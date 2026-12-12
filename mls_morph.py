"""Pipeline step 3: rigid line MLS morph between two videos at a fit from matches.json (step 2).

    python mls_morph.py video/IMG_5627.MOV video/IMG_5629.MOV --rank 1            # A, morph, B -> one video
    python mls_morph.py video/IMG_5627.MOV video/IMG_5629.MOV --composite 5      # alternating A->B, B->A, ... clips

For each blend frame k (A frame a0+k with B frame b0+k, dissolve weight t = k / (n-1)) both frames are warped
with rigid line MLS onto in-between line handles (1-g) lines_A + g lines_B, then cross-dissolved. Line handles are
the skeleton bones, optionally plus handles from the segmentation (see MorphConfig.seg_handles). With output "full"
the subject is cut out, morphed in a subject-centred crop and pasted back onto a background dissolved between the
two videos, at a position interpolated between A's and B's.
"""
import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

import draw_utils as du
from bn_lines import drop_bad_lines
from delaunay_warp import draw_mesh, point_handles
from morph_flow import FlowAligner
from morph_handles import build_morph_lines, frame_layers, seg_overlay
from morph_plan import (WARPS, MorphConfig, Pair, bone_fraction, build_transition_plan, geometry_weight, mls_morph_pair,
                        prepare, tag)
from morph_scene import build_scene, center_crop, clean_edges, compose_full_frame, follow_path, frame_alphas
from video_io import even_crop, open_writer, pair_output_dir
from video_pose import PoseConfig, oriented, run_pose


def load_pair(path_a, path_b, pose_cfg: PoseConfig = None):
    """Videos + pose sequences (step 1, cached) as a Pair."""
    pose_cfg = pose_cfg or PoseConfig()
    (va, pa), (vb, pb) = run_pose([path_a, path_b], pose_cfg)
    return Pair(va, pa, vb, pb, frame_stride=pose_cfg.frame_stride)


def load_matches(path):
    return json.loads(Path(path).read_text())


def default_overlap(matches, cfg: MorphConfig):
    """Blend length in processed frames: cfg.overlap, or the matched sequence length + 2."""
    return cfg.overlap or matches["settings"]["num_frame_seq"] + 2


def blend_overlap(blend_sec, fps, stride):
    """Blend length in processed frames for a blend of blend_sec seconds (None: None, i.e. the default)."""
    return None if blend_sec is None else max(2, int(round(blend_sec * fps / stride)) + 1)


def get_fit(matches, rank):
    fit = next((f for f in matches["sequence_matches"] if f["rank"] == rank), None)
    if fit is None:
        raise ValueError(f"No sequence fit with rank {rank} ({len(matches['sequence_matches'])} fits)")
    return fit


def fit_pair(pair: Pair, fit):
    """The pair as the fit saw it: with B flipped left-right (frames and poses) if the fit says mirror_b."""
    if not fit.get("mirror_b"):
        return pair
    vb, pb = oriented(pair.video_b, pair.pose_b, True)
    return replace(pair, video_b=vb, pose_b=pb)


def prepare_morph(pair: Pair, frame_a, frame_b, cfg: MorphConfig, overlap, labels=("A", "B", "MLS")):
    """Plan + line handles (+ background scene) for morphing pair.video_a at frame_a into pair.video_b at frame_b."""
    plan = build_transition_plan(pair, frame_a, frame_b, cfg, overlap)
    plan["labels"] = labels
    handles = build_morph_lines(plan)
    if cfg.warp == "beier-neely":
        handles = drop_bad_lines(handles)
    elif cfg.warp == "delaunay":
        g = [geometry_weight(float(t), cfg.geom_ramp) for t in plan["w_b"]]
        handles = point_handles(handles, g, cfg.out_size[::-1])
    if cfg.full:
        plan["scene"] = build_scene(plan)
        if cfg.output == "center" and cfg.center_follow:
            plan["center_path"] = follow_path(plan)
    n_skel = handles["n_skeleton"]
    print(f"A frame {plan['a0']} <-> B frame {plan['b0']} | {plan['n_blend']} blend frames | "
          f"{len(handles['names'])} line handles ({n_skel} skeleton bones + {len(handles['names']) - n_skel} segmentation)")
    return plan, handles


def render_morph(plan, handles, out, warps_path=None, n_preview=5, context=None, clip=None, a_from=None,
                 b_until=None):
    """Write A (before a0), the MLS morph of A[a0:a0+n] into B[b0:b0+n], then B (after b0+n).

    out: a file path, or an open writer (anything with append_data; left open).
    context: None for the whole videos, else only this many frames of A before and of B after the morph.
    a_from, b_until: explicit first A frame and end (exclusive) B frame; they override context.
    warps_path: optional side-by-side video of the two warped frames with the in-between lines drawn.
    clip: optional (path, frames): also write, in the same pass, just the morph with up to this many frames of A
          before and of B after it (fewer where a video runs out).
    Returns [(k, t, morph, warp_a, warp_b, lines)] for n_preview evenly spaced blend frames."""
    cfg, pair = plan["cfg"], plan["pair"]
    va, vb = pair.video_a, pair.video_b
    a0, b0, n, w_b = plan["a0"], plan["b0"], plan["n_blend"], plan["w_b"]
    lab_a, lab_b, lab_m = plan["labels"]
    path = plan.get("center_path")
    size = cfg.center_crop_size if cfg.output == "center" else None
    fin = lambda f, j: center_crop(f, size, None if path is None else path[min(j, len(path) - 1)])
    size_a = (va.width, va.height)
    as_a_size = lambda f: f if (f.shape[1], f.shape[0]) == size_a else cv2.resize(f, size_a)
    lines_a, lines_b = handles["lines_a"], handles["lines_b"]
    preview_k = set(np.linspace(0, n - 1, max(n_preview, 1)).round().astype(int).tolist()) if n_preview else set()
    aligner = FlowAligner(cfg) if cfg.flow_align else None
    previews = []
    own = not hasattr(out, "append_data")
    writer = open_writer(out, va.fps) if own else out
    warp_writer = open_writer(warps_path, va.fps) if warps_path else None
    clip_writer = open_writer(clip[0], va.fps) if clip else None
    clip_start_a = a0 - clip[1] if clip else 0                # A frames from here on, and B frames before
    clip_stop_b = b0 + n + clip[1] if clip else 0             # this, also go to the clip

    def emit(img, in_clip=True):
        writer.append_data(img)
        if clip_writer is not None and in_clip:
            clip_writer.append_data(img)

    start = a_from if a_from is not None else 0 if context is None else max(0, a0 - context)
    stop_b = b_until if b_until is not None else None if context is None else b0 + n + context
    gen_b = vb.iter_frames(start=b0, stop=stop_b)
    try:
        for idx, frame_a in tqdm(va.iter_frames(start=start, stop=a0 + n), total=a0 + n - start, desc="MLS morph: A + morph"):
            if idx < a0:
                emit(tag(fin(even_crop(frame_a), idx) if cfg.full else prepare(frame_a, idx, "A", plan), lab_a, plan),
                     idx >= clip_start_a)
                continue
            k = idx - a0
            idx_b, frame_b = next(gen_b)
            t = float(w_b[k])
            lay_a, lay_b = frame_layers(handles, k)
            if cfg.full:
                pa, pb = frame_alphas(plan, handles, frame_a, idx, frame_b, idx_b)
                (ca, ma), (cb, mb) = (clean_edges(f, m, cfg.edge_clean) for f, m in ((frame_a, pa), (frame_b, pb)))
                fa = np.dstack([prepare(ca, idx, "A", plan, cv2.BORDER_REPLICATE), prepare(ma, idx, "A", plan)])
                fb = np.dstack([prepare(cb, idx_b, "B", plan, cv2.BORDER_REPLICATE), prepare(mb, idx_b, "B", plan)])
            else:
                fa, fb = prepare(frame_a, idx, "A", plan), prepare(frame_b, idx_b, "B", plan)
            img, warp_a, warp_b, lt = mls_morph_pair(fa, fb, lines_a[k], lines_b[k], t, cfg.mls_step, cfg.geom_ramp,
                                                     lay_a, lay_b, aligner, cfg.dissolve_window, cfg.dissolve_bands, cfg.warp)
            if cfg.full:
                img = fin(compose_full_frame(img, (frame_a, pa), (frame_b, pb), idx, idx_b, k, t,
                                             geometry_weight(t, cfg.geom_ramp), plan), idx)
                warp_a, warp_b = warp_a[..., :3].copy(), warp_b[..., :3].copy()
            if k in preview_k:
                previews.append((k, t, img.copy(), warp_a, warp_b, lt))
            if warp_writer is not None:
                draw = (lambda f, l: draw_mesh(f, l, lay_a)) if cfg.warp == "delaunay" else du.draw_lines
                warp_writer.append_data(np.hstack([draw(warp_a, lt), draw(warp_b, lt)]))
            emit(tag(img, lab_m, plan))
        n_rest = (vb.frame_count if stop_b is None else min(stop_b, vb.frame_count)) - b0 - n
        for idx_b, frame_b in tqdm(gen_b, total=max(n_rest, 0), desc="MLS morph: rest of B"):
            emit(tag(fin(even_crop(as_a_size(frame_b)), a0 + idx_b - b0) if cfg.full
                     else prepare(frame_b, idx_b, "B", plan), lab_b, plan), idx_b < clip_stop_b)
    finally:
        if own:
            writer.close()
        if warp_writer is not None:
            warp_writer.close()
        if clip_writer is not None:
            clip_writer.close()
    return previews


def morph_fit(pair: Pair, matches, rank, cfg: MorphConfig, out_path, warps_path=None, context=None, n_preview=5,
              clip_sec=3.0):
    """Morph the fit of the given rank: A up to the match, the morph, then B. Returns (plan, handles, previews).

    Also writes <out_path stem>_clip.mp4: the morph with clip_sec of A before and of B after it (less where a video
    runs out). Skipped when clip_sec is 0 or context already limits the main video to that much."""
    fit = get_fit(matches, rank)
    mirrored = " (B mirrored)" if fit.get("mirror_b") else ""
    print(f"Fit #{rank}: A {fit['start_a']['time']:.2f}s <-> B {fit['start_b']['time']:.2f}s{mirrored} | distance "
          f"{fit['distance']} (pose {fit['pose_distance']}, position {fit['position_distance']})")
    plan, handles = prepare_morph(fit_pair(pair, fit), fit["start_a"]["frame"], fit["start_b"]["frame"], cfg,
                                  default_overlap(matches, cfg), ("A", "B mirrored" if mirrored else "B", "MLS"))
    out_path = Path(out_path)
    clip_frames = int(round(clip_sec * pair.video_a.fps))
    clip = None
    if clip_frames > 0 and (context is None or context > clip_frames):
        clip = (out_path.with_name(f"{out_path.stem}_clip{out_path.suffix}"), clip_frames)
    previews = render_morph(plan, handles, out_path, warps_path, n_preview, context, clip)
    print("Saved:", out_path)
    if clip:
        print("Saved clip:", clip[0])
    return plan, handles, previews


class _FixedSizeWriter:
    """Resizes every frame to the first frame's size (the two videos may differ)."""

    def __init__(self, writer):
        self.writer, self.size = writer, None

    def append_data(self, f):
        if self.size is None:
            self.size = (f.shape[1], f.shape[0])
        elif (f.shape[1], f.shape[0]) != self.size:
            f = cv2.resize(f, self.size)
        self.writer.append_data(f)


def select_fits(pair: Pair, matches, cfg: MorphConfig, n=5, min_gap_sec=1.0, min_bone_fraction=0.95):
    """Valid fits among ranks 1..n: not within min_gap_sec of an already chosen fit (in A or in B) and with at least
    min_bone_fraction of the skeleton bones reliable in both sequences. Returns (chosen, [(rank, reason skipped)])."""
    overlap = default_overlap(matches, cfg)
    n_blend = (overlap - 1) * pair.frame_stride + 1
    used, skipped = [], []
    for f in sorted((f for f in matches["sequence_matches"] if f["rank"] <= n), key=lambda f: f["rank"]):
        ta, tb = f["start_a"]["time"], f["start_b"]["time"]
        near = next((u for u in used if abs(u["start_a"]["time"] - ta) < min_gap_sec
                     or abs(u["start_b"]["time"] - tb) < min_gap_sec), None)
        if near is not None:
            skipped.append((f["rank"], f"within {min_gap_sec:g}s of fit #{near['rank']}"))
            continue
        bf = bone_fraction(pair, f["start_a"]["frame"], f["start_b"]["frame"], n_blend, cfg)
        if bf < min_bone_fraction:
            skipped.append((f["rank"], f"only {bf:.0%} of skeleton bones reliable"))
            continue
        used.append(f)
    return used, skipped


def make_composite(pair: Pair, matches, cfg: MorphConfig, out_path, n=5, context_sec=2.0, min_gap_sec=1.0,
                   min_bone_fraction=0.95):
    """One video going back and forth: the valid fits among the top n, in rank order, alternate direction
    (1st A -> B, 2nd B -> A, ...), each with context_sec of the source before and of the target after.
    Returns the list of (rank, direction) morphs made."""
    used, skipped = select_fits(pair, matches, cfg, n, min_gap_sec, min_bone_fraction)
    for r, why in skipped:
        print(f"Skipping fit #{r}: {why}")
    print("Composite fits:", ", ".join(f"#{f['rank']}" for f in used) or "none")
    overlap = default_overlap(matches, cfg)
    ctx = int(round(context_sec * pair.video_a.fps))
    out_path = Path(out_path)
    part = out_path.with_name(f"{out_path.stem}_part.mp4")   # each morph goes to a part file first, so a
    done = []                                                # morph that fails leaves nothing behind
    with open_writer(out_path, pair.video_a.fps) as w:
        writer = _FixedSizeWriter(w)
        for f in used:
            r, fa, fb = f["rank"], f["start_a"]["frame"], f["start_b"]["frame"]
            swap = len(done) % 2 == 1                          # alternate, counting the morphs actually made
            name = "B->A" if swap else "A->B"
            lb = "B mirrored" if f.get("mirror_b") else "B"
            print(f"--- fit #{r}: {name}{' (B mirrored)' if f.get('mirror_b') else ''} ---")
            try:
                p = fit_pair(pair, f)
                if swap:
                    plan, hd = prepare_morph(p.swapped(), fb, fa, cfg, overlap, (lb, "A", f"#{r} B->A"))
                else:
                    plan, hd = prepare_morph(p, fa, fb, cfg, overlap, ("A", lb, f"#{r} A->B"))
                render_morph(plan, hd, part, None, 0, context=ctx)
            except Exception as e:                             # e.g. the blend runs off the end of a video
                print(f"Fit #{r} {name} failed, left out: {type(e).__name__}: {e}")
                continue
            finally:
                plan = hd = None
                gc.collect()
            cap = cv2.VideoCapture(str(part))
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                writer.append_data(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            done.append((r, name))
    part.unlink(missing_ok=True)
    print(f"Saved composite ({len(done)} morphs):", out_path)
    return done


def handles_figure(plan, handles):
    """Line handles on the first blend frame of A and the last of B (skeleton white, segmentation coloured), plus the
    segmentation and arm layers when used."""
    import matplotlib.pyplot as plt
    pair = plan["pair"]
    ia, ib = plan["a0"], plan["b0"] + plan["n_blend"] - 1
    fa, fb = pair.video_a.get_frames([ia])[ia], pair.video_b.get_frames([ib])[ib]
    n_skel, n_all = handles["n_skeleton"], len(handles["names"])
    cols = [(255, 255, 255)] * n_skel + [tuple(int(255 * c) for c in plt.get_cmap("hsv")(i / max(1, n_all - n_skel))[:3])
                                         for i in range(n_all - n_skel)]
    shown = [du.draw_lines(prepare(fa, ia, "A", plan), handles["lines_a"][0], color=cols),
             du.draw_lines(prepare(fb, ib, "B", plan), handles["lines_b"][-1], color=cols)]
    titles = [f"A frame {ia} (morph start)", f"B frame {ib} (morph end)"]
    if handles["seg_a"] is not None:
        shown += [prepare(seg_overlay(fa, handles["seg_a"][ia]), ia, "A", plan),
                  prepare(seg_overlay(fb, handles["seg_b"][ib]), ib, "B", plan)]
        titles += ["A segmentation", "B segmentation"]
    fig, axes = plt.subplots(1, len(shown), figsize=(4 * len(shown), 6), squeeze=False)
    for ax, img, t in zip(axes[0], shown, titles):
        ax.imshow(img); ax.set_title(t); ax.axis("off")
    fig.tight_layout()
    return fig


def previews_figure(previews):
    """Morph frames and the two warps that were dissolved to make them."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, len(previews), figsize=(3 * len(previews), 12), squeeze=False)
    for c, (k, t, out, wa, wb, lt) in enumerate(previews):
        for r, (img, name) in enumerate([(out, "morph"), (du.draw_lines(wa, lt), "A warped"), (du.draw_lines(wb, lt), "B warped")]):
            axes[r, c].imshow(img)
            axes[r, c].set_title(f"{name}, blend frame {k}\nt = {t:.2f}", fontsize=9)
            axes[r, c].axis("off")
    fig.tight_layout()
    return fig


def add_edge_args(ap):
    """Add the person-mask and cut-out edge options to a parser; returns the MorphConfig fields they set."""
    ap.add_argument("--seg-box", default=MorphConfig.seg_box, choices=["frame", "fixed"],
                    help="box given to the segmentation: fitted to each frame, or one for the whole blend")
    edge = {"seg_smooth_mask": "average the person mask over this many frames on each side (0 = off)",
            "seg_fill_below": "fill mask holes from Mask R-CNN below this keypoint coverage (1.01 = always)",
            "edge_clean": "trim the cut-out by this many px and continue its edge colours outwards (0 = off)",
            "bg_dilate": "px around the subject also removed from the background",
            "paste_dilate": "px the pasted cut-out is grown by", "paste_feather": "blur (px) of the pasted cut-out's edge"}
    for name, text in edge.items():
        ap.add_argument("--" + name.replace("_", "-"), default=getattr(MorphConfig, name), help=text,
                        type=float if name in ("seg_fill_below", "paste_feather") else int)
    return ["seg_box", *edge]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_a"); ap.add_argument("video_b")
    ap.add_argument("--matches", default=None, help="matches.json (default outputs/<A>__<B>/matches.json)")
    ap.add_argument("--rank", type=int, default=1, help="fit to morph (1 = best)")
    ap.add_argument("--composite", type=int, default=0, metavar="N",
                    help="instead: alternating composite of the valid fits among the top N")
    ap.add_argument("--context", type=float, default=None,
                    help="seconds of A before / B after the morph (default: whole videos; composite: 2)")
    ap.add_argument("--clip", type=float, default=3.0,
                    help="also write rank<r>_mls_morph_clip.mp4 with this many seconds of A before / B after the "
                         "morph (0 = off)")
    ap.add_argument("--output", default=MorphConfig.output, choices=["full", "center", "crop"])
    ap.add_argument("--seg-handles", default=MorphConfig.seg_handles,
                    help="none, outline, rays, parts or both (= outline+rays); combine kinds with +")
    ap.add_argument("--background", default=MorphConfig.background_mode, choices=["inpaint", "plate"])
    ap.add_argument("--align-cameras", action="store_true", help='"plate": align the two framings')
    ap.add_argument("--no-arm-layers", action="store_true", help="do not warp forearms + hands as separate layers")
    ap.add_argument("--warp", default=MorphConfig.warp, choices=list(WARPS),
                    help="beier-neely and delaunay add their name to the output names")
    ap.add_argument("--no-flow", action="store_true", help="skip the optical-flow alignment before the dissolve")
    ap.add_argument("--dissolve-window", type=float, default=MorphConfig.dissolve_window,
                    help="fraction of the blend the colours switch over (1 = linear over the whole blend)")
    ap.add_argument("--dissolve-bands", type=int, default=MorphConfig.dissolve_bands,
                    help="pyramid bands of the dissolve (1 = single band)")
    ap.add_argument("--blend-sec", type=float, default=None,
                    help="length of the morph in seconds of video A (default: the matched sequence length + 2 frames)")
    ap.add_argument("--warps", action="store_true", help="also write the side-by-side warps video")
    ap.add_argument("--model-size", default=PoseConfig.model_size, help="Sapiens pose size; v2-<size> for Sapiens2")
    ap.add_argument("--seg-model-size", default=MorphConfig.seg_model_size,
                    help="Sapiens segmentation size; v2-<size> for Sapiens2")
    edge = add_edge_args(ap)
    ap.add_argument("--stride", type=int, default=PoseConfig.frame_stride)
    args = ap.parse_args(argv)
    out_dir = pair_output_dir(args.video_a, args.video_b)
    matches = load_matches(args.matches or out_dir / "matches.json")
    pair = load_pair(args.video_a, args.video_b, PoseConfig(model_size=args.model_size, frame_stride=args.stride))
    cfg = MorphConfig(**{name: getattr(args, name) for name in edge},
                      warp=args.warp, output=args.output, seg_handles=args.seg_handles, seg_model_size=args.seg_model_size,
                      background_mode=args.background, align_cameras=args.align_cameras, use_arm_layers=not args.no_arm_layers,
                      flow_align=not args.no_flow, dissolve_window=args.dissolve_window,
                      dissolve_bands=args.dissolve_bands,
                      overlap=blend_overlap(args.blend_sec, pair.video_a.fps, pair.frame_stride))
    sfx = "" if args.warp == "mls" else f"_{args.warp}"
    if args.composite:
        make_composite(pair, matches, cfg, out_dir / f"composite_mls_morph{sfx}.mp4", n=args.composite,
                       context_sec=2.0 if args.context is None else args.context)
    else:
        ctx = None if args.context is None else int(round(args.context * pair.video_a.fps))
        morph_fit(pair, matches, args.rank, cfg, out_dir / f"rank{args.rank}_mls_morph{sfx}.mp4",
                  out_dir / f"rank{args.rank}_mls_warps{sfx}.mp4" if args.warps else None, ctx, clip_sec=args.clip)


if __name__ == "__main__":
    main()
