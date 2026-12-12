"""Pipeline step 3 for N videos: render the chain in chain.json (from chain_matching.py) as one video.

    python chain_morph.py video/a.mp4 video/b.mp4 video/c.mp4 [--context 3] [--clip 3]

Give the videos in the same order as to chain_matching.py; that order names the output folder. The output plays the
first video in the chain, morphs into the next at each cut with the same rigid line MLS morph as mls_morph.py, and
ends with the last video. Videos the chain flips (chain.json "mirrored") play flipped left-right throughout. Frames
are tagged with the video names, and each morph with "<from>-><to>".
Writes outputs/chain__<v1>__<v2>__.../chain_mls_morph.mp4, plus chain_mls_morph_cut<k>_clip.mp4 for each cut: that
morph with up to --clip seconds before and after it, never reaching into another morph.
"""
import argparse
import gc
import json
from pathlib import Path

from chain_matching import chain_output_dir, short_name
from mls_morph import _FixedSizeWriter, add_edge_args, prepare_morph, render_morph
from morph_plan import MorphConfig, Pair
from video_io import open_writer
from video_pose import PoseConfig, oriented, refine_poses, run_pose, swap_arms


class _ClipTap:
    """Passes frames on to a writer and also copies output frame ranges [start, stop) to their own files."""

    def __init__(self, writer, clips, fps):
        self.writer, self.clips, self.fps, self.i, self.open = writer, clips, fps, 0, {}

    def append_data(self, f):
        self.writer.append_data(f)
        for k, (path, start, stop) in enumerate(self.clips):
            if start <= self.i < stop:
                if k not in self.open:
                    self.open[k] = open_writer(path, self.fps)
                self.open[k].append_data(f)
            elif self.i >= stop and k in self.open:
                self.open.pop(k).close()
        self.i += 1

    def close(self):
        for w in self.open.values():
            w.close()
        self.open = {}


def chain_layout(chain, videos, context=None):
    """For each cut: (first A frame written, end of the B frames written (exclusive) or None for the end of the
    video, output index of the first blend frame, plain frames before the blend, plain frames after it)."""
    s = chain["settings"]
    n = (s["overlap"] - 1) * s["frame_stride"] + 1
    cuts, out, g = chain["cuts"], [], 0
    for k, c in enumerate(cuts):
        a0, b0 = c["start_a"]["frame"], c["start_b"]["frame"]
        vb = videos[c["video_b"]]
        a_from = a0 if k > 0 else 0 if context is None else max(0, a0 - context)
        last = k + 1 == len(cuts)
        b_until = cuts[k + 1]["start_a"]["frame"] if not last else None if context is None else b0 + n + context
        pre = a0 - a_from if k == 0 else out[-1][4]
        post = (min(b_until, vb.frame_count) if b_until is not None else vb.frame_count) - b0 - n
        g += pre if k == 0 else n + pre
        out.append((a_from, b_until, g, pre, post))
    return out


def blend_frames(chain, margin=15):
    """{video: frame indices} in and up to `margin` frames around the morphs: the ones whose keypoints shape them."""
    s = chain["settings"]
    n = (s["overlap"] - 1) * s["frame_stride"] + 1
    out = {}
    for c in chain["cuts"]:
        for v, start in ((c["video_a"], c["start_a"]["frame"]), (c["video_b"], c["start_b"]["frame"])):
            out.setdefault(v, set()).update(range(start - margin, start + n + margin))
    return out


def morph_chain(videos, poses, chain, cfg: MorphConfig, out_path, context=None, clip_sec=3.0):
    """Render the chain. videos/poses: {posix path: Video / pose dict} for every video in it, already flipped
    (video_pose.oriented) where chain["mirrored"] says so."""
    s = chain["settings"]
    overlap, stride = s["overlap"], s["frame_stride"]
    n = (overlap - 1) * stride + 1
    out_path = Path(out_path)
    first = videos[chain["videos"][0]]
    layout = chain_layout(chain, videos, context)
    clips = []
    for k, (_, _, g, pre, post) in enumerate(layout, 1):
        c = int(round(clip_sec * first.fps))
        if c > 0:
            clips.append((out_path.with_name(f"{out_path.stem}_cut{k}_clip{out_path.suffix}"),
                          g - min(c, pre), g + n + min(c, post)))
    with open_writer(out_path, first.fps) as w:
        tap = _ClipTap(w, clips, first.fps)
        writer = _FixedSizeWriter(tap)
        try:
            for k, (c, (a_from, b_until, _, _, _)) in enumerate(zip(chain["cuts"], layout), 1):
                ka, kb = c["video_a"], c["video_b"]
                na, nb = (short_name(Path(k).stem, 24) + (" mirrored" if getattr(videos[k], "mirrored", False) else "")
                          for k in (ka, kb))
                print(f"--- cut {k}/{len(layout)}: {na} {c['start_a']['time']:.2f}s -> {nb} {c['start_b']['time']:.2f}s ---")
                pose_a = swap_arms(poses[ka]) if c.get("swap_arms") else poses[ka]      # set by hand in chain.json
                plan, hd = prepare_morph(Pair(videos[ka], pose_a, videos[kb], poses[kb], frame_stride=stride),
                                         c["start_a"]["frame"], c["start_b"]["frame"], cfg, overlap,
                                         (na, nb, f"{na}->{nb}"))
                render_morph(plan, hd, writer, None, 0, a_from=a_from, b_until=b_until)
                plan = hd = None
                gc.collect()
        finally:
            tap.close()
    print("Saved:", out_path)
    for path, _, _ in clips:
        print("Saved clip:", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--chain", default=None, help="chain.json (default outputs/chain__<v1>__<v2>__.../chain.json)")
    ap.add_argument("--name", default=None, help="output folder name under outputs/, as given to chain_matching.py")
    ap.add_argument("--context", type=float, default=None,
                    help="seconds of the first video before the first morph and of the last after the last "
                         "(default: all of them)")
    ap.add_argument("--clip", type=float, default=3.0,
                    help="seconds before / after each morph in its _cut<k>_clip.mp4 (0 = no clips)")
    ap.add_argument("--output", default=MorphConfig.output, choices=["full", "center", "crop"])
    ap.add_argument("--seg-handles", default=MorphConfig.seg_handles,
                    help="none, outline, rays, parts or both (= outline+rays); combine kinds with +")
    ap.add_argument("--background", default=MorphConfig.background_mode, choices=["inpaint", "plate"])
    ap.add_argument("--align-cameras", action="store_true", help='"plate": align the two framings')
    ap.add_argument("--no-arm-layers", action="store_true", help="do not warp forearms + hands as separate layers")
    ap.add_argument("--no-flow", action="store_true", help="skip the optical-flow alignment before the dissolve")
    ap.add_argument("--dissolve-window", type=float, default=MorphConfig.dissolve_window,
                    help="fraction of the blend the colours switch over (1 = linear over the whole blend)")
    ap.add_argument("--dissolve-bands", type=int, default=MorphConfig.dissolve_bands,
                    help="pyramid bands of the dissolve (1 = single band)")
    ap.add_argument("--seg-model-size", default=MorphConfig.seg_model_size,
                    help="Sapiens segmentation size; v2-<size> for Sapiens2")
    ap.add_argument("--no-labels", action="store_true", help="do not write the video names on the frames")
    ap.add_argument("--suffix", default="", help="added to the output file names")
    ap.add_argument("--refine-pose", default=None, metavar="SIZE",
                    help="re-estimate the keypoints around each morph with this Sapiens size, e.g. v2-5b; the cuts stay")
    edge = add_edge_args(ap)
    args = ap.parse_args(argv)
    out_dir = chain_output_dir(args.videos, name=args.name)
    chain = json.loads(Path(args.chain or out_dir / "chain.json").read_text())
    s = chain["settings"]
    loaded = run_pose(chain["videos"], PoseConfig(model_size=s["model_size"], frame_stride=s["frame_stride"]))
    if args.refine_pose:
        loaded = refine_poses(loaded, blend_frames(chain), PoseConfig(model_size=args.refine_pose))
    mirrored = chain.get("mirrored", {})
    loaded = [oriented(v, p, mirrored.get(Path(v.path).as_posix(), False)) for v, p in loaded]
    videos = {Path(v.path).as_posix(): v for v, _ in loaded}
    poses = {Path(v.path).as_posix(): p for v, p in loaded}
    cfg = MorphConfig(**{name: getattr(args, name) for name in edge}, label_segments=not args.no_labels,
                      output=args.output, seg_handles=args.seg_handles, background_mode=args.background,
                      align_cameras=args.align_cameras, use_arm_layers=not args.no_arm_layers,
                      flow_align=not args.no_flow, dissolve_window=args.dissolve_window,
                      dissolve_bands=args.dissolve_bands, seg_model_size=args.seg_model_size)
    ctx = None if args.context is None else int(round(args.context * loaded[0][0].fps))
    morph_chain(videos, poses, chain, cfg, out_dir / f"chain_mls_morph{args.suffix}.mp4", ctx, args.clip)


if __name__ == "__main__":
    main()
