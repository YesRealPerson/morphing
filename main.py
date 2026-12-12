"""Run the full video morph pipeline on N videos: pose -> chain of matched cuts -> one morphed video.

    python main.py video/a.mp4 video/b.mp4 video/c.mp4 [--fixed-order] [--min-segment 2]
    python main.py "video/Final Group" --fixed-order --no-mirror --seq 6 --min-segment 0.1 --name chain__final_group
    python main.py --chain outputs/chain__final_group/chain.json        # render an existing (e.g. hand-edited) chain

1. pose   (utils/sapiens)  Sapiens keypoints for every frame of every video, cached in cache/.
2. match  (utils/match)    the chain through all the videos with the lowest sum of cut distances -> chain.json.
3. morph  (utils/mls)      the chain rendered with a rigid line MLS morph at each cut -> chain_mls_morph.mp4, plus
                           chain_mls_morph_cut<k>_clip.mp4 with each morph and up to --clip seconds around it.

A folder argument stands for the videos in it, in name order. Outputs go to outputs/<--name>, by default
outputs/chain__<v1>__<v2>__... (or the folder of --chain). --match-only stops after chain.json, which can be edited
by hand (cuts, or "swap_arms": true on a cut) and then rendered with --chain.
"""
import argparse
import json
from pathlib import Path

from utils.match.chain import ChainConfig, match_chain, print_chain, write_chain
from utils.match.distance import MatchConfig
from utils.mls.chain import blend_frames, morph_chain
from utils.mls.plan import MorphConfig
from utils.sapiens import sapiens2
from utils.sapiens.pose import PoseConfig, oriented, refine_poses, run_pose
from utils.video_io import SUPPORTED_EXTENSIONS, short_name


def expand_videos(args):
    """Video paths: a folder stands for the video files in it, in name order."""
    out = []
    for a in args:
        p = Path(a)
        out += sorted(str(f) for f in p.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS) if p.is_dir() else [a]
    return out


def output_dir(args, videos):
    """outputs/<name>, by default the --chain file's folder, else chain__<folder> for a single folder argument, else
    chain__<stem 1>__<stem 2>__... (each stem shortened if the whole name would be over 80 characters)."""
    if args.name:
        out = Path("outputs") / args.name
    elif args.chain:
        out = Path(args.chain).parent
    elif len(args.videos) == 1 and Path(args.videos[0]).is_dir():
        out = Path("outputs") / ("chain__" + short_name(Path(args.videos[0]).name, 60))
    else:
        stems = [Path(p).stem for p in videos]
        name = "chain__" + "__".join(stems)
        if len(name) > 80:
            name = "chain__" + "__".join(short_name(s) for s in stems)
        out = Path("outputs") / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def edge_args(ap):
    """Add the person-mask and cut-out edge options; returns the MorphConfig fields they set."""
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


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", help="videos, or folders of videos, in chain order for --fixed-order")
    ap.add_argument("--name", default=None, help="output folder under outputs/")

    g = ap.add_argument_group("1. pose")
    g.add_argument("--model-size", default=PoseConfig.model_size,
                   choices=["0.3b", "0.6b", "1b", *sapiens2.SIZES], help="Sapiens pose size")
    g.add_argument("--stride", type=int, default=PoseConfig.frame_stride, help="process every Nth frame")

    g = ap.add_argument_group("2. match")
    g.add_argument("--chain", default=None, help="render this chain.json instead of searching for one")
    g.add_argument("--match-only", action="store_true", help="stop after writing chain.json")
    g.add_argument("--fixed-order", action="store_true", help="visit the videos in the order given")
    g.add_argument("--min-segment", type=float, default=ChainConfig.min_segment_sec,
                   help="seconds of plain playback of each video between its blends")
    g.add_argument("--seq", type=int, default=MatchConfig.num_frame_seq, help="sequence length (processed frames)")
    g.add_argument("--position-weight", type=float, default=MatchConfig.position_weight)
    g.add_argument("--scale-weight", type=float, default=MatchConfig.scale_weight)
    g.add_argument("--velocity", action="store_true", help="add the velocity term")
    g.add_argument("--no-mirror", action="store_true", help="do not try videos flipped left-right")
    g.add_argument("--blend-sec", type=float, default=None,
                   help="length of each morph in seconds of the first video (default: --seq + 2 processed frames)")

    g = ap.add_argument_group("3. morph")
    g.add_argument("--context", type=float, default=None,
                   help="seconds of the first video before the first morph and of the last after the last "
                        "(default: all of them)")
    g.add_argument("--clip", type=float, default=3.0,
                   help="seconds before / after each morph in its _cut<k>_clip.mp4 (0 = no clips)")
    g.add_argument("--output", default=MorphConfig.output, choices=["full", "center", "crop"])
    g.add_argument("--seg-handles", default=MorphConfig.seg_handles,
                   help="none, outline, rays, parts or both (= outline+rays); combine kinds with +")
    g.add_argument("--background", default=MorphConfig.background_mode, choices=["inpaint", "plate"])
    g.add_argument("--align-cameras", action="store_true", help='"plate": align the two framings')
    g.add_argument("--no-arm-layers", action="store_true", help="do not warp forearms + hands as separate layers")
    g.add_argument("--no-flow", action="store_true", help="skip the optical-flow alignment before the dissolve")
    g.add_argument("--dissolve-window", type=float, default=MorphConfig.dissolve_window,
                   help="fraction of the blend the colours switch over (1 = linear over the whole blend)")
    g.add_argument("--dissolve-bands", type=int, default=MorphConfig.dissolve_bands,
                   help="pyramid bands of the dissolve (1 = single band)")
    g.add_argument("--seg-model-size", default=MorphConfig.seg_model_size,
                   help="Sapiens segmentation size; v2-<size> for Sapiens2")
    g.add_argument("--refine-pose", default=None, metavar="SIZE",
                   help="re-estimate the keypoints around each morph with this Sapiens size, e.g. v2-5b; the cuts stay")
    g.add_argument("--no-labels", action="store_true", help="do not write the video names on the frames")
    g.add_argument("--suffix", default="", help="added to the output file names")
    edge = edge_args(g)
    args = ap.parse_args(argv)
    if not args.chain and len(expand_videos(args.videos)) < 2:
        ap.error("give at least two videos (or a folder of them), or --chain")
    if args.chain and args.match_only:
        ap.error("--match-only searches for a chain; it cannot be combined with --chain")
    args.edge = edge
    return args


def main(argv=None):
    args = parse_args(argv)

    # ---- 1 + 2: pose, then the chain (or an existing chain.json) ----
    if args.chain:
        chain = json.loads(Path(args.chain).read_text())
        out_dir = output_dir(args, chain["videos"])
        s = chain["settings"]
        loaded = run_pose(chain["videos"], PoseConfig(model_size=s["model_size"], frame_stride=s["frame_stride"]))
    else:
        paths = expand_videos(args.videos)
        out_dir = output_dir(args, paths)
        pose_cfg = PoseConfig(model_size=args.model_size, frame_stride=args.stride)
        loaded = run_pose(paths, pose_cfg)
        cfg = MatchConfig(num_frame_seq=args.seq, position_weight=args.position_weight, scale_weight=args.scale_weight,
                          use_velocity=args.velocity, allow_mirror=not args.no_mirror)
        overlap = (None if args.blend_sec is None
                   else max(2, int(round(args.blend_sec * loaded[0][0].fps / pose_cfg.frame_stride)) + 1))
        ccfg = ChainConfig(min_segment_sec=args.min_segment, fixed_order=args.fixed_order, overlap=overlap)
        chain = match_chain([v for v, _ in loaded], [p for _, p in loaded], cfg, ccfg, pose_cfg)
        print("Wrote", write_chain(chain, out_dir / "chain.json"))
    print_chain(chain)
    if args.match_only:
        return

    # ---- 3: render ----
    by_path = {Path(v.path).as_posix(): (v, p) for v, p in loaded}
    loaded = [by_path[Path(p).as_posix()] for p in chain["videos"]]          # chain order
    if args.refine_pose:
        loaded = refine_poses(loaded, blend_frames(chain), PoseConfig(model_size=args.refine_pose))
    mirrored = chain.get("mirrored", {})
    loaded = [oriented(v, p, mirrored.get(Path(v.path).as_posix(), False)) for v, p in loaded]
    videos = {Path(v.path).as_posix(): v for v, _ in loaded}
    poses = {Path(v.path).as_posix(): p for v, p in loaded}
    cfg = MorphConfig(**{name: getattr(args, name) for name in args.edge}, label_segments=not args.no_labels,
                      output=args.output, seg_handles=args.seg_handles, background_mode=args.background,
                      align_cameras=args.align_cameras, use_arm_layers=not args.no_arm_layers,
                      flow_align=not args.no_flow, dissolve_window=args.dissolve_window,
                      dissolve_bands=args.dissolve_bands, seg_model_size=args.seg_model_size)
    ctx = None if args.context is None else int(round(args.context * loaded[0][0].fps))
    morph_chain(videos, poses, chain, cfg, out_dir / f"chain_mls_morph{args.suffix}.mp4", ctx, args.clip)


if __name__ == "__main__":
    main()
