"""Run Sapiens pose estimation and body-part segmentation on the same images.

Calls sapiens_pose.py and sapiens_seg.py one after the other (only one model is in
memory at a time) and writes their outputs to <out>/pose and <out>/seg.

Examples:
  python run_sapiens.py examples/pitt1.jpg examples/norton1.jpg
  python run_sapiens.py images/ --pose-model 2b-wholebody --seg-model 1b --out out/
  python run_sapiens.py photo.jpg --skip-pose
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent))  # moved to old/: the Sapiens modules are in the repo root
import argparse
import gc
from pathlib import Path

import torch

import sapiens_pose
import sapiens_seg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files and/or directories")
    ap.add_argument("--out", default="sapiens_out", help="output root; results go in <out>/pose and <out>/seg")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                    help="person box for every image (pose skips the detector; seg segments only this region)")
    ap.add_argument("--no-vis", action="store_true", help="skip writing visualization images")

    pose = ap.add_argument_group("pose (sapiens_pose.py)")
    pose.add_argument("--skip-pose", action="store_true")
    pose.add_argument("--pose-model", default="1b-goliath", choices=sorted(sapiens_pose.CHECKPOINTS))
    pose.add_argument("--pose-checkpoint", help="local .pt2 path (overrides --pose-model)")
    pose.add_argument("--detector", default="torchvision", choices=["torchvision", "none"])
    pose.add_argument("--det-thr", type=float, default=0.5)
    pose.add_argument("--max-people", type=int, default=0)
    pose.add_argument("--kpt-thr", type=float, default=0.3)
    pose.add_argument("--batch-size", type=int, default=4)

    seg = ap.add_argument_group("segmentation (sapiens_seg.py)")
    seg.add_argument("--skip-seg", action="store_true")
    seg.add_argument("--seg-model", default="1b", choices=sorted(sapiens_seg.CHECKPOINTS))
    seg.add_argument("--seg-checkpoint", help="local .pt2 path (overrides --seg-model)")
    seg.add_argument("--fg-thr", type=float, default=0.5)
    seg.add_argument("--opacity", type=float, default=0.5)
    args = ap.parse_args()

    if args.skip_pose and args.skip_seg:
        raise SystemExit("Nothing to do: both --skip-pose and --skip-seg were given.")

    out = Path(args.out)
    common = ["--device", args.device] + (["--no-vis"] if args.no_vis else [])
    if args.bbox is not None:
        common += ["--bbox", *map(str, args.bbox)]

    if not args.skip_pose:
        print("=== Pose ===")
        argv = [*args.inputs, *common, "--out", str(out / "pose"), "--model", args.pose_model,
                "--detector", args.detector, "--det-thr", str(args.det_thr),
                "--max-people", str(args.max_people), "--kpt-thr", str(args.kpt_thr),
                "--batch-size", str(args.batch_size)]
        if args.pose_checkpoint:
            argv += ["--checkpoint", args.pose_checkpoint]
        sapiens_pose.main(argv)
        free_memory()

    if not args.skip_seg:
        print("=== Segmentation ===")
        argv = [*args.inputs, *common, "--out", str(out / "seg"), "--model", args.seg_model,
                "--fg-thr", str(args.fg_thr), "--opacity", str(args.opacity)]
        if args.seg_checkpoint:
            argv += ["--checkpoint", args.seg_checkpoint]
        sapiens_seg.main(argv)
        free_memory()


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
