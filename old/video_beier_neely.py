"""Feature-Based Image Metamorphosis (Beier & Neely 1992) on two walking videos.

    python old/video_beier_neely.py                       # IMG_5632 -> IMG_5626, the default walk pair
    python old/video_beier_neely.py A.MOV B.MOV --start-a 51 --start-b 47 --frames 24
        [--mirror-b] [--moving-camera] [--context 2] [--out outputs/name]

warp() and morph() are copied unchanged from morph.ipynb and make every blend frame on the whole image: no MLS, optical
flow, cut-outs or background compositing. As in the paper's section on animated sequences, both videos keep playing
during the morph and every frame has its own lines. The lines are found instead of drawn: skeleton bones from the pose
keypoints, pieces of the silhouette from the segmentation (morph_handles.py), the frame border and the baseboard
(not with --moving-camera).

Writes to outputs/<A>__<B>/ (or --out):
  beier_neely_morph.mp4   A, the morph, B
  beier_neely_demo.mp4    the same, then the morph slowed down between A and B with their lines drawn
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import draw_utils as du
from bn_lines import well_matched
from mls_morph import fit_pair, load_pair
from morph_handles import build_morph_lines
from morph_plan import MorphConfig, build_transition_plan, crop_to_frame
from morph_scene import horizon_line
from video_io import open_writer, pair_output_dir


# ---------------- from morph.ipynb ----------------
def perpendicular(v):
    return np.array([v[1],-v[0]])


def warp(img, src_lines, dest_lines, AW, BW, PW, step=4):
    src_lines = np.asarray(src_lines, dtype=np.float32)
    dest_lines = np.asarray(dest_lines, dtype=np.float32)
    h, w = img.shape[:2]
    # Claude speed optimizations
    # Compute at low res and rescale
    # Compute X' separately as X' Y' 
    Y, X = np.mgrid[0:h:step, 0:w:step].astype(np.float32)
    DSUMx = np.zeros_like(X)
    DSUMy = np.zeros_like(X)
    wsum = np.zeros_like(X)

    for (Psrc, Qsrc), (Pdest, Qdest) in zip(src_lines, dest_lines):
        # calculate u,v based on Pi,Qi
        vector = Qdest - Pdest
        length = np.linalg.norm(vector)
        dX = X - Pdest[0]
        dY = Y - Pdest[1]
        u = (dX * vector[0] + dY * vector[1]) / length**2
        v = (dX * vector[1] - dY * vector[0]) / length

        # calculate X'i based on u,v and Pi',Qi'
        vectorP = Qsrc - Psrc
        perpP = perpendicular(vectorP) / np.linalg.norm(vectorP)
        Xprime_x = Psrc[0] + u * vectorP[0] + v * perpP[0]
        Xprime_y = Psrc[1] + u * vectorP[1] + v * perpP[1]

        # Shortest distance from X to PiQi see dagger
        dist = np.abs(v)  # abs(v) if 0<u<1
        dist = np.where(u < 0, np.hypot(dX, dY), dist)
        dist = np.where(u > 1, np.hypot(X - Qdest[0], Y - Qdest[1]), dist)
        weight = (length**PW / (AW + dist))**BW
        DSUMx += (Xprime_x - X) * weight
        DSUMy += (Xprime_y - Y) * weight
        wsum += weight

    dispx = cv2.resize(DSUMx / wsum, (w, h), interpolation=cv2.INTER_LINEAR)
    dispy = cv2.resize(DSUMy / wsum, (w, h), interpolation=cv2.INTER_LINEAR)

    Xfull, Yfull = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, Xfull + dispx, Yfull + dispy,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def morph(img1, lines1, img2, lines2, t, AW=1.0, BW=1.0, PW=0.5):
    lines1 = np.array(lines1, dtype=np.float64)
    lines2 = np.array(lines2, dtype=np.float64)
    lines_t = (1 - t) * lines1 + t * lines2  # interpolate line endpoints
    warped1 = warp(img1, lines1, lines_t, AW, BW, PW)
    warped2 = warp(img2, lines2, lines_t, AW, BW, PW)
    frame = (1 - t) * warped1.astype(np.float64) + t * warped2.astype(np.float64)  # cross-dissolve
    return np.clip(frame, 0, 255).astype(np.uint8)


# ---------------- lines for every blend frame ----------------
def body_lines(pair, a0, b0, n):
    """Matching body lines (n, N, 2, 2) for A and B in frame pixels."""
    cfg = MorphConfig(use_arm_layers=False)
    plan = build_transition_plan(pair, a0, b0, cfg, n)
    h = build_morph_lines(plan)
    la = np.stack([crop_to_frame(h["lines_a"][k], a0 + k, "A", plan) for k in range(n)])
    lb = np.stack([crop_to_frame(h["lines_b"][k], b0 + k, "B", plan) for k in range(n)])
    keep = well_matched(la, lb)
    print(f"Dropped {int((~keep).sum())} of {len(keep)} body lines as bad matches")
    return la[:, keep], lb[:, keep]


def scene_lines(edge_a, edge_b, body_a, body_b, size, gap=60):
    """Lines that hold the background in one frame pair: the frame border and, if found in both videos, the baseboard.
    The baseboard is two lines that stop `gap` px short of the body, so that it does not pull on the legs; the sides
    of the border are split where it meets them."""
    W, H = size
    r, b = W - 1, H - 1
    if edge_a is None or edge_b is None:
        border = np.array([[[0, 0], [r, 0]], [[r, 0], [r, b]], [[r, b], [0, b]], [[0, b], [0, 0]]], float)
        return border, border
    x0 = min(body_a[..., 0].min(), body_b[..., 0].min()) - gap
    x1 = max(body_a[..., 0].max(), body_b[..., 0].max()) + gap

    def lines(e):
        y = lambda x: e[0] * x + e[1]
        out = [[[0, 0], [r, 0]], [[r, b], [0, b]], [[0, 0], [0, y(0)]], [[0, y(0)], [0, b]],
               [[r, 0], [r, y(r)]], [[r, y(r)], [r, b]]]
        if x0 > gap:
            out.append([[0, y(0)], [x0, y(x0)]])
        if x1 < r - gap:
            out.append([[x1, y(x1)], [r, y(r)]])
        return np.array(out, float)
    return lines(edge_a), lines(edge_b)


def panel(img, cx, text, lines=None, size=(640, 1080)):
    """Column of the frame around x = cx, with its lines and a caption."""
    img = du.draw_lines(img, lines) if lines is not None else img.copy()
    x = int(np.clip(cx - size[0] / 2, 0, img.shape[1] - size[0]))
    out = np.ascontiguousarray(img[:size[1], x:x + size[0]])
    for color, th in (((0, 0, 0), 6), ((255, 255, 255), 2)):
        cv2.putText(out, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, th, cv2.LINE_AA)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_a", nargs="?", default="video/CS180 Videos/IMG_5632.MOV")
    ap.add_argument("video_b", nargs="?", default="video/CS180 Videos/IMG_5626.MOV")
    ap.add_argument("--start-a", type=int, default=51, help="first blend frame of A")
    ap.add_argument("--start-b", type=int, default=47, help="first blend frame of B")
    ap.add_argument("--frames", type=int, default=24, help="blend length")
    ap.add_argument("--slow", type=int, default=6, help="times each blend frame is shown in the slow part of the demo")
    ap.add_argument("-a", type=float, default=1.0); ap.add_argument("-b", type=float, default=2.0)
    ap.add_argument("-p", type=float, default=0.0, help="a, b, p: the paper's line weight (length^p / (a + dist))^b")
    ap.add_argument("--mirror-b", action="store_true", help="flip B left-right")
    ap.add_argument("--moving-camera", action="store_true", help="hold only the frame border, not a baseboard")
    ap.add_argument("--context", type=float, default=None,
                    help="seconds of A before and of B after the morph (default: all, until B's subject has left)")
    ap.add_argument("--out", default=None, help="output folder")
    args = ap.parse_args(argv)
    os.chdir(ROOT)                                  # cache/ and outputs/ are in the repo root
    a0, b0, n = args.start_a, args.start_b, args.frames
    pair = fit_pair(load_pair(args.video_a, args.video_b), {"mirror_b": args.mirror_b})
    va, vb = pair.video_a, pair.video_b
    if (va.width, va.height) != (vb.width, vb.height):
        raise SystemExit("The two videos must have the same frame size.")
    frames_a, frames_b = va.get_frames(range(a0, a0 + n)), vb.get_frames(range(b0, b0 + n))
    la, lb = body_lines(pair, a0, b0, n)
    edge_a = edge_b = None
    if not args.moving_camera:
        edge_a, edge_b = (horizon_line(f, (0.5, 1.0)) for f in (frames_a[a0], frames_b[b0]))

    blend, slow = [], []
    for k in range(n):
        t = k / (n - 1)
        fa, fb = frames_a[a0 + k], frames_b[b0 + k]
        sa, sb = scene_lines(edge_a, edge_b, la[k], lb[k], (va.width, va.height))
        img = morph(fa, np.concatenate([la[k], sa]), fb, np.concatenate([lb[k], sb]), t, args.a, args.b, args.p)
        blend.append(img)
        xa, xb = la[k, ..., 0].mean(), lb[k, ..., 0].mean()
        slow.append(np.hstack([panel(fa, xa, "A + lines", la[k]), panel(img, (1 - t) * xa + t * xb, f"morph t={t:.2f}"),
                               panel(fb, xb, "B + lines", lb[k])]))

    first_a = 0
    last_b = int(pair.pose_b["frame_ids"][pair.pose_b["found"]].max()) + 1      # stop once B has left the frame
    if args.context is not None:
        first_a = max(0, a0 - int(round(args.context * va.fps)))
        last_b = min(last_b, b0 + n + int(round(args.context * vb.fps)))
    out = Path(args.out) if args.out else pair_output_dir(args.video_a, args.video_b)
    out.mkdir(parents=True, exist_ok=True)
    clean, demo = out / "beier_neely_morph.mp4", out / "beier_neely_demo.mp4"
    with open_writer(clean, va.fps) as w, open_writer(demo, va.fps) as d:
        def emit(f):
            w.append_data(f); d.append_data(f)
        for _, f in va.iter_frames(start=first_a, stop=a0):
            emit(f)
        for f in blend:
            emit(f)
        for _, f in vb.iter_frames(start=b0 + n, stop=max(last_b, b0 + n)):
            emit(f)
        size = (va.width, va.height)
        for f in slow:
            for _ in range(args.slow):
                d.append_data(f if (f.shape[1], f.shape[0]) == size else cv2.resize(f, size))
    print("Saved:", clean); print("Saved:", demo)


if __name__ == "__main__":
    main()
