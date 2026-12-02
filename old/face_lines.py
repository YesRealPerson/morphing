"""Build Beier-Neely feature lines for face/body images.

  1. Get the 133 COCO-WholeBody keypoints (body, feet, 68 face points, hands) for EVERY image
     from a Sapiens WholeBody model (or from existing sapiens_pose.py JSONs via --pose-json).
  2. Turn them into face and body lines, keeping only lines whose two endpoints score
     >= --min-score and lie inside the image in EVERY image (and in --reference, if given),
     so each kept line exists in all images.
  3. For each image, ask you to click points along both ears, the outline of the hair, and the
     hairline across the forehead.
     Press "Skip section" (or S) if a feature isn't visible: it is dropped from ALL images,
     including ones you already clicked.
  4. Once every image is done, save <name>_lines.json and <name>_lines.png for each.

Lines are listed in the same order for every image, so line i in image A corresponds to
line i in image B. Click the same number of points, in the same order, on every image.
Run all the images you will morph together in one call so they share the same lines.

Clicking: left-click adds a point; right-click, Backspace or "Undo" removes the last one;
"Skip section" or S skips the current section in every image. The window moves on once
you've placed the requested number of points. Closing a window aborts without saving.

Examples:
  python face_lines.py examples/pitt.jpg examples/norton.jpg --out examples/lines
  python face_lines.py examples/pitt.jpg --pose-json examples/pose/pitt.json
  python face_lines.py examples/norton.jpg --reference examples/lines/pitt_lines.json
  python face_lines.py a.jpg b.jpg --parts face body hands --skip right_leg
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent))  # moved to old/: the Sapiens modules are in the repo root
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

NUM_KPTS = 133  # COCO-WholeBody

# COCO-WholeBody keypoints 23..90 are the 68 face points in the 300-W layout:
#   0-16 jaw (image-left -> image-right), 17-21 / 22-26 brows, 27-30 nose bridge,
#   31-35 bottom of nose, 36-41 / 42-47 eyes (loops), 48-59 outer lips (loop), 60-67 inner lips.
FACE_OFFSET = 23
NUM_FACE = 68

# Face polylines (face indices 0-67). Consecutive points become one line each.
# Every other jaw/lip point is used so lines aren't too short. Edit to taste.
FACE_POLYLINES = {
    "jaw": [0, 2, 4, 6, 8, 10, 12, 14, 16],
    "brow_a": [17, 19, 21],
    "brow_b": [22, 24, 26],
    "nose_bridge": [27, 30],
    "nose_bottom": [31, 33, 35],
    "eye_a": [36, 37, 38, 39, 40, 41, 36],
    "eye_b": [42, 43, 44, 45, 46, 47, 42],
    "mouth": [48, 50, 52, 54, 56, 58, 48],
}

# Body polylines (WholeBody indices). left/right are the PERSON's left/right, as in COCO.
#   5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees, 15/16 ankles,
#   17/20 big toes, 19/22 heels.
BODY_POLYLINES = {
    "shoulders": [5, 6],
    "torso_left": [5, 11],
    "torso_right": [6, 12],
    "hips": [11, 12],
    "left_arm": [5, 7, 9],
    "right_arm": [6, 8, 10],
    "left_leg": [11, 13, 15],
    "right_leg": [12, 14, 16],
    "left_foot": [19, 15, 17],
    "right_foot": [22, 16, 20],
}

# Hand polylines (WholeBody indices): root -> base -> tip of each finger.
#   left hand 91 (root), 92-95 thumb, 96-99 index, 100-103 middle, 104-107 ring, 108-111 pinky;
#   right hand is the same +21.
_FINGERS = {"thumb": 1, "index": 5, "middle": 9, "ring": 13, "pinky": 17}
HAND_POLYLINES = {
    f"{side}_{finger}": [root, root + first, root + first + 3]
    for side, root in (("left", 91), ("right", 112))
    for finger, first in _FINGERS.items()
}

PARTS = {
    "face": {k: [FACE_OFFSET + i for i in v] for k, v in FACE_POLYLINES.items()},
    "body": BODY_POLYLINES,
    "hands": HAND_POLYLINES,
}

# Keypoints each part contributes as MLS control points (body skips nose/eyes, which the face covers).
PART_KEYPOINTS = {
    "face": range(FACE_OFFSET, FACE_OFFSET + NUM_FACE),
    "body": range(3, 23),
    "hands": range(91, 133),
}

MANUAL_NAMES = ["ear_image_left", "hair", "ear_image_right", "hairline"]


def manual_sections(ear_points: int, hair_points: int, hairline_points: int, skip=()):
    """(name, number of points, instructions) for each hand-clicked polyline not in `skip`."""
    sections = [
        ("ear_image_left", ear_points,
         "Ear on the LEFT side of the image: click from the TOP of the ear down to the LOBE"),
        ("hair", hair_points,
         "Hair outline: start where the hair meets the top of the LEFT-side ear, "
         "go over the top of the head, end at the top of the RIGHT-side ear"),
        ("hairline", hairline_points,
         "Hairline (where forehead skin meets hair): start at the LEFT-side temple (beside the "
         "outer end of the eyebrow), follow the hairline across the forehead, end at the RIGHT-side temple. "
         "Hidden by a hat or bangs? Press Skip"),
        ("ear_image_right", ear_points,
         "Ear on the RIGHT side of the image: click from the TOP of the ear down to the LOBE"),
    ]
    return [s for s in sections if s[1] > 0 and s[0] not in skip]


# --------------------------------------------------------------------------------------
# Keypoints
# --------------------------------------------------------------------------------------
def largest_instance(instances):
    def area(inst):
        x1, y1, x2, y2 = inst["bbox"]
        return (x2 - x1) * (y2 - y1)
    return max(instances, key=area)


def wholebody_from_instance(inst, source):
    kpts = np.asarray(inst["keypoints"], dtype=np.float32)
    if len(kpts) != NUM_KPTS:
        raise SystemExit(f"{source} has {len(kpts)} keypoints; need a COCO-WholeBody (133) model.")
    return kpts, np.asarray(inst["keypoint_scores"], dtype=np.float32)


def wholebody_from_pose_json(path: Path):
    record = json.loads(path.read_text())
    return wholebody_from_instance(largest_instance(record["instances"]), path)


class WholeBodyModel:
    """Runs sapiens_pose.py's pipeline and returns the 133 keypoints of the largest person."""

    def __init__(self, model_key, checkpoint, device, use_detector, det_thr):
        import torch
        import sapiens_pose as sp

        self.sp = sp
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = sp.resolve_checkpoint(model_key, checkpoint)
        print(f"Loading {ckpt.name} on {self.device}...")
        self.model = sp.load_pose_model(ckpt, self.device)
        self.detector = sp.PersonDetector(self.device, det_thr) if use_detector else None

    def __call__(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        bboxes = self.detector(img_rgb) if self.detector else np.empty((0, 4), np.float32)
        if len(bboxes) == 0:
            bboxes = np.array([[0, 0, w - 1, h - 1]], dtype=np.float32)
        results = self.sp.estimate_pose(self.model, img_rgb, bboxes, self.device, batch_size=4)
        return wholebody_from_instance(largest_instance(results), "Model output (use a *-wholebody model)")


# --------------------------------------------------------------------------------------
# Automatic (keypoint) lines
# --------------------------------------------------------------------------------------
def auto_segments(polylines):
    """[(line name, keypoint a, keypoint b)] for every consecutive pair in the polylines."""
    return [(f"{poly_name}_{j}", a, b)
            for poly_name, idx in polylines.items()
            for j, (a, b) in enumerate(zip(idx[:-1], idx[1:]))]


def usable_points(kpts, scores, size, min_score):
    """Bool mask of keypoints that score >= min_score and lie inside a (w, h) image."""
    w, h = size
    inside = (kpts[:, 0] >= 0) & (kpts[:, 0] <= w - 1) & (kpts[:, 1] >= 0) & (kpts[:, 1] <= h - 1)
    return inside & (scores >= min_score)


def corresponding_segments(polylines, detections, min_score):
    """Split segments into (kept, dropped). detections: [(kpts, scores, (w, h))].
    A segment is kept only if both endpoints are usable in every image."""
    usable = [usable_points(k, s, size, min_score) for k, s, size in detections]
    kept, dropped = [], []
    for seg in auto_segments(polylines):
        _, a, b = seg
        (kept if all(u[a] and u[b] for u in usable) else dropped).append(seg)
    return kept, dropped


def corresponding_keypoints(parts, skip, detections, min_score):
    """WholeBody indices usable in every image, from the chosen parts, minus any keypoint
    that belongs to a skipped polyline. Same list for every image -> MLS control points."""
    skipped = {i for polys in PARTS.values() for name, idx in polys.items() if name in skip for i in idx}
    usable = [usable_points(k, s, size, min_score) for k, s, size in detections]
    return [i for part in parts for i in PART_KEYPOINTS[part]
            if i not in skipped and all(u[i] for u in usable)]


def control_points(kpts, kpt_idx, manual):
    """(names, points): the shared keypoints, then every clicked point, in a fixed order."""
    from sapiens_keypoints import COCO_WHOLEBODY_KEYPOINTS

    names = [COCO_WHOLEBODY_KEYPOINTS[i] for i in kpt_idx]
    pts = [kpts[i].tolist() for i in kpt_idx]
    for section, clicked in manual.items():
        names += [f"{section}_{j}" for j in range(len(clicked))]
        pts += [list(p) for p in clicked]
    return names, pts


def load_control_points(json_paths, min_score=None):
    """Corresponding control points from saved *_lines.json files (works on files saved
    before control_points existed). Re-applies the "usable in every image" rule across
    exactly these files, so pass all the images you'll morph together.

    Returns (names, [ (N, 2) float array per file ]); row i is the same feature in every file.
    """
    recs = [json.loads(Path(p).read_text()) for p in json_paths]
    min_score = recs[0].get("min_score", 0.3) if min_score is None else min_score
    parts = recs[0].get("parts", ["face"])
    skip = set().union(*(r.get("skipped", []) for r in recs))
    detections = [(np.asarray(r["points"]["keypoints"], np.float32),
                   np.asarray(r["points"]["keypoint_scores"], np.float32), (r["width"], r["height"]))
                  for r in recs]
    kpt_idx = corresponding_keypoints(parts, skip, detections, min_score)
    out = []
    for r, (kpts, _, _) in zip(recs, detections):
        manual = {k: v for k, v in r["points"].items()
                  if k in MANUAL_NAMES and k not in skip}
        names, pts = control_points(kpts, kpt_idx, manual)
        out.append(np.asarray(pts, dtype=np.float64))
    if len({len(p) for p in out}) != 1:
        raise ValueError("Files have different clicked sections; annotate them in one run.")
    return names, out


# --------------------------------------------------------------------------------------
# Clicking
# --------------------------------------------------------------------------------------
def _toolbar_busy(fig):
    """True while the zoom/pan tool is active, so those clicks aren't taken as points."""
    mode = getattr(getattr(fig.canvas, "toolbar", None), "mode", "")
    return getattr(mode, "name", mode) not in ("", "NONE")


def click_points(img_rgb, shown_pts, done_polylines, name, count, instructions, reference=None):
    """Collect exactly `count` clicks. Returns the points, or None if the section was skipped."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    for key in ("keymap.save", "keymap.back"):  # free up S and Backspace
        plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("s", "backspace")]

    if reference is not None:
        fig, (ax, ax_ref) = plt.subplots(1, 2, figsize=(16, 9))
        ax_ref.imshow(reference["image"])
        ref_pts = np.asarray(reference["points"].get(name, []))
        if len(ref_pts):
            ax_ref.plot(ref_pts[:, 0], ref_pts[:, 1], "-o", color="orange", ms=5)
            for i, (x, y) in enumerate(ref_pts):
                ax_ref.annotate(str(i + 1), (x, y), color="yellow", fontsize=11,
                                xytext=(4, -4), textcoords="offset points")
        ax_ref.set_title(f"Reference: {reference['label']}", fontsize=10)
        ax_ref.axis("off")
    else:
        fig, ax = plt.subplots(figsize=(10, 10))
    fig.subplots_adjust(bottom=0.09, top=0.92, left=0.02, right=0.98)

    ax.imshow(img_rgb)
    if len(shown_pts):
        ax.scatter(shown_pts[:, 0], shown_pts[:, 1], s=8, c="cyan")
    for pts in done_polylines.values():
        pts = np.asarray(pts)
        ax.plot(pts[:, 0], pts[:, 1], "-o", color="lime", ms=3, lw=1)
    ax.axis("off")
    ax.autoscale(False)
    clicked_line, = ax.plot([], [], "-o", color="red", ms=4, lw=1)

    state = {"pts": [], "result": None}

    def refresh():
        pts = np.asarray(state["pts"]).reshape(-1, 2)
        clicked_line.set_data(pts[:, 0], pts[:, 1])
        ax.set_title(f"{instructions}\n{len(state['pts'])}/{count} points. Left-click add, right-click/"
                     f"Backspace undo, S = skip this section in ALL images.", fontsize=10)
        fig.canvas.draw_idle()

    def finish(result):
        state["result"] = result
        plt.close(fig)

    def undo(_=None):
        if state["pts"]:
            state["pts"].pop()
            refresh()

    def on_click(ev):
        if ev.inaxes is not ax or _toolbar_busy(fig):
            return
        if ev.button == 1 and ev.xdata is not None:
            state["pts"].append([float(ev.xdata), float(ev.ydata)])
            if len(state["pts"]) == count:
                finish("done")
            else:
                refresh()
        elif ev.button == 3:
            undo()

    def on_key(ev):
        if ev.key == "backspace":
            undo()
        elif ev.key in ("s", "S"):
            finish("skip")

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    skip_btn = Button(fig.add_axes([0.55, 0.015, 0.2, 0.05]), "Skip section (S)")
    skip_btn.on_clicked(lambda _: finish("skip"))
    undo_btn = Button(fig.add_axes([0.3, 0.015, 0.2, 0.05]), "Undo (Backspace)")
    undo_btn.on_clicked(undo)
    refresh()
    plt.show()  # blocks until finish() closes the window

    if state["result"] is None:
        raise SystemExit("Window closed; aborting (nothing saved).")
    return state["pts"] if state["result"] == "done" else None


# --------------------------------------------------------------------------------------
# Lines + output
# --------------------------------------------------------------------------------------
def build_lines(kpts, manual, segments):
    """Return (lines, names). lines: (N, 2, 2) array of [[x1, y1], [x2, y2]]."""
    lines, names = [], []
    for name, a, b in segments:
        lines.append([kpts[a].tolist(), kpts[b].tolist()])
        names.append(name)
    for poly_name, pts in manual.items():
        for j, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
            lines.append([p, q])
            names.append(f"{poly_name}_{j}")
    return lines, names


def draw_lines(img_bgr, shown_pts, lines):
    vis = img_bgr.copy()
    s = max(1, round(max(vis.shape[:2]) / 600))
    for x, y in shown_pts:  # all confidently detected keypoints, whether or not they're in a line
        cv2.circle(vis, (round(x), round(y)), 2 * s, (255, 255, 0), -1, cv2.LINE_AA)
    for i, (p, q) in enumerate(lines):
        p = tuple(round(v) for v in p)
        q = tuple(round(v) for v in q)
        cv2.line(vis, p, q, (0, 255, 0), s, cv2.LINE_AA)
        cv2.circle(vis, p, 2 * s, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, q, 2 * s, (0, 0, 255), -1, cv2.LINE_AA)
        mid = ((p[0] + q[0]) // 2, (p[1] + q[1]) // 2)
        cv2.putText(vis, str(i), mid, cv2.FONT_HERSHEY_SIMPLEX, 0.35 * s, (0, 255, 255), max(1, s // 2), cv2.LINE_AA)
    return vis


def load_reference(path: Path):
    """A previous *_lines.json: its image and clicks (shown while clicking), its keypoints
    (so lines missing there are dropped here too) and its line names (to check they match)."""
    rec = json.loads(path.read_text())
    img = cv2.cvtColor(cv2.imread(rec["image"]), cv2.COLOR_BGR2RGB)
    pts = rec["points"]
    if "keypoints" in pts:
        kpts = np.asarray(pts["keypoints"], dtype=np.float32)
        scores = np.asarray(pts["keypoint_scores"], dtype=np.float32)
    elif "face" in pts:  # older files: face points only; don't constrain anything else
        kpts = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        scores = np.full(NUM_KPTS, np.inf, dtype=np.float32)
        kpts[FACE_OFFSET:FACE_OFFSET + NUM_FACE] = pts["face"]
        scores[FACE_OFFSET:FACE_OFFSET + NUM_FACE] = pts["face_scores"]
    else:
        kpts = scores = None
    return {"image": img, "points": pts, "label": Path(rec["image"]).name,
            "detection": None if kpts is None else (kpts, scores, (rec["width"], rec["height"])),
            "line_names": rec.get("line_names")}


def main():
    auto_names = [n for polys in PARTS.values() for n in polys]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="images, annotated in the order given")
    ap.add_argument("--out", default="lines_out", help="output folder")
    ap.add_argument("--pose-json", nargs="+",
                    help="sapiens_pose.py JSONs (WholeBody model), one per image, instead of running the model")
    ap.add_argument("--model", default="2b-wholebody", help="sapiens_pose.py --model key (must be *-wholebody)")
    ap.add_argument("--checkpoint", help="local WholeBody .pt2 checkpoint (overrides --model)")
    ap.add_argument("--device", help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--detector", default="torchvision", choices=["torchvision", "none"],
                    help="'none' uses the whole image as the person box")
    ap.add_argument("--det-thr", type=float, default=0.5)
    ap.add_argument("--parts", nargs="+", default=["face", "body"], choices=list(PARTS),
                    help="which automatic keypoint lines to use (default: face body)")
    ap.add_argument("--min-score", type=float, default=0.3,
                    help="drop a keypoint line unless both endpoints score at least this, and lie inside "
                         "the image, in every image (0 keeps every in-image line)")
    ap.add_argument("--ear-points", type=int, default=4, help="points to click per ear (0 to skip ears)")
    ap.add_argument("--hair-points", type=int, default=9, help="points to click along the hair outline")
    ap.add_argument("--hairline-points", type=int, default=7,
                    help="points along the forehead hairline, temple to temple (0 to skip the hairline)")
    ap.add_argument("--reference", help="a previous *_lines.json to show beside each image while clicking; "
                                        "defaults to the first image annotated in this run")
    ap.add_argument("--skip", nargs="+", default=[], metavar="SECTION", choices=MANUAL_NAMES + auto_names,
                    help="sections to leave out of every image up front (manual sections can also be "
                         "skipped while clicking). Choices: " + ", ".join(MANUAL_NAMES + auto_names))
    args = ap.parse_args()

    if args.pose_json and len(args.pose_json) != len(args.images):
        raise SystemExit("--pose-json needs exactly one JSON per image.")
    skip = set(args.skip)
    sections = manual_sections(args.ear_points, args.hair_points, args.hairline_points, skip)
    polylines = {k: v for part in args.parts for k, v in PARTS[part].items() if k not in skip}
    if skip:
        print(f"Skipping: {', '.join(sorted(skip))}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    reference = load_reference(Path(args.reference)) if args.reference else None

    # Pass 1: keypoints for every image, before any clicking.
    images = []  # (path, img_bgr, kpts, scores)
    model = None
    if not args.pose_json:
        model = WholeBodyModel(args.model, args.checkpoint, args.device,
                               args.detector == "torchvision", args.det_thr)
    for i, img_path in enumerate(map(Path, args.images)):
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise SystemExit(f"Could not read {img_path}")
        if args.pose_json:
            kpts, scores = wholebody_from_pose_json(Path(args.pose_json[i]))
        else:
            kpts, scores = model(img_bgr)
        h, w = img_bgr.shape[:2]
        n_ok = int(usable_points(kpts, scores, (w, h), args.min_score).sum())
        print(f"{img_path.name}: {n_ok}/{NUM_KPTS} keypoints usable (score >= {args.min_score}, inside image)")
        images.append((img_path, img_bgr, kpts, scores))
    del model  # free GPU memory before the clicking UI

    # Keep only keypoint lines usable in every image (and in --reference, if given).
    detections = [(k, s, im.shape[1::-1]) for _, im, k, s in images]
    if reference is not None and reference["detection"] is not None:
        detections.append(reference["detection"])
    segments, dropped = corresponding_segments(polylines, detections, args.min_score)
    print(f"Keypoint lines: keeping {len(segments)}, dropping {len(dropped)}"
          + (f" ({', '.join(n for n, *_ in dropped)})" if dropped else ""))
    kpt_idx = corresponding_keypoints(args.parts, skip, detections, args.min_score)
    print(f"Control points: {len(kpt_idx)} keypoints usable in every image (plus your clicks)")

    # Pass 2: click the manual features on every image. Skipping a section drops it everywhere.
    manual_all = [{} for _ in images]
    runtime_skipped = []
    for idx, (img_path, img_bgr, kpts, scores) in enumerate(images):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        shown = kpts[usable_points(kpts, scores, img_rgb.shape[1::-1], args.min_score)]
        ref = reference if reference is not None else (
            {"image": cv2.cvtColor(images[0][1], cv2.COLOR_BGR2RGB), "points": manual_all[0],
             "label": images[0][0].name} if idx > 0 else None)
        print(f"Clicking {img_path.name} ({idx + 1}/{len(images)})")
        for name, count, instructions in sections:
            if name in runtime_skipped:
                continue
            pts = click_points(img_rgb, shown, manual_all[idx], name, count, instructions, ref)
            if pts is None:
                runtime_skipped.append(name)
                for m in manual_all:
                    m.pop(name, None)
                print(f"  skipped {name} in all images")
            else:
                manual_all[idx][name] = pts

    # Save everything.
    all_skipped = sorted(skip | set(runtime_skipped))
    for (img_path, img_bgr, kpts, scores), manual in zip(images, manual_all):
        h, w = img_bgr.shape[:2]
        lines, line_names = build_lines(kpts, manual, segments)
        cp_names, cp = control_points(kpts, kpt_idx, manual)
        record = {
            "image": str(img_path),
            "width": w,
            "height": h,
            "points": {"keypoints": kpts.tolist(), "keypoint_scores": scores.tolist(), **manual},
            "polylines": polylines,
            "parts": args.parts,
            "skipped": all_skipped,
            "min_score": args.min_score,
            "dropped_lines": [n for n, *_ in dropped],
            "line_names": line_names,
            "lines": lines,
            "control_point_names": cp_names,
            "control_points": cp,
        }
        json_path = out_dir / f"{img_path.stem}_lines.json"
        json_path.write_text(json.dumps(record, indent=1))
        shown = kpts[usable_points(kpts, scores, (w, h), args.min_score)]
        cv2.imwrite(str(out_dir / f"{img_path.stem}_lines.png"), draw_lines(img_bgr, shown, lines))
        print(f"saved {json_path} ({len(lines)} lines)")

    if reference is not None and reference["line_names"] is not None and reference["line_names"] != line_names:
        print(f"WARNING: {args.reference} has different lines than this run produced; "
              "re-run all images together so the line lists correspond.")


if __name__ == "__main__":
    main()
