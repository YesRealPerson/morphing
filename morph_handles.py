"""Line handles for the morph: skeleton bones from the keypoints, plus optional handles from Sapiens body-part
segmentation (silhouette outline, or bone-profile rays), and arm layers. Used by mls_morph.py."""
import warnings

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

import sapiens2
import sapiens_seg as ss
from morph_plan import (LINE_IDX, LINE_NAMES, MorphConfig, keypoint_track, prepare, select_lines, smooth,
                        to_output_coords)
from sapiens_seg_classes import GOLIATH_SEG_CLASSES, GOLIATH_SEG_PALETTE
from video_pose import GOLIATH_BODY, MATCH_IDS

SEG_ID = {name: i for i, name in enumerate(GOLIATH_SEG_CLASSES)}
HAND_IDS = [SEG_ID["Left_Hand"], SEG_ID["Right_Hand"]]
HEAD_IDS = [SEG_ID[n] for n in ("Hair", "Face_Neck", "Lower_Lip", "Upper_Lip", "Lower_Teeth", "Upper_Teeth", "Tongue")]
HEAD_POINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
HAND_FRACTIONS = [0.35, 0.7]
NOT_ARM_IDS = HEAD_IDS + [SEG_ID[c] for c in GOLIATH_SEG_CLASSES
                          if c == "Background" or c == "Lower_Clothing" or c.endswith(("_Leg", "_Shoe", "_Sock", "_Foot"))]

# ---------------- segmentation ----------------
_seg_models = {}


def get_seg_model(size, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if (size, device) not in _seg_models:
        if sapiens2.is_v2(size):
            dtype = torch.float16 if device == "cuda" else torch.float32
            _seg_models[(size, device)] = sapiens2.load("seg", size, device, dtype)
        else:
            _seg_models[(size, device)] = ss.load_seg_model(ss.resolve_checkpoint(size, None), torch.device(device))
    return _seg_models[(size, device)], torch.device(device)


def _person_mask(rgb, pts):
    """Mask R-CNN mask (H, W) bool of the person containing the most of the keypoints pts, or None."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if ("maskrcnn", device) not in _seg_models:
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
        _seg_models["maskrcnn", device] = maskrcnn_resnet50_fpn_v2(
            weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).to(device).eval()
    with torch.inference_mode():
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).float() / 255
        o = _seg_models["maskrcnn", device]([x])[0]
        masks = (o["masks"][(o["labels"] == 1) & (o["scores"] > 0.5), 0] > 0.5).cpu().numpy()
    if not len(masks):
        return None
    cover = [_coverage(m, pts) for m in masks]
    return masks[int(np.argmax(cover))] if max(cover) >= 0.5 else None


def _coverage(mask, pts):
    """Fraction of the points (m, 2) that lie on the mask."""
    H, W = mask.shape
    q = np.clip(np.rint(pts).astype(int), 0, [W - 1, H - 1])
    return float((mask[q[:, 1], q[:, 0]] != 0).mean()) if len(q) else 1.0


def _fill_labels(labels, mask, kp):
    """Label map with the holes inside the person `mask` filled as clothing: lower where a leg is the nearest bone,
    else upper. Regions that do not touch the mask (other objects taken for a body part) are removed."""
    out = labels.copy()
    ys, xs = np.nonzero(mask & (labels == 0))
    if len(ys):
        c = np.stack([xs, ys], 1).astype(np.float32)

        def dist(bones):
            best = np.full(len(c), np.inf, np.float32)
            for s, e in bones:
                p, v = kp_point(kp, s).astype(np.float32), (kp_point(kp, e) - kp_point(kp, s)).astype(np.float32)
                u = np.clip((c - p) @ v / max(float(v @ v), 1e-6), 0, 1)
                best = np.minimum(best, np.linalg.norm(c - p - u[:, None] * v, axis=1))
            return best

        sides = ("left", "right")
        legs = [(f"{s}_{i}", f"{s}_{j}") for s in sides for i, j in (("hip", "knee"), ("knee", "ankle"))]
        upper = [(f"{s}_{i}", f"{s}_{j}") for s in sides for i, j in (("shoulder", "elbow"), ("elbow", "wrist"))]
        upper += [("neck", ("left_hip", "right_hip")), ("left_shoulder", "right_shoulder")]
        out[ys, xs] = np.where(dist(legs) < dist(upper), SEG_ID["Lower_Clothing"], SEG_ID["Upper_Clothing"])
    _, cc = cv2.connectedComponents((out != 0).astype(np.uint8))
    out[~np.isin(cc, np.unique(cc[mask]))] = 0
    return out


def _smooth_masks(labels, images, radius):
    """Label maps {frame: (H, W)} whose person mask is the weighted majority over the frames up to `radius` away, each
    moved onto the frame along the optical flow. Added pixels take the nearest label."""
    ids = sorted(labels)
    ys, xs = np.nonzero(np.any([labels[f] != 0 for f in ids], axis=0))
    if not len(ys):
        return labels
    H, W = labels[ids[0]].shape
    win = np.s_[max(0, ys.min() - 60):min(H, ys.max() + 61), max(0, xs.min() - 60):min(W, xs.max() + 61)]
    grey = {f: cv2.cvtColor(np.ascontiguousarray(images[f][win]), cv2.COLOR_RGB2GRAY) for f in ids}
    person = {f: (labels[f][win] != 0).astype(np.float32) for f in ids}
    h, w = grey[ids[0]].shape
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).astype(np.float32)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out = {}
    for f in ids:
        total, weight = person[f].copy(), 1.0
        for g in ids:
            if g == f or abs(g - f) > radius:
                continue
            c = 1 - abs(g - f) / (radius + 1)
            total += c * cv2.remap(person[g], grid + dis.calc(grey[f], grey[g], None), None, cv2.INTER_LINEAR)
            weight += c
        keep = cv2.GaussianBlur(total / weight, (0, 0), 1.5) > 0.5
        lab = labels[f][win]
        _, near = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(near.max() + 1, np.uint8)
        lut[near[lab != 0]] = lab[lab != 0]
        out[f] = np.zeros_like(labels[f])
        out[f][win] = np.where(keep, lut[near], 0)
    return out


def segment_frames(video, pose, frames, cfg: MorphConfig):
    """{frame index: (H, W) uint8 Goliath label map}. Only a 3:4 box around the subject's keypoints, enlarged by
    seg_box_padding, is segmented (the model needs context: tight boxes lose patterned clothing).

    Sapiens can still label whole garments background (white on white, black on black). If in any frame it covers
    less than seg_fill_below of the confident body keypoints, the holes are filled from a Mask R-CNN person mask, in
    every frame so that the silhouette does not switch between the two models."""
    model, device = get_seg_model(cfg.seg_model_size)
    ids = pose["frame_ids"]
    out, body, span = {}, {}, {}
    images = video.get_frames(frames)
    for idx in images:
        i = int(np.argmin(np.abs(ids - idx)))
        k = pose["keypoints"][i][pose["scores"][i] >= cfg.conf_threshold]
        span[idx] = np.concatenate([k.min(0), k.max(0)])
    if cfg.seg_box == "fixed":                                   # one box around the subject in all the frames
        s = np.array(list(span.values()))
        span = dict.fromkeys(span, np.concatenate([s[:, :2].min(0), s[:, 2:].max(0)]))
    for idx, rgb in tqdm(sorted(images.items()), desc=f"Segmenting {video.path.name}"):
        i = int(np.argmin(np.abs(ids - idx)))
        kp, ok = pose["keypoints"][i], pose["scores"][i] >= cfg.conf_threshold
        x1, y1, x2, y2 = span[idx]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        h = max((y2 - y1), (x2 - x1) / 0.75) * cfg.seg_box_padding
        w = 0.75 * h
        out[idx], _ = ss.segment_image(model, rgb, device, [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        body[idx] = kp, kp[MATCH_IDS][ok[MATCH_IDS]]
    worst = min(_coverage(out[f], body[f][1]) for f in out)
    if worst < cfg.seg_fill_below:
        filled = 0
        for f, rgb in images.items():
            mask = _person_mask(rgb, body[f][1])
            if mask is not None:
                out[f] = _fill_labels(out[f], mask, body[f][0])
                filled += 1
        print(f"Segmentation of {video.path.name} covers only {worst:.0%} of the body keypoints in its worst frame: "
              f"filled from Mask R-CNN in {filled}/{len(out)} frames")
    if pose.get("arms_swapped", False):                          # video_pose.swap_arms
        lut = np.arange(256, dtype=np.uint8)
        for part in ("Hand", "Lower_Arm", "Upper_Arm"):
            left, right = SEG_ID[f"Left_{part}"], SEG_ID[f"Right_{part}"]
            lut[left], lut[right] = right, left
        out = {f: lut[labels] for f, labels in out.items()}
    return _smooth_masks(out, images, cfg.seg_smooth_mask) if cfg.seg_smooth_mask > 0 else out


def seg_overlay(frame, labels, opacity=0.55):
    lut = np.zeros((256, 3), np.uint8)
    lut[:len(GOLIATH_SEG_PALETTE)] = GOLIATH_SEG_PALETTE
    return cv2.addWeighted(frame, 1 - opacity, lut[labels], opacity, 0)


def kp_point(kp, spec):
    """Keypoint (or mean of several, if `spec` is a tuple of names) from kp (..., K, 2)."""
    names = spec if isinstance(spec, tuple) else (spec,)
    return np.mean([kp[..., GOLIATH_BODY[n], :] for n in names], axis=0)


def fill_smooth(x, window):
    """x: (n, m) with NaN gaps -> gaps interpolated over time per column, then smoothed."""
    t = np.arange(len(x))
    out = np.full(x.shape, np.nan)
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if ok.any():
            out[:, j] = smooth(np.interp(t, t[ok], x[ok, j]), window)
    return out


def _both_ok(sc_a, sc_b, names, cfg):
    ok = lambda sc: (sc[:, [GOLIATH_BODY[x] for x in names]] >= cfg.conf).all(1).mean() >= cfg.line_fraction
    return ok(sc_a) and ok(sc_b)


# ---------------- hands ----------------
def hand_tip(labels, wrist, elbow):
    """Fingertip estimate: the hand-mask pixel farthest from the wrist, in the hand blob nearest the wrist."""
    L = float(np.linalg.norm(wrist - elbow))
    if not np.isfinite(L) or L < 5:
        return None
    H, W = labels.shape
    x0, y0 = int(max(0, wrist[0] - L)), int(max(0, wrist[1] - L))
    x1, y1 = int(min(W, wrist[0] + L + 1)), int(min(H, wrist[1] + L + 1))
    if x1 <= x0 or y1 <= y0:
        return None
    n_cc, cc = cv2.connectedComponents(np.isin(labels[y0:y1, x0:x1], HAND_IDS).astype(np.uint8))
    best, best_near, best_d = None, 0.35 * L, None
    for c in range(1, n_cc):
        ys, xs = np.nonzero(cc == c)
        pts = np.stack([xs + x0, ys + y0], 1).astype(np.float64)
        d = np.linalg.norm(pts - wrist, axis=1)
        if d.min() < best_near:
            best, best_near, best_d = pts, d.min(), d
    if best is None or best_d.max() < 0.15 * L:
        return None
    return best[np.argmax(best_d)]


def hand_tracks(kp_a, sc_a, segs_a, kp_b, sc_b, segs_b, cfg):
    """Fingertip tracks {(side, "A"/"B"): (n, 2)} and wrist -> fingertip line handles [(name, pa0, pa1, pb0, pb1)]."""
    n = len(segs_a)
    tips, lines = {}, []
    for side in ("left", "right"):
        if not _both_ok(sc_a, sc_b, (f"{side}_wrist", f"{side}_elbow"), cfg):
            continue
        ends = []
        for kp, segs in ((kp_a, segs_a), (kp_b, segs_b)):
            w, el = kp_point(kp, f"{side}_wrist"), kp_point(kp, f"{side}_elbow")
            track = np.array([t if (t := hand_tip(segs[k], w[k], el[k])) is not None else [np.nan, np.nan]
                              for k in range(n)])
            ends.append((w, track))
        if min(np.isfinite(t[:, 0]).mean() for _, t in ends) < cfg.seg_valid_fraction:
            continue
        (wa, ta), (wb, tb) = [(w, fill_smooth(t, cfg.seg_smooth)) for w, t in ends]
        tips[(side, "A")], tips[(side, "B")] = ta, tb
        lines.append((f"{side}_hand_axis", wa, ta, wb, tb))
    return tips, lines


# ---------------- "rays": bone-profile and head rays ----------------
def profile_bones(cfg):
    """(name, start, end, fractions along the bone, max ray length as a fraction of the bone length)."""
    bones = [("torso", ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"), [0.25, 0.5, 0.75, 0.92], 0.8)]
    for side in ("left", "right"):
        bones += [(f"{side}_upper_arm", f"{side}_shoulder", f"{side}_elbow", [0.35, 0.65, 0.9], 0.5),
                  (f"{side}_forearm", f"{side}_elbow", f"{side}_wrist", [0.25, 0.5, 0.75, 0.95], 0.5)]
        if cfg.seg_include_legs:
            bones += [(f"{side}_thigh", f"{side}_hip", f"{side}_knee", [0.3, 0.6, 0.9], 0.4),
                      (f"{side}_shin", f"{side}_knee", f"{side}_ankle", [0.3, 0.6, 0.9], 0.4)]
    return bones


def march(labels, origins, dirs, max_len, head_mode):
    """Distance (px) along each ray to the first pixel leaving its region (the label at the origin, or the head
    classes for head rays); NaN if none within max_len."""
    H, W = labels.shape
    T = int(np.ceil(np.nanmax(max_len))) + 2
    ts = np.arange(T, dtype=np.float64)
    P = np.rint(origins[:, None, :] + ts[None, :, None] * dirs[:, None, :]).astype(np.int64)
    x, y = P[..., 0], P[..., 1]
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    lab = np.zeros(x.shape, np.uint8)
    lab[inside] = labels[y[inside], x[inside]]
    in_region = np.where(head_mode[:, None], np.isin(lab, HEAD_IDS), lab == lab[:, :1])
    start_ok = np.where(head_mode, in_region[:, 0], lab[:, 0] != 0)
    leave = ~in_region
    first = leave.argmax(1)
    r = first - 0.5
    ok = start_ok & leave.any(1) & (first > 0) & (r <= max_len)
    return np.where(ok, r, np.nan)


def ray_handle_lines(kp_a, sc_a, segs_a, kp_b, sc_b, segs_b, tips, cfg):
    """Rays perpendicular to the bones (and fanned over the head) walk out to the segmentation edge; consecutive hit
    points on one side of a bone become line handles. Returns lines_a, lines_b (n, M, 2, 2) and M names."""
    n = len(segs_a)
    flat = lambda s: s if isinstance(s, tuple) else (s,)
    bones = [(name, kp_point(kp_a, s), kp_point(kp_a, e), kp_point(kp_b, s), kp_point(kp_b, e), fr, mf)
             for name, s, e, fr, mf in profile_bones(cfg) if _both_ok(sc_a, sc_b, flat(s) + flat(e), cfg)]
    for side in ("left", "right"):
        if (side, "A") in tips:
            bones.append((f"{side}_hand", kp_point(kp_a, f"{side}_wrist"), tips[(side, "A")],
                          kp_point(kp_b, f"{side}_wrist"), tips[(side, "B")], HAND_FRACTIONS, 0.6))

    def bone_rays(s, e, fr, mf):
        v = e - s
        L = np.linalg.norm(v, axis=-1, keepdims=True)
        u = v / np.maximum(L, 1e-9)
        nrm = np.stack([-u[:, 1], u[:, 0]], -1)
        return [(s + f * v, sgn * nrm, mf * L[:, 0]) for f in fr for sgn in (1, -1)]

    meta, rays_a, rays_b = [], [], []                  # meta: (group, order, head_mode)
    for name, sa, ea, sb, eb, fr, mf in bones:
        for q, (x, y) in enumerate(zip(bone_rays(sa, ea, fr, mf), bone_rays(sb, eb, fr, mf))):
            meta.append((f"{name}{'+' if q % 2 == 0 else '-'}", q // 2, False))
            rays_a.append(x); rays_b.append(y)
    if _both_ok(sc_a, sc_b, ("nose", "neck"), cfg):
        for kp, rays in ((kp_a, rays_a), (kp_b, rays_b)):
            c, neck = kp_point(kp, HEAD_POINTS), kp_point(kp, "neck")
            up = c - neck
            Lh = np.linalg.norm(up, axis=-1)
            up = up / np.maximum(Lh, 1e-9)[:, None]
            for th in np.radians(cfg.seg_head_angles):
                d = np.stack([np.cos(th) * up[:, 0] - np.sin(th) * up[:, 1],
                              np.sin(th) * up[:, 0] + np.cos(th) * up[:, 1]], -1)
                rays.append((c, d, 2.5 * Lh))
        meta += [("head", q, True) for q in range(len(cfg.seg_head_angles))]
    empty = (np.empty((n, 0, 2, 2)), np.empty((n, 0, 2, 2)), [])
    if not meta:
        return empty
    head_mode = np.array([m[2] for m in meta])

    def lengths(rays, segs):
        O = np.stack([r[0] for r in rays], 1); D = np.stack([r[1] for r in rays], 1); M = np.stack([r[2] for r in rays], 1)
        return O, D, np.stack([march(segs[k], O[k], D[k], M[k], head_mode) for k in range(n)])

    Oa, Da, Ra = lengths(rays_a, segs_a)
    Ob, Db, Rb = lengths(rays_b, segs_b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ratio = np.nanmedian(Ra, 0) / np.nanmedian(Rb, 0)
    keep = ((np.isfinite(Ra).mean(0) >= cfg.seg_valid_fraction) & (np.isfinite(Rb).mean(0) >= cfg.seg_valid_fraction)
            & (np.maximum(ratio, 1 / ratio) <= cfg.seg_max_width_ratio))
    Pa = Oa + fill_smooth(Ra, cfg.seg_smooth)[..., None] * Da
    Pb = Ob + fill_smooth(Rb, cfg.seg_smooth)[..., None] * Db
    names, la, lb = [], [], []
    groups = {}
    for j, (g, order, _) in enumerate(meta):
        if keep[j]:
            groups.setdefault(g, []).append((order, j))
    for g, items in groups.items():
        items.sort()
        for (o1, j1), (o2, j2) in zip(items[:-1], items[1:]):
            if o2 != o1 + 1:
                continue                                  # a dropped ray in between: don't bridge the gap
            names.append(f"seg_{g}_{o1}")
            la.append(np.stack([Pa[:, j1], Pa[:, j2]], 1)); lb.append(np.stack([Pb[:, j1], Pb[:, j2]], 1))
    print(f"Segmentation rays kept: {int(keep.sum())}/{len(keep)} -> {len(names)} line handles")
    return (np.stack(la, 1), np.stack(lb, 1), names) if names else empty


# ---------------- "outline": silhouette outline handles ----------------
# Anchors in the cyclic order they meet the outline. Secondaries (elbows, knees) are looked up only on the outline
# arc between their two neighbouring primaries, which decides inner vs outer side.
OUTLINE_SEQ = ["head_top",
               "right_shoulder", "right_elbow_out", "right_hand", "right_elbow_in", "right_hip",
               "right_knee_out", "right_foot", "right_knee_in",
               "left_knee_in", "left_foot", "left_knee_out",
               "left_hip", "left_elbow_in", "left_hand", "left_elbow_out", "left_shoulder"]
OUTLINE_PRIMARY = {"head_top", "right_shoulder", "right_hand", "right_hip", "right_foot",
                   "left_foot", "left_hip", "left_hand", "left_shoulder"}
OUTLINE_SECONDARY_KP = {f"{s}_{j}_{io}": f"{s}_{j}" for s in ("left", "right") for j in ("elbow", "knee")
                        for io in ("out", "in")}
FOOT_POINTS = {s: (f"{s}_ankle", f"{s}_heel", f"{s}_big_toe", f"{s}_small_toe") for s in ("left", "right")}


def person_outline(labels, kp, sc, torso, conf):
    """(outer contour (m, 2), filled mask) of the person blob holding most confident body keypoints, or (None, None)
    if the segmentation does not look like the whole person (the blob must hold >= half of the confident body
    keypoints, after growing it by 0.1 x torso, and cover >= 0.8 x torso^2)."""
    m = cv2.morphologyEx((labels != 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n_cc, cc = cv2.connectedComponents(m)
    if n_cc < 2:
        return None, None
    H, W = m.shape
    body = np.array(sorted(GOLIATH_BODY.values()))
    p = np.rint(kp[body][sc[body] >= conf]).astype(np.int64)
    p = p[(p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)]
    if len(p) < 5:
        return None, None
    votes = np.bincount(cc[p[:, 1], p[:, 0]], minlength=n_cc)
    votes[0] = 0
    if votes.max() == 0:
        return None, None
    blob = (cc == votes.argmax()).astype(np.uint8)
    r = max(1, int(0.1 * torso))
    grown = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if grown[p[:, 1], p[:, 0]].mean() < 0.5 or blob.sum() < 0.8 * torso ** 2:
        return None, None
    cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    filled = np.zeros((H, W), np.uint8)
    cv2.drawContours(filled, [c], -1, 1, -1)
    return c[:, 0].astype(np.float64), filled.astype(bool)


def ray_exit(mask, origin, d, max_len):
    """Point where a ray from `origin` along unit `d` first leaves `mask` (None if it starts outside or never leaves)."""
    H, W = mask.shape
    t = np.arange(int(max_len) + 2, dtype=np.float64)
    P = np.rint(origin[None] + t[:, None] * d[None]).astype(np.int64)
    ok = (P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)
    inside = np.zeros(len(t), bool)
    inside[ok] = mask[P[ok, 1], P[ok, 0]]
    if not inside[0] or inside.all():
        return None
    return origin + (np.argmin(inside) - 0.5) * d


def _lis(vals):
    """Indices of a longest strictly increasing subsequence of vals."""
    prev, tails = [-1] * len(vals), []
    for i, v in enumerate(vals):
        lo = int(np.searchsorted([vals[j] for j in tails], v))
        prev[i] = tails[lo - 1] if lo else -1
        if lo == len(tails):
            tails.append(i)
        else:
            tails[lo] = i
    out, i = [], tails[-1] if tails else -1
    while i >= 0:
        out.append(i)
        i = prev[i]
    return out[::-1]


def outline_anchors(labels, kp, sc, tips_k, cfg):
    """One frame: dict(contour, dir, idx={anchor: contour index}, torso) or None. tips_k: {side: fingertip or None}."""
    conf = lambda *names: all(sc[GOLIATH_BODY[x]] >= cfg.conf for x in names)
    P = lambda name: kp[GOLIATH_BODY[name]]
    if not conf("left_shoulder", "right_shoulder", "left_hip", "right_hip", "neck", "nose"):
        return None
    neck, pelvis = P("neck"), (P("left_hip") + P("right_hip")) / 2
    torso = float(np.linalg.norm((P("left_shoulder") + P("right_shoulder")) / 2 - pelvis))
    if torso < 5:
        return None
    c, mask = person_outline(labels, kp, sc, torso, cfg.conf)
    if c is None or len(c) < 20:
        return None
    m = len(c)
    unit = lambda v: v / max(np.linalg.norm(v), 1e-9)
    snap_max = cfg.outline_snap * torso
    pts = {}
    head_c = np.mean([P(x) for x in HEAD_POINTS if conf(x)], 0)
    pts["head_top"] = ray_exit(mask, head_c, unit(head_c - neck), 2.5 * np.linalg.norm(head_c - neck) + 5)
    for s in ("left", "right"):
        pts[f"{s}_shoulder"] = ray_exit(mask, neck, unit(P(f"{s}_shoulder") - neck), 1.2 * torso)
        pts[f"{s}_hip"] = ray_exit(mask, pelvis, unit(P(f"{s}_hip") - pelvis), 1.2 * torso)
        if conf(f"{s}_wrist"):
            pts[f"{s}_hand"] = tips_k.get(s) if tips_k.get(s) is not None else P(f"{s}_wrist")
        feet = [P(x) for x in FOOT_POINTS[s] if conf(x)]
        if feet:
            pts[f"{s}_foot"] = np.mean(feet, 0)
    idx = {}
    for name, p in pts.items():
        if p is None or not np.all(np.isfinite(p)):
            continue
        d = np.linalg.norm(c - p, axis=1)
        j = int(np.argmin(d))
        if d[j] <= snap_max:
            idx[name] = j
    if "head_top" not in idx:
        return None
    h = idx["head_top"]
    order = [nm for nm in OUTLINE_SEQ if nm in idx]
    best = None
    for di in (1, -1):                                 # outline direction in which most anchors are in order
        keep = _lis([((idx[nm] - h) * di) % m for nm in order])
        if best is None or len(keep) > len(best[1]):
            best = (di, keep)
    di = best[0]
    idx = {order[i]: idx[order[i]] for i in best[1]}
    pos = lambda j: ((j - h) * di) % m
    n_seq = len(OUTLINE_SEQ)
    for name, kpn in OUTLINE_SECONDARY_KP.items():
        if not conf(kpn):
            continue
        q = OUTLINE_SEQ.index(name)
        before = next((OUTLINE_SEQ[i] for i in range(q - 1, -1, -1)
                       if OUTLINE_SEQ[i] in OUTLINE_PRIMARY and OUTLINE_SEQ[i] in idx), None)
        after = next((OUTLINE_SEQ[i % n_seq] for i in range(q + 1, q + n_seq)
                      if OUTLINE_SEQ[i % n_seq] in OUTLINE_PRIMARY and OUTLINE_SEQ[i % n_seq] in idx), None)
        if before is None or after is None:
            continue
        p0, p1 = pos(idx[before]), (pos(idx[after]) if after != "head_top" else m)
        if p1 - p0 < 3:
            continue
        arc = (h + di * np.arange(p0 + 1, p1)) % m
        d = np.linalg.norm(c[arc] - P(kpn), axis=1)
        j = int(np.argmin(d))
        if d[j] <= snap_max:
            idx[name] = int(arc[j])
    order = [nm for nm in OUTLINE_SEQ if nm in idx]     # final order check over all anchors
    idx = {order[i]: idx[order[i]] for i in _lis([pos(idx[nm]) for nm in order])}
    return dict(contour=c, dir=di, idx=idx, torso=torso)


def _arc_points(fr, u, v):
    """Outline points from anchor u to anchor v (inclusive), following the frame's outline direction."""
    c, di, m = fr["contour"], fr["dir"], len(fr["contour"])
    i0, i1 = fr["idx"][u], fr["idx"][v]
    return c[(i0 + di * np.arange(((i1 - i0) * di) % m + 1)) % m]


def _resample(poly, n_seg):
    """n_seg + 1 points evenly spaced by arc length along a polyline."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
    if s[-1] <= 0:
        return np.repeat(poly[:1], n_seg + 1, 0)
    t = np.linspace(0, s[-1], n_seg + 1)
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)


def outline_handle_lines(kp_a, sc_a, segs_a, kp_b, sc_b, segs_b, tips, cfg):
    """Handles along the silhouette outline: arcs between anchors found in both videos, resampled to the same
    number of points. Returns lines_a, lines_b (n, M, 2, 2) and M names."""
    n = len(segs_a)
    rec = {}
    for which, kp, sc, segs in (("A", kp_a, sc_a, segs_a), ("B", kp_b, sc_b, segs_b)):
        rec[which] = [outline_anchors(segs[k], kp[k], sc[k],
                                      {s: (tips[(s, which)][k] if (s, which) in tips else None) for s in ("left", "right")},
                                      cfg) for k in range(n)]
    valid = lambda which, nm: np.array([r is not None and nm in r["idx"] for r in rec[which]])
    vf = cfg.seg_valid_fraction
    chosen = [nm for nm in OUTLINE_SEQ if valid("A", nm).mean() >= vf and valid("B", nm).mean() >= vf]
    if "head_top" not in chosen:
        chosen = []
    names, la, lb, kept, dropped = [], [], [], [], []
    for u, v in (zip(chosen, chosen[1:] + chosen[:1]) if len(chosen) > 1 else []):
        both = {w: valid(w, u) & valid(w, v) for w in ("A", "B")}
        if min(both["A"].mean(), both["B"].mean()) < vf:
            dropped.append(f"{u}~{v}")
            continue
        polys = {w: [_arc_points(r, u, v) if ok else None for r, ok in zip(rec[w], both[w])] for w in ("A", "B")}
        rel = {w: np.median([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / r["torso"]
                             for p, r in zip(polys[w], rec[w]) if p is not None]) for w in ("A", "B")}
        ratio = max(rel.values()) / max(min(rel.values()), 1e-6)
        if ratio > cfg.outline_max_arc_ratio:
            dropped.append(f"{u}~{v} (length ratio {ratio:.1f})")
            continue
        n_seg = int(np.clip(round(np.mean(list(rel.values())) / cfg.outline_spacing), 1, 40))
        pts = {}
        for w in ("A", "B"):
            x = np.full((n, n_seg + 1, 2), np.nan)
            for k, p in enumerate(polys[w]):
                if p is not None:
                    x[k] = _resample(p, n_seg)
            pts[w] = fill_smooth(x.reshape(n, -1), cfg.seg_smooth).reshape(n, n_seg + 1, 2)
        side = next((s for s in ("left", "right") if {u, v} <= {f"{s}_elbow_out", f"{s}_hand", f"{s}_elbow_in"}), None)
        base = f"outline_{side}_forearm" if side else f"outline_{u}~{v}"
        for q in range(n_seg):
            names.append(f"{base}_{q}")
            la.append(pts["A"][:, q:q + 2]); lb.append(pts["B"][:, q:q + 2])
        kept.append(f"{u}~{v}:{n_seg}")
    print(f"Outline: {len(chosen)} anchors -> {len(kept)} arcs, {len(names)} line handles"
          + (f" | dropped arcs: {', '.join(dropped)}" if dropped else ""))
    if not names:
        return np.empty((n, 0, 2, 2)), np.empty((n, 0, 2, 2)), []
    return np.stack(la, 1), np.stack(lb, 1), names


# ---------------- "parts": outline split by body part and bone side ----------------
# Each part is a bone (start, end) from the keypoints. An outline point belongs to the part its segmentation label
# names (skin and shoe classes are per part); clothing and apparel go to the nearest bone. Points on the two sides
# of a part's bone form separate runs, so A's outer left sleeve pairs with B's outer left sleeve whatever else the
# outline does (limbs crossing the body break the cyclic order "outline" relies on, not this).
PART_BONES = {"head": ("neck", HEAD_POINTS), "torso": (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"))}
for _s in ("left", "right"):
    PART_BONES.update({f"{_s}_upper_arm": (f"{_s}_shoulder", f"{_s}_elbow"),
                       f"{_s}_forearm": (f"{_s}_elbow", f"{_s}_wrist"),
                       f"{_s}_thigh": (f"{_s}_hip", f"{_s}_knee"),
                       f"{_s}_shin": (f"{_s}_knee", f"{_s}_ankle"),
                       f"{_s}_foot": (f"{_s}_ankle", (f"{_s}_big_toe", f"{_s}_small_toe"))})
PART_OF_LABEL = {SEG_ID[c]: "head" for c in ("Face_Neck", "Hair", "Lower_Lip", "Upper_Lip", "Lower_Teeth",
                                               "Upper_Teeth", "Tongue")}
PART_OF_LABEL[SEG_ID["Torso"]] = "torso"
for _s, _S in (("left", "Left"), ("right", "Right")):
    PART_OF_LABEL.update({SEG_ID[f"{_S}_Upper_Arm"]: f"{_s}_upper_arm", SEG_ID[f"{_S}_Lower_Arm"]: f"{_s}_forearm",
                          SEG_ID[f"{_S}_Hand"]: f"{_s}_forearm", SEG_ID[f"{_S}_Upper_Leg"]: f"{_s}_thigh",
                          SEG_ID[f"{_S}_Lower_Leg"]: f"{_s}_shin", SEG_ID[f"{_S}_Sock"]: f"{_s}_shin",
                          SEG_ID[f"{_S}_Shoe"]: f"{_s}_foot", SEG_ID[f"{_S}_Foot"]: f"{_s}_foot"})


def _flat(spec):
    return spec if isinstance(spec, tuple) else (spec,)


def part_runs(labels, kp, sc, tips_k, cfg):
    """One frame: ({(part, side): outline run (m, 2), ordered along the bone}, torso) or None."""
    conf = lambda names: all(sc[GOLIATH_BODY[x]] >= cfg.conf for x in names)
    if not conf(("left_shoulder", "right_shoulder", "left_hip", "right_hip")):
        return None
    sh, hp = kp_point(kp, ("left_shoulder", "right_shoulder")), kp_point(kp, ("left_hip", "right_hip"))
    torso = float(np.linalg.norm(sh - hp))
    if torso < 5:
        return None
    c, _ = person_outline(labels, kp, sc, torso, cfg.conf)
    if c is None or len(c) < 20:
        return None
    parts, S, E = [], [], []
    for name, (s, e) in PART_BONES.items():
        if not conf(_flat(s) + _flat(e)):
            continue
        p0, p1 = kp_point(kp, s), kp_point(kp, e)
        side = name.split("_")[0]
        if name.endswith("forearm") and tips_k.get(side) is not None:
            p1 = tips_k[side]                                    # forearm part runs on to the fingertip
        parts.append(name); S.append(p0); E.append(p1)
    if len(parts) < 2:
        return None
    S, E = np.array(S), np.array(E)
    V = E - S
    L2 = np.maximum((V ** 2).sum(1), 1e-9)
    u = np.clip(((c[:, None] - S[None]) * V[None]).sum(-1) / L2[None], 0, 1)           # (m, P) along each bone
    d = np.linalg.norm(c[:, None] - (S[None] + u[..., None] * V[None]), axis=-1)       # distance to each bone
    owner = np.argmin(d, 1)
    H, W = labels.shape
    ci = np.clip(np.rint(c).astype(int), 0, [W - 1, H - 1])
    by_name = {nm: i for i, nm in enumerate(parts)}
    lab_part = np.array([by_name.get(PART_OF_LABEL.get(int(l)), -1) for l in labels[ci[:, 1], ci[:, 0]]])
    owner = np.where(lab_part >= 0, lab_part, owner)
    rel = c - S[owner]
    side = np.sign(V[owner, 0] * rel[:, 1] - V[owner, 1] * rel[:, 0]).astype(int)
    key = owner * 2 + (side > 0)
    m, runs = len(c), {}
    starts = np.flatnonzero(key != np.roll(key, 1))
    if len(starts) == 0:
        return None
    for a, b in zip(starts, np.roll(starts, -1)):                # cyclic runs of equal key
        n_run = (b - a) % m or m
        idx = (a + np.arange(n_run)) % m
        k = int(key[a])
        if k not in runs or n_run > len(runs[k]):
            runs[k] = idx
    out = {}
    for k, idx in runs.items():
        pi, sd = k // 2, "+" if k % 2 else "-"
        run = c[idx]
        if np.linalg.norm(np.diff(run, axis=0), axis=1).sum() < 0.15 * torso:
            continue
        if u[idx[0], pi] > u[idx[-1], pi]:
            run = run[::-1]                                      # from the bone's start towards its end
        out[(parts[pi], sd)] = run
    return out, torso


def part_handle_lines(kp_a, sc_a, segs_a, kp_b, sc_b, segs_b, tips, cfg):
    """Handles along the outline, per body part and bone side, resampled to the same number of points in A and B.
    Returns lines_a, lines_b (n, M, 2, 2) and M names."""
    n = len(segs_a)
    rec = {}
    for which, kp, sc, segs in (("A", kp_a, sc_a, segs_a), ("B", kp_b, sc_b, segs_b)):
        rec[which] = [part_runs(segs[k], kp[k], sc[k],
                                {s: (tips[(s, which)][k] if (s, which) in tips else None) for s in ("left", "right")},
                                cfg) for k in range(n)]
    keys = sorted({key for w in ("A", "B") for r in rec[w] if r is not None for key in r[0]})
    vf = cfg.seg_valid_fraction
    names, la, lb, kept, dropped = [], [], [], [], []
    for key in keys:
        has = {w: np.array([r is not None and key in r[0] for r in rec[w]]) for w in ("A", "B")}
        if min(has["A"].mean(), has["B"].mean()) < vf:
            continue
        rel = {w: np.median([np.linalg.norm(np.diff(r[0][key], axis=0), axis=1).sum() / r[1]
                             for r, ok in zip(rec[w], has[w]) if ok]) for w in ("A", "B")}
        ratio = max(rel.values()) / max(min(rel.values()), 1e-6)
        if ratio > cfg.outline_max_arc_ratio:
            dropped.append(f"{key[0]}{key[1]} (length ratio {ratio:.1f})")
            continue
        n_seg = int(np.clip(round(np.mean(list(rel.values())) / cfg.outline_spacing), 1, 40))
        pts = {}
        for w in ("A", "B"):
            x = np.full((n, n_seg + 1, 2), np.nan)
            for k, (r, ok) in enumerate(zip(rec[w], has[w])):
                if ok:
                    x[k] = _resample(r[0][key], n_seg)
            pts[w] = fill_smooth(x.reshape(n, -1), cfg.seg_smooth).reshape(n, n_seg + 1, 2)
        for q in range(n_seg):
            names.append(f"part_{key[0]}{key[1]}_{q}")
            la.append(pts["A"][:, q:q + 2]); lb.append(pts["B"][:, q:q + 2])
        kept.append(f"{key[0]}{key[1]}:{n_seg}")
    print(f"Parts: {len(kept)} part sides -> {len(names)} line handles"
          + (f" | dropped: {', '.join(dropped)}" if dropped else ""))
    if not names:
        return np.empty((n, 0, 2, 2)), np.empty((n, 0, 2, 2)), []
    return np.stack(la, 1), np.stack(lb, 1), names


# ---------------- arm layers ----------------
def arm_mask(labels, elbow, wrist, tip, cfg):
    """uint8 (H, W) mask (0/255) of a forearm + hand: person pixels in a capsule around elbow -> wrist (minus head,
    legs and trousers), plus hand-class pixels around wrist -> fingertip."""
    L = float(np.linalg.norm(wrist - elbow))
    H, W = labels.shape
    pt = lambda p: (int(round(float(p[0]))), int(round(float(p[1]))))
    cap = np.zeros((H, W), np.uint8)
    r = max(2, int(round(cfg.arm_radius_frac * L)))
    cv2.line(cap, pt(elbow), pt(wrist), 1, 2 * r + 1)
    cv2.circle(cap, pt(elbow), r, 1, -1); cv2.circle(cap, pt(wrist), r, 1, -1)
    arm = cap.astype(bool) & ~np.isin(labels, NOT_ARM_IDS)
    cap[:] = 0
    rh = max(2, int(round(0.5 * L)))
    cv2.line(cap, pt(wrist), pt(tip), 1, 2 * rh + 1)
    cv2.circle(cap, pt(wrist), rh, 1, -1); cv2.circle(cap, pt(tip), rh, 1, -1)
    hand = cap.astype(bool) & np.isin(labels, HAND_IDS)
    out = arm | hand
    # Fingers labelled something else (clothing, when filled from Mask R-CNN) would stay behind with the body: small
    # pieces around the hand that are cut off from the rest of the person by the arm belong to it.
    grow = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(((labels != 0) & ~grow(out)).astype(np.uint8))
    for c in range(1, n_cc):
        piece = cc == c
        if stats[c, cv2.CC_STAT_AREA] < 0.5 * out.sum() and (piece & cap.astype(bool)).sum() > 0.5 * piece.sum():
            out |= grow(piece) & (labels != 0)
    if n_cc > 1:
        out |= grow(out) & cap.astype(bool) & (labels != 0) & ~grow(cc == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (out * 255).astype(np.uint8)


# ---------------- all handles for a plan ----------------
def build_morph_lines(plan):
    """Per-blend-frame line handles for A and B in output (crop) coordinates.

    Returns dict(lines_a, lines_b (n, N, 2, 2), names, n_skeleton (the first n_skeleton are skeleton bones),
    seg_a / seg_b ({frame index: label map} or None), layers ([dict(side, sel, masks_a, masks_b)]))."""
    cfg, pair = plan["cfg"], plan["pair"]
    a0, b0, n = plan["a0"], plan["b0"], plan["n_blend"]
    fr_a, fr_b = np.arange(a0, a0 + n), np.arange(b0, b0 + n)
    kp_a, sc_a = keypoint_track(pair.pose_a, fr_a, cfg.kp_smooth)
    kp_b, sc_b = keypoint_track(pair.pose_b, fr_b, cfg.kp_smooth)
    use = select_lines(sc_a, sc_b, cfg.conf, cfg.line_fraction)
    if len(use) < 3:
        raise RuntimeError(f"Only {len(use)} bones are reliable in both sequences; lower conf / line_fraction.")
    raw_a, raw_b = kp_a[:, LINE_IDX[use]], kp_b[:, LINE_IDX[use]]       # (n, N, 2, 2) frame pixels
    names = [LINE_NAMES[u] for u in use]
    seg_a = seg_b = None
    layers = []
    if cfg.needs_seg:
        seg_a = segment_frames(pair.video_a, pair.pose_a, fr_a, cfg)
        seg_b = segment_frames(pair.video_b, pair.pose_b, fr_b, cfg)
        sa, sb = [seg_a[f] for f in fr_a], [seg_b[f] for f in fr_b]
        extra = []                                                       # (lines_a, lines_b, names)
        kinds = cfg.seg_handle_kinds
        tips, hand_lines = ({}, []) if not kinds and not cfg.use_arm_layers else \
            hand_tracks(kp_a, sc_a, sa, kp_b, sc_b, sb, cfg)
        if hand_lines:
            extra.append((np.stack([np.stack([p0, p1], 1) for _, p0, p1, _, _ in hand_lines], 1),
                          np.stack([np.stack([p0, p1], 1) for _, _, _, p0, p1 in hand_lines], 1),
                          [h[0] for h in hand_lines]))
        if "rays" in kinds:
            extra.append(ray_handle_lines(kp_a, sc_a, sa, kp_b, sc_b, sb, tips, cfg))
        if "outline" in kinds:
            extra.append(outline_handle_lines(kp_a, sc_a, sa, kp_b, sc_b, sb, tips, cfg))
        if "parts" in kinds:
            extra.append(part_handle_lines(kp_a, sc_a, sa, kp_b, sc_b, sb, tips, cfg))
        for la, lb, nm in extra:
            if len(nm):
                raw_a, raw_b = np.concatenate([raw_a, la], 1), np.concatenate([raw_b, lb], 1)
                names += list(nm)
        if cfg.use_arm_layers:
            for side in ("left", "right"):
                bone = f"{side}_elbow-{side}_wrist"
                if bone not in names:
                    continue                                             # forearm not reliable in both videos
                sel = np.array([i for i, nm in enumerate(names) if nm == bone or nm == f"{side}_hand_axis"
                                or nm.startswith((f"seg_{side}_forearm", f"seg_{side}_hand", f"outline_{side}_forearm",
                                                  f"part_{side}_forearm"))])
                masks = []
                for kp, seg, frs, which in ((kp_a, seg_a, fr_a, "A"), (kp_b, seg_b, fr_b, "B")):
                    el, wr = kp_point(kp, f"{side}_elbow"), kp_point(kp, f"{side}_wrist")
                    tip = tips.get((side, which))
                    if tip is None:
                        tip = wr + 0.4 * (wr - el)                       # no hand mask: guess from the forearm
                    ms = []
                    for k in range(n):
                        m = prepare(arm_mask(seg[frs[k]], el[k], wr[k], tip[k], cfg), frs[k], which, plan)
                        m = m.astype(np.float32) / 255
                        ms.append(cv2.GaussianBlur(m, (0, 0), cfg.arm_feather) if cfg.arm_feather > 0 else m)
                    masks.append(ms)
                layers.append(dict(side=side, sel=sel, masks_a=masks[0], masks_b=masks[1]))
    lines_a = np.stack([to_output_coords(raw_a[k], a0 + k, "A", plan) for k in range(n)])
    lines_b = np.stack([to_output_coords(raw_b[k], b0 + k, "B", plan) for k in range(n)])
    return dict(lines_a=lines_a, lines_b=lines_b, names=names, n_skeleton=len(use), seg_a=seg_a, seg_b=seg_b,
                layers=layers)


def frame_layers(handles, k):
    """(layers_a, layers_b) for blend frame k, in the form warp_layered() takes."""
    L = handles.get("layers") or []
    return [(l["sel"], l["masks_a"][k]) for l in L], [(l["sel"], l["masks_b"][k]) for l in L]
