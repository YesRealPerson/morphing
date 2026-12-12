"""Full-frame compositing for the morph: background (clean plate or inpainting), optional camera alignment, the
subject's alpha (segmentation + shadow) and pasting the morphed subject back at an interpolated position."""
import warnings

import cv2
import numpy as np
from tqdm.auto import tqdm

from morph_plan import crop_box, geometry_weight, smooth
from video_io import even_crop

h3 = lambda M: np.vstack([M, [0.0, 0.0, 1.0]])                      # 2x3 -> 3x3


def sim_interp(M, g):
    """Similarity g of the way from the identity to M (log-scale, angle and translation interpolated linearly)."""
    a, b = M[0, 0], M[1, 0]
    ls, th, tx, ty = g * np.log(np.hypot(a, b)), g * np.arctan2(b, a), g * M[0, 2], g * M[1, 2]
    s = np.exp(ls)
    return np.array([[s * np.cos(th), -s * np.sin(th), tx], [s * np.sin(th), s * np.cos(th), ty]])


# ---------------- camera alignment on a horizon / baseboard line ----------------
def horizon_line(img, search, free_mask=None, n_bands=48):
    """Fit y = a x + b to the strongest bright-above / dark-below horizontal edge in rows `search` (fractions of the
    height), one edge row per vertical band of columns (bands on the subject, free_mask == 0, skipped), least
    squares with outlier rejection. Returns (a, b, bands used) or None."""
    H, W = img.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=5)
    y0, y1 = int(H * search[0]), int(H * search[1])
    xs, ys = [], []
    for x0 in np.linspace(0, W, n_bands + 1)[:-1].astype(int):
        x1 = x0 + W // n_bands
        if free_mask is not None and (free_mask[y0:y1, x0:x1] == 0).mean() > 0.2:
            continue
        xs.append((x0 + x1) / 2); ys.append(y0 + float(np.argmax(-gy[y0:y1, x0:x1].mean(1))))
    xs, ys = np.array(xs), np.array(ys)
    keep = np.ones(len(xs), bool)
    for _ in range(3):
        if keep.sum() < 4:
            return None
        a, b = np.polyfit(xs[keep], ys[keep], 1)
        keep = np.abs(ys - (a * xs + b)) < 6
    return (a, b, int(keep.sum())) if keep.sum() >= 4 else None


def line_similarity(src_line, dst_line, W):
    """Rigid map taking the src line onto the dst one (rotation about the line's middle + vertical shift).
    Identity if either line is missing."""
    if src_line is None or dst_line is None:
        return np.eye(2, 3)
    (a1, b1, _), (a2, b2, _) = src_line, dst_line
    th = np.arctan(a2) - np.arctan(a1)
    c1, c2 = np.array([W / 2, a1 * W / 2 + b1]), np.array([W / 2, a2 * W / 2 + b2])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return np.hstack([R, (c2 - R @ c1)[:, None]])


def subject_box_mask(pose, idx, shape, cfg):
    """uint8 mask: 0 on a box around the subject (widened by shadow_margin x its height each side), 255 elsewhere."""
    H, W = shape[:2]
    i = int(np.argmin(np.abs(pose["frame_ids"] - idx)))
    k = pose["keypoints"][i][pose["scores"][i] >= cfg.conf_threshold]
    m = np.full((H, W), 255, np.uint8)
    if len(k):
        (x1, y1), (x2, y2) = k.min(0), k.max(0)
        h = y2 - y1
        x1, x2, y1, y2 = x1 - cfg.shadow_margin * h, x2 + cfg.shadow_margin * h, y1 - 0.15 * h, y2 + 0.15 * h
        m[max(0, int(y1)):max(0, int(y2)), max(0, int(x1)):max(0, int(x2))] = 0
    return m


# ---------------- backgrounds ----------------
def build_plate(video, pose, ref_idx, need_ids, cfg):
    """Clean background plate in the coordinates of frame ref_idx: every plate_step-th frame within plate_window,
    aligned to the reference on its horizon line, per-pixel median over the frames where the pixel is away from the
    subject. Also returns {frame: 2x3 frame -> reference} for the sampled frames and need_ids."""
    lo, hi = max(0, ref_idx - cfg.plate_window), min(video.frame_count, ref_idx + cfg.plate_window + 1)
    ids = sorted(set(range(lo, hi, cfg.plate_step)) | {ref_idx} | set(int(i) for i in need_ids))
    frames = video.get_frames(ids)
    ref = frames[ref_idx]
    H, W = ref.shape[:2]
    ref_line = horizon_line(ref, cfg.horizon_search, subject_box_mask(pose, ref_idx, ref.shape, cfg))
    to_ref, stack, valid = {}, [], []
    for idx in tqdm(ids, desc=f"Aligning {video.path.name}"):
        f, free = frames[idx], subject_box_mask(pose, idx, frames[idx].shape, cfg)
        M = np.eye(2, 3) if idx == ref_idx else line_similarity(horizon_line(f, cfg.horizon_search, free), ref_line, W)
        to_ref[idx] = M
        if (idx - lo) % cfg.plate_step == 0:
            stack.append(cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR))
            valid.append(cv2.warpAffine(free, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0)
    S, V = np.stack(stack), np.stack(valid)
    plate = ref.copy()
    for y in range(0, H, 120):                                         # masked median, strip by strip (memory)
        s = S[:, y:y + 120].astype(np.float32)
        s[~V[:, y:y + 120]] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(s, 0)
        ok = np.isfinite(med[..., 0])
        plate[y:y + 120][ok] = med[ok].astype(np.uint8)
    return plate, to_ref


def build_scene(plan):
    """Background data for the plan: "inpaint" (no camera alignment) or clean plates of A and B with, for every
    blend frame k, T[k] mapping A frame a0+k -> B frame b0+k."""
    cfg, pair = plan["cfg"], plan["pair"]
    va, vb = pair.video_a, pair.video_b
    if (va.width, va.height) != (vb.width, vb.height):
        raise ValueError('output "full"/"center" needs both videos at the same resolution')
    a0, b0, n = plan["a0"], plan["b0"], plan["n_blend"]
    if cfg.background_mode == "inpaint":
        return dict(mode="inpaint", T=[np.eye(3)] * n)
    fr_a, fr_b = np.arange(a0, a0 + n), np.arange(b0, b0 + n)
    plate_a, to_ref_a = build_plate(va, pair.pose_a, a0 + n // 2, fr_a, cfg)
    plate_b, to_ref_b = build_plate(vb, pair.pose_b, b0 + n // 2, fr_b, cfg)
    la, lb = ((horizon_line(plate_a, cfg.horizon_search), horizon_line(plate_b, cfg.horizon_search))
              if cfg.align_cameras else (None, None))
    M_ab = line_similarity(la, lb, plate_a.shape[1])
    T = [np.linalg.inv(h3(to_ref_b[fr_b[k]])) @ h3(M_ab) @ h3(to_ref_a[fr_a[k]]) for k in range(n)]
    return dict(mode="plate", plate_a=plate_a, plate_b=plate_b, to_ref_a=to_ref_a, to_ref_b=to_ref_b, M_ab=M_ab, T=T,
                lines=(la, lb))


def clean_background(frame, alpha, cfg):
    """The frame with the subject removed: mask dilated by bg_dilate, Telea inpainting at half resolution."""
    m = cv2.dilate((alpha > 127).astype(np.uint8),
                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.bg_dilate + 1,) * 2))
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(m, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    fill = cv2.resize(cv2.inpaint(small, ms, 5, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_LINEAR)
    wgt = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[..., None]
    return (frame * (1 - wgt) + fill * wgt).astype(np.uint8)


def person_alpha(labels):
    """uint8 (H, W) subject mask (0/255) from a Goliath label map."""
    return ((labels != 0) * 255).astype(np.uint8)


def clean_edges(frame, alpha, px, reach=40):
    """(frame, alpha) with the cut-out shrunk by px and its edge colours continued `reach` px outwards, so that soft
    or slightly wrong edges show the subject's own colours instead of a rim of its background."""
    core = cv2.erode((alpha > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2))
    if px <= 0 or not core.any():
        return frame, alpha
    d, near = cv2.distanceTransformWithLabels(1 - core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros((near.max() + 1, 3), np.uint8)
    lut[near[core > 0]] = frame[core > 0]
    band = (d > 0) & (d <= reach)
    out = frame.copy()
    out[band] = lut[near[band]]
    return out, core * np.uint8(255)


def plate_in(scene, which, idx, C=np.eye(3)):
    """The clean plate of video `which` resampled through C (3x3, output pixels -> that video's frame idx)."""
    plate = scene["plate_a"] if which == "A" else scene["plate_b"]
    R = h3((scene["to_ref_a"] if which == "A" else scene["to_ref_b"])[idx])
    H, W = plate.shape[:2]
    return cv2.warpAffine(plate, (R @ C)[:2], (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def subject_alpha(frame, plate_k, labels, pose, idx, cfg):
    """uint8 alpha of the subject: the segmentation mask plus the subject's shadow (pixels near the subject darker
    than the clean plate, after matching exposure, kept only where they touch the person)."""
    person = labels != 0
    box = subject_box_mask(pose, idx, frame.shape, cfg) == 0
    f, p = frame.astype(np.float32), plate_k.astype(np.float32)
    gain = np.median(p[~box], 0) / np.maximum(np.median(f[~box], 0), 1.0)
    darker = cv2.GaussianBlur((p - f * gain).mean(2), (0, 0), 3)
    soft = np.clip((darker - cfg.shadow_lo) / (cfg.shadow_hi - cfg.shadow_lo), 0, 1) * box
    _, cc = cv2.connectedComponents((soft > 0.3).astype(np.uint8))
    near = cv2.dilate(person.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    attached = np.isin(cc, np.setdiff1d(np.unique(cc[near]), [0]))
    attached = cv2.GaussianBlur(cv2.dilate(attached.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32),
                                (0, 0), 5)
    return (np.maximum(person, soft * attached) * 255).astype(np.uint8)


def frame_alphas(plan, handles, frame_a, idx_a, frame_b, idx_b):
    """(alpha A, alpha B) of the subject in the two source frames."""
    sc, pair, cfg = plan["scene"], plan["pair"], plan["cfg"]
    if sc["mode"] == "plate":
        return (subject_alpha(frame_a, plate_in(sc, "A", idx_a), handles["seg_a"][idx_a], pair.pose_a, idx_a, cfg),
                subject_alpha(frame_b, plate_in(sc, "B", idx_b), handles["seg_b"][idx_b], pair.pose_b, idx_b, cfg))
    return person_alpha(handles["seg_a"][idx_a]), person_alpha(handles["seg_b"][idx_b])


# ---------------- output framing ----------------
def center_crop(frame, size, center=None):
    """(w, h) crop centred on `center` (None = middle), kept inside the frame, sampled sub-pixel. size None = no crop."""
    if size is None:
        return frame
    H, W = frame.shape[:2]
    w, h = min(int(size[0]), W) // 2 * 2, min(int(size[1]), H) // 2 * 2
    cx, cy = (W / 2, H / 2) if center is None else center
    cx = float(np.clip(cx, w / 2, W - w / 2)) - 0.5
    cy = float(np.clip(cy, h / 2, H - h / 2)) - 0.5
    return np.ascontiguousarray(cv2.getRectSubPix(np.ascontiguousarray(frame), (w, h), (cx, cy)))


def output_cameras(plan, k, g):
    """(C_A, C_B): 3x3 maps from output pixels to A frame a0+k and to B frame b0+k, for camera weight g."""
    T = plan["scene"]["T"][k]
    C_A = h3(sim_interp(np.linalg.inv(T)[:2], g))
    return C_A, T @ C_A


def box_to_output(box, C):
    """A crop box (cx, cy, h) in a video's frame coordinates -> output coordinates (C maps output -> frame)."""
    cx, cy, bh = box
    Ci = np.linalg.inv(C)
    x, y, _ = Ci @ [cx, cy, 1.0]
    return x, y, bh * np.hypot(Ci[0, 0], Ci[1, 0])


def morph_box(plan, k, idx_a, idx_b, g):
    """(cx, cy, box_h) in output pixels where the morphed subject is pasted on blend frame k."""
    C_A, C_B = output_cameras(plan, k, g)
    (xa, ya, ha), (xb, yb, hb) = (box_to_output(crop_box(plan, "A", idx_a), C_A),
                                  box_to_output(crop_box(plan, "B", idx_b), C_B))
    return (1 - g) * xa + g * xb, (1 - g) * ya + g * yb, np.exp((1 - g) * np.log(ha) + g * np.log(hb))


def follow_path(plan):
    """Crop centre for every output frame: A's subject track before the morph, the paste position during it, B's
    track after; smoothed over center_follow_smooth frames."""
    cfg, vb = plan["cfg"], plan["pair"].video_b
    a0, b0, n, w_b = plan["a0"], plan["b0"], plan["n_blend"], plan["w_b"]
    pts = [crop_box(plan, "A", idx)[:2] for idx in range(a0)]
    pts += [morph_box(plan, k, a0 + k, b0 + k, geometry_weight(float(w_b[k]), cfg.geom_ramp))[:2] for k in range(n)]
    pts += [crop_box(plan, "B", idx)[:2] for idx in range(b0 + n, vb.frame_count)]
    pts = np.array(pts, np.float64)
    return np.stack([smooth(pts[:, c], cfg.center_follow_smooth) for c in range(2)], 1)


def edge_taper(h, w, margin):
    """(h, w) weight: 1 inside, falling smoothly to 0 over `margin` px at the border."""
    ramp = lambda n: np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / max(margin, 1), 0, 1)
    m = np.minimum(ramp(h)[:, None], ramp(w)[None, :])
    return (m ** 2 * (3 - 2 * m)).astype(np.float32)


def paste_subject(rgba, bg, box_a, box_b, g, cfg):
    """Composite the morphed RGBA crop over `bg` at the box interpolated between A's (g = 0) and B's (g = 1);
    alpha grown by paste_dilate and blurred by paste_feather."""
    OUT_W, OUT_H = cfg.out_size
    (cxa, cya, ha), (cxb, cyb, hb) = box_a, box_b
    cx, cy = (1 - g) * cxa + g * cxb, (1 - g) * cya + g * cyb
    bh = np.exp((1 - g) * np.log(ha) + g * np.log(hb))
    s = bh / OUT_H
    M = np.array([[s, 0, cx - OUT_W * s / 2], [0, s, cy - bh / 2]], dtype=np.float32)   # crop -> frame
    H, W = bg.shape[:2]
    rgb = cv2.warpAffine(np.ascontiguousarray(rgba[..., :3]), M, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(np.ascontiguousarray(rgba[..., 3]), M, (W, H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) / 255
    if cfg.paste_dilate > 0:
        alpha = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.paste_dilate + 1,) * 2))
    if cfg.paste_feather > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), cfg.paste_feather)
    taper = cv2.warpAffine(edge_taper(OUT_H, OUT_W, 4 * cfg.paste_feather + cfg.paste_dilate), M, (W, H),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = (alpha * taper)[..., None]
    return even_crop((a * rgb + (1 - a) * bg).astype(np.uint8))


def compose_full_frame(rgba, frame_a, frame_b, idx_a, idx_b, k, t, g, plan):
    """Full output frame for blend frame k: dissolved backgrounds + the morphed subject pasted at an interpolated
    position. frame_a / frame_b: (frame, subject alpha). The output camera moves from A's framing to B's with g."""
    sc, cfg = plan["scene"], plan["cfg"]
    C_A, C_B = output_cameras(plan, k, g)
    if sc["mode"] == "plate":
        bg_a, bg_b = plate_in(sc, "A", idx_a, C_A), plate_in(sc, "B", idx_b, C_B)
    else:
        (fa, pa), (fb, pb) = frame_a, frame_b
        H, W = fa.shape[:2]
        rs = lambda img, C: cv2.warpAffine(img, C[:2], (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                           borderMode=cv2.BORDER_REPLICATE)
        bg_a, bg_b = rs(clean_background(fa, pa, cfg), C_A), rs(clean_background(fb, pb, cfg), C_B)
    bg = cv2.addWeighted(bg_a, 1 - t, bg_b, t, 0.0)
    return paste_subject(rgba, bg, box_to_output(crop_box(plan, "A", idx_a), C_A),
                         box_to_output(crop_box(plan, "B", idx_b), C_B), g, cfg)
