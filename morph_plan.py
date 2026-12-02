"""Morph settings, the video pair, transition plans, subject crops and the layered MLS warp (used by mls_morph.py)."""
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from mls_lines import rigid_mls_lines
from video_io import draw_label, even_crop
from video_pose import GOLIATH_BODY, SKELETON_IDX, SKELETON_NAMES

LINE_IDX = np.array(SKELETON_IDX)                     # (N, 2) keypoint index pairs, one per bone
LINE_NAMES = [f"{a}-{b}" for a, b in SKELETON_NAMES]


@dataclass
class MorphConfig:
    # ---- output ----
    output: str = "full"                  # "full": morphed subject pasted back into full frames
                                          # "center": "full", then a center_crop_size crop that follows the subject
                                          # "crop": subject-centred crops only
    center_crop_size: tuple = (1080, 1080)  # "center": (width, height) px, clamped to the frame
    center_follow: bool = True            # "center": follow the subject (False: fixed crop in the middle)
    center_follow_smooth: int = 15        # "center": smoothing of the crop path (frames)
    work_h: int = 1080                    # "full"/"center": crop height the morph is computed at (width = 3/4)
    crop_size: tuple = (540, 720)         # "crop": output (width, height)
    crop_mode: str = "scaled"             # subject crop follows subject size ("scaled") or one size ("fixed")
    crop_torso_multiple: float = 5.0      # crop height = this many torso lengths
    track_smooth: int = 9                 # smoothing of the subject track (frames)
    label_segments: bool = True           # burn "A" / "MLS" / "B" tags into the frames
    # ---- blend ----
    overlap: int = None                   # blend length in processed frames (None: num_frame_seq + 2 from matches.json)
    geom_ramp: float = 1.0                # 1: pose moves A -> B with the dissolve; 0: A snaps straight to B's pose
    mls_step: int = 4                     # MLS grid spacing in px (1 = exact, much slower)
    conf: float = 0.3                     # keypoint confidence for a bone to count as reliable in a frame
    line_fraction: float = 0.8            # bone must be reliable in this fraction of the blend frames of A and B
    kp_smooth: int = 3                    # temporal smoothing of keypoints (frames)
    conf_threshold: float = 0.3           # keypoint confidence used for subject tracks / boxes
    # ---- line handles from the segmentation ----
    seg_handles: str = "none"             # "none": skeleton bones only | "outline": silhouette outline handles
                                          # | "rays": bone-profile + head rays | "both"
    seg_model_size: str = "1b"            # sapiens_seg.py checkpoint: "0.3b" | "0.6b" | "1b"
    seg_box_padding: float = 2.5          # segment a box this much larger than the keypoints (the model needs context)
    seg_include_legs: bool = False        # "rays": also profile the legs
    seg_head_angles: tuple = tuple(np.linspace(-105, 105, 9))  # "rays": head rays, degrees from neck -> head
    seg_valid_fraction: float = 0.6       # a handle must be found in this fraction of the blend frames of A and B
    seg_max_width_ratio: float = 1.8      # "rays": drop rays whose typical length in A and B differ more than this
    seg_smooth: int = 3                   # temporal smoothing of ray lengths / outline points / fingertips
    outline_spacing: float = 0.15         # outline handle length, fraction of the torso length
    outline_snap: float = 0.25            # an anchor must lie within this x torso length of the outline
    outline_max_arc_ratio: float = 1.8    # drop an outline arc whose length (/ torso) in A and B differ more than this
    use_arm_layers: bool = False          # cut forearm + hand out and warp them separately
    arm_radius_frac: float = 0.2          # forearm capsule radius, fraction of forearm length
    arm_feather: float = 1.5              # blur (px) of the arm layer's alpha edge
    # ---- background / paste ("full" and "center") ----
    background_mode: str = "inpaint"      # "inpaint": each frame with the subject inpainted (works with moving cameras)
                                          # "plate": clean background plate, median over time (static camera)
    align_cameras: bool = False           # "plate": align A's and B's framing on the baseboard / horizon line
    bg_dilate: int = 15                   # "inpaint": grow the subject mask by this much before inpainting
    plate_window: int = 150               # "plate": plate built from frames within this many of the morph
    plate_step: int = 3                   # "plate": every Nth frame goes into the plate
    shadow_margin: float = 0.6            # "plate": subject box widened by this x subject height for the shadow
    shadow_lo: float = 8                  # "plate": darker-than-plate (grey levels) where the shadow alpha starts ...
    shadow_hi: float = 24                 # ... and where it reaches 1
    horizon_search: tuple = (0.5, 1.0)    # "plate": rows (fraction of height) searched for the baseboard edge
    paste_dilate: int = 5                 # grow the pasted subject's alpha by this many px ...
    paste_feather: int = 10               # ... then blur it with this Gaussian sigma (px)

    @property
    def full(self):
        return self.output in ("full", "center")

    @property
    def out_size(self):
        """(width, height) of the subject crops the morph is computed on."""
        if self.full:
            return (self.work_h * 3 // 4) // 2 * 2, self.work_h // 2 * 2
        return self.crop_size

    @property
    def needs_seg(self):
        return self.full or self.seg_handles != "none" or self.use_arm_layers


@dataclass
class Pair:
    """The two videos and their pose sequences. swapped() gives the same pair with the roles of A and B exchanged."""
    video_a: object
    pose_a: dict
    video_b: object
    pose_b: dict
    frame_stride: int = 1

    def swapped(self):
        return replace(self, video_a=self.video_b, pose_a=self.pose_b, video_b=self.video_a, pose_b=self.pose_a)

    def video(self, which):
        return self.video_a if which == "A" else self.video_b

    def pose(self, which):
        return self.pose_a if which == "A" else self.pose_b


# ---------------- subject tracks and crops ----------------
def smooth(x, w):
    w += (w % 2 == 0)  # odd, so the output length is unchanged
    if w <= 1:
        return x
    return np.convolve(np.pad(x, (w // 2, w // 2), mode="edge"), np.ones(w) / w, mode="valid")


def subject_track(pose, start, stop, cfg: MorphConfig):
    """Smoothed hip midpoint (cx, cy) and torso length for every frame index in [start, stop]; unreliable frames
    and stride gaps are interpolated."""
    ids = pose["frame_ids"]
    sel = (ids >= start) & (ids <= stop)
    ids, kp, sc = ids[sel], pose["keypoints"][sel], pose["scores"][sel]
    lh, rh = GOLIATH_BODY["left_hip"], GOLIATH_BODY["right_hip"]
    ls, rs = GOLIATH_BODY["left_shoulder"], GOLIATH_BODY["right_shoulder"]
    hips = kp[:, [lh, rh]].mean(axis=1)
    torso = np.linalg.norm(kp[:, [ls, rs]].mean(axis=1) - hips, axis=1)
    ok = (sc[:, [lh, rh, ls, rs]] >= cfg.conf_threshold).all(axis=1) & (torso > 1e-6)
    if not ok.any():
        raise RuntimeError(f"No reliable hips/shoulders in frames {start}-{stop}")
    frames = np.arange(start, stop + 1)
    f = lambda v: np.interp(frames, ids[ok], v[ok])
    return dict(start=start, cx=smooth(f(hips[:, 0]), cfg.track_smooth), cy=smooth(f(hips[:, 1]), cfg.track_smooth),
                torso=np.exp(smooth(np.log(f(torso)), cfg.track_smooth)))


def box_height(trk, k, fixed_h, cfg: MorphConfig):
    return cfg.crop_torso_multiple * trk["torso"][k] if cfg.crop_mode == "scaled" else fixed_h


def crop_box(plan, which, idx):
    """(cx, cy, box_h) of the subject crop of frame idx, in that frame's pixel coordinates."""
    trk = plan["trk_a"] if which == "A" else plan["trk_b"]
    k = min(max(idx - trk["start"], 0), len(trk["cx"]) - 1)
    return trk["cx"][k], trk["cy"][k], box_height(trk, k, plan["fixed_h"], plan["cfg"])


def _crop_matrix(plan, which, idx):
    W, H = plan["cfg"].out_size
    cx, cy, box_h = crop_box(plan, which, idx)
    s = box_h / H
    ox, oy = cx - W * s / 2, cy - box_h / 2
    return np.array([[1 / s, 0, -ox / s], [0, 1 / s, -oy / s]], dtype=np.float32), (W, H)


def prepare(frame, idx, which, plan, border=cv2.BORDER_CONSTANT):
    """Output-sized frame (or mask) for video "A" or "B": the subject crop. border: CONSTANT = black outside the
    frame, REPLICATE = edge pixels (used for the full-frame paste, so its feathered edge never shows black)."""
    M, size = _crop_matrix(plan, which, idx)
    return cv2.warpAffine(frame, M, size, flags=cv2.INTER_LINEAR, borderMode=border, borderValue=0)


def to_output_coords(pts, idx, which, plan):
    """Frame-pixel points (..., 2) -> coordinates in the crop prepare() returns."""
    M, _ = _crop_matrix(plan, which, idx)
    return pts * M[0, 0] + M[:, 2]


def tag(img, text, plan):
    return draw_label(img, text) if plan["cfg"].label_segments and text else img


def build_transition_plan(pair: Pair, frame_a, frame_b, cfg: MorphConfig, overlap):
    """Frame positions, blend weights and subject-crop tracks for morphing A from frame_a into B at frame_b."""
    if overlap < 2:
        raise ValueError("overlap must be >= 2")
    n_blend = (overlap - 1) * pair.frame_stride + 1                      # real frames in the blend
    va, vb = pair.video_a, pair.video_b
    if frame_a + n_blend > va.frame_count or frame_b + n_blend > vb.frame_count:
        raise ValueError(f"The {n_blend}-frame blend runs past the end of video A or B.")
    trk_a = subject_track(pair.pose_a, 0, frame_a + n_blend - 1, cfg)
    trk_b = subject_track(pair.pose_b, frame_b, max(vb.frame_count - 1, frame_b), cfg)
    fixed_h = cfg.crop_torso_multiple * float(np.median(np.concatenate([trk_a["torso"], trk_b["torso"]])))
    return dict(a0=frame_a, b0=frame_b, n_blend=n_blend, w_b=np.linspace(0.0, 1.0, n_blend),
                trk_a=trk_a, trk_b=trk_b, fixed_h=fixed_h, pair=pair, cfg=cfg, labels=("A", "B", "MLS"))


# ---------------- keypoint tracks and skeleton handles ----------------
def keypoint_track(pose, frames, window):
    """Keypoints (F, K, 2) and scores (F, K) at every frame index in `frames` (interpolated across stride gaps),
    positions smoothed over `window` frames."""
    ids = pose["frame_ids"]
    kp, sc = pose["keypoints"].astype(np.float64), pose["scores"].astype(np.float64)
    K = kp.shape[1]
    pts = np.empty((len(frames), K, 2))
    scores = np.empty((len(frames), K))
    for j in range(K):
        scores[:, j] = np.interp(frames, ids, sc[:, j])
        for c in range(2):
            pts[:, j, c] = smooth(np.interp(frames, ids, kp[:, j, c]), window)
    return pts, scores


def select_lines(scores_a, scores_b, conf, fraction):
    """Bones whose two endpoints are confident in >= `fraction` of the frames of BOTH tracks."""
    ok = lambda s: ((s[:, LINE_IDX[:, 0]] >= conf) & (s[:, LINE_IDX[:, 1]] >= conf)).mean(0) >= fraction
    return np.nonzero(ok(scores_a) & ok(scores_b))[0]


def bone_fraction(pair: Pair, frame_a, frame_b, n, cfg: MorphConfig):
    """Fraction of skeleton bones reliable in both n-frame sequences (the test build_morph_lines uses)."""
    _, sa = keypoint_track(pair.pose_a, np.arange(frame_a, frame_a + n), cfg.kp_smooth)
    _, sb = keypoint_track(pair.pose_b, np.arange(frame_b, frame_b + n), cfg.kp_smooth)
    return len(select_lines(sa, sb, cfg.conf, cfg.line_fraction)) / len(LINE_IDX)


# ---------------- warping ----------------
def geometry_weight(t, ramp):
    """How far the shape has moved from A's pose to B's at dissolve weight t (ramp 0: always B's pose)."""
    return 1.0 if ramp <= 0 else float(np.clip(t / ramp, 0.0, 1.0))


def _remap(img, m):
    return cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def warp_layered(img, l_src, lt, layers, step):
    """Backward-warp `img` from its own lines l_src onto the target lines lt.

    layers: [] for one MLS warp of the whole image, or [(line indices, alpha mask (H, W) in [0, 1])] for parts cut
    out and warped separately (arm layers): the body is warped with the remaining lines after the cut-out regions
    are inpainted, and each layer is warped with only its own lines and composited on top."""
    if np.allclose(l_src, lt, atol=1e-3):
        return img                                              # identity warp
    h, w = img.shape[:2]
    if not layers:
        return _remap(img, rigid_mls_lines(lt, l_src, (h, w), step))
    layer_idx = np.concatenate([sel for sel, _ in layers])
    body_sel = np.setdiff1d(np.arange(len(lt)), layer_idx)
    hole = (np.max([m for _, m in layers], axis=0) > 0.05).astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((5, 5), np.uint8))
    body = cv2.inpaint(np.ascontiguousarray(img[..., :3]), hole, 7, cv2.INPAINT_TELEA)
    if img.shape[2] == 4:                                       # RGBA: inpaint the alpha too
        body = np.dstack([body, cv2.inpaint(np.ascontiguousarray(img[..., 3]), hole, 7, cv2.INPAINT_TELEA)])
    out = _remap(body, rigid_mls_lines(lt[body_sel], l_src[body_sel], (h, w), step)).astype(np.float32)
    for sel, mask in layers:
        m = rigid_mls_lines(lt[sel], l_src[sel], (h, w), step)
        alpha = cv2.remap(mask, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out = alpha[..., None] * _remap(img, m).astype(np.float32) + (1 - alpha[..., None]) * out
    return np.clip(out, 0, 255).astype(np.uint8)


def dissolve_rgba(wa, wb, t, eps=0.05):
    """Cross-dissolve two RGBA layers (alpha = person mask): alpha = (1-t) a_A + t a_B, colour alpha-weighted, so
    where only one subject is present its colour is used unmixed."""
    A, B = wa.astype(np.float32) / 255, wb.astype(np.float32) / 255
    aa, ab = (1 - t) * A[..., 3:], t * B[..., 3:]
    plain = (1 - t) * A[..., :3] + t * B[..., :3]
    rgb = (aa * A[..., :3] + ab * B[..., :3] + eps * plain) / (aa + ab + eps)
    return np.clip(np.dstack([rgb, aa + ab]) * 255, 0, 255).astype(np.uint8)


def mls_morph_pair(fa, fb, la, lb, t, step, ramp=1.0, layers_a=(), layers_b=()):
    """One morph frame: both frames warped onto the in-between lines (1-g) la + g lb, then dissolved with t.
    Returns (morph, warp_a, warp_b, target lines)."""
    g = geometry_weight(t, ramp)
    lt = (1 - g) * la + g * lb
    warp_a = warp_layered(fa, la, lt, list(layers_a), step)
    warp_b = warp_layered(fb, lb, lt, list(layers_b), step)
    if fa.shape[2] == 4:
        return dissolve_rgba(warp_a, warp_b, t), warp_a, warp_b, lt
    return cv2.addWeighted(warp_a, 1 - t, warp_b, t, 0.0), warp_a, warp_b, lt
