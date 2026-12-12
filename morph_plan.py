"""Morph settings, the video pair, transition plans, subject crops and the layered MLS warp (used by mls_morph.py)."""
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from bn_lines import beier_neely_lines
from delaunay_warp import delaunay_points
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
    dissolve_window: float = 0.75         # colours switch A -> B over this fraction of the blend, centred, on a
                                          # smoothstep (1 = linear over the whole blend). The shape still moves over
                                          # the whole blend; a shorter window shows a double image for fewer frames
    dissolve_bands: int = 4               # > 1: Laplacian pyramid levels; the finest switches over dissolve_window,
                                          # coarser ones over longer windows up to the whole blend
    warp: str = "mls"                     # "mls" (rigid line MLS) | "beier-neely" | "delaunay" (triangle mesh)
    mls_step: int = 4                     # MLS grid spacing in px (1 = exact, much slower)
    conf: float = 0.3                     # keypoint confidence for a bone to count as reliable in a frame
    line_fraction: float = 0.8            # bone must be reliable in this fraction of the blend frames of A and B
    kp_smooth: float = 1.5                # temporal smoothing of keypoints: Gaussian sigma in frames, each frame
                                          # weighted by its confidence; frames around the blend are used too (0 = off)
    conf_threshold: float = 0.3           # keypoint confidence used for subject tracks / boxes
    # ---- residual optical-flow alignment (morph_flow.py) ----
    flow_align: bool = True               # after the line warp, align the two frames with RAFT flow before dissolving
    flow_scale: float = 0.5               # flow computed at this fraction of the crop size
    flow_iters: int = 12                  # RAFT refinement iterations
    flow_max_frac: float = 0.1            # flow longer than this x crop height is not trusted
    flow_consistency_px: float = 1.0      # forward-backward tolerance (px) on top of 10% of the flow length
    flow_feather: float = 0.01            # blur (x crop height) of the trust map, so trusted regions fade out
    # ---- line handles from the segmentation ----
    seg_handles: str = "parts+rays"       # "none": skeleton bones only | "outline": silhouette outline handles
                                          # | "rays": bone-profile + head rays | "parts": outline split by body
                                          # part and bone side | "both" (= "outline+rays"); kinds join with "+"
    seg_model_size: str = "1b"            # Sapiens size: "0.3b" | "0.6b" | "1b", or Sapiens2: "v2-0.4b" |
                                          # "v2-0.8b" | "v2-1b" | "v2-5b"
    seg_box_padding: float = 2.5          # segment a box this much larger than the keypoints (the model needs context)
    seg_box: str = "frame"                # "frame": box fitted to each frame's keypoints | "fixed": one box for the whole blend
    seg_smooth_mask: int = 0              # average the person mask over this many frames on each side, moved along the
                                          # optical flow (steadier silhouette; 0 = off)
    seg_fill_below: float = 0.9           # if Sapiens covers less of the body keypoints than this in any frame, fill the
                                          # holes from a Mask R-CNN person mask (0 = never)
    seg_include_legs: bool = False        # "rays": also profile the legs
    seg_head_angles: tuple = tuple(np.linspace(-105, 105, 9))  # "rays": head rays, degrees from neck -> head
    seg_valid_fraction: float = 0.6       # a handle must be found in this fraction of the blend frames of A and B
    seg_max_width_ratio: float = 1.8      # "rays": drop rays whose typical length in A and B differ more than this
    seg_smooth: int = 3                   # temporal smoothing of ray lengths / outline points / fingertips
    outline_spacing: float = 0.15         # outline handle length, fraction of the torso length
    outline_snap: float = 0.25            # an anchor must lie within this x torso length of the outline
    outline_max_arc_ratio: float = 1.8    # drop an outline arc whose length (/ torso) in A and B differ more than this
    use_arm_layers: bool = True           # cut forearm + hand out and warp them separately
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
    edge_clean: int = 0                   # shrink the cut-out by this many px and continue its edge colours outwards, so
                                          # no rim of the old background is pasted with it (0 = off)
    paste_dilate: int = 5                 # grow the pasted subject's alpha by this many px ...
    paste_feather: int = 25               # ... then blur it with this Gaussian sigma (px)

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
    def seg_handle_kinds(self):
        """The set of segmentation handle kinds in seg_handles ("outline", "rays", "parts")."""
        kinds = set(self.seg_handles.replace("both", "outline+rays").split("+")) - {"none", ""}
        unknown = kinds - {"outline", "rays", "parts"}
        if unknown:
            raise ValueError(f"Unknown seg_handles kind(s): {', '.join(sorted(unknown))}")
        return kinds

    @property
    def needs_seg(self):
        return self.full or bool(self.seg_handle_kinds) or self.use_arm_layers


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


def crop_to_frame(pts, idx, which, plan):
    """Inverse of to_output_coords: crop coordinates -> frame pixels."""
    M, _ = _crop_matrix(plan, which, idx)
    return (pts - M[:, 2]) / M[0, 0]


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
def keypoint_track(pose, frames, sigma):
    """Keypoints (F, K, 2) and scores (F, K) at every frame index in `frames` (interpolated across stride gaps).
    Positions are smoothed over time with a Gaussian of `sigma` frames in which each frame counts in proportion to
    its confidence, so a low-confidence glitch barely moves the track. Frames up to 3 sigma before and after
    `frames` are included, so the first and last frames are smoothed like the rest. Scores are not smoothed."""
    ids = pose["frame_ids"]
    kp, sc = pose["keypoints"].astype(np.float64), pose["scores"].astype(np.float64)
    frames = np.asarray(frames)
    pad = int(np.ceil(3 * sigma)) if sigma > 0 else 0
    ext = np.arange(frames[0] - pad, frames[-1] + pad + 1)
    ext = ext[(ext >= ids[0]) & (ext <= ids[-1])] if len(ids) else ext        # only frames the video has
    K = kp.shape[1]
    scores = np.stack([np.interp(frames, ids, sc[:, j]) for j in range(K)], 1)
    if pad == 0 or len(ext) == 0:
        pts = np.stack([np.stack([np.interp(frames, ids, kp[:, j, c]) for c in range(2)], -1) for j in range(K)], 1)
        return pts, scores
    x = np.stack([np.stack([np.interp(ext, ids, kp[:, j, c]) for c in range(2)], -1) for j in range(K)], 1)
    w = np.maximum(np.stack([np.interp(ext, ids, sc[:, j]) for j in range(K)], 1), 1e-3)   # (E, K)
    pts = np.empty((len(frames), K, 2))
    for f, fr in enumerate(frames):
        g = np.exp(-0.5 * ((ext - fr) / sigma) ** 2)[:, None] * w                       # (E, K)
        pts[f] = (g[..., None] * x).sum(0) / g.sum(0)[:, None]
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


WARPS = {"mls": rigid_mls_lines, "beier-neely": beier_neely_lines, "delaunay": delaunay_points}


def warp_layered(img, l_src, lt, layers, step, warp="mls"):
    """Backward-warp `img` from its own lines l_src onto the target lines lt.

    warp: a key of WARPS. layers: [] for one warp of the whole image, or [(line indices, alpha mask (H, W) in [0, 1])] for parts cut
    out and warped separately (arm layers): the body is warped with the remaining lines after the cut-out regions
    are inpainted, and each layer is warped with only its own lines and composited on top."""
    if np.allclose(l_src, lt, atol=1e-3):
        return img                                              # identity warp
    field = WARPS[warp]
    h, w = img.shape[:2]
    if not layers:
        return _remap(img, field(lt, l_src, (h, w), step))
    layer_idx = np.concatenate([sel for sel, _ in layers])
    body_sel = np.setdiff1d(np.arange(len(lt)), layer_idx)
    hole = (np.max([m for _, m in layers], axis=0) > 0.05).astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((5, 5), np.uint8))
    body = cv2.inpaint(np.ascontiguousarray(img[..., :3]), hole, 7, cv2.INPAINT_TELEA)
    if img.shape[2] == 4:                                       # RGBA: inpaint the alpha too
        body = np.dstack([body, cv2.inpaint(np.ascontiguousarray(img[..., 3]), hole, 7, cv2.INPAINT_TELEA)])
    out = _remap(body, field(lt[body_sel], l_src[body_sel], (h, w), step)).astype(np.float32)
    for sel, mask in layers:
        m = field(lt[sel], l_src[sel], (h, w), step)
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


def colour_weight(t, window):
    """Share of B in the colours at blend position t: a smoothstep over `window` (fraction of the blend, centred on
    the middle); window >= 1 is the plain linear dissolve t."""
    if window >= 1:
        return float(t)
    x = float(np.clip((t - 0.5) / max(window, 1e-6) + 0.5, 0.0, 1.0))
    return x * x * (3 - 2 * x)


def _pyramid(img, levels):
    """Laplacian pyramid (finest first, coarsest = the Gaussian residual)."""
    g, out = img, []
    for _ in range(levels - 1):
        down = cv2.pyrDown(g)
        out.append(g - cv2.pyrUp(down, dstsize=(g.shape[1], g.shape[0])))
        g = down
    return out + [g]


def _collapse(pyr):
    img = pyr[-1]
    for lap in reversed(pyr[:-1]):
        img = cv2.pyrUp(img, dstsize=(lap.shape[1], lap.shape[0])) + lap
    return img


def blend_layers(wa, wb, t, window, bands):
    """Dissolve two warped layers (RGB, or RGBA with alpha = person mask). Colours switch from A to B by
    colour_weight; with bands > 1 in a Laplacian pyramid where the finest band switches over `window` and coarser
    bands over longer windows up to the whole blend, so fine texture is doubled for fewer frames while overall
    colour still changes gradually. Alpha (the silhouette) always dissolves linearly with t."""
    if window >= 1 and bands <= 1:                       # the plain dissolve
        if wa.shape[2] == 4:
            return dissolve_rgba(wa, wb, t)
        return cv2.addWeighted(wa, 1 - t, wb, t, 0.0)
    A, B = wa.astype(np.float32) / 255, wb.astype(np.float32) / 255
    rgba = wa.shape[2] == 4
    if rgba:
        # Where only one person is present, both layers take that person's colour, so it shows unmixed. A layer
        # borrows the other's colour only where it has no person itself (alpha < 0.25: soft edges keep their own
        # colour) and the other one does; where neither has the person both keep their own (background) colour.
        own_a, own_b = np.clip(A[..., 3:] * 4, 0, 1), np.clip(B[..., 3:] * 4, 0, 1)
        A0, B0 = A[..., :3], B[..., :3]
        A = own_a * A0 + (1 - own_a) * (own_b * B0 + (1 - own_b) * A0)
        B = own_b * B0 + (1 - own_b) * (own_a * A0 + (1 - own_a) * B0)
    if bands <= 1:
        c = colour_weight(t, window)
        rgb = (1 - c) * A + c * B
    else:
        pa, pb = _pyramid(A, bands), _pyramid(B, bands)
        ws = [colour_weight(t, window + (1 - window) * l / (bands - 1)) for l in range(bands)]
        rgb = _collapse([(1 - w) * x + w * y for x, y, w in zip(pa, pb, ws)])
    if rgba:
        # outside both people (what the feathered paste lets through around the edge) dissolve linearly with t,
        # like the background the subject is pasted onto
        person = np.maximum(own_a, own_b)
        rgb = person * rgb + (1 - person) * ((1 - t) * A + t * B)
        rgb = np.dstack([rgb, (1 - t) * wa[..., 3:].astype(np.float32) / 255 + t * wb[..., 3:].astype(np.float32) / 255])
    return np.clip(rgb * 255, 0, 255).astype(np.uint8)


def mls_morph_pair(fa, fb, la, lb, t, step, ramp=1.0, layers_a=(), layers_b=(), aligner=None, window=1.0, bands=1,
                   warp="mls"):
    """One morph frame: both frames warped onto the in-between lines (1-g) la + g lb, optionally aligned with each
    other by optical flow (aligner: morph_flow.FlowAligner), then dissolved with t (blend_layers: window, bands).
    Returns (morph, warp_a, warp_b, target lines); warp_a / warp_b are the layers that were dissolved."""
    g = geometry_weight(t, ramp)
    lt = (1 - g) * la + g * lb
    warp_a = warp_layered(fa, la, lt, list(layers_a), step, warp)
    warp_b = warp_layered(fb, lb, lt, list(layers_b), step, warp)
    if aligner is not None and 0 < t < 1:
        warp_a, warp_b = aligner.align(warp_a, warp_b, g)
    return blend_layers(warp_a, warp_b, t, window, bands), warp_a, warp_b, lt
