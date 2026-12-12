"""Frame and sequence distances between two pose sequences (used by the chain search in chain.py).

Distance between processed frame i of A and frame j of B:
    pose      RMS distance of the body keypoints confident in both frames, each pose normalized to translation
              (hip midpoint as origin) and scale (torso length or keypoint-box height)
  + w_pos *   position: |hip midpoint A - hip midpoint B| in frame fractions + w_scale * |log(size A / size B)|
 (+ w_vel *   velocity: the same RMS distance on pose velocities, optional)
A sequence distance averages the frame distance along a same-speed diagonal of num_frame_seq frames.
"""
import warnings
from dataclasses import dataclass

import numpy as np

from ..sapiens.keypoints import GOLIATH_BODY, MATCH_IDS


@dataclass
class MatchConfig:
    conf_threshold: float = 0.3       # keypoints below this confidence are ignored
    scale_mode: str = "torso"         # "torso" (mid-shoulder to mid-hip) or "bbox_height" (height of confident keypoints)
    min_common_keypoints: int = 8     # frame pairs sharing fewer confident keypoints get infinite distance
    use_velocity: bool = False        # add a motion term
    velocity_weight: float = 0.5
    velocity_half_window: int = 2     # velocity = (pose[t+w] - pose[t-w]) over 2w processed frames
    position_weight: float = 0.5      # weight of the in-frame position term (0 = pose only)
    scale_weight: float = 0.5         # inside the position term: weight of |log(subject size ratio)|
    num_frame_seq: int = 10           # sequence length in processed frames
    allow_mirror: bool = True         # also try videos flipped left-right (chain.json then says "mirrored")


# ---------------- distances ----------------
def normalize_poses(kps, scores, cfg: MatchConfig):
    """Normalized keypoints (N, K, 2), validity mask (N, K) and frame validity (N,) for the matching subset."""
    P = kps[:, MATCH_IDS, :].astype(np.float64)
    S = scores[:, MATCH_IDS]
    mask = S >= cfg.conf_threshold
    lh, rh = GOLIATH_BODY["left_hip"], GOLIATH_BODY["right_hip"]
    ls, rs = GOLIATH_BODY["left_shoulder"], GOLIATH_BODY["right_shoulder"]
    hip_ok = (scores[:, lh] >= cfg.conf_threshold) & (scores[:, rh] >= cfg.conf_threshold)
    sh_ok = (scores[:, ls] >= cfg.conf_threshold) & (scores[:, rs] >= cfg.conf_threshold)
    root = kps[:, [lh, rh], :].astype(np.float64).mean(axis=1)
    if cfg.scale_mode == "torso":
        scale = np.linalg.norm(kps[:, [ls, rs], :].astype(np.float64).mean(axis=1) - root, axis=1)
        ok = hip_ok & sh_ok
    elif cfg.scale_mode == "bbox_height":
        ys = np.where(mask, P[..., 1], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            scale = np.nanmax(ys, axis=1) - np.nanmin(ys, axis=1)
        ok = hip_ok & (mask.sum(1) >= 3)
    else:
        raise ValueError("scale_mode must be 'torso' or 'bbox_height'")
    ok &= np.isfinite(scale) & (scale > 1e-6)
    scale = np.where(ok, scale, 1.0)
    Pn = (P - root[:, None, :]) / scale[:, None, None]
    mask = mask & ok[:, None]
    return np.where(mask[..., None], Pn, 0.0), mask, ok


def pose_velocity(Pn, mask, w):
    N = len(Pn)
    idx = np.arange(N)
    a, b = np.clip(idx - w, 0, N - 1), np.clip(idx + w, 0, N - 1)
    V = (Pn[b] - Pn[a]) / np.maximum(b - a, 1)[:, None, None]
    mv = mask[a] & mask[b]
    return np.where(mv[..., None], V, 0.0), mv


def pairwise_rms(PA, MA, PB, MB, min_common):
    """(N, M) RMS of per-keypoint L2 distances over keypoints valid in both frames (vectorized)."""
    A, B = MA.astype(np.float64), MB.astype(np.float64)
    PA = np.where(MA[..., None], PA, 0.0)
    PB = np.where(MB[..., None], PB, 0.0)
    sqA, sqB = (PA ** 2).sum(-1), (PB ** 2).sum(-1)
    d2 = (A * sqA) @ B.T + A @ (B * sqB).T
    d2 -= 2.0 * sum(PA[..., d] @ PB[..., d].T for d in range(2))
    count = A @ B.T
    out = np.sqrt(np.maximum(d2, 0.0) / np.maximum(count, 1.0))
    out[count < min_common] = np.inf
    return out


def subject_position(kps, scores, width, height, conf):
    """Hip midpoint as a fraction of the frame (N, 2), torso length / frame height (N,), and reliability (N,)."""
    lh, rh = GOLIATH_BODY["left_hip"], GOLIATH_BODY["right_hip"]
    ls, rs = GOLIATH_BODY["left_shoulder"], GOLIATH_BODY["right_shoulder"]
    ok = (scores[:, [lh, rh, ls, rs]] >= conf).all(1)
    hips = kps[:, [lh, rh]].astype(np.float64).mean(1)
    torso = np.linalg.norm(kps[:, [ls, rs]].astype(np.float64).mean(1) - hips, axis=1)
    ok &= torso > 1e-6
    return hips / [width, height], torso / height, ok


def position_distance(pa, sa, oka, pb, sb, okb, scale_weight):
    """(N, M) in-frame position distance; inf where either frame has no reliable hips/shoulders."""
    D = np.linalg.norm(pa[:, None] - pb[None], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        D = D + scale_weight * np.abs(np.log(sa[:, None] / sb[None]))
    D[~(oka[:, None] & okb[None])] = np.inf
    return D


def distance_matrices(video_a, pose_a, video_b, pose_b, cfg: MatchConfig):
    """dict(D total, D_pose, D_pos, ok_a, ok_b) over the processed frames of A (rows) and B (columns)."""
    Pa, Ma, ok_a = normalize_poses(pose_a["keypoints"], pose_a["scores"], cfg)
    Pb, Mb, ok_b = normalize_poses(pose_b["keypoints"], pose_b["scores"], cfg)
    D_pose = pairwise_rms(Pa, Ma, Pb, Mb, cfg.min_common_keypoints)
    D = D_pose
    if cfg.use_velocity:
        Va, MVa = pose_velocity(Pa, Ma, cfg.velocity_half_window)
        Vb, MVb = pose_velocity(Pb, Mb, cfg.velocity_half_window)
        D = D + cfg.velocity_weight * pairwise_rms(Va, MVa, Vb, MVb, cfg.min_common_keypoints)
    pos_a = subject_position(pose_a["keypoints"], pose_a["scores"], video_a.width, video_a.height, cfg.conf_threshold)
    pos_b = subject_position(pose_b["keypoints"], pose_b["scores"], video_b.width, video_b.height, cfg.conf_threshold)
    D_pos = position_distance(*pos_a, *pos_b, cfg.scale_weight)
    if cfg.position_weight > 0:
        D = D + cfg.position_weight * D_pos
    return dict(D=D, D_pose=D_pose, D_pos=D_pos, ok_a=ok_a, ok_b=ok_b)


def sequence_scores(D, L):
    """S[i, j] = mean_k D[i+k, j+k], k = 0..L-1 (same-speed diagonals). inf if any frame pair is inf."""
    Na, Nb = D.shape
    if L < 1 or L > min(Na, Nb):
        raise ValueError(f"num_frame_seq={L} must be between 1 and min(#frames A, #frames B) = {min(Na, Nb)}")
    ra, rb = Na - L + 1, Nb - L + 1
    S = np.zeros((ra, rb))
    for k in range(L):
        S += D[k:k + ra, k:k + rb]
    return S / L


def _num(x):
    return round(float(x), 5) if np.isfinite(x) else None
