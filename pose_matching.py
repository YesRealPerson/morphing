"""Pipeline step 2: find where two videos match in pose AND in-frame position; write a ranked matches.json.

    python pose_matching.py video/IMG_5627.MOV video/IMG_5629.MOV [--seq 10] [--position-weight 0.5]

Distance between frame i of A and frame j of B:
    pose      RMS distance of the body keypoints confident in both frames, each pose normalized to translation
              (hip midpoint as origin) and scale (torso length or keypoint-box height)
  + w_pos *   position: |hip midpoint A - hip midpoint B| in frame fractions + w_scale * |log(size A / size B)|
 (+ w_vel *   velocity: the same RMS distance on pose velocities, optional)
A sequence fit averages the distance along a same-speed diagonal of num_frame_seq frames. The best fits (with
non-maximum suppression) go to outputs/<A>__<B>/matches.json, which step 3 (mls_morph.py) reads.
"""
import argparse
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from video_io import pair_output_dir
from video_pose import GOLIATH_BODY, MATCH_IDS, PoseConfig, mirror_pose, run_pose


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
    edge_margin: int = 1              # keep fits >= this many frames from either end of a video
    top_k: int = 20                   # fits written to matches.json
    allow_mirror: bool = True         # also try B flipped left-right; a fit then says mirror_b and step 3 flips B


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


def oriented_matrices(video_a, pose_a, video_b, pose_b, cfg: MatchConfig):
    """distance_matrices plus their sequence scores S, S_pose, S_pos, where with cfg.allow_mirror every entry is the
    better of B as is and B flipped left-right. mirror_D / mirror_S mark the entries where the flipped B won. A
    sequence keeps one orientation throughout (S is the min of the two orientations' sequence scores)."""
    out = None
    for mirror in ([False, True] if cfg.allow_mirror else [False]):
        M = distance_matrices(video_a, pose_a, video_b, mirror_pose(pose_b, video_b.width) if mirror else pose_b, cfg)
        for k in ("D", "D_pose", "D_pos"):
            M["S" + k[1:]] = sequence_scores(M[k], cfg.num_frame_seq)
        if out is None:
            out = M
            out["mirror_D"], out["mirror_S"] = np.zeros(M["D"].shape, bool), np.zeros(M["S"].shape, bool)
            continue
        for fam, mask in (("D", "mirror_D"), ("S", "mirror_S")):
            better = M[fam] < out[fam]
            out[mask] = better
            for k in (fam, fam + "_pose", fam + "_pos"):
                out[k] = np.where(better, M[k], out[k])
        del M
    return out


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


def find_top_matches(D, k, edge_margin, suppress=5):
    """Up to k (row, col, distance), best first, at least edge_margin from the ends; a (2*suppress+1)
    neighbourhood around each pick is blanked so the picks are distinct."""
    D_search = np.where(np.isfinite(D), D, np.inf)
    if edge_margin > 0:
        D_search[:edge_margin, :] = np.inf; D_search[-edge_margin:, :] = np.inf
        D_search[:, :edge_margin] = np.inf; D_search[:, -edge_margin:] = np.inf
    if not np.isfinite(D_search).any():
        raise RuntimeError("No valid frame pairs. Check the pose detection or lower conf_threshold.")
    picks = []
    for _ in range(k):
        if not np.isfinite(D_search).any():
            break
        i, j = np.unravel_index(np.argmin(D_search), D_search.shape)
        picks.append((int(i), int(j), float(D_search[i, j])))
        D_search[max(0, i - suppress): i + suppress + 1, max(0, j - suppress): j + suppress + 1] = np.inf
    return picks


# ---------------- step 2 ----------------
def _num(x):
    return round(float(x), 5) if np.isfinite(x) else None


def match_videos(video_a, pose_a, video_b, pose_b, cfg: MatchConfig = None, pose_cfg: PoseConfig = None):
    """Ranked sequence and frame fits (the matches.json dict), and dict(S = sequence distances as float32, ok_a,
    ok_b) for plotting. The full frame-distance matrices are freed (they are N_A x N_B float64, ~0.3 GB each for
    two 4-minute videos)."""
    cfg = cfg or MatchConfig()
    pose_cfg = pose_cfg or PoseConfig()
    M = oriented_matrices(video_a, pose_a, video_b, pose_b, cfg)
    ids_a, ids_b = pose_a["frame_ids"], pose_b["frame_ids"]
    at = lambda ids, vid, i: dict(frame=int(ids[i]), time=round(float(ids[i]) / vid.fps, 4))
    L = cfg.num_frame_seq
    S, S_pose, S_pos = M["S"], M["S_pose"], M["S_pos"]
    seq_fits = find_top_matches(S, cfg.top_k, cfg.edge_margin, suppress=max(5, L))
    frame_fits = find_top_matches(M["D"], cfg.top_k, cfg.edge_margin)
    matches = dict(
        video_a=Path(video_a.path).as_posix(), video_b=Path(video_b.path).as_posix(),
        fps_a=video_a.fps, fps_b=video_b.fps,
        settings=dict(model_size=pose_cfg.model_size, frame_stride=pose_cfg.frame_stride, **asdict(cfg)),
        distance="pose + position_weight * position" + (" + velocity_weight * velocity" if cfg.use_velocity else ""),
        # best runs of num_frame_seq consecutive frames, best first; distances are means over the run
        sequence_matches=[dict(rank=r, start_a=at(ids_a, video_a, i), end_a=at(ids_a, video_a, i + L - 1),
                               start_b=at(ids_b, video_b, j), end_b=at(ids_b, video_b, j + L - 1), num_frames=L,
                               distance=_num(d), pose_distance=_num(S_pose[i, j]), position_distance=_num(S_pos[i, j]),
                               mirror_b=bool(M["mirror_S"][i, j]))
                          for r, (i, j, d) in enumerate(seq_fits, 1)],
        # best single frame pairs, best first
        frame_matches=[dict(rank=r, a=at(ids_a, video_a, i), b=at(ids_b, video_b, j), distance=_num(d),
                            pose_distance=_num(M["D_pose"][i, j]), position_distance=_num(M["D_pos"][i, j]),
                            mirror_b=bool(M["mirror_D"][i, j]))
                       for r, (i, j, d) in enumerate(frame_fits, 1)],
    )
    return matches, dict(S=S.astype(np.float32), ok_a=M["ok_a"], ok_b=M["ok_b"])


def write_matches(matches, path):
    Path(path).write_text(json.dumps(matches, indent=1))
    return path


def print_fits(matches, n=5):
    for f in matches["sequence_matches"][:n]:
        print(f"  {f['rank']}. A {f['start_a']['time']:7.2f}s (frame {f['start_a']['frame']})  <->  "
              f"B {f['start_b']['time']:7.2f}s (frame {f['start_b']['frame']}){' mirrored' if f.get('mirror_b') else ''}"
              f"   d = {f['distance']} (pose {f['pose_distance']}, position {f['position_distance']})")


def plot_distance_heatmap(D, picks, t_a, t_b, title, cbar_label="distance",
                          xlabel="Video A time (s)", ylabel="Video B time (s)"):
    """Heatmap of D (rows = A, columns = B) with the picks marked (best = star)."""
    import matplotlib.pyplot as plt
    Dp = np.where(np.isfinite(D), D, np.nan)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(Dp.T, origin="lower", aspect="auto", cmap="viridis_r", extent=[t_a[0], t_a[-1], t_b[0], t_b[-1]],
                   vmax=np.nanpercentile(Dp, 95))
    for n, (i, j) in enumerate(picks):
        ax.plot(t_a[i], t_b[j], marker="*" if n == 0 else "o", color="red", markersize=14 if n == 0 else 6,
                markeredgecolor="white")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    fig.colorbar(im, label=cbar_label)
    fig.tight_layout()
    return fig


def plot_sequence_heatmap(matches, mats, pose_a, pose_b, n_marks=5):
    """Sequence-distance heatmap with the top fits marked."""
    S = mats["S"]
    ids_a, ids_b = pose_a["frame_ids"], pose_b["frame_ids"]
    row = {int(f): i for i, f in enumerate(ids_a)}
    col = {int(f): j for j, f in enumerate(ids_b)}
    picks = [(row[f["start_a"]["frame"]], col[f["start_b"]["frame"]]) for f in matches["sequence_matches"][:n_marks]]
    L = matches["settings"]["num_frame_seq"]
    return plot_distance_heatmap(S, picks, ids_a[:S.shape[0]] / matches["fps_a"], ids_b[:S.shape[1]] / matches["fps_b"],
                                 f"Sequence distance, {L} frames (bright = more similar)", "mean distance over the sequence",
                                 "Video A sequence start (s)", "Video B sequence start (s)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_a"); ap.add_argument("video_b")
    ap.add_argument("--model-size", default=PoseConfig.model_size)
    ap.add_argument("--stride", type=int, default=PoseConfig.frame_stride)
    ap.add_argument("--seq", type=int, default=MatchConfig.num_frame_seq, help="sequence length (processed frames)")
    ap.add_argument("--position-weight", type=float, default=MatchConfig.position_weight)
    ap.add_argument("--scale-weight", type=float, default=MatchConfig.scale_weight)
    ap.add_argument("--velocity", action="store_true", help="add the velocity term")
    ap.add_argument("--no-mirror", action="store_true", help="do not try B flipped left-right")
    ap.add_argument("--top-k", type=int, default=MatchConfig.top_k)
    ap.add_argument("--out", default=None, help="matches.json path (default outputs/<A>__<B>/matches.json)")
    args = ap.parse_args(argv)
    pose_cfg = PoseConfig(model_size=args.model_size, frame_stride=args.stride)
    (va, pa), (vb, pb) = run_pose([args.video_a, args.video_b], pose_cfg)
    cfg = MatchConfig(num_frame_seq=args.seq, position_weight=args.position_weight, scale_weight=args.scale_weight,
                      use_velocity=args.velocity, top_k=args.top_k, allow_mirror=not args.no_mirror)
    matches, _ = match_videos(va, pa, vb, pb, cfg, pose_cfg)
    out = Path(args.out) if args.out else pair_output_dir(args.video_a, args.video_b) / "matches.json"
    write_matches(matches, out)
    print_fits(matches)
    print(f"Wrote {len(matches['sequence_matches'])} sequence fits to {out}")


if __name__ == "__main__":
    main()
