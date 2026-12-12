"""Pipeline step 2 for N videos: find a chain that goes through every video once; write chain.json.

    python chain_matching.py video/a.mp4 video/b.mp4 video/c.mp4 [--fixed-order] [--min-segment 2]

The chain plays the first video from its start. At each cut it morphs into the next video, which plays on from the
matched frame until the next cut. The last video plays to its end. Each cut is a sequence fit as in
pose_matching.py, with the same distance and the same num_frame_seq. The chain minimizes the sum of the cut
distances, subject to:
  - time only moves forward in each video. A video is left at least min_segment_sec after the blend that entered it
    ends (for the first video, after its start). The last video also plays at least that long after its blend;
  - every blend fits inside both of its videos.
With --fixed-order, the videos are visited in the order given. Otherwise the order is optimized as well, by exact
dynamic programming over subsets (up to 12 videos; on the GPU when there is one). The result goes to outputs/chain__<v1>__<v2>__.../chain.json,
which chain_morph.py renders.
"""
import argparse
import itertools
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from pose_matching import MatchConfig, _num, distance_matrices, sequence_scores, write_matches
from video_pose import PoseConfig, mirror_pose, run_pose

MAX_SEARCH = 12         # videos; above this use --fixed-order (the search is 2^N * N^2 transitions; 10 short clips take ~5 s)


@dataclass
class ChainConfig:
    min_segment_sec: float = 2.0    # plain playback of each video between its blends (or start / end)
    fixed_order: bool = False       # keep the videos in the order given
    overlap: int = None             # blend length in processed frames; None = num_frame_seq + 2, as mls_morph uses


def short_name(stem, n=20):
    """ASCII-only, at most n characters: for folder names (Windows paths are limited to 260 characters) and for
    on-frame labels (OpenCV cannot draw emoji or other non-ASCII text)."""
    s = re.sub(r"[^\w\-]+", "_", stem.encode("ascii", "ignore").decode()).strip("_")
    return s[:n].rstrip("_") or "video"


def chain_output_dir(paths, root="outputs", name=None):
    """outputs/<name>, by default chain__<stem 1>__<stem 2>__... in the order given (each stem shortened with
    short_name if the whole name would be over 80 characters), created if needed."""
    if name is None:
        stems = [Path(p).stem for p in paths]
        name = "chain__" + "__".join(stems)
        if len(name) > 80:
            name = "chain__" + "__".join(short_name(s) for s in stems)
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def pair_sequence_scores(videos, poses, cfg: MatchConfig):
    """{(u, v, rel): S} for u < v: S[i, j] = sequence distance from processed frame i of video u to frame j of video
    v (float32), with v flipped left-right relative to u when rel = 1 (only rel = 0 without cfg.allow_mirror). The
    other direction is S.T, because every distance term is symmetric, and flipping both videos changes nothing."""
    S = {}
    for u, v in itertools.combinations(range(len(videos)), 2):
        for rel in ((0, 1) if cfg.allow_mirror else (0,)):
            pv = mirror_pose(poses[v], videos[v].width) if rel else poses[v]
            M = distance_matrices(videos[u], poses[u], videos[v], pv, cfg)
            S[u, v, rel] = sequence_scores(M["D"], cfg.num_frame_seq).astype(np.float32)
            del M
        print(f"  scored {videos[u].path.name} x {videos[v].path.name}")
    return S


def _min_plus(r, S, budget=2 ** 24):
    """out[j] = min_i r[i] + S[i, j] and its argmin i (-1 where no finite value), in column blocks. S is a numpy
    array or a torch tensor (then computed on its device)."""
    if isinstance(S, torch.Tensor):
        return _min_plus_torch(r, S, 4 * budget)
    out = np.full(S.shape[1], np.inf, dtype=np.float32)
    arg = np.full(S.shape[1], -1, dtype=np.int32)
    rows = np.flatnonzero(np.isfinite(r))
    if len(rows) == 0:
        return out, arg
    rr = r[rows].astype(np.float32)[:, None]
    step = max(1, budget // len(rows))
    for c0 in range(0, S.shape[1], step):
        blk = S[rows, c0:c0 + step] + rr
        k = np.argmin(blk, axis=0)
        out[c0:c0 + step] = blk[k, np.arange(blk.shape[1])]
        arg[c0:c0 + step] = rows[k]
    arg[~np.isfinite(out)] = -1
    return out, arg


def _ready(E, gap):
    """R[i] = min_{j <= i - gap} E[j] (the best way to be in this video and free to leave at i), with the argmin j."""
    n = len(E)
    R = np.full(n, np.inf, dtype=np.float32)
    arg = np.full(n, -1, dtype=np.int32)
    m = n - gap
    if m > 0:
        pm = np.minimum.accumulate(E[:m])
        am = np.maximum.accumulate(np.where(E[:m] == pm, np.arange(m), 0))
        R[gap:], arg[gap:] = pm, am
    return R, arg



def _min_plus_torch(r, S, budget):
    out = np.full(S.shape[1], np.inf, dtype=np.float32)
    arg = np.full(S.shape[1], -1, dtype=np.int32)
    rows_np = np.flatnonzero(np.isfinite(r))
    if len(rows_np) == 0:
        return out, arg
    rows = torch.from_numpy(rows_np).to(S.device)
    rr = torch.from_numpy(np.ascontiguousarray(r[rows_np], dtype=np.float32)).to(S.device)[:, None]
    step = max(1, budget // len(rows_np))
    vals, args = [], []
    for c0 in range(0, S.shape[1], step):
        v, k = (S[rows, c0:c0 + step] + rr).min(0)
        vals.append(v)
        args.append(rows[k])
    out = torch.cat(vals).cpu().numpy()
    arg = torch.cat(args).cpu().numpy().astype(np.int32)
    arg[~np.isfinite(out)] = -1
    return out, arg

class _Chain:
    """Dynamic programming over (videos visited, current video and its orientation, frame the current video was
    entered at). Orientation 1 = the video plays flipped left-right; a cut's distance depends on whether its two
    videos have the same orientation."""

    def __init__(self, videos, poses, S, ccfg: ChainConfig, overlap, stride, mirror):
        # the search is almost all min-plus products. For long videos the GPU is ~60x faster (11 skating programs at
        # stride 2: ~20 min instead of ~20 h); for short clips its per-call overhead makes it slower than numpy.
        if torch.cuda.is_available() and np.mean([m.size for m in S.values()]) > 4e6:
            S = {k: torch.from_numpy(v).cuda() for k, v in S.items()}
        self.S, self.n = S, len(videos)
        self.orients = (0, 1) if mirror else (0,)
        n_blend = (overlap - 1) * stride + 1
        self.N, self.fit, self.gap, self.first_gap = [], [], [], []
        for v, p in zip(videos, poses):
            ids = p["frame_ids"]
            dwell = int(math.ceil(ccfg.min_segment_sec * v.fps))
            self.N.append(len(ids))
            self.fit.append(int(np.sum(ids + n_blend <= v.frame_count)))      # blend starts that fit in the video
            self.gap.append(int(math.ceil((n_blend + dwell) / stride)))        # entry -> earliest exit
            self.first_gap.append(int(math.ceil(dwell / stride)))              # start -> earliest exit

    def pair(self, u, v, rel):
        return self.S[u, v, rel] if u < v else self.S[v, u, rel].T

    def start(self, v):
        """The chain starts at the beginning of video v."""
        R = np.full(self.N[v], np.inf, dtype=np.float32)
        R[self.first_gap[v]:] = 0.0
        return dict(E=None, R=R, argR=np.zeros(self.N[v], dtype=np.int32))

    def extend(self, prevs, v, ov):
        """Enter video v, in orientation ov, from the best of prevs {(u, orientation of u): state}."""
        E = np.full(self.N[v], np.inf, dtype=np.float32)
        arg_node = np.full(self.N[v], -1, dtype=np.int16)               # 2 * u + orientation of u
        arg_i = np.full(self.N[v], -1, dtype=np.int32)
        for (u, ou), st in prevs.items():
            Suv = self.pair(u, v, ou ^ ov)
            rows, cols = min(Suv.shape[0], self.fit[u]), min(Suv.shape[1], self.fit[v])
            e, ai = _min_plus(st["R"][:rows], Suv[:rows, :cols])
            better = e < E[:cols]
            E[:cols][better], arg_node[:cols][better], arg_i[:cols][better] = e[better], 2 * u + ou, ai[better]
        R, argR = _ready(E, self.gap[v])
        return dict(E=E, arg_node=arg_node, arg_i=arg_i, R=R, argR=argR)

    def finish(self, st, v):
        """Best entry into the last video, which must still play min_segment after its blend: (cost, entry)."""
        last = max(0, self.N[v] - self.gap[v] + 1)
        E = st["E"][:last]
        if len(E) == 0 or not np.isfinite(E).any():
            return np.inf, -1
        j = int(np.argmin(E))
        return float(E[j]), j


def _backtrack(state_of, key, j):
    """Cuts [(u, ou, i, v, ov, j)] in order, walking back from the final state (key, entered at j).
    state_of(key) -> (state, video, orientation, prev), where prev(u, ou) is the key of the state the chain came
    from (in video u, orientation ou), or None for the state the chain starts in."""
    cuts = []
    while True:
        st, v, ov, prev = state_of(key)
        if prev is None:
            return cuts[::-1]
        u, ou = divmod(int(st["arg_node"][j]), 2)
        i = int(st["arg_i"][j])
        cuts.append((u, ou, i, v, ov, j))
        key = prev(u, ou)
        j = int(state_of(key)[0]["argR"][i])


def solve_chain(videos, poses, S, ccfg: ChainConfig, overlap, stride, mirror=False):
    """Best chain: (total distance, [(u, ou, i, v, ov, j)] cuts in order: u's processed frame i -> v's frame j, with
    ou / ov the videos' orientations (1 = flipped left-right). The first video is never flipped: flipping every
    video gives the same distances."""
    ch, n = _Chain(videos, poses, S, ccfg, overlap, stride, mirror), len(videos)
    no_chain = "No chain fits: the videos are too short for the blends and min_segment_sec."
    if ccfg.fixed_order:
        layers = [{(0, 0): ch.start(0)}]
        for v in range(1, n):
            layers.append({(v, o): ch.extend(layers[-1], v, o) for o in ch.orients})
        cost, j, o = min(((*ch.finish(st, n - 1), o) for (_, o), st in layers[-1].items()), key=lambda x: x[0])
        if not np.isfinite(cost):
            raise RuntimeError(no_chain)
        state_of = lambda k: (layers[k[0]][k[1], k[2]], k[1], k[2],
                              None if k[0] == 0 else (lambda u, ou: (k[0] - 1, u, ou)))
        return cost, _backtrack(state_of, (n - 1, n - 1, o), j)

    if n > MAX_SEARCH:
        raise ValueError(f"Searching the order is limited to {MAX_SEARCH} videos; use --fixed-order.")
    full = (1 << n) - 1
    states = {(1 << v, v, 0): ch.start(v) for v in range(n)}
    for size in range(2, n + 1):
        for members in itertools.combinations(range(n), size):
            mask = sum(1 << m for m in members)
            for v in members:
                rest = mask ^ (1 << v)
                prevs = {(u, ou): states[rest, u, ou] for u in members if u != v for ou in ch.orients
                         if (rest, u, ou) in states}
                for ov in ch.orients:
                    states[mask, v, ov] = ch.extend(prevs, v, ov)
        if size >= 3:                                   # E of the previous size is no longer needed
            for key, st in states.items():
                if bin(key[0]).count("1") == size - 1:
                    st["E"] = None
    cost, j, v, o = min(((*ch.finish(states[full, v, o], v), v, o) for v in range(n) for o in ch.orients),
                        key=lambda x: x[0])
    if not np.isfinite(cost):
        raise RuntimeError(no_chain)
    state_of = lambda k: (states[k], k[1], k[2],
                          None if k[0] == 1 << k[1] else (lambda u, ou: (k[0] ^ (1 << k[1]), u, ou)))
    return cost, _backtrack(state_of, (full, v, o), j)


def _cut_terms(videos, poses, u, ou, i, v, ov, j, cfg: MatchConfig):
    """Pose and position distance of one cut (means over its sequence), with the videos in their orientations."""
    L = cfg.num_frame_seq
    part = lambda w, o, a: (lambda p: dict(keypoints=p["keypoints"][a:a + L], scores=p["scores"][a:a + L]))(
        mirror_pose(poses[w], videos[w].width) if o else poses[w])
    M = distance_matrices(videos[u], part(u, ou, i), videos[v], part(v, ov, j), cfg)
    return _num(np.mean(np.diag(M["D_pose"]))), _num(np.mean(np.diag(M["D_pos"])))


def match_chain(videos, poses, cfg: MatchConfig = None, ccfg: ChainConfig = None, pose_cfg: PoseConfig = None):
    """The chain.json dict for the best chain through all the videos."""
    cfg, ccfg, pose_cfg = cfg or MatchConfig(), ccfg or ChainConfig(), pose_cfg or PoseConfig()
    overlap = ccfg.overlap or cfg.num_frame_seq + 2
    S = pair_sequence_scores(videos, poses, cfg)
    cost, cuts = solve_chain(videos, poses, S, ccfg, overlap, pose_cfg.frame_stride, cfg.allow_mirror)
    L = cfg.num_frame_seq
    path = lambda v: Path(videos[v].path).as_posix()
    at = lambda v, i: dict(frame=int(poses[v]["frame_ids"][i]), time=round(float(poses[v]["frame_ids"][i]) / videos[v].fps, 4))
    order = [(cuts[0][0], cuts[0][1])] + [(c[3], c[4]) for c in cuts]
    cut_list = []
    for k, (u, ou, i, v, ov, j) in enumerate(cuts, 1):
        pose_d, pos_d = _cut_terms(videos, poses, u, ou, i, v, ov, j, cfg)
        d = S[u, v, ou ^ ov][i, j] if u < v else S[v, u, ou ^ ov][j, i]
        cut_list.append(dict(index=k, video_a=path(u), video_b=path(v), start_a=at(u, i), end_a=at(u, i + L - 1),
                             start_b=at(v, j), end_b=at(v, j + L - 1), num_frames=L, mirror_a=bool(ou),
                             mirror_b=bool(ov), distance=_num(d), pose_distance=pose_d, position_distance=pos_d))
    return dict(
        input_videos=[Path(v.path).as_posix() for v in videos],
        videos=[path(v) for v, _ in order],
        mirrored={path(v): bool(o) for v, o in order},   # played flipped left-right
        fps={path(v): videos[v].fps for v, _ in order},
        settings=dict(model_size=pose_cfg.model_size, frame_stride=pose_cfg.frame_stride, overlap=overlap,
                      **asdict(cfg), **{k: v for k, v in asdict(ccfg).items() if k != "overlap"}),
        distance="pose + position_weight * position" + (" + velocity_weight * velocity" if cfg.use_velocity else ""),
        total_distance=_num(cost),
        cuts=cut_list,
    )


def print_chain(chain):
    m = chain.get("mirrored", {})
    print("Chain:", " -> ".join(Path(v).stem + (" (mirrored)" if m.get(v) else "") for v in chain["videos"]),
          f"| total distance {chain['total_distance']}")
    for c in chain["cuts"]:
        print(f"  {c['index']}. {Path(c['video_a']).stem} {c['start_a']['time']:7.2f}s (frame {c['start_a']['frame']})"
              f"  ->  {Path(c['video_b']).stem} {c['start_b']['time']:7.2f}s (frame {c['start_b']['frame']})"
              f"   d = {c['distance']} (pose {c['pose_distance']}, position {c['position_distance']})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--fixed-order", action="store_true", help="visit the videos in the order given")
    ap.add_argument("--min-segment", type=float, default=ChainConfig.min_segment_sec,
                    help="seconds of plain playback of each video between its blends")
    ap.add_argument("--model-size", default=PoseConfig.model_size)
    ap.add_argument("--stride", type=int, default=PoseConfig.frame_stride)
    ap.add_argument("--seq", type=int, default=MatchConfig.num_frame_seq, help="sequence length (processed frames)")
    ap.add_argument("--position-weight", type=float, default=MatchConfig.position_weight)
    ap.add_argument("--scale-weight", type=float, default=MatchConfig.scale_weight)
    ap.add_argument("--velocity", action="store_true", help="add the velocity term")
    ap.add_argument("--no-mirror", action="store_true", help="do not try videos flipped left-right")
    ap.add_argument("--blend-sec", type=float, default=None,
                    help="length of each morph in seconds of the first video (default: --seq + 2 processed frames)")
    ap.add_argument("--name", default=None, help="output folder name under outputs/ (default chain__<v1>__<v2>__...)")
    ap.add_argument("--out", default=None, help="chain.json path (default outputs/<name>/chain.json)")
    args = ap.parse_args(argv)
    if len(args.videos) < 2:
        ap.error("give at least two videos")
    pose_cfg = PoseConfig(model_size=args.model_size, frame_stride=args.stride)
    loaded = run_pose(args.videos, pose_cfg)
    cfg = MatchConfig(num_frame_seq=args.seq, position_weight=args.position_weight, scale_weight=args.scale_weight,
                      use_velocity=args.velocity, allow_mirror=not args.no_mirror)
    overlap = (None if args.blend_sec is None
               else max(2, int(round(args.blend_sec * loaded[0][0].fps / pose_cfg.frame_stride)) + 1))
    ccfg = ChainConfig(min_segment_sec=args.min_segment, fixed_order=args.fixed_order, overlap=overlap)
    chain = match_chain([v for v, _ in loaded], [p for _, p in loaded], cfg, ccfg, pose_cfg)
    out = Path(args.out) if args.out else chain_output_dir(args.videos, name=args.name) / "chain.json"
    write_matches(chain, out)
    print_chain(chain)
    print("Wrote", out)


if __name__ == "__main__":
    main()
