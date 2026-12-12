# utils/match — step 2: the chain of cuts

Finds where each video should morph into the next. The result is `chain.json`, which `utils/mls` renders.

| File | Contents |
|---|---|
| [distance.py](distance.py) | `MatchConfig`, the frame distance between two pose sequences, and sequence scores. |
| [chain.py](chain.py) | `ChainConfig`, `match_chain` (the best order, orientations and cuts), `print_chain`, `write_chain`. |

```python
from utils.match.chain import ChainConfig, match_chain, write_chain
from utils.match.distance import MatchConfig

chain = match_chain(videos, poses, MatchConfig(num_frame_seq=6, allow_mirror=False),
                    ChainConfig(min_segment_sec=0.1, fixed_order=True), pose_cfg)
write_chain(chain, "outputs/my_chain/chain.json")
```

`videos` and `poses` come from `utils.sapiens.pose.run_pose`. Only `width`, `height`, `fps`, `frame_count` and `path` are read from each video.

## Frame and sequence distance (`distance.py`)

`distance_matrices(video_a, pose_a, video_b, pose_b, cfg)` scores every processed frame *i* of A against every frame *j* of B. The distance is the sum of these terms:

- **Pose:** RMS distance over the body keypoints (`MATCH_IDS`) confident in both frames. Each pose is first normalized to the hip midpoint and the torso length (`scale_mode="torso"`) or the keypoint-box height (`"bbox_height"`). A frame pair sharing fewer than `min_common_keypoints` confident keypoints gets an infinite distance.
- **Position:** `position_weight` × (the distance between the hip midpoints, as fractions of the frame, + `scale_weight` × |log of the subject size ratio|). It makes a good fit also need the subject in the same place and at the same size.
- **Velocity** (optional, `use_velocity`): `velocity_weight` × the same RMS distance on pose velocities.

`sequence_scores(D, L)` averages `D` along same-speed diagonals: `S[i, j] = mean_k D[i+k, j+k]` for `k < L = num_frame_seq`. A cut's distance is one entry of `S`.

| `MatchConfig` field | Default | Meaning |
|---|---|---|
| `num_frame_seq` | `10` | Sequence length in processed frames. The blend is 2 frames longer unless `ChainConfig.overlap` says otherwise. |
| `position_weight` | `0.5` | Weight of the position term; `0` matches on pose only. |
| `scale_weight` | `0.5` | Weight of the size term inside the position term. |
| `conf_threshold` | `0.3` | Keypoints below this confidence are ignored. |
| `min_common_keypoints` | `8` | Minimum number of shared confident keypoints for a finite distance. |
| `use_velocity`, `velocity_weight`, `velocity_half_window` | `False`, `0.5`, `2` | The velocity term. |
| `allow_mirror` | `True` | Also try videos flipped left-right. |

## Chain search (`chain.py`)

A chain plays every video once. The first video plays from its start, each cut morphs into the next video at a matched frame, and the last video plays to its end. `match_chain` minimizes the sum of the cut distances, subject to:

- time only moves forward within each video;
- each video plays for at least `min_segment_sec` after the blend that entered it (the first video, after its start) before it is left, and the last video plays at least that long after its blend;
- every blend fits inside both of its videos.

The search is exact dynamic programming:

- **With `fixed_order`:** the videos are visited in the order given, with no limit on their number.
- **Otherwise:** the search runs over subsets of videos (at most `MAX_SEARCH = 12`). Each state is (videos visited, current video, its orientation, frame it was entered at). Transitions are min-plus products of the sequence-score matrices; these run on the GPU when the matrices are large, since for short clips numpy is faster.
- **With mirroring:** each video also plays flipped or not for its whole time in the chain. The first video is never flipped, because flipping every video gives the same distances.

| `ChainConfig` field | Default | Meaning |
|---|---|---|
| `min_segment_sec` | `2.0` | Plain playback of each video between its blends. Lower it if no chain fits. |
| `fixed_order` | `False` | Keep the videos in the order given. |
| `overlap` | `None` | Blend length in processed frames; `None` = `num_frame_seq + 2`. |

## `chain.json`

```json
{
  "input_videos": ["video/a.mp4", "..."],
  "videos": ["video/c.mp4", "video/a.mp4", "..."],
  "mirrored": {"video/a.mp4": false, "...": "..."},
  "fps": {"video/a.mp4": 25.0},
  "settings": {"model_size": "0.3b", "frame_stride": 1, "overlap": 8, "num_frame_seq": 6, "...": "..."},
  "total_distance": 3.13373,
  "cuts": [{"index": 1, "video_a": "...", "video_b": "...",
            "start_a": {"frame": 65, "time": 2.6}, "end_a": {"...": "..."},
            "start_b": {"frame": 64, "time": 2.56}, "end_b": {"...": "..."},
            "num_frames": 6, "mirror_a": false, "mirror_b": false,
            "distance": 0.27163, "pose_distance": 0.22625, "position_distance": 0.09076}]
}
```

`videos` is the chain order. Each cut morphs `video_a` from frame `start_a` into `video_b` from `start_b`, over `settings.overlap` processed frames. The file can be edited by hand before rendering, for example to splice in cuts from other searches or to add `"swap_arms": true` to a cut. The renderer only reads `videos`, `mirrored`, `settings` (`model_size`, `frame_stride`, `overlap`) and each cut's `video_a`/`video_b`/`start_a`/`start_b`/`swap_arms`.
