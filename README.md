# Acknowledgement
We implemented the core morphing pipeline steps by hand and used AI to link them together into the comprehensive pipeline and optimize them. 

# Morphing

Feature-based morphing of images and videos of people.

- **Video morph pipeline**: finds the moment where two videos of a person match in pose and in-frame position. It then morphs one into the other with rigid moving-least-squares (MLS) warping on line segments, using pose keypoints from Sapiens.
- **Earlier work, in [old/](old/)**: Beier–Neely image morphing (`old/morph.ipynb`), with feature lines from `old/face_lines.py`; rigid MLS with points and line segments (`old/rigidmlspoint.ipynb`, `old/rigidmlslines.ipynb`, after Schaefer et al. 2006, [resources/mls.pdf](resources/mls.pdf)); and the development notebooks for the video pipeline. See [Earlier work](#earlier-work-old).

## Install

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

The `--extra-index-url` installs the CUDA build of PyTorch; leave it out for CPU-only PyTorch. Model checkpoints download from Hugging Face on first use and are cached after that. A GPU is strongly recommended: pose estimation runs on every frame.

## Video morph pipeline

```
video A, video B
  -> 1. pose      video_pose.py      Sapiens keypoints for every frame (cached in cache/)
  -> 2. matching  pose_matching.py   ranked fits -> outputs/<A>__<B>/matches.json
  -> 3. morph     mls_morph.py       rigid line MLS morph at a fit, or a composite over the top fits
```

### Quick start: notebook

Open [pipeline.ipynb](pipeline.ipynb), set `VIDEO_A_PATH` and `VIDEO_B_PATH` in the first code cell (for example `video/IMG_5627.MOV` and `video/IMG_5629.MOV`), and run all cells. The settings in that cell cover the main options; every other option is a field of the config dataclasses listed below.

### Quick start: command line

```
python video_pose.py   video/IMG_5627.MOV video/IMG_5629.MOV --overlay
python pose_matching.py video/IMG_5627.MOV video/IMG_5629.MOV
python mls_morph.py    video/IMG_5627.MOV video/IMG_5629.MOV --rank 1
python mls_morph.py    video/IMG_5627.MOV video/IMG_5629.MOV --composite 5
```

Each step runs the earlier steps' work it needs. Poses come from the cache when present, so running `pose_matching.py` alone is enough before `mls_morph.py`. Run any script with `--help` for its options.

### Step 1: Pose (`video_pose.py`)

Each frame goes through a Faster R-CNN person detector, which keeps the largest person, and then the Sapiens Goliath pose model (308 keypoints). Decoding, detection and Sapiens run as overlapping stages. Results are cached as `cache/<video>_<hash>_sapiens<size>_s<stride>[_fp16].npz` (fp32 caches have no suffix; a cache of another precision is used if there is none of the configured one, and a stride-k run takes every k-th frame of a finer cache), with the following arrays:

| Array | Contents |
|---|---|
| `frame_ids` | Index of each processed frame. |
| `keypoints` | `(N, 308, 2)`, in frame pixels. |
| `scores` | Keypoint confidence. |
| `found` | Whether a person was detected in that frame. |

The hash covers the file's path, size and modification time, so editing a video invalidates its cache.

Settings are in `PoseConfig`:

| Setting | Default | Meaning |
|---|---|---|
| `model_size` | `"0.3b"` | Sapiens size: `0.3b`, `0.6b` or `1b` (no 2b pose checkpoint is published). On an RTX 4080 SUPER in fp16: 13.3, 7.4 and 5.8 frames/s. |
| `precision` | `"fp16"` | Sapiens weights. `fp16` is about 3.5x faster than `fp32`; 97% of keypoints come out identical, the rest are near-ties between two positions. |
| `batch_size` | `1` | Crops per Sapiens call. Larger batches are no faster, and in fp16 change ~1% of keypoints. |
| `frame_stride` | `1` | Process every Nth frame. `2` halves the time on long videos. |
| `force_recompute` | `False` | Ignore the cache. |

### Step 2: Matching (`pose_matching.py`)

The distance between frame *i* of A and frame *j* of B is the sum of these terms:

- **Pose:** the RMS distance between the body keypoints that are confident in both frames. Each pose is first normalized to the hip midpoint (translation) and the torso length (scale).
- **Position:** `position_weight` × the distance between the two hip midpoints, as fractions of the frame, plus `scale_weight` × |log of the subject size ratio|. This makes a good fit also need the person in about the same place and size in the frame.
- **Velocity** (optional, `use_velocity`): the same RMS distance on pose velocities.

**Mirroring** (`allow_mirror`, on by default; `--no-mirror` turns it off): every distance is also computed with B flipped left-right. The x coordinates are mirrored and left and right keypoints are swapped, so a skater spinning clockwise can match one spinning counter-clockwise. A fit is flipped or not for its whole sequence, and a flipped fit has `"mirror_b": true`. Step 3 then flips B's frames for the whole output, so any text in B (scoreboards, broadcaster logos) reads backwards.

A **sequence fit** is the mean distance over `num_frame_seq` consecutive frames of A and B at the same speed. The best fits, each at least a sequence length apart, are written to `outputs/<A>__<B>/matches.json`:

```json
{
  "video_a": "video/IMG_5627.MOV", "video_b": "video/IMG_5629.MOV", "fps_a": 30.0, "fps_b": 30.0,
  "settings": {"model_size": "0.3b", "frame_stride": 1, "num_frame_seq": 10, "position_weight": 0.5, "...": "..."},
  "sequence_matches": [
    {"rank": 1, "start_a": {"frame": 51, "time": 1.7}, "end_a": {"frame": 60, "time": 2.0},
     "start_b": {"frame": 39, "time": 1.3}, "end_b": {"frame": 48, "time": 1.6}, "num_frames": 10,
     "distance": 0.1797, "pose_distance": 0.11686, "position_distance": 0.12568, "mirror_b": false}
  ],
  "frame_matches": [{"rank": 1, "a": {"frame": 58, "time": 1.9333}, "b": {"frame": 46, "time": 1.5333},
                     "distance": 0.15062, "pose_distance": 0.09176, "position_distance": 0.11772}]
}
```

### Step 3: Morph (`mls_morph.py`)

The morph blends A's frames `a0 … a0+n-1` into B's frames `b0 … b0+n-1`, where `n` is the matched sequence plus 2 frames. Each blend frame *k* has a dissolve weight `t = k/(n-1)` and goes through these steps:

1. **Line handles:** the skeleton bones from the keypoints in A and in B. With `seg_handles` set, segmentation handles are added too (see below).
2. **Warp:** both frames are warped with rigid line MLS onto in-between handles `(1-g)·lines_A + g·lines_B`. With `geom_ramp = 1`, `g` follows `t`: at the first frame B is warped onto A's pose, at 50% both are at the average pose, and at the end A is warped onto B's.
3. **Align:** optical flow between the two warped frames moves each the rest of the way onto the other (`flow_align`).
4. **Dissolve:** the two frames are cross-dissolved: the silhouette with `t`, the colours over a shorter window in the middle and per pyramid band (`dissolve_window`, `dissolve_bands`).

With `output = "full"` (the default), the morph is computed on a crop around the subject. The subject's alpha comes from Sapiens body-part segmentation. The morphed subject is then pasted, with a feathered edge, onto a background dissolved between the two videos, at a position and size interpolated between A's and B's.

Main settings are in `MorphConfig`:

| Setting | Default | Options |
|---|---|---|
| `output` | `"full"` | `"full"`: whole frames. `"center"`: a `center_crop_size` crop that follows the subject, so they stay put in the frame. `"crop"`: the subject crop only. |
| `seg_handles` | `"parts+rays"` | Handles from the segmentation, on top of the skeleton bones. `"parts"`: the silhouette outline split by body part and by side of the part's bone (skin and shoe labels name the part; clothing goes to the nearest bone), matched side by side between A and B. `"rays"`: handles where rays out from the bones hit the segmentation edge. `"outline"`: the outline cut into arcs between anchors (head top, shoulders, hands, hips, feet, elbows, knees) in cyclic order; it folds when a limb crosses the body. `"none"`: skeleton only. Combine kinds with `+`; `"both"` = `"outline+rays"`. |
| `warp` | `"mls"` | `"mls"`: rigid line MLS. `"beier-neely"`: Beier–Neely line warp. `"delaunay"`: the line handles become points, the in-between points are triangulated (Delaunay) and each triangle is warped affinely; points that would fold the mesh are dropped. Command line: `--warp`. |
| `use_arm_layers` | `True` | Cut out each forearm and hand and warp it as a separate layer over the body. This avoids the torn, doubled hand you get when a hand slides across the body. |
| `flow_align` | `True` | After the line warp, estimate dense optical flow (RAFT) between the two warped frames and move each part of the way along it, so leftover offsets in clothing, hair and edges line up before the dissolve. Only flow that is inside the person, consistent forward and backward, and under `flow_max_frac` of the height is used. |
| `dissolve_window` | `0.75` | The colours switch from A to B over this fraction of the blend, centred, on a smoothstep; the shape still moves over the whole blend. `1` is the plain linear dissolve. Shorter shows a double image for fewer frames. |
| `dissolve_bands` | `4` | Laplacian pyramid bands: the finest switches over `dissolve_window`, coarser ones over longer windows up to the whole blend, so fine texture does not double while overall colour still changes gradually. `1` = single band. |
| `background_mode` | `"inpaint"` | `"inpaint"`: each frame with the subject inpainted; works with a moving camera. `"plate"`: a clean background plate (median over time) plus a shadow alpha; cleaner with a tripod. |
| `align_cameras` | `False` | `"plate"` only: align A's and B's framing on a fitted horizon or baseboard line. |
| `seg_box_padding` | `2.5` | Context around the subject given to the segmentation model. Below about 2, patterned clothing tends to get labelled background. |
| `seg_fill_below` | `0.9` | Sapiens sometimes labels whole garments background (a white tracksuit in a pale room, a black jacket on a dark stage). If it covers less than this fraction of the body keypoints in any blend frame, the holes are filled from a Mask R-CNN person mask. `0` = never. |
| `overlap` | `None` | Blend length in processed frames. `None` is the sequence length + 2. On the command line, `--blend-sec` (in `mls_morph.py` and `chain_matching.py`) sets it in seconds instead; at 60 fps the default is only 0.2 s. |
| `kp_smooth` | `1.5` | Temporal smoothing of the keypoints before the line handles are built: Gaussian sigma in frames, each frame weighted by its confidence, using frames around the blend as well. `0` = off. |
| `mls_step` | `4` | MLS grid spacing in pixels. `1` is exact but about 16× slower. |

**Outline handles** split the silhouette outline at anchors that exist in both videos:
- head top, shoulders, hands, hips and feet;
- elbows and knees on both their inner and outer sides.

Each arc between anchors is resampled to the same number of points in A and B, and consecutive points become line handles. Arcs that are missing too often, or whose lengths differ too much between A and B, are skipped.

**Composite** (`make_composite`, or `--composite N`): one video that goes back and forth between the clips. The valid fits among the top *N* are taken in rank order, alternating direction: the 1st morphs A→B, the 2nd B→A, and so on. Each has `context_sec` of the source before the morph and of the target after it. A fit is skipped if it starts within `min_gap_sec` (1 s) of a fit already used, or if fewer than 95% of the skeleton bones are reliable in it.

### Chains through N videos

```
python chain_matching.py video/a.mp4 video/b.mp4 video/c.mp4 [--fixed-order] [--min-segment 2]
python chain_morph.py    video/a.mp4 video/b.mp4 video/c.mp4 [--context 3] [--clip 3]
```

A chain plays every video once. The first plays from its start, each cut morphs into the next video at a matched frame, and the last plays to its end. `chain_matching.py` picks the cuts, and by default the order too, to minimize the sum of the cut distances. Each cut distance is the same sequence distance `pose_matching.py` uses. Time only moves forward in each video: a video is left at least `--min-segment` seconds (default 2) after the blend that entered it ends, and every blend fits inside its videos. The search is exact (dynamic programming over subsets of videos) for up to 12 videos (10 short clips take about 5 s); with `--fixed-order` the videos are visited in the order given, with no limit. With mirroring on, each video also plays either as recorded or flipped left-right for its whole time in the chain (`"mirrored"` in `chain.json`), whichever gives the lower total. The first video is never flipped, since flipping every video changes nothing. Short clips may not fit in the middle of a chain: a middle video needs two blends plus `--min-segment`, so lower `--min-segment` if no chain is found.

`chain_morph.py` takes the videos in the same order (that order names the folder `outputs/chain__<v1>__<v2>__.../`). It writes `chain_mls_morph.mp4`, plus `chain_mls_morph_cut<k>_clip.mp4` for each cut: that morph with up to `--clip` seconds on either side, never reaching into a neighbouring morph. The morph settings are the same as in `mls_morph.py`.

### Outputs (`outputs/<A>__<B>/`)

| File | Made by |
|---|---|
| `matches.json` | Step 2. |
| `rank<r>_mls_morph.mp4` | Step 3: A, then the morph at fit *r*, then B. Frames are tagged `A` / `MLS` / `B`. |
| `rank<r>_mls_morph_clip.mp4` | Step 3: the same morph with only 3 s of A before and of B after it (`--clip SECONDS`, `0` = off); shorter on a side where the video runs out. Not written when `--context` is already that short. |
| `rank<r>_mls_warps.mp4` | Step 3 with `--warps`: the two warped frames side by side, with the in-between handles drawn. |
| `composite_mls_morph.mp4` | Composite; each morph is tagged `#rank A->B` or `#rank B->A`. |

### Code layout

| File | Contents |
|---|---|
| [video_io.py](video_io.py) | `Video` reader (handles phone rotation metadata) and the H.264 writer. |
| [video_pose.py](video_pose.py) | Step 1: `PoseConfig`, `PoseEstimator`, `run_pose`, `draw_pose`, keypoint and skeleton definitions. |
| [pose_matching.py](pose_matching.py) | Step 2: `MatchConfig`, the distance terms, `match_videos`, heatmap plots. |
| [chain_matching.py](chain_matching.py) | Step 2 for N videos: `ChainConfig`, `match_chain` (best order and cuts), `chain.json`. |
| [chain_morph.py](chain_morph.py) | Step 3 for N videos: `morph_chain` renders a chain, with a clip per cut. |
| [mls_lines.py](mls_lines.py) | `rigid_mls_lines`: rigid MLS with line segments, using the closed-form integrals of the paper's Appendix B. |
| [delaunay_warp.py](delaunay_warp.py) | `delaunay_points`: triangle-mesh warp; `point_handles` picks its points from the line handles. |
| [morph_plan.py](morph_plan.py) | `MorphConfig`, `Pair`, transition plans, subject crops, keypoint tracks and the layered warp and dissolve. |
| [morph_handles.py](morph_handles.py) | Line handles: skeleton, segmentation (outline and rays), fingertips and arm layers. |
| [morph_scene.py](morph_scene.py) | Backgrounds (inpaint or plate), camera alignment, subject alpha and shadow, and pasting the morphed subject. |
| [mls_morph.py](mls_morph.py) | Step 3: `morph_fit`, `make_composite`, `render_morph` and figure helpers. |
| [pipeline.ipynb](pipeline.ipynb) | Runs the three steps on two videos. |
| [sapiens_seg.py](sapiens_seg.py), [sapiens_seg_classes.py](sapiens_seg_classes.py) | Sapiens body-part segmentation, used by step 3 (also a command-line tool, see below). |
| [sapiens_pose.py](sapiens_pose.py), [sapiens_keypoints.py](sapiens_keypoints.py) | Pose on images (command-line tool); `sapiens_seg.py` reuses its preprocessing. |
| [draw_utils.py](draw_utils.py) | Drawing points and lines on images, for checking handles. |

### Tips

- **Choosing footage:** the morph works best with a fixed camera, one full-body subject at a similar size in both videos, and repeated movement (walking, a dance routine, the same sports move). Motion blur and fast spins defeat the segmentation, and limbs crossing in front of the body are hard to morph cleanly.
- **Broadcast footage with a moving camera:** keep `background_mode = "inpaint"`. Graphics and other people in the frame dissolve with the background.
- **Long videos:** pose estimation is most of the run time. On a long video, set `frame_stride = 2`; repeated runs reuse the cache.

## Image tools

### Pose on images (`sapiens_pose.py`)

```
python sapiens_pose.py <image or folder> --model 1b-goliath --out pose_out
```

Writes `<name>.json` and `<name>_pose.png` for each image. The JSON holds `keypoint_names` and, for each person, `bbox`, `keypoints` (image pixels) and `keypoint_scores`. Run with `--help` for the detector and model options.

| `--model` | Keypoints |
|---|---|
| `0.3b-goliath`, `0.6b-goliath`, `1b-goliath` | 308: body, hands, feet and dense face. |
| `0.3b-coco` … `2b-coco` | 17 COCO body keypoints. |
| `0.3b-wholebody` … `2b-wholebody` | 133: body, feet, 68 face points and hands. |

Keypoint names and skeleton links are in [sapiens_keypoints.py](sapiens_keypoints.py).

### Body-part segmentation (`sapiens_seg.py`)

```
python sapiens_seg.py <image or folder> --model 1b --out seg_out
```

Writes `<name>_seg.png`, a label map with one of the 28 Goliath classes (listed in [sapiens_seg_classes.py](sapiens_seg_classes.py)), plus `<name>_seg.json` and a visualization. `old/run_sapiens.py` runs pose and segmentation on the same images.

## Earlier work (`old/`)

Earlier work, not needed by the video pipeline:

| File | Contents |
|---|---|
| `morph.ipynb`, `face_lines.py`, `examples/` | Beier–Neely image morphing and its feature lines (below). |
| `video_beier_neely.py` | The Beier–Neely `warp` and `morph` from `morph.ipynb` on a pair of walking videos, with lines from the pose and segmentation. Run `python old/video_beier_neely.py` from the repo root; writes `beier_neely_morph.mp4` and `beier_neely_demo.mp4` to `outputs/<A>__<B>/`. |
| `rigidmlspoint.ipynb`, `rigidmlslines.ipynb` | Rigid MLS with points and with line segments on the `examples/fullbody` images. |
| `video_morph.ipynb` | The development notebook the pipeline modules were taken from, with step-by-step explanations and extra previews (jump cuts, fade and dissolve transitions). |
| `frame_matching.ipynb` | The original frame-matching notebook (it points at an `input/` folder that no longer exists). |
| `run_sapiens.py` | Pose and segmentation on the same images. |
| `pose_pairs/`, `*.mp4`, `*.gif` | Earlier results. |

Run the notebooks in `old/` from that folder. The ones that use modules from the repo root add the root to the import path: `rigidmlslines.ipynb`, `video_morph.ipynb`, `face_lines.py` and `run_sapiens.py`. `video_morph.ipynb` also switches to the repo root, for `video/`, `cache/` and `outputs/`.

### Feature lines for image morphing (`old/face_lines.py`)

```
cd old
python face_lines.py examples/pitt.jpg examples/norton.jpg --out examples/lines
```

Gets the 68 face keypoints from a COCO-WholeBody model, then asks you to click points along the ears, the hair outline and, optionally, the hairline. It saves `<name>_lines.json` (`lines`: `[[x1, y1], [x2, y2]]` in the same order for every image, so line *i* matches across images) and `<name>_lines.png`.

- Left-click adds a point; right-click or Backspace removes the last one.
- Click in the same order on every image.
- **Skip section** (or `S`) drops a feature that isn't visible from all images.

Run with `--help` for the point counts and other options.

### Image morph (`old/morph.ipynb`)

Load two line files and their images, then call `morph` with the blend weight `t`:

```python
norton = json.load(open("./examples/lines2/norton_lines.json"))
pitt = json.load(open("./examples/lines2/pitt_lines.json"))
nortonimg = cv2.cvtColor(cv2.imread(norton["image"]), cv2.COLOR_BGR2RGB)
pittimg = cv2.cvtColor(cv2.imread(pitt["image"]), cv2.COLOR_BGR2RGB)
frame = morph(nortonimg, norton["lines"], pittimg, pitt["lines"], t=0.5)
```

Call it over a range of `t` to make a video:

<img src="./old/example1.gif"><br/>
<img src="./old/example2.gif"><br/>

## AI usage

- The morphing code in `old/morph.ipynb` is my own, apart from debugging and speed optimizations.
- Claude wrote the pose and segmentation runners (`sapiens_pose.py`, `sapiens_seg.py`, `old/run_sapiens.py`) and `old/face_lines.py`, which run the models and provide a UI for clicking points around the head.
- Claude Code wrote the video morph pipeline (`video_io.py`, `video_pose.py`, `pose_matching.py`, `mls_lines.py`, `morph_*.py`, `mls_morph.py`, `pipeline.ipynb`, `old/video_morph.ipynb`) and this README.
