# utils/mls — step 3: the morph

Renders a chain (`chain.json` from `utils/match`) as one video, with a rigid moving-least-squares (MLS) line morph at each cut (Schaefer, McPhail & Warren 2006, [resources/mls.pdf](../../resources/mls.pdf)).

| File | Contents |
|---|---|
| [chain.py](chain.py) | `morph_chain`: renders the whole chain, plus a clip per cut. `chain_layout`, `blend_frames`. |
| [render.py](render.py) | One morph: `prepare_morph` (plan, handles, background) and `render_morph` (A, the morph, B). |
| [plan.py](plan.py) | `MorphConfig`, `Pair`, transition plans, subject tracks and crops, keypoint tracks, the layered warp and the dissolve. |
| [lines.py](lines.py) | `rigid_mls_lines`: the rigid line MLS deformation field, using the closed-form integrals of the paper's Appendix B. |
| [handles.py](handles.py) | Line handles: skeleton bones, segmentation handles (parts, rays, outline), fingertips, arm layers; the person masks. |
| [flow.py](flow.py) | `FlowAligner`: RAFT optical-flow alignment of the two warped frames before the dissolve. |
| [scene.py](scene.py) | Backgrounds (inpaint or plate), camera alignment, subject alpha and shadow, pasting the morphed subject into the frame. |

```python
from utils.mls.chain import morph_chain
from utils.mls.plan import MorphConfig
from utils.sapiens.pose import oriented

# videos / poses: {posix path: Video / pose dict}, already flipped with oriented() where chain["mirrored"] says so
morph_chain(videos, poses, chain, MorphConfig(seg_fill_below=1.01), "outputs/x/chain_mls_morph.mp4",
            context=None, clip_sec=3.0)
```

`main.py` does this loading and orienting for you.

## One morph

A cut morphs A's frames `a0 … a0+n-1` into B's frames `b0 … b0+n-1`, where `n` is the blend length (`overlap`). Blend frame *k* has dissolve weight `t = k/(n-1)` and geometry weight `g = t` (with `geom_ramp = 1`).

1. **Plan** (`build_transition_plan`): smoothed subject tracks (hip midpoint, torso length) for both videos. The morph is computed on a crop around the subject, `work_h` px high, that follows these tracks.
2. **Handles** (`build_morph_lines`): line segments that correspond between A and B in every blend frame:
   - **skeleton bones** reliable in both videos, from keypoints smoothed over time (`kp_smooth`);
   - **segmentation handles** (`seg_handles`, Sapiens body-part labels):
     - `parts`: the silhouette outline split by body part and by side of the part's bone;
     - `rays`: where rays out from the bones and head hit the silhouette edge;
     - `outline`: the outline cut into arcs between anchors such as hands, feet and elbows.
   - Handles missing in too many frames, or too different in length between A and B, are dropped; the log line `Parts: … dropped: …` lists them.
3. **Warp** (`warp_layered`): both frames are backward-warped with rigid line MLS onto the in-between handles `(1-g)·lines_A + g·lines_B`. With `use_arm_layers`, each forearm and hand is cut out and warped separately over the inpainted body.
4. **Align** (`FlowAligner`): RAFT flow between the two warped frames moves A by `g` and B by `1-g` of the way onto each other. Only flow that is inside the person, consistent forward and backward, and under `flow_max_frac` of the height is trusted.
5. **Dissolve** (`blend_layers`): the silhouette dissolves linearly with `t`. The colours switch over the middle `dissolve_window` of the blend on a smoothstep, per Laplacian pyramid band (`dissolve_bands`), so fine texture doubles for fewer frames.
6. **Composite** (`output="full"`, `scene.py`): the morphed RGBA subject is pasted, with a feathered edge, onto a background dissolved between the two videos. The background has the subject removed by inpainting (`"inpaint"`) or comes from a median clean plate (`"plate"`), and the paste position and size are interpolated between A's and B's.

## The chain

`morph_chain` writes, in order:

- the first video up to the first cut;
- for each cut, the morph followed by the next video up to the next cut;
- the last video to its end.

`context` (in frames) trims the first and last videos. Every frame passes through `FixedSizeWriter`, which resizes it to the first frame's size, so videos of different sizes can be mixed. For each cut, `<name>_cut<k>_clip.mp4` gets the morph with up to `clip_sec` seconds on either side, never reaching into the neighbouring morphs. Frames are tagged with the video names unless `label_segments=False`.

## Main `MorphConfig` settings

| Field | Default | Meaning |
|---|---|---|
| `output` | `"full"` | `"full"` frames; `"center"`: a `center_crop_size` crop that follows the subject; `"crop"`: the subject crop only. |
| `seg_handles` | `"parts+rays"` | Any of `parts`, `rays`, `outline` joined with `+`; `"none"` = skeleton only; `"both"` = `outline+rays`. |
| `seg_model_size` | `"1b"` | Sapiens segmentation size, or `v2-<size>`. |
| `use_arm_layers` | `True` | Warp forearms and hands as separate layers. |
| `flow_align` | `True` | RAFT alignment before the dissolve. |
| `dissolve_window`, `dissolve_bands` | `0.75`, `4` | Colour switch window and pyramid bands. |
| `background_mode` | `"inpaint"` | `"inpaint"` (any camera) or `"plate"` (static camera); `align_cameras` aligns the framings in plate mode. |
| `seg_fill_below` | `0.9` | Fill segmentation holes from a Mask R-CNN person mask when Sapiens covers less than this fraction of the body keypoints (`1.01` = always). |
| `seg_smooth_mask` | `0` | Average the person mask over this many frames on each side, along optical flow. |
| `edge_clean` | `0` | Trim the cut-out by this many px and extend its edge colours outwards. |
| `paste_dilate`, `paste_feather` | `5`, `25` | Growth and blur (px) of the pasted subject's alpha. |
| `kp_smooth` | `1.5` | Gaussian sigma (frames) of the confidence-weighted keypoint smoothing. |
| `mls_step` | `4` | MLS grid spacing in px; `1` is exact and ~16× slower. |
| `label_segments` | `True` | Write the video names on the frames. |

The other fields (crop sizes, track smoothing, ray and outline thresholds, flow trust, plate and shadow parameters) are documented inline in [plan.py](plan.py). The `chain__final_group` example used `seg_fill_below=1.01, seg_smooth_mask=3, edge_clean=2, paste_dilate=1, paste_feather=1.5, label_segments=False`.
