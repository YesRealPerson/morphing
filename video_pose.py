"""Pipeline step 1: Sapiens pose on every frame of a video (cached).

    python video_pose.py video/IMG_5627.MOV video/IMG_5629.MOV [--model-size 0.3b] [--stride 1] [--overlay]

For each video, every FRAME_STRIDE-th frame goes through a Faster R-CNN person detector (largest person) and the
Sapiens Goliath pose model (308 keypoints), in fp16 by default. Decoding, detection and Sapiens run as overlapping
stages. Results are cached in cache/<video>_<hash>_sapiens<size>_s<stride>[_fp16].npz with arrays frame_ids (N,),
keypoints (N, 308, 2) in frame pixels, scores (N, 308) and found (N,) (person detected). A cache of another
precision is used when there is none of the configured one.
"""
import argparse
import contextlib
import dataclasses
import hashlib
import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

import sapiens2
from video_io import Video, even_crop, open_writer, pair_output_dir

# ---- Goliath keypoint indices used by this project ----
GOLIATH_BODY = {
    "nose": 0, "left_eye": 1, "right_eye": 2, "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_hip": 9, "right_hip": 10, "left_knee": 11, "right_knee": 12,
    "left_ankle": 13, "right_ankle": 14,
    "left_big_toe": 15, "left_small_toe": 16, "left_heel": 17,
    "right_big_toe": 18, "right_small_toe": 19, "right_heel": 20,
    "right_wrist": 41, "left_wrist": 62,
    "left_olecranon": 63, "right_olecranon": 64,
    "left_cubital_fossa": 65, "right_cubital_fossa": 66,
    "left_acromion": 67, "right_acromion": 68, "neck": 69,
}
MATCH_IDS = np.array(sorted(GOLIATH_BODY.values()))  # keypoints used for matching and drawing
SKELETON_NAMES = [
    ("left_eye", "nose"), ("right_eye", "nose"), ("left_ear", "left_eye"), ("right_ear", "right_eye"),
    ("nose", "neck"), ("neck", "left_acromion"), ("neck", "right_acromion"),
    ("left_acromion", "left_shoulder"), ("right_acromion", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"), ("left_ankle", "left_big_toe"), ("left_big_toe", "left_small_toe"),
    ("right_ankle", "right_heel"), ("right_ankle", "right_big_toe"), ("right_big_toe", "right_small_toe"),
]
SKELETON_IDX = [(GOLIATH_BODY[a], GOLIATH_BODY[b]) for a, b in SKELETON_NAMES]

def _mirror_permutation():
    """Index of each Goliath keypoint's left/right counterpart (itself for centre points): body and hands are
    named left_* / right_*, face points l_* / r_* or *_of_l_* / *_of_r_*."""
    from sapiens_keypoints import GOLIATH_KEYPOINTS as names
    swap = {"left": "right", "right": "left", "l": "r", "r": "l"}
    index = {n: i for i, n in enumerate(names)}
    return np.array([index["_".join(swap.get(t, t) for t in n.split("_"))] for n in names])


GOLIATH_MIRROR = _mirror_permutation()


def mirror_pose(pose, width):
    """The pose sequence of the horizontally flipped video: x -> width - 1 - x, left and right swapped."""
    kps = pose["keypoints"][:, GOLIATH_MIRROR].copy()
    kps[..., 0] = (width - 1) - kps[..., 0]
    return dict(pose, keypoints=kps, scores=pose["scores"][:, GOLIATH_MIRROR])


def swap_arms(pose):
    """The pose sequence with the left and right arms (shoulders to fingertips) exchanged, for morphing a raised left
    arm into a raised right one. morph_handles.segment_frames exchanges the arm labels of such a pose as well."""
    from sapiens_keypoints import GOLIATH_KEYPOINTS as names
    other = {"eye", "ear", "hip", "knee", "ankle", "toe", "heel"}
    perm = np.arange(len(names))
    for i, n in enumerate(names):
        t = n.split("_")
        if t[0] in ("left", "right") and not other & set(t):
            perm[i] = GOLIATH_MIRROR[i]
    return dict(pose, keypoints=pose["keypoints"][:, perm], scores=pose["scores"][:, perm],
                arms_swapped=not pose.get("arms_swapped", False))


class MirroredVideo(Video):
    """A Video whose frames come out flipped left-right (same path, size and timing)."""

    def __init__(self, video):
        self.__dict__.update(video.__dict__)
        self.mirrored = True

    def iter_frames(self, start=0, stop=None):
        for idx, f in super().iter_frames(start, stop):
            yield idx, np.ascontiguousarray(f[:, ::-1])

    def __repr__(self):
        return super().__repr__()[:-1] + ", mirrored)"


def oriented(video, pose, mirror):
    """(video, pose) as is, or both flipped left-right."""
    return (MirroredVideo(video), mirror_pose(pose, video.width)) if mirror else (video, pose)


SAPIENS_W, SAPIENS_H = 768, 1024  # model input (width, height)
_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


@dataclass
class PoseConfig:
    model_size: str = "0.3b"        # Sapiens size: "0.3b" | "0.6b" | "1b", or Sapiens2: "v2-0.4b" |
                                    # "v2-0.8b" | "v2-1b" | "v2-5b"
    precision: str = "fp16"         # Sapiens weights: "fp16" | "bf16" | "fp32" (fp32 on CPU). fp16 is ~3.5x faster
                                    # than fp32; 97% of keypoints come out identical, the rest are near-ties
    batch_size: int = 1             # crops per Sapiens call. Larger batches are no faster (one 1024x768 crop already
                                    # fills the GPU) and in fp16 flip ~1% of keypoints at near-ties vs batch 1
    prefetch: int = 16              # frames buffered between the decode, detect+crop and Sapiens stages
    device: str = None              # None: "cuda" if available, else "cpu"
    bbox_padding: float = 1.25      # enlarge the detected person box before cropping
    detect_min_score: float = 0.5   # detector confidence for a box to count as a person
    frame_stride: int = 1           # 1 = every frame
    cache_dir: str = "cache"
    force_recompute: bool = False

    def resolved_device(self):
        return self.device or ("cuda" if torch.cuda.is_available() else "cpu")


class PoseEstimator:
    """Faster R-CNN person detector + Sapiens Goliath pose (v1 TorchScript build or Sapiens2, from Hugging Face)."""

    def __init__(self, cfg: PoseConfig):
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn

        self.cfg = cfg
        self.device = cfg.resolved_device()
        self.precision = cfg.precision if self.device == "cuda" else "fp32"
        self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(self.precision, torch.float32)
        if sapiens2.is_v2(cfg.model_size):
            self.model = sapiens2.load("pose", cfg.model_size, self.device, self.dtype)
        else:
            self.model = self._load_v1(cfg.model_size)
        self.detector = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).to(self.device).eval()
        self.mean = torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_STD, device=self.device).view(1, 3, 1, 1)
        print(f"Loaded Sapiens pose {cfg.model_size} on {self.device} ({self.precision})")

    def _load_v1(self, size):
        from huggingface_hub import hf_hub_download, list_repo_files
        repo_id = f"facebook/sapiens-pose-{size}-torchscript"
        files = [f for f in list_repo_files(repo_id) if f.endswith((".pt2", ".pt"))]
        if not files:
            raise RuntimeError(f"No TorchScript checkpoint found in {repo_id}")
        model = torch.jit.load(hf_hub_download(repo_id, files[0]), map_location=self.device).eval()
        if self.dtype == torch.float16:      # cast the weights: autocast does not reach into a TorchScript graph
            model.half()
        elif self.dtype == torch.bfloat16:
            model.bfloat16()
        return model

    @torch.no_grad()
    def detect_person_bbox(self, frame_rgb):
        """Largest detected person box (x1, y1, x2, y2) or None."""
        t = torch.from_numpy(frame_rgb).to(self.device).permute(2, 0, 1).float().div(255)
        out = self.detector([t])[0]
        keep = (out["labels"] == 1) & (out["scores"] >= self.cfg.detect_min_score)  # COCO label 1 = person
        if keep.sum() == 0:
            return None
        boxes = out["boxes"][keep]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return boxes[areas.argmax()].cpu().numpy()

    def crop(self, frame_rgb, bbox):
        """Model-input crop (H, W, 3) uint8 around bbox (None = whole frame), padded to the model's aspect ratio,
        and (s, ox, oy) mapping crop pixels back to the frame: frame = crop * s + (ox, oy)."""
        H0, W0 = frame_rgb.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in (bbox if bbox is not None else (0, 0, W0, H0))]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (x2 - x1) * self.cfg.bbox_padding, (y2 - y1) * self.cfg.bbox_padding
        aspect = SAPIENS_W / SAPIENS_H
        if w / h > aspect:
            h = w / aspect
        else:
            w = h * aspect
        s = h / SAPIENS_H  # crop pixels per model-input pixel
        ox, oy = cx - w / 2, cy - h / 2
        M = np.array([[1 / s, 0, -ox / s], [0, 1 / s, -oy / s]], dtype=np.float32)
        return cv2.warpAffine(frame_rgb, M, (SAPIENS_W, SAPIENS_H), flags=cv2.INTER_LINEAR), (s, ox, oy)

    @torch.no_grad()
    def keypoints(self, crops, xforms):
        """Sapiens on a batch of crops: keypoints (B, K, 2) in frame pixels and scores (B, K)."""
        x = torch.from_numpy(np.stack(crops)).to(self.device).permute(0, 3, 1, 2).float()
        x = ((x - self.mean) / self.std).to(self.dtype)
        heat = self.model(x)                                     # (B, K, Hh, Hw)
        B, K, Hh, Hw = heat.shape
        scores, idx = heat.view(B, K, -1).max(dim=2)
        ys, xs = (idx // Hw).float(), (idx % Hw).float()
        stride = SAPIENS_W / Hw  # heatmap -> model-input pixels
        kp_in = torch.stack([xs * stride, ys * stride], dim=2).cpu().numpy()
        t = np.array(xforms, dtype=np.float64)                   # (B, 3): s, ox, oy
        kps = kp_in * t[:, None, :1] + t[:, None, 1:]            # back to frame coordinates
        return kps.astype(np.float32), scores.float().cpu().numpy().astype(np.float32)

    def __call__(self, frame_rgb):
        """keypoints (K, 2) in frame pixels, scores (K,), and whether a person was detected."""
        bbox = self.detect_person_bbox(frame_rgb)
        crop, xf = self.crop(frame_rgb, bbox)
        kps, scores = self.keypoints([crop], [xf])
        return kps[0], scores[0], bbox is not None


def cache_file(video, cfg: PoseConfig, precision=None):
    """Cache path for this video and config. fp32 caches have no precision suffix (as before precision was
    recorded); fp16 / bf16 ones end in _fp16 / _bf16."""
    st = video.path.stat()
    key = hashlib.md5(f"{video.path.resolve()}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:10]
    precision = precision or cfg.precision
    suffix = "" if precision == "fp32" else f"_{precision}"
    return Path(cfg.cache_dir) / f"{video.path.stem}_{key}_sapiens{cfg.model_size}_s{cfg.frame_stride}{suffix}.npz"


def find_cache(video, cfg: PoseConfig):
    """An existing cache for this video, model size and stride: the configured precision first, else any other
    (the keypoints of the precisions agree closely); failing that, a cache at a finer stride that divides this one.
    None if there is none or cfg.force_recompute."""
    if cfg.force_recompute:
        return None
    # this stride first, then any finer stride that divides it (extract_pose_sequence keeps every frame_stride-th)
    for stride in [cfg.frame_stride] + [s for s in range(cfg.frame_stride - 1, 0, -1) if cfg.frame_stride % s == 0]:
        c = dataclasses.replace(cfg, frame_stride=stride)
        for p in [cfg.precision] + [p for p in ("fp32", "fp16", "bf16") if p != cfg.precision]:
            path = cache_file(video, c, p)
            if path.exists():
                return path
    return None


_END = object()


def _background(items, size):
    """Iterate `items` in a background thread, up to `size` ahead; an exception is re-raised in the consumer."""
    q = queue.Queue(maxsize=size)

    def run():
        try:
            for it in items:
                q.put(it)
        except BaseException as e:          # handed to the consumer
            q.put(e)
            return
        q.put(_END)

    threading.Thread(target=run, daemon=True).start()
    while True:
        it = q.get()
        if it is _END:
            return
        if isinstance(it, BaseException):
            raise it
        yield it


def extract_pose_sequence(video, cfg: PoseConfig = None, estimator: PoseEstimator = None):
    """Per-frame keypoints of a video, from the cache if present. The model is only loaded when needed.

    Three overlapping stages: decoding (thread), person detection + crop (thread, own CUDA stream), and batched
    Sapiens (this thread). Returns dict(frame_ids, keypoints, scores, found)."""
    cfg = cfg or PoseConfig()
    cached = find_cache(video, cfg)
    if cached is not None:
        d = np.load(cached)
        keep = d["frame_ids"] % cfg.frame_stride == 0           # a finer-stride cache: every frame_stride-th frame
        print(f"Loaded cached keypoints: {cached.name}" + ("" if keep.all() else f" (stride {cfg.frame_stride} from a finer cache)"))
        return {k: d[k][keep] for k in d.files}
    cache = cache_file(video, cfg)
    est = estimator or PoseEstimator(cfg)
    frames = _background(((i, f) for i, f in video.iter_frames() if i % cfg.frame_stride == 0), cfg.prefetch)
    det_stream = torch.cuda.Stream() if est.device == "cuda" else None

    def detect_and_crop():
        with torch.cuda.stream(det_stream) if det_stream is not None else contextlib.nullcontext():
            for i, f in frames:
                bbox = est.detect_person_bbox(f)
                crop, xf = est.crop(f, bbox)
                yield i, crop, xf, bbox is not None

    ids, kps_all, scores_all, found_all = [], [], [], []
    batch = []

    def flush():
        k, s = est.keypoints([b[1] for b in batch], [b[2] for b in batch])
        for (i, _, _, f), kk, ss in zip(batch, k, s):
            ids.append(i); kps_all.append(kk); scores_all.append(ss); found_all.append(f)
        batch.clear()

    total = -(-video.frame_count // cfg.frame_stride)
    for item in tqdm(_background(detect_and_crop(), cfg.prefetch), total=total, desc=f"Sapiens on {video.path.name}"):
        batch.append(item)
        if len(batch) == cfg.batch_size:
            flush()
    if batch:
        flush()
    data = dict(frame_ids=np.array(ids), keypoints=np.stack(kps_all), scores=np.stack(scores_all),
                found=np.array(found_all))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **data)
    print(f"Saved keypoints to {cache}")
    return data


def run_pose(paths, cfg: PoseConfig = None):
    """Step 1 for several videos (one model load for all of them). Returns [(Video, pose dict)]."""
    cfg = cfg or PoseConfig()
    videos = [Video(p) for p in paths]
    need = [v for v in videos if find_cache(v, cfg) is None]
    estimator = PoseEstimator(cfg) if need else None
    out = []
    for v in videos:
        pose = extract_pose_sequence(v, cfg, estimator)
        print(f"{v.path.name}: {len(pose['frame_ids'])} frames processed, {int((~pose['found']).sum())} with no person detected")
        out.append((v, pose))
    return out


def refine_poses(loaded, frames, cfg: PoseConfig):
    """Re-estimate only some frames with another (larger, slower) model and merge them into the pose sequences.

    loaded: [(Video, pose dict)] from run_pose; frames: {posix video path: frame indices}; cfg: the model to use. Frames
    the sequence does not have yet (stride gaps) are added. Results are kept in cache/..._frames_<precision>.npz, which
    grows as more frames are asked for; a complete cache of the model is used if there is one."""
    est, out = None, []
    cfg = dataclasses.replace(cfg, frame_stride=1)
    for video, pose in loaded:
        want = np.array(sorted({int(f) for f in frames.get(video.path.as_posix(), ()) if 0 <= f < video.frame_count}), int)
        if not len(want):
            out.append((video, pose))
            continue
        full, part = find_cache(video, cfg), cache_file(video, cfg)
        part = part.with_name(part.name.replace(f"_sapiens{cfg.model_size}_s1", f"_sapiens{cfg.model_size}_frames"))
        src = full or (part if part.exists() else None)
        new = {k: v for k, v in np.load(src).items()} if src else None
        todo = want if new is None else np.setdiff1d(want, new["frame_ids"])
        if len(todo) and full is None:
            est = est or PoseEstimator(cfg)
            rows = []
            for run in np.split(todo, np.nonzero(np.diff(todo) > 1)[0] + 1):
                for i, f in tqdm(video.iter_frames(int(run[0]), int(run[-1]) + 1), total=len(run),
                                 desc=f"Sapiens {cfg.model_size} on {video.path.name}"):
                    rows.append((i, *est(f)))
            if rows:
                got = {k: np.stack(v) for k, v in zip(("frame_ids", "keypoints", "scores", "found"), zip(*rows))}
                new = got if new is None else _merge_poses(new, got)
                part.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(part, **new)
        if new is not None:
            sel = np.isin(new["frame_ids"], want)
            print(f"{video.path.name}: {int(sel.sum())} frames from Sapiens {cfg.model_size}")
            pose = _merge_poses(pose, {k: new[k][sel] for k in new})
        out.append((video, pose))
    if est is not None:
        del est
        torch.cuda.empty_cache()
    return out


def _merge_poses(old, new):
    """Both pose sequences in frame order; `new` wins where they share a frame."""
    keep = ~np.isin(old["frame_ids"], new["frame_ids"])
    order = np.argsort(np.concatenate([old["frame_ids"][keep], new["frame_ids"]]))
    return {k: np.concatenate([old[k][keep], new[k]])[order] for k in ("frame_ids", "keypoints", "scores", "found")}


def _pt(p):
    return (int(round(float(p[0]))), int(round(float(p[1]))))


def draw_pose(frame_rgb, kps, scores, thr=0.3, draw_all=False, labels=False):
    """Skeleton + keypoints drawn on a copy of the frame."""
    img = frame_rgb.copy()
    h, w = img.shape[:2]
    r = max(2, int(round(min(h, w) / 200)))
    for a, b in SKELETON_IDX:
        if scores[a] >= thr and scores[b] >= thr:
            cv2.line(img, _pt(kps[a]), _pt(kps[b]), (0, 255, 0), max(1, r // 2 + 1), cv2.LINE_AA)
    for k in (range(len(kps)) if draw_all else MATCH_IDS):
        if scores[k] >= thr:
            cv2.circle(img, _pt(kps[k]), r, (255, 60, 60), -1, cv2.LINE_AA)
            if labels:
                cv2.putText(img, str(k), _pt(kps[k] + np.array([r, -r])), cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.3, r / 8), (255, 255, 0), 1, cv2.LINE_AA)
    return img


def render_pose_video(video, pose, out_path, thr=0.3):
    """The processed frames with the skeleton drawn on them."""
    lookup = {int(fid): i for i, fid in enumerate(pose["frame_ids"])}
    stride = int(np.median(np.diff(pose["frame_ids"]))) if len(pose["frame_ids"]) > 1 else 1
    with open_writer(out_path, video.fps / stride) as writer:
        for idx, frame in tqdm(video.iter_frames(), total=video.frame_count, desc="Rendering overlay"):
            i = lookup.get(idx)
            if i is not None:
                writer.append_data(even_crop(draw_pose(frame, pose["keypoints"][i], pose["scores"][i], thr)))
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--model-size", default=PoseConfig.model_size, choices=["0.3b", "0.6b", "1b", "2b", *sapiens2.SIZES])
    ap.add_argument("--precision", default=PoseConfig.precision, choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--stride", type=int, default=PoseConfig.frame_stride, help="process every Nth frame")
    ap.add_argument("--force", action="store_true", help="ignore the cache")
    ap.add_argument("--overlay", action="store_true", help="also write <video>_pose_overlay.mp4 to outputs/")
    args = ap.parse_args(argv)
    cfg = PoseConfig(model_size=args.model_size, precision=args.precision, frame_stride=args.stride,
                     force_recompute=args.force)
    for video, pose in run_pose(args.videos, cfg):
        if args.overlay:
            out = Path("outputs") / f"{video.path.stem}_pose_overlay.mp4"
            out.parent.mkdir(exist_ok=True)
            print("Overlay video:", render_pose_video(video, pose, out))


if __name__ == "__main__":
    main()
