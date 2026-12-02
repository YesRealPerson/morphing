"""Pipeline step 1: Sapiens pose on every frame of a video (cached).

    python video_pose.py video/IMG_5627.MOV video/IMG_5629.MOV [--model-size 0.3b] [--stride 1] [--overlay]

For each video, every FRAME_STRIDE-th frame goes through a Faster R-CNN person detector (largest person) and the
Sapiens Goliath pose model (308 keypoints). Results are cached in cache/<video>_<hash>_sapiens<size>_s<stride>.npz
with arrays frame_ids (N,), keypoints (N, 308, 2) in frame pixels, scores (N, 308) and found (N,) (person detected).
"""
import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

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

SAPIENS_W, SAPIENS_H = 768, 1024  # model input (width, height)
_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


@dataclass
class PoseConfig:
    model_size: str = "0.3b"        # Sapiens size: "0.3b" | "0.6b" | "1b" | "2b"
    precision: str = "fp32"         # "fp32" | "fp16" | "bf16" (fp32 on CPU)
    device: str = None              # None: "cuda" if available, else "cpu"
    bbox_padding: float = 1.25      # enlarge the detected person box before cropping
    detect_min_score: float = 0.5   # detector confidence for a box to count as a person
    frame_stride: int = 1           # 1 = every frame
    cache_dir: str = "cache"
    force_recompute: bool = False

    def resolved_device(self):
        return self.device or ("cuda" if torch.cuda.is_available() else "cpu")


class PoseEstimator:
    """Faster R-CNN person detector + Sapiens Goliath pose (TorchScript build from Hugging Face)."""

    def __init__(self, cfg: PoseConfig):
        from huggingface_hub import hf_hub_download, list_repo_files
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn

        self.cfg = cfg
        self.device = cfg.resolved_device()
        precision = cfg.precision if self.device == "cuda" else "fp32"
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
        repo_id = f"facebook/sapiens-pose-{cfg.model_size}-torchscript"
        files = [f for f in list_repo_files(repo_id) if f.endswith((".pt2", ".pt"))]
        if not files:
            raise RuntimeError(f"No TorchScript checkpoint found in {repo_id}")
        self.model = torch.jit.load(hf_hub_download(repo_id, files[0]), map_location=self.device).eval()
        self.detector = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).to(self.device).eval()
        print(f"Loaded {repo_id} / {files[0]} on {self.device} ({precision})")

    @torch.no_grad()
    def detect_person_bbox(self, frame_rgb):
        """Largest detected person box (x1, y1, x2, y2) or None."""
        t = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().div(255).to(self.device)
        out = self.detector([t])[0]
        keep = (out["labels"] == 1) & (out["scores"] >= self.cfg.detect_min_score)  # COCO label 1 = person
        if keep.sum() == 0:
            return None
        boxes = out["boxes"][keep]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return boxes[areas.argmax()].cpu().numpy()

    @torch.no_grad()
    def __call__(self, frame_rgb):
        """keypoints (K, 2) in frame pixels, scores (K,), and whether a person was detected."""
        H0, W0 = frame_rgb.shape[:2]
        bbox = self.detect_person_bbox(frame_rgb)
        found = bbox is not None
        if bbox is None:
            bbox = np.array([0, 0, W0, H0], dtype=np.float32)  # fall back to the whole frame
        # crop with padding to the model's aspect ratio
        x1, y1, x2, y2 = [float(v) for v in bbox]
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
        crop = cv2.warpAffine(frame_rgb, M, (SAPIENS_W, SAPIENS_H), flags=cv2.INTER_LINEAR)

        x = ((crop.astype(np.float32) - _MEAN) / _STD).transpose(2, 0, 1)
        inp = torch.from_numpy(x).unsqueeze(0).to(self.device)
        with torch.autocast(device_type="cuda", dtype=self.amp_dtype,
                            enabled=(self.amp_dtype is not None and self.device == "cuda")):
            heat = self.model(inp)[0].float()  # (K, Hh, Hw)
        K, Hh, Hw = heat.shape
        scores, idx = heat.view(K, -1).max(dim=1)
        ys, xs = (idx // Hw).float(), (idx % Hw).float()
        stride = SAPIENS_W / Hw  # heatmap -> model-input pixels
        kp_in = torch.stack([xs * stride, ys * stride], dim=1).cpu().numpy()
        kps = kp_in * s + np.array([ox, oy])  # back to frame coordinates
        return kps.astype(np.float32), scores.cpu().numpy().astype(np.float32), found


def cache_file(video, cfg: PoseConfig):
    st = video.path.stat()
    key = hashlib.md5(f"{video.path.resolve()}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:10]
    return Path(cfg.cache_dir) / f"{video.path.stem}_{key}_sapiens{cfg.model_size}_s{cfg.frame_stride}.npz"


def extract_pose_sequence(video, cfg: PoseConfig = None, estimator: PoseEstimator = None):
    """Per-frame keypoints of a video, from the cache if present. The model is only loaded when needed.

    Returns dict(frame_ids, keypoints, scores, found)."""
    cfg = cfg or PoseConfig()
    cache = cache_file(video, cfg)
    if cache.exists() and not cfg.force_recompute:
        d = np.load(cache)
        print(f"Loaded cached keypoints: {cache.name}")
        return {k: d[k] for k in d.files}
    estimator = estimator or PoseEstimator(cfg)
    ids, kps_all, scores_all, found_all = [], [], [], []
    for idx, frame in tqdm(video.iter_frames(), total=video.frame_count, desc=f"Sapiens on {video.path.name}"):
        if idx % cfg.frame_stride:
            continue
        k, s, f = estimator(frame)
        ids.append(idx); kps_all.append(k); scores_all.append(s); found_all.append(f)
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
    need = [v for v in videos if cfg.force_recompute or not cache_file(v, cfg).exists()]
    estimator = PoseEstimator(cfg) if need else None
    out = []
    for v in videos:
        pose = extract_pose_sequence(v, cfg, estimator)
        print(f"{v.path.name}: {len(pose['frame_ids'])} frames processed, {int((~pose['found']).sum())} with no person detected")
        out.append((v, pose))
    return out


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
    ap.add_argument("--model-size", default=PoseConfig.model_size, choices=["0.3b", "0.6b", "1b", "2b"])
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
