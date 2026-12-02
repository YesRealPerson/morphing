"""Run Sapiens body-part segmentation (facebookresearch/sapiens, "lite" TorchScript models) on images.

Pipeline (mirrors lite/demo/vis_seg.py):
  1. Resize the whole image (or a --bbox region of it) to 1024x768 and normalize.
  2. Run the Sapiens TorchScript model -> logits (C x 512 x 384).
  3. Upsample logits bilinearly to the original resolution and take the argmax
     (the 1-channel foreground model is thresholded after a sigmoid instead).
  4. Write <name>_seg.png (uint8 label map, pixel value = class index),
     <name>_seg.json (class names, palette, per-class pixel counts) and
     <name>_seg_vis.png (visualization).

Install:
  pip install torch torchvision opencv-python numpy huggingface_hub

Examples:
  python sapiens_seg.py images/ --model 1b --out out/
  python sapiens_seg.py face.jpg --model 0.3b
  python sapiens_seg.py photo.jpg --model foreground
  python sapiens_seg.py photo.jpg --checkpoint path/to/model_torchscript.pt2
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sapiens_pose import INPUT_H, INPUT_W, MEAN, STD, collect_images
from sapiens_seg_classes import CLASS_SETS

# --------------------------------------------------------------------------------------
# Checkpoints (Hugging Face). Goliath = 28 body-part classes; foreground = person mask.
# --------------------------------------------------------------------------------------
CHECKPOINTS = {
    "0.3b": ("facebook/sapiens-seg-0.3b-torchscript", "sapiens_0.3b_goliath_best_goliath_mIoU_7673_epoch_194_torchscript.pt2"),
    "0.6b": ("facebook/sapiens-seg-0.6b-torchscript", "sapiens_0.6b_goliath_best_goliath_mIoU_7777_epoch_178_torchscript.pt2"),
    "1b": ("facebook/sapiens-seg-1b-torchscript", "sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2"),
    "foreground": ("facebook/sapiens-seg-foreground-1b-torchscript", "sapiens_1b_seg_foreground_epoch_8_torchscript.pt2"),
}


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
def resolve_checkpoint(model_key: str | None, checkpoint: str | None) -> Path:
    if checkpoint:
        return Path(checkpoint)
    from huggingface_hub import hf_hub_download

    repo_id, filename = CHECKPOINTS[model_key]
    print(f"Fetching {repo_id}/{filename} (cached after first download)...")
    return Path(hf_hub_download(repo_id=repo_id, filename=filename))


def load_seg_model(path: Path, device: torch.device):
    if "_torchscript" in path.name:
        model = torch.jit.load(str(path), map_location=device)
    else:  # bfloat16 .pt2 exports (torch.export); meant for recent CUDA GPUs
        model = torch.export.load(str(path)).module().to(device)
    model.eval()
    return model


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------
def preprocess(img_rgb: np.ndarray) -> np.ndarray:
    img = cv2.resize(img_rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
    img = (img.astype(np.float32) - MEAN) / STD
    return img.transpose(2, 0, 1)  # CHW


@torch.inference_mode()
def segment(model, img_rgb: np.ndarray, device, fg_thr: float = 0.5) -> tuple[np.ndarray, int]:
    """Returns (label map (H, W) uint8 at the input image's resolution, number of model channels)."""
    h, w = img_rgb.shape[:2]
    x = torch.from_numpy(preprocess(img_rgb))[None].to(device)
    logits = model(x).float()  # (1, C, h', w')
    logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)[0]
    if logits.shape[0] > 1:
        labels = logits.argmax(dim=0)
    else:
        labels = (logits[0].sigmoid() > fg_thr).long()
    return labels.to(torch.uint8).cpu().numpy(), logits.shape[0]


def segment_image(model, img_rgb: np.ndarray, device, bbox=None, fg_thr: float = 0.5):
    """Segments the whole image, or only the xyxy `bbox` region (everything outside is background)."""
    if bbox is None:
        return segment(model, img_rgb, device, fg_thr)
    h, w = img_rgb.shape[:2]
    x1, y1 = max(0, int(np.floor(bbox[0]))), max(0, int(np.floor(bbox[1])))
    x2, y2 = min(w, int(np.ceil(bbox[2]))), min(h, int(np.ceil(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"--bbox {bbox} does not overlap the {w}x{h} image")
    crop_labels, channels = segment(model, img_rgb[y1:y2, x1:x2], device, fg_thr)
    labels = np.zeros((h, w), dtype=np.uint8)
    labels[y1:y2, x1:x2] = crop_labels
    return labels, channels


def colorize(labels: np.ndarray, palette) -> np.ndarray:
    """Label map -> RGB image using the palette."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[: len(palette)] = palette
    return lut[labels]


def draw(img_bgr: np.ndarray, labels: np.ndarray, palette, opacity: float) -> np.ndarray:
    """Original image side by side with the color-coded overlay (as in the Sapiens demo)."""
    color_bgr = colorize(labels, palette)[..., ::-1]
    overlay = (img_bgr * (1 - opacity) + color_bgr * opacity).astype(np.uint8)
    return np.concatenate([img_bgr, overlay], axis=1)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files and/or directories")
    ap.add_argument("--model", default="1b", choices=sorted(CHECKPOINTS), help="checkpoint to download from Hugging Face")
    ap.add_argument("--checkpoint", help="local .pt2 path (overrides --model)")
    ap.add_argument("--out", default="seg_out", help="output directory")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                    help="segment only this region of every image (rest is background)")
    ap.add_argument("--fg-thr", type=float, default=0.5, help="sigmoid threshold for the foreground model")
    ap.add_argument("--opacity", type=float, default=0.5, help="overlay opacity in the visualization")
    ap.add_argument("--no-vis", action="store_true", help="skip writing visualization images")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    ckpt = resolve_checkpoint(args.model, args.checkpoint)
    print(f"Loading {ckpt.name} on {device}...")
    model = load_seg_model(ckpt, device)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = collect_images(args.inputs)
    if not images:
        raise SystemExit("No images found.")

    for path in images:
        img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"[skip] could not read {path}")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        labels, channels = segment_image(model, img_rgb, device, args.bbox, args.fg_thr)
        names, palette = CLASS_SETS.get(channels, (None, None))
        if palette is None:  # unknown model: fall back to a fixed random palette
            rng = np.random.default_rng(0)
            palette = rng.integers(0, 256, (channels, 3)).tolist()

        counts = np.bincount(labels.ravel(), minlength=len(palette))
        label_file = out_dir / f"{path.stem}_seg.png"
        cv2.imwrite(str(label_file), labels)
        record = {
            "image": str(path),
            "width": w,
            "height": h,
            "checkpoint": ckpt.name,
            "bbox": args.bbox,
            "label_map": label_file.name,
            "class_names": names,
            "palette": palette,
            "pixel_counts": {(names[i] if names else str(i)): int(c) for i, c in enumerate(counts) if c},
        }
        (out_dir / f"{path.stem}_seg.json").write_text(json.dumps(record))
        if not args.no_vis:
            cv2.imwrite(str(out_dir / f"{path.stem}_seg_vis.png"), draw(img_bgr, labels, palette, args.opacity))
        present = [names[i] if names else str(i) for i in np.flatnonzero(counts[1:]) + 1]
        print(f"{path.name}: {len(present)} class(es) present: {', '.join(present) or 'none'}")


if __name__ == "__main__":
    main()
