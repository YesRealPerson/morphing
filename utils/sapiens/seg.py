"""Sapiens body-part segmentation (facebookresearch/sapiens "lite" TorchScript models, or Sapiens2).

The image (or a box of it) is resized to 1024x768 and normalized; the model's logits are upsampled bilinearly to the
input resolution and the argmax is the label map, one of the 28 Goliath classes per pixel.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import sapiens2

# The 28 classes of the Goliath models: the original 34 Goliath classes minus Eyeglass_Frame, Eyeglass_Lenses,
# Visible_Badge, Chair, Lower_Spandex and Headset (from facebookresearch/sapiens lite/demo/classes_and_palettes.py).
GOLIATH_SEG_CLASSES = ['Background', 'Apparel', 'Face_Neck', 'Hair', 'Left_Foot', 'Left_Hand', 'Left_Lower_Arm',
 'Left_Lower_Leg', 'Left_Shoe', 'Left_Sock', 'Left_Upper_Arm', 'Left_Upper_Leg', 'Lower_Clothing',
 'Right_Foot', 'Right_Hand', 'Right_Lower_Arm', 'Right_Lower_Leg', 'Right_Shoe', 'Right_Sock',
 'Right_Upper_Arm', 'Right_Upper_Leg', 'Torso', 'Upper_Clothing', 'Lower_Lip', 'Upper_Lip',
 'Lower_Teeth', 'Upper_Teeth', 'Tongue']

CHECKPOINTS = {
    "0.3b": ("facebook/sapiens-seg-0.3b-torchscript", "sapiens_0.3b_goliath_best_goliath_mIoU_7673_epoch_194_torchscript.pt2"),
    "0.6b": ("facebook/sapiens-seg-0.6b-torchscript", "sapiens_0.6b_goliath_best_goliath_mIoU_7777_epoch_178_torchscript.pt2"),
    "1b": ("facebook/sapiens-seg-1b-torchscript", "sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2"),
}

INPUT_H, INPUT_W = 1024, 768  # model input (H, W)
MEAN = np.array([123.5, 116.5, 103.5], dtype=np.float32)  # RGB, 0-255 space
STD = np.array([58.5, 57.0, 57.5], dtype=np.float32)


def resolve_checkpoint(size):
    """Local path of the TorchScript checkpoint of a Sapiens v1 size (downloaded from Hugging Face once)."""
    from huggingface_hub import hf_hub_download

    repo_id, filename = CHECKPOINTS[size]
    print(f"Fetching {repo_id}/{filename} (cached after first download)...")
    return Path(hf_hub_download(repo_id=repo_id, filename=filename))


def load_seg_model(path: Path, device: torch.device):
    if "_torchscript" in path.name:
        model = torch.jit.load(str(path), map_location=device)
    else:  # bfloat16 .pt2 exports (torch.export); meant for recent CUDA GPUs
        model = torch.export.load(str(path)).module().to(device)
    model.eval()
    return model


_seg_models = {}


def get_seg_model(size, device=None):
    """(model, torch device) for a Sapiens size ("0.3b" | "0.6b" | "1b" or Sapiens2 "v2-<size>"), loaded once."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if (size, device) not in _seg_models:
        if sapiens2.is_v2(size):
            dtype = torch.float16 if device == "cuda" else torch.float32
            _seg_models[(size, device)] = sapiens2.load("seg", size, device, dtype)
        else:
            _seg_models[(size, device)] = load_seg_model(resolve_checkpoint(size), torch.device(device))
    return _seg_models[(size, device)], torch.device(device)


def preprocess(img_rgb: np.ndarray) -> np.ndarray:
    img = cv2.resize(img_rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
    img = (img.astype(np.float32) - MEAN) / STD
    return img.transpose(2, 0, 1)  # CHW


@torch.inference_mode()
def segment(model, img_rgb: np.ndarray, device) -> np.ndarray:
    """Label map (H, W) uint8 at the input image's resolution."""
    h, w = img_rgb.shape[:2]
    x = torch.from_numpy(preprocess(img_rgb))[None].to(device)
    logits = model(x).float()  # (1, C, h', w')
    logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)[0]
    return logits.argmax(dim=0).to(torch.uint8).cpu().numpy()


def segment_image(model, img_rgb: np.ndarray, device, bbox=None) -> np.ndarray:
    """Segments the whole image, or only the xyxy `bbox` region (everything outside is background)."""
    if bbox is None:
        return segment(model, img_rgb, device)
    h, w = img_rgb.shape[:2]
    x1, y1 = max(0, int(np.floor(bbox[0]))), max(0, int(np.floor(bbox[1])))
    x2, y2 = min(w, int(np.ceil(bbox[2]))), min(h, int(np.ceil(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox {bbox} does not overlap the {w}x{h} image")
    labels = np.zeros((h, w), dtype=np.uint8)
    labels[y1:y2, x1:x2] = segment(model, img_rgb[y1:y2, x1:x2], device)
    return labels
