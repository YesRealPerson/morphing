"""Sapiens2 (facebookresearch/sapiens2) pose and body-part segmentation, as stand-ins for the Sapiens v1 models.

A Sapiens2 model is chosen by putting "v2-" before its size wherever a Sapiens size is given: "v2-0.4b", "v2-0.8b",
"v2-1b" or "v2-5b". The loaded model takes and returns what the v1 TorchScript models do:
  pose  (B, 3, 1024, 768) -> heatmaps (B, 308, 256, 192); same keypoints in the same order as v1
  seg   (B, 3, 1024, 768) -> logits (B, 28, 1024, 768) over the v1 classes (v1's logits are 512 x 384). Sapiens2
        has a 29th class, Eyeglass, at index 2; it is merged into Face_Neck.

Needs transformers >= 5.10. Weights are under the Sapiens2 License (see the repository above).
"""
import torch

PREFIX = "v2-"
SIZES = tuple(PREFIX + s for s in ("0.4b", "0.8b", "1b", "5b"))
EYEGLASS, FACE_NECK = 2, 3      # Sapiens2 class indices; the others are v1's classes in v1's order


def is_v2(size):
    return size is not None and size.startswith(PREFIX)


def merge_eyeglass(logits):
    """(B, 29, H, W) Sapiens2 logits -> (B, 28, H, W) in v1's class order; Face_Neck wins where Eyeglass would."""
    face = torch.maximum(logits[:, EYEGLASS], logits[:, FACE_NECK])[:, None]
    return torch.cat([logits[:, :EYEGLASS], face, logits[:, FACE_NECK + 1:]], 1)


class _V1Interface(torch.nn.Module):
    """Casts the input to the weights' dtype and returns the plain output tensor."""

    def __init__(self, model, task):
        super().__init__()
        self.model, self.task = model, task

    def forward(self, x):
        out = self.model(pixel_values=x.to(self.model.dtype))
        return out.heatmaps if self.task == "pose" else merge_eyeglass(out.logits)


def load(task, size, device, dtype=torch.float32):
    """task: "pose" | "seg"; size: one of SIZES."""
    if size not in SIZES:
        raise ValueError(f"Unknown Sapiens2 size {size!r}: use one of {', '.join(SIZES)}")
    try:
        from transformers import Sapiens2ForPoseEstimation, Sapiens2ForSemanticSegmentation
    except ImportError as e:
        raise ImportError("Sapiens2 needs transformers >= 5.10: pip install -U transformers") from e
    cls = Sapiens2ForPoseEstimation if task == "pose" else Sapiens2ForSemanticSegmentation
    model = cls.from_pretrained(f"facebook/sapiens2-{task}-{size.removeprefix(PREFIX)}", dtype=dtype)
    return _V1Interface(model.to(device), task).eval()
