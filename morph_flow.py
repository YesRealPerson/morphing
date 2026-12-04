"""Residual optical-flow alignment of the two warped frames before they are dissolved (used by morph_plan.py).

The line-handle warp brings A and B to the same pose, but clothing, hair and the body outline are still off by a
few to tens of pixels, and the dissolve shows both copies (ghosting). Here RAFT estimates the dense flow between the
two warped frames in both directions; each frame is then moved part of the way along it, A by g and B by 1 - g
(g = how far the shape has moved from A to B), so the two textures land on top of each other before the dissolve.

Flow is only trusted where it is plausible: inside the subject (alpha, for RGBA frames), where the forward and
backward flows agree (an occluded or unmatched region fails this), and up to flow_max_frac x the frame height.
Elsewhere the weight falls smoothly to 0 and the frames are dissolved as warped.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

_models = {}


def _raft(device):
    if device not in _models:
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        _models[device] = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()
    return _models[device]


class FlowAligner:
    def __init__(self, cfg, device=None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _raft(self.device)

    @torch.no_grad()
    def flows(self, a, b):
        """Flow A->B and B->A (H, W, 2) in pixels: a(x) ~ b(x + F_ab(x)). a, b: uint8 RGB (H, W, 3)."""
        H, W = a.shape[:2]
        s = self.cfg.flow_scale
        h, w = max(8, int(round(H * s / 8)) * 8), max(8, int(round(W * s / 8)) * 8)
        t = lambda img: torch.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1).float()
        x = torch.stack([t(a), t(b)])
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False) / 127.5 - 1
        out = self.model(x, x.flip(0), num_flow_updates=self.cfg.flow_iters)[-1]    # (2, 2, h, w): ab, ba
        out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
        out[:, 0] *= W / w
        out[:, 1] *= H / h
        f = out.permute(0, 2, 3, 1).cpu().numpy()
        return f[0], f[1]

    def weights(self, f_ab, f_ba, mask):
        """Per-pixel trust in [0, 1] for f_ab: forward-backward consistent, not too large, inside `mask`."""
        H, W = f_ab.shape[:2]
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        back = cv2.remap(f_ba, gx + f_ab[..., 0], gy + f_ab[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(1e4, 1e4))
        err = np.sum((f_ab + back) ** 2, -1)
        bound = 0.01 * (np.sum(f_ab ** 2, -1) + np.sum(back ** 2, -1)) + self.cfg.flow_consistency_px ** 2
        ok = (err < bound) & (np.linalg.norm(f_ab, axis=-1) < self.cfg.flow_max_frac * H)
        w = ok.astype(np.float32)
        if mask is not None:
            w *= mask
        sigma = self.cfg.flow_feather * H
        return cv2.GaussianBlur(w, (0, 0), sigma) if sigma > 0 else w

    def align(self, wa, wb, g):
        """wa, wb (H, W, 3 or 4, uint8; channel 4 = subject alpha) moved toward each other: A by g and B by 1 - g of
        the way. Returns the aligned (wa, wb)."""
        rgba = wa.shape[2] == 4
        f_ab, f_ba = self.flows(wa[..., :3], wb[..., :3])
        if rgba:
            r = max(1, int(0.02 * wa.shape[0]))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            ma = cv2.dilate((wa[..., 3] > 127).astype(np.uint8), k).astype(np.float32)
            mb = cv2.dilate((wb[..., 3] > 127).astype(np.uint8), k).astype(np.float32)
        else:
            ma = mb = None
        w_ab, w_ba = self.weights(f_ab, f_ba, ma), self.weights(f_ba, f_ab, mb)
        f_ab, f_ba = f_ab * w_ab[..., None], f_ba * w_ba[..., None]
        # flow from the in-between frame back to A and to B (linear-motion approximation, as in Super SloMo)
        f_t0 = -(1 - g) * g * f_ab + g * g * f_ba
        f_t1 = (1 - g) * (1 - g) * f_ab - g * (1 - g) * f_ba
        H, W = wa.shape[:2]
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        move = lambda img, f: cv2.remap(img, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REFLECT)
        return move(wa, f_t0), move(wb, f_t1)


def misalignment(aligner, wa, wb):
    """Mean length (px) of the forward-backward-consistent flow between two layers inside both subjects' alpha (or
    over the whole frame for RGB): how far apart the textures that get dissolved are. Lower = less ghosting."""
    f_ab, f_ba = aligner.flows(wa[..., :3], wb[..., :3])
    H, W = f_ab.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    back = cv2.remap(f_ba, gx + f_ab[..., 0], gy + f_ab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=(1e4, 1e4))
    ok = np.sum((f_ab + back) ** 2, -1) < 0.01 * (np.sum(f_ab ** 2, -1) + np.sum(back ** 2, -1)) + 1.0
    if wa.shape[2] == 4:
        ok &= (wa[..., 3] > 127) & (wb[..., 3] > 127)
    m = np.linalg.norm(f_ab, axis=-1)[ok]
    return float(m.mean()) if len(m) else float("nan")
