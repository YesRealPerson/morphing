"""One rigid line MLS morph: video A up to a matched frame, the morph of A[a0:a0+n] into B[b0:b0+n], then video B.

For each blend frame k (A frame a0+k with B frame b0+k, dissolve weight t = k / (n-1)) both frames are warped
with rigid line MLS onto in-between line handles (1-g) lines_A + g lines_B, aligned with each other by optical flow
and cross-dissolved. Line handles are the skeleton bones, plus handles from the segmentation (see
MorphConfig.seg_handles). With output "full" the subject is cut out, morphed in a subject-centred crop and pasted back
onto a background dissolved between the two videos, at a position interpolated between A's and B's.
"""
import cv2
import numpy as np
from tqdm.auto import tqdm

from ..video_io import even_crop
from .flow import FlowAligner
from .handles import build_morph_lines, frame_layers
from .plan import MorphConfig, Pair, build_transition_plan, geometry_weight, mls_morph_pair, prepare, tag
from .scene import build_scene, center_crop, clean_edges, compose_full_frame, follow_path, frame_alphas


def prepare_morph(pair: Pair, frame_a, frame_b, cfg: MorphConfig, overlap, labels=("A", "B", "MLS")):
    """Plan + line handles (+ background scene) for morphing pair.video_a at frame_a into pair.video_b at frame_b."""
    plan = build_transition_plan(pair, frame_a, frame_b, cfg, overlap)
    plan["labels"] = labels
    handles = build_morph_lines(plan)
    if cfg.full:
        plan["scene"] = build_scene(plan)
        if cfg.output == "center" and cfg.center_follow:
            plan["center_path"] = follow_path(plan)
    n_skel = handles["n_skeleton"]
    print(f"A frame {plan['a0']} <-> B frame {plan['b0']} | {plan['n_blend']} blend frames | "
          f"{len(handles['names'])} line handles ({n_skel} skeleton bones + {len(handles['names']) - n_skel} segmentation)")
    return plan, handles


def render_morph(plan, handles, writer, a_from=0, b_until=None):
    """Write A frames a_from .. a0-1, the MLS morph of A[a0:a0+n] into B[b0:b0+n], then B frames b0+n .. b_until-1
    (b_until None: to the end of B) to `writer` (anything with append_data)."""
    cfg, pair = plan["cfg"], plan["pair"]
    va, vb = pair.video_a, pair.video_b
    a0, b0, n, w_b = plan["a0"], plan["b0"], plan["n_blend"], plan["w_b"]
    lab_a, lab_b, lab_m = plan["labels"]
    path = plan.get("center_path")
    size = cfg.center_crop_size if cfg.output == "center" else None
    fin = lambda f, j: center_crop(f, size, None if path is None else path[min(j, len(path) - 1)])
    size_a = (va.width, va.height)
    as_a_size = lambda f: f if (f.shape[1], f.shape[0]) == size_a else cv2.resize(f, size_a)
    lines_a, lines_b = handles["lines_a"], handles["lines_b"]
    aligner = FlowAligner(cfg) if cfg.flow_align else None

    gen_b = vb.iter_frames(start=b0, stop=b_until)
    for idx, frame_a in tqdm(va.iter_frames(start=a_from, stop=a0 + n), total=a0 + n - a_from, desc="MLS morph: A + morph"):
        if idx < a0:
            writer.append_data(tag(fin(even_crop(frame_a), idx) if cfg.full else prepare(frame_a, idx, "A", plan),
                                   lab_a, plan))
            continue
        k = idx - a0
        idx_b, frame_b = next(gen_b)
        t = float(w_b[k])
        lay_a, lay_b = frame_layers(handles, k)
        if cfg.full:
            pa, pb = frame_alphas(plan, handles, frame_a, idx, frame_b, idx_b)
            (ca, ma), (cb, mb) = (clean_edges(f, m, cfg.edge_clean) for f, m in ((frame_a, pa), (frame_b, pb)))
            fa = np.dstack([prepare(ca, idx, "A", plan, cv2.BORDER_REPLICATE), prepare(ma, idx, "A", plan)])
            fb = np.dstack([prepare(cb, idx_b, "B", plan, cv2.BORDER_REPLICATE), prepare(mb, idx_b, "B", plan)])
        else:
            fa, fb = prepare(frame_a, idx, "A", plan), prepare(frame_b, idx_b, "B", plan)
        img, _, _, _ = mls_morph_pair(fa, fb, lines_a[k], lines_b[k], t, cfg.mls_step, cfg.geom_ramp,
                                      lay_a, lay_b, aligner, cfg.dissolve_window, cfg.dissolve_bands)
        if cfg.full:
            img = fin(compose_full_frame(img, (frame_a, pa), (frame_b, pb), idx, idx_b, k, t,
                                         geometry_weight(t, cfg.geom_ramp), plan), idx)
        writer.append_data(tag(img, lab_m, plan))
    n_rest = (vb.frame_count if b_until is None else min(b_until, vb.frame_count)) - b0 - n
    for idx_b, frame_b in tqdm(gen_b, total=max(n_rest, 0), desc="MLS morph: rest of B"):
        writer.append_data(tag(fin(even_crop(as_a_size(frame_b)), a0 + idx_b - b0) if cfg.full
                               else prepare(frame_b, idx_b, "B", plan), lab_b, plan))


class FixedSizeWriter:
    """Resizes every frame to the first frame's size (the videos may differ)."""

    def __init__(self, writer):
        self.writer, self.size = writer, None

    def append_data(self, f):
        if self.size is None:
            self.size = (f.shape[1], f.shape[0])
        elif (f.shape[1], f.shape[0]) != self.size:
            f = cv2.resize(f, self.size)
        self.writer.append_data(f)
