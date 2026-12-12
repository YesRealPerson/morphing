"""Pipeline step 3: render a chain (chain.json from utils.match.chain) as one video.

The output plays the first video in the chain, morphs into the next at each cut (utils.mls.render), and ends with
the last video. Videos the chain flips (chain.json "mirrored") play flipped left-right throughout. Frames are tagged
with the video names, and each morph with "<from>-><to>". Besides the chain video, <name>_cut<k>_clip.mp4 holds
cut k's morph with up to clip_sec seconds before and after it, never reaching into another morph.
"""
import gc
from pathlib import Path

from ..sapiens.keypoints import swap_arms
from ..video_io import open_writer, short_name
from .plan import MorphConfig, Pair
from .render import FixedSizeWriter, prepare_morph, render_morph


class _ClipTap:
    """Passes frames on to a writer and also copies output frame ranges [start, stop) to their own files."""

    def __init__(self, writer, clips, fps):
        self.writer, self.clips, self.fps, self.i, self.open = writer, clips, fps, 0, {}

    def append_data(self, f):
        self.writer.append_data(f)
        for k, (path, start, stop) in enumerate(self.clips):
            if start <= self.i < stop:
                if k not in self.open:
                    self.open[k] = open_writer(path, self.fps)
                self.open[k].append_data(f)
            elif self.i >= stop and k in self.open:
                self.open.pop(k).close()
        self.i += 1

    def close(self):
        for w in self.open.values():
            w.close()
        self.open = {}


def chain_layout(chain, videos, context=None):
    """For each cut: (first A frame written, end of the B frames written (exclusive) or None for the end of the
    video, output index of the first blend frame, plain frames before the blend, plain frames after it)."""
    s = chain["settings"]
    n = (s["overlap"] - 1) * s["frame_stride"] + 1
    cuts, out, g = chain["cuts"], [], 0
    for k, c in enumerate(cuts):
        a0, b0 = c["start_a"]["frame"], c["start_b"]["frame"]
        vb = videos[c["video_b"]]
        a_from = a0 if k > 0 else 0 if context is None else max(0, a0 - context)
        last = k + 1 == len(cuts)
        b_until = cuts[k + 1]["start_a"]["frame"] if not last else None if context is None else b0 + n + context
        pre = a0 - a_from if k == 0 else out[-1][4]
        post = (min(b_until, vb.frame_count) if b_until is not None else vb.frame_count) - b0 - n
        g += pre if k == 0 else n + pre
        out.append((a_from, b_until, g, pre, post))
    return out


def blend_frames(chain, margin=15):
    """{video: frame indices} in and up to `margin` frames around the morphs: the ones whose keypoints shape them."""
    s = chain["settings"]
    n = (s["overlap"] - 1) * s["frame_stride"] + 1
    out = {}
    for c in chain["cuts"]:
        for v, start in ((c["video_a"], c["start_a"]["frame"]), (c["video_b"], c["start_b"]["frame"])):
            out.setdefault(v, set()).update(range(start - margin, start + n + margin))
    return out


def morph_chain(videos, poses, chain, cfg: MorphConfig, out_path, context=None, clip_sec=3.0):
    """Render the chain. videos/poses: {posix path: Video / pose dict} for every video in it, already flipped
    (utils.sapiens.pose.oriented) where chain["mirrored"] says so. context: None for all of the first video before
    the first morph and of the last after the last, else this many frames."""
    s = chain["settings"]
    overlap, stride = s["overlap"], s["frame_stride"]
    n = (overlap - 1) * stride + 1
    out_path = Path(out_path)
    first = videos[chain["videos"][0]]
    layout = chain_layout(chain, videos, context)
    clips = []
    for k, (_, _, g, pre, post) in enumerate(layout, 1):
        c = int(round(clip_sec * first.fps))
        if c > 0:
            clips.append((out_path.with_name(f"{out_path.stem}_cut{k}_clip{out_path.suffix}"),
                          g - min(c, pre), g + n + min(c, post)))
    with open_writer(out_path, first.fps) as w:
        tap = _ClipTap(w, clips, first.fps)
        writer = FixedSizeWriter(tap)
        try:
            for k, (c, (a_from, b_until, _, _, _)) in enumerate(zip(chain["cuts"], layout), 1):
                ka, kb = c["video_a"], c["video_b"]
                na, nb = (short_name(Path(k).stem, 24) + (" mirrored" if getattr(videos[k], "mirrored", False) else "")
                          for k in (ka, kb))
                print(f"--- cut {k}/{len(layout)}: {na} {c['start_a']['time']:.2f}s -> {nb} {c['start_b']['time']:.2f}s ---")
                pose_a = swap_arms(poses[ka]) if c.get("swap_arms") else poses[ka]      # set by hand in chain.json
                plan, hd = prepare_morph(Pair(videos[ka], pose_a, videos[kb], poses[kb], frame_stride=stride),
                                         c["start_a"]["frame"], c["start_b"]["frame"], cfg, overlap,
                                         (na, nb, f"{na}->{nb}"))
                render_morph(plan, hd, writer, a_from, b_until)
                plan = hd = None
                gc.collect()
        finally:
            tap.close()
    print("Saved:", out_path)
    for path, _, _ in clips:
        print("Saved clip:", path)
