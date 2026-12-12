"""Video reading and writing shared by the pipeline steps."""
import re
from pathlib import Path

import cv2
import imageio
import numpy as np

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


class Video:
    """Lightweight video handle (video stream only, audio is dropped). Frames are RGB uint8."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video not found: {self.path}")
        if self.path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported extension '{self.path.suffix}'. Use {sorted(SUPPORTED_EXTENSIONS)}")
        cap = self._open()
        if not cap.isOpened():
            raise IOError(f"OpenCV could not open {self.path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, bgr = cap.read()  # measure size from a real (orientation-corrected) frame
        cap.release()
        if not ok:
            raise IOError(f"Could not read first frame of {self.path}")
        self.height, self.width = bgr.shape[:2]

    def _open(self):
        cap = cv2.VideoCapture(str(self.path))
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):  # honour phone rotation metadata (common in .MOV)
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        return cap

    @property
    def duration(self):
        return self.frame_count / self.fps

    def iter_frames(self, start=0, stop=None):
        """Yield (frame_index, RGB frame) sequentially for start <= index < stop (decodes from 0, frame-accurate)."""
        cap = self._open()
        try:
            idx = 0
            while stop is None or idx < stop:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx >= start:
                    yield idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                idx += 1
        finally:
            cap.release()

    def get_frames(self, ids):
        """{frame_index: RGB frame} for the requested indices."""
        wanted = set(int(i) for i in ids)
        return {idx: f for idx, f in self.iter_frames(stop=max(wanted) + 1) if idx in wanted}

    def __repr__(self):
        return (f"Video({self.path.name}, {self.width}x{self.height}, {self.fps:.2f} fps, "
                f"{self.frame_count} frames, {self.duration:.2f}s)")


def even_crop(frame):
    """H.264 (yuv420p) needs even dimensions."""
    h, w = frame.shape[:2]
    return np.ascontiguousarray(frame[: h - h % 2, : w - w % 2])


def open_writer(path, fps):
    """Browser-playable H.264 writer via imageio-ffmpeg."""
    return imageio.get_writer(str(path), format="FFMPEG", mode="I", fps=float(fps), codec="libx264",
                              quality=8, macro_block_size=1, pixelformat="yuv420p")


def short_name(stem, n=20):
    """ASCII-only, at most n characters: for folder names (Windows paths are limited to 260 characters) and for
    on-frame labels (OpenCV cannot draw emoji or other non-ASCII text)."""
    s = re.sub(r"[^\w\-]+", "_", stem.encode("ascii", "ignore").decode()).strip("_")
    return s[:n].rstrip("_") or "video"


def draw_label(img, text):
    """Burn a small tag into the top-left corner (in place) and return the image."""
    cv2.putText(img, text, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 0), 3, cv2.LINE_AA)
    return img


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
