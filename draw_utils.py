"""Draw control points / feature lines on images, for checking correspondences.

Images are numpy arrays (H, W, 3) in RGB (or grayscale), uint8 or float in [0, 1].
The input is never modified; a drawn copy is returned.

By default each point/line gets a color from its index, so point i has the same color
in every image: matching colors that land on different features mean a bad correspondence.

    import draw_utils as du
    du.show(du.draw_points(img_a, pts_a, labels=True), du.draw_points(img_b, pts_b, labels=True))
    du.show(du.draw_lines(img_a, lines_a), du.draw_lines(img_b, lines_b))
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _prepare(img):
    """Copy as a 3-channel image; returns (image, scale) where scale maps 0-255 colors to its range."""
    out = np.array(img, copy=True)
    if out.ndim == 2:
        out = np.repeat(out[..., None], 3, axis=2)
    elif out.shape[2] == 4:
        out = out[..., :3].copy()
    if out.dtype == np.uint8:
        return out, 1.0
    out = out.astype(np.float32)
    return out, (1 / 255 if out.max() <= 1.0 else 1.0)


def _colors(n, color, scale):
    """n colors: one fixed color, a list of per-item colors, or (None) a colormap by index."""
    if color is None:
        cmap = plt.get_cmap("hsv")
        cols = [tuple(int(255 * c) for c in cmap(i / max(n, 1))[:3]) for i in range(n)]
    elif np.ndim(color) == 1:
        cols = [tuple(color)] * n
    else:
        cols = [tuple(c) for c in color]
        if len(cols) != n:
            raise ValueError(f"got {len(cols)} colors for {n} items")
    return [tuple(float(v) * scale for v in c) for c in cols]


def _auto_size(img, size, factor):
    return size if size is not None else max(1, round(max(img.shape[:2]) * factor))


def _text(img, text, pos, color, s):
    font_scale = 0.35 * s
    th = max(1, s // 2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, th, cv2.LINE_AA)


def draw_points(img, points, color=None, radius=None, labels=False, names=None):
    """Draw points on a copy of `img`.

    points: (N, 2) array-like of [x, y] pixel coordinates.
    color:  None (colormap by index), one RGB tuple, or one RGB tuple per point (0-255).
    radius: dot radius in pixels (default scales with the image).
    labels: write each point's index next to it.
    names:  optional list of strings to write instead of indices (implies labels).
    """
    out, scale = _prepare(img)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    r = _auto_size(out, radius, 1 / 250)
    s = max(1, round(max(out.shape[:2]) / 600))
    cols = _colors(len(pts), color, scale)
    for i, ((x, y), c) in enumerate(zip(pts, cols)):
        p = (round(x), round(y))
        cv2.circle(out, p, r + 1, (0, 0, 0), -1, cv2.LINE_AA)  # dark rim so dots show on any background
        cv2.circle(out, p, r, c, -1, cv2.LINE_AA)
        if labels or names is not None:
            _text(out, str(names[i]) if names is not None else str(i), (p[0] + r + 2, p[1] - r - 2), c, s)
    return out


def draw_lines(img, lines, color=None, thickness=None, endpoints=True, labels=False, names=None):
    """Draw line segments on a copy of `img`.

    lines:     (N, 2, 2) array-like of [[x1, y1], [x2, y2]] (the `lines` field of *_lines.json).
    color:     None (colormap by index), one RGB tuple, or one RGB tuple per line (0-255).
    thickness: line width in pixels (default scales with the image).
    endpoints: mark both ends; the start point is filled, the end point is hollow, so
               flipped lines (which Beier-Neely treats differently) are easy to spot.
    labels:    write each line's index at its midpoint.
    names:     optional list of strings to write instead of indices (implies labels).
    """
    out, scale = _prepare(img)
    segs = np.asarray(lines, dtype=np.float64).reshape(-1, 2, 2)
    t = _auto_size(out, thickness, 1 / 600)
    r = t + 2
    s = max(1, round(max(out.shape[:2]) / 600))
    cols = _colors(len(segs), color, scale)
    for i, ((p, q), c) in enumerate(zip(segs, cols)):
        p = (round(p[0]), round(p[1]))
        q = (round(q[0]), round(q[1]))
        cv2.line(out, p, q, c, t, cv2.LINE_AA)
        if endpoints:
            cv2.circle(out, p, r, c, -1, cv2.LINE_AA)
            cv2.circle(out, q, r, c, max(1, t // 2 + 1), cv2.LINE_AA)
        if labels or names is not None:
            mid = ((p[0] + q[0]) // 2, (p[1] + q[1]) // 2)
            _text(out, str(names[i]) if names is not None else str(i), mid, c, s)
    return out


def show(*imgs, titles=None, figsize=None):
    """Show images side by side with matplotlib."""
    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=figsize or (7 * n, 7), squeeze=False)
    for i, (ax, im) in enumerate(zip(axes[0], imgs)):
        im = np.asarray(im)
        if im.dtype != np.uint8:  # floats: show 0-1 as is, rescale 0-255 floats
            im = np.clip(im / 255 if im.max() > 1 else im, 0, 1)
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        if titles:
            ax.set_title(titles[i])
        ax.axis("off")
    fig.tight_layout()
    plt.show()
