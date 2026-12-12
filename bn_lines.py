"""Beier-Neely line warp (Feature-Based Image Metamorphosis, 1992) as an alternative to rigid MLS (mls_lines.py).

beier_neely_lines(dest_lines, src_lines, shape, step) returns the source point of every pixel, like rigid_mls_lines. It
is the warp() of old/morph.ipynb, returning the coordinates instead of the warped image.
"""
import cv2
import numpy as np


def beier_neely_lines(dest_lines, src_lines, shape, step=4, a=1.0, b=2.0, p=0.0):
    """(h, w, 2) float32 [x, y]: where each pixel of the warped image comes from. Lines (N, 2, 2); a, b, p: the
    paper's line weight (length^p / (a + dist))^b."""
    dest_lines, src_lines = np.asarray(dest_lines, np.float32), np.asarray(src_lines, np.float32)
    h, w = shape[:2]
    Y, X = np.mgrid[0:h:step, 0:w:step].astype(np.float32)
    sum_x, sum_y, wsum = np.zeros_like(X), np.zeros_like(X), np.zeros_like(X)
    for (P, Q), (Ps, Qs) in zip(dest_lines, src_lines):
        d, ds = Q - P, Qs - Ps
        length, length_s = np.linalg.norm(d), np.linalg.norm(ds)
        if length < 1e-6 or length_s < 1e-6:                    # a point has no direction to warp by
            continue
        dX, dY = X - P[0], Y - P[1]
        u = (dX * d[0] + dY * d[1]) / length ** 2
        v = (dX * d[1] - dY * d[0]) / length
        x_src = Ps[0] + u * ds[0] + v * ds[1] / length_s
        y_src = Ps[1] + u * ds[1] - v * ds[0] / length_s
        dist = np.where(u < 0, np.hypot(dX, dY), np.where(u > 1, np.hypot(X - Q[0], Y - Q[1]), np.abs(v)))
        weight = (length ** p / (a + dist)) ** b
        sum_x += (x_src - X) * weight
        sum_y += (y_src - Y) * weight
        wsum += weight
    dx = cv2.resize(sum_x / wsum, (w, h), interpolation=cv2.INTER_LINEAR)
    dy = cv2.resize(sum_y / wsum, (w, h), interpolation=cv2.INTER_LINEAR)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return np.stack([gx + dx, gy + dy], -1)


def well_matched(la, lb, min_length=4, min_cos=0.6, max_ratio=2):
    """(N,) bool for line tracks la, lb (n, N, 2, 2): lines that in no frame nearly vanish, or turn or stretch a lot
    between A and B. Beier-Neely extrapolates along every line, so a bad one bends the image far away from it. Decided
    for the whole blend, so that no line comes and goes."""
    da, db = la[:, :, 1] - la[:, :, 0], lb[:, :, 1] - lb[:, :, 0]
    na, nb = np.linalg.norm(da, axis=-1), np.linalg.norm(db, axis=-1)
    cos = (da * db).sum(-1) / np.maximum(na * nb, 1e-9)
    ratio = np.maximum(na, nb) / np.maximum(np.minimum(na, nb), 1e-9)
    return ((np.minimum(na, nb) > min_length) & (cos > min_cos) & (ratio < max_ratio)).all(0)


def drop_bad_lines(handles):
    """build_morph_lines() handles without the badly matched lines. A layer or the body keeps all of its lines if it
    would be left with none."""
    la, lb = handles["lines_a"], handles["lines_b"]
    keep = well_matched(la, lb)
    layers = handles.get("layers") or []
    body = np.setdiff1d(np.arange(len(keep)), np.concatenate([l["sel"] for l in layers]) if layers else [])
    for sel in [body] + [l["sel"] for l in layers]:
        if not keep[sel].any():
            keep[sel] = True
    new = np.cumsum(keep) - 1
    print(f"Dropped {int((~keep).sum())} of {len(keep)} line handles as bad matches")
    return dict(handles, lines_a=la[:, keep], lines_b=lb[:, keep],
                names=[nm for nm, k in zip(handles["names"], keep) if k],
                n_skeleton=int(keep[:handles["n_skeleton"]].sum()),
                layers=[dict(l, sel=new[l["sel"][keep[l["sel"]]]]) for l in layers])
