"""Delaunay triangle-mesh warp as an alternative to rigid MLS (mls_lines.py), on points found from the pose.

point_handles() turns the line handles of a blend (skeleton bones and silhouette pieces, build_morph_lines()) into point
handles: the line ends, plus points along each bone so that triangles do not reach across a limb. One set of points is
used for the whole blend, without points that nearly coincide or that fold the mesh over.

delaunay_points(dest, src, shape) returns the source point of every pixel, like rigid_mls_lines. The in-between points
are triangulated and the triangles are reused for the source, so A and B, which are warped onto the same in-between
points, always share one mesh. Each triangle is an affine map.

Points are kept as zero-length lines (N, 2, 2), so that the layers, the interpolation and the drawing need no changes.
"""
import cv2
import numpy as np
from matplotlib.tri import Triangulation


def with_ring(dest, srcs, shape):
    """dest (N, 2) and each of srcs (N, 2) with 8 points added around the image. In a source they follow the similarity
    (shift, turn, scale) that best fits its points, so that an arm layer's surroundings move along with the arm."""
    h, w = shape[:2]
    lo = np.minimum(dest.min(0), 0) - 0.1 * h
    hi = np.maximum(dest.max(0), [w, h]) + 0.1 * h
    mid = (lo + hi) / 2
    ring = np.array([[x, y] for y in (lo[1], mid[1], hi[1]) for x in (lo[0], mid[0], hi[0])])[[0, 1, 2, 3, 5, 6, 7, 8]]
    c = dest.mean(0)
    z = (dest - c) @ [1, 1j]
    out = []
    for s in srcs:
        cs = s.mean(0)
        den = (np.abs(z) ** 2).sum()
        m = (np.conj(z) * ((s - cs) @ [1, 1j])).sum() / den if den > 1e-6 else 1.0
        r = m * ((ring - c) @ [1, 1j])
        out.append(np.concatenate([s, np.stack([r.real, r.imag], 1) + cs]))
    return np.concatenate([dest, ring]), out


def signed_area(p, tri):
    """Twice the signed area of each triangle."""
    u, v = p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def delaunay_points(dest_lines, src_lines, shape, step=None):
    """(h, w, 2) float32 [x, y]: where each pixel of the warped image comes from. Points as zero-length lines
    (N, 2, 2). Exact at every pixel; step is ignored (it is there to match rigid_mls_lines)."""
    h, w = shape[:2]
    dest, (src,) = with_ring(np.asarray(dest_lines, float)[:, 0], [np.asarray(src_lines, float)[:, 0]], shape)
    mesh = Triangulation(dest[:, 0], dest[:, 1])
    tri = mesh.triangles
    # affine map of each triangle: src = [x, y, 1] @ M
    M = np.linalg.solve(np.concatenate([dest[tri], np.ones((len(tri), 3, 1))], -1), src[tri])
    X, Y = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    m = M[mesh.get_trifinder()(X, Y)]                           # the ring encloses the image: no pixel is outside
    return (X[..., None] * m[..., 0, :] + Y[..., None] * m[..., 1, :] + m[..., 2, :]).astype(np.float32)


def _spread(pa, pb, order, min_dist):
    """Indices, taken in `order`, of points that stay min_dist px from every point taken before, in all frames of both
    tracks (n, M, 2)."""
    kept = []
    for i in order:
        if all(min(np.linalg.norm(p[:, i] - p[:, j], axis=-1).min() for p in (pa, pb)) >= min_dist for j in kept):
            kept.append(i)
    return np.array(kept, int)


def _unfold(pa, pb, g, joint, shape, label):
    """Boolean mask of the points (n, M, 2) that are left after removing, one at a time, the point in the most triangles
    that are turned over in A or B in any frame. Joints count for less, so they go last."""
    keep = np.ones(pa.shape[1], bool)
    while keep.sum() > 3:
        idx = np.nonzero(keep)[0]
        votes = np.zeros(len(idx) + 8)
        for k in range(len(pa)):
            a, b = pa[k, idx], pb[k, idx]
            d, srcs = with_ring((1 - g[k]) * a + g[k] * b, [a, b], shape)
            tri = Triangulation(d[:, 0], d[:, 1]).triangles
            sign = np.sign(signed_area(d, tri))
            for s in srcs:
                np.add.at(votes, tri[signed_area(s, tri) * sign < -1], 1)
        votes = votes[:len(idx)] * np.where(joint[idx], 0.4, 1)
        if votes.max() == 0:
            break
        keep[idx[np.argmax(votes)]] = False
    print(f"Delaunay {label}: {keep.sum()} of {len(keep)} points kept, the rest fold the mesh")
    return keep


def point_handles(handles, g, shape, min_dist=10, bone_points=3):
    """build_morph_lines() handles with points in place of the lines. g (n,): how far the shape has moved from A to B
    in each blend frame; bone_points: points added along each bone."""
    la, lb, n_skel = handles["lines_a"], handles["lines_b"], handles["n_skeleton"]
    layers = handles.get("layers") or []
    in_layer = np.full(la.shape[1], -1)
    for i, l in enumerate(layers):
        in_layer[l["sel"]] = i
    inner = np.linspace(0, 1, bone_points + 2)[1:-1]
    spec = [(i, u, 0) for i in range(n_skel) for u in (0.0, 1.0)]                       # (line, position, rank)
    spec += [(i, u, 1) for i in range(n_skel, la.shape[1]) for u in (0.0, 1.0)]
    spec += [(i, u, 2) for i in range(n_skel) for u in inner]
    line, u, rank = (np.array(c) for c in zip(*spec))
    at = lambda l: l[:, line, 0] * (1 - u[:, None]) + l[:, line, 1] * u[:, None]
    pa, pb = at(la), at(lb)
    chosen = []
    for i in range(-1, len(layers)):                            # -1: the body
        sel = np.nonzero(in_layer[line] == i)[0]                # already in order of rank
        sel = _spread(pa, pb, sel, min_dist)
        if len(sel):
            label = "body" if i < 0 else f"{layers[i]['side']} arm"
            sel = sel[_unfold(pa[:, sel], pb[:, sel], g, rank[sel] == 0, shape, label)]
        chosen.append(sel)
    idx = np.concatenate(chosen)
    owner = np.concatenate([np.full(len(c), i - 1) for i, c in enumerate(chosen)])
    order = np.argsort(line[idx] >= n_skel, kind="stable")      # skeleton points first, as in the line handles
    idx, owner = idx[order], owner[order]
    as_lines = lambda p: np.repeat(p[:, idx, None], 2, axis=2)
    return dict(handles, lines_a=as_lines(pa), lines_b=as_lines(pb), n_skeleton=int((line[idx] < n_skel).sum()),
                names=[f"{handles['names'][line[i]]}@{u[i]:.2f}" for i in idx],
                layers=[dict(l, sel=np.nonzero(owner == i)[0]) for i, l in enumerate(layers)])


def draw_mesh(img, lines, layers=()):
    """img with the mesh over the points: the body's white, each layer's ([(point indices, mask)]) orange."""
    out = np.ascontiguousarray(img).copy()
    sels = [sel for sel, _ in layers]
    body = np.setdiff1d(np.arange(len(lines)), np.concatenate(sels) if sels else [])
    for sel, color in [(body, (255, 255, 255))] + [(s, (255, 140, 0)) for s in sels]:
        p, _ = with_ring(np.asarray(lines, float)[sel, 0], [], img.shape)
        edges = Triangulation(p[:, 0], p[:, 1]).edges
        if color != (255, 255, 255):                            # the ring of a layer would only clutter the body
            edges = edges[(edges < len(sel)).all(1)]
        for i, j in edges:
            cv2.line(out, tuple(int(c) for c in p[i]), tuple(int(c) for c in p[j]), color, 1, cv2.LINE_AA)
        for q in p[:len(sel)]:
            cv2.circle(out, tuple(int(c) for c in q), 3, color, -1, cv2.LINE_AA)
    return out
