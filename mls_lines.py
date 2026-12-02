"""Rigid moving-least-squares deformation with line segments (Schaefer, McPhail & Warren 2006, Sec. 3).

rigid_mls_lines(p_lines, q_lines, shape, step) returns, for every pixel v of an image of `shape`, the point f_r(v)
of the rigid line MLS map taking segments p_i onto segments q_i. Use it for a backward warp: pass the TARGET lines
as p and the SOURCE image's lines as q, then cv2.remap the source image with the result.
"""
import cv2
import numpy as np

GL_T, GL_W = np.polynomial.legendre.leggauss(16)      # Gauss-Legendre nodes/weights on [-1, 1]
FAR_T, FAR_W = np.polynomial.legendre.leggauss(4)

def segment_deltas(v, a, b, kappa=0.1, h_min=1e-3, far_ratio=10.0):
    """delta00, delta01, delta11 of Sec. 3.1 (alpha = 2) for every pixel v and segment a_i -> b_i.

    v: (..., 2) pixel coords; a, b: (N, 2) segment endpoints. Returns three (..., N) float64 arrays.
    float64 throughout: the closed form subtracts large, nearly equal terms.

    Three ways of evaluating the same integrals, each used where it is accurate
    (all checked against brute-force integration to ~1e-9 relative error):
      1. Appendix B closed form: everywhere except the two cases below.
      2. v nearly in line with the segment, beyond an endpoint: the closed form cancels
         catastrophically (Delta -> 0). Substitute y = 1/x and use 16-point Gauss-Legendre.
      3. v far from the segment (> far_ratio * length): the closed form loses precision; the
         integrand is nearly constant there, so 4-point Gauss-Legendre in t is accurate.
    """
    v = np.asarray(v, np.float64)[..., None, :]          # (..., 1, 2) against (N, 2) segments
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    e = b - a
    L = np.linalg.norm(e, axis=-1)                       # |p_i'(t)| = segment length
    u = e / L[:, None]                                   # unit vector along each segment
    n = np.stack([-u[:, 1], u[:, 0]], -1)                # unit normal (u_perp)

    # Work in each segment's own frame: v - a = s*u + h*n.
    r = v - a
    s = (r * u).sum(-1)                                  # how far along the line v is (0 at a, L at b)
    h = (r * n).sum(-1)                                  # signed distance of v from the line
    # p_i(t) - v = (tL - s) u - h n, so with x = tL - s:  |p_i(t) - v|^2 = x^2 + h^2,  x in [-s, L - s]
    x0, x1 = -s, L - s
    outside = (x0 > 0) | (x1 < 0)                        # v is beyond an endpoint (x never 0)
    xmin = np.minimum(np.abs(x0), np.abs(x1))
    dist = np.sqrt(np.where(outside, xmin, 0.0) ** 2 + h**2)   # distance from v to the segment
    far = dist > far_ratio * L
    collinear = outside & (np.abs(h) < kappa * xmin) & ~far
    # v on the segment itself: the weights are infinite there and "f interpolates the line
    # segments" (Appendix B). Keep a tiny distance so they stay finite but dominant.
    h = np.where(~outside & (np.abs(h) < h_min), np.where(h < 0, -h_min, h_min), h)

    # 1. Appendix B. In the segment frame a - v = (-s, -h), b - v = (L - s, -h).
    av = np.stack([-s, -h], -1)
    bv = np.stack([L - s, -h], -1)
    D = -h * L                                           # Delta_i = (a_i - v)_perp (a_i - b_i)^T
    cross = av[..., 0] * bv[..., 1] - av[..., 1] * bv[..., 0]
    th = np.arctan2(cross, (av * bv).sum(-1))            # theta_i: the angle the segment subtends at v
    b00 = (av * av).sum(-1)                              # beta00 = (a - v)(a - v)^T
    b11 = (bv * bv).sum(-1)                              # beta11 = (v - b)(v - b)^T
    b01 = -(av * bv).sum(-1)                             # beta01 = (a - v)(v - b)^T
    with np.errstate(divide="ignore", invalid="ignore"):
        k = L / (2 * D**2)                               # |a - b| / (2 Delta^2)
        d00 = k * (b01 / b00 - b11 * th / D)
        d01 = k * (1 - b01 * th / D)
        d11 = k * (b01 / b11 - b00 * th / D)

    # 2. Nearly collinear, beyond an endpoint. x has one sign on the whole segment, so y = 1/x is
    #    finite and the integrand  t-poly * y^2 / (1 + h^2 y^2)^2  is smooth in y.  (Rare pixels.)
    if collinear.any():
        idx = np.nonzero(collinear)
        sc, hc, Lc = s[idx], h[idx], np.broadcast_to(L, s.shape)[idx]
        y0, y1 = 1 / (Lc - sc), 1 / (-sc)                # y runs over [1/x1, 1/x0]
        ym, yr = (y0 + y1) / 2, (y1 - y0) / 2
        y = ym[:, None] + yr[:, None] * GL_T
        t = (1 / y + sc[:, None]) / Lc[:, None]
        g = y**2 / (1 + (hc[:, None] * y) ** 2) ** 2 * (yr[:, None] * GL_W)
        d00[idx] = (g * (1 - t) ** 2).sum(-1)
        d01[idx] = (g * t * (1 - t)).sum(-1)
        d11[idx] = (g * t**2).sum(-1)

    # 3. Far away: w_i(t) = L / (x^2 + h^2)^2 is nearly constant, 4 nodes are plenty.
    t = (FAR_T + 1) / 2                                  # nodes mapped to [0, 1]
    x = t * L[:, None] - s[..., None]
    g = L[:, None] / (x**2 + h[..., None] ** 2) ** 2 * (FAR_W / 2)
    d00 = np.where(far, (g * (1 - t) ** 2).sum(-1), d00)
    d01 = np.where(far, (g * t * (1 - t)).sum(-1), d01)
    d11 = np.where(far, (g * t**2).sum(-1), d11)
    return d00, d01, d11


def rigid_lines_at(v_all, a, b, c, d, chunk_rows=32):
    """Rigid line MLS f_r(v) (Sec. 3.3 + eq. 8) at the given coordinates.

    v_all: (H, W, 2) coordinates [x, y]. Segments p_i: a_i -> b_i map to q_i: c_i -> d_i, (N, 2) each.
    """
    out = np.empty(v_all.shape, np.float32)
    for y0 in range(0, v_all.shape[0], chunk_rows):       # row blocks: arrays are (rows, W, N)
        v = v_all[y0:y0 + chunk_rows]
        d00, d01, d11 = segment_deltas(v, a, b)

        # Centroids, Sec. 3.1: endpoint a_i is weighted by (d00 + d01), endpoint b_i by (d01 + d11).
        wa, wb = d00 + d01, d01 + d11
        wsum = (wa + wb).sum(-1, keepdims=True)           # sum_i d00 + 2 d01 + d11
        p_star = (wa @ a + wb @ b) / wsum
        q_star = (wa @ c + wb @ d) / wsum
        ah = a - p_star[..., None, :]; bh = b - p_star[..., None, :]   # a_hat, b_hat   (rows, W, N, 2)
        ch = c - q_star[..., None, :]; dh = d - q_star[..., None, :]   # c_hat, d_hat

        # f_vec = sum_j (c_hat d_hat) A_j, with A_j from eq. (14). As in the point notebook, pull
        # M(v - p*) out of the sum. W_j mixes the endpoints:
        #   (c_hat, d_hat) W_j = (d00 c_hat + d01 d_hat,  d01 c_hat + d11 d_hat) =: (U1, U2)
        # and the stacked [a_hat; -a_hat_perp; b_hat; -b_hat_perp] gives
        #   U1 M(a_hat) + U2 M(b_hat),   where  u M(x) = (u . x,  u_x x_y - u_y x_x).
        U1 = d00[..., None] * ch + d01[..., None] * dh
        U2 = d01[..., None] * ch + d11[..., None] * dh
        s1 = ((U1 * ah).sum(-1) + (U2 * bh).sum(-1)).sum(-1)
        s2 = (U1[..., 0] * ah[..., 1] - U1[..., 1] * ah[..., 0]
              + U2[..., 0] * bh[..., 1] - U2[..., 1] * bh[..., 0]).sum(-1)
        dv = v - p_star
        f_vec = np.stack([s1 * dv[..., 0] + s2 * dv[..., 1],      # (s1, s2) M(v - p*)
                          s1 * dv[..., 1] - s2 * dv[..., 0]], -1)

        # eq. (8), exactly as for points: keep the rotation, drop the similarity scale.
        f_len = np.linalg.norm(f_vec, axis=-1, keepdims=True)
        out[y0:y0 + chunk_rows] = (np.linalg.norm(dv, axis=-1, keepdims=True) * f_vec
                                   / np.maximum(f_len, 1e-12) + q_star)
    return out


def rigid_mls_lines(p_lines, q_lines, shape, step=4):
    """Rigid line MLS for every pixel of an image of `shape` -> (h, w, 2) float32 [x, y].

    p_lines, q_lines: (N, 2, 2) corresponding segments [[x1, y1], [x2, y2]] (the `lines` field).
    step: evaluate f on a grid every `step` px and fill in bilinearly, as the paper does (Sec. 4:
          "we approximate the image with a grid and apply the deformation function to each
          vertex"). step=4 is ~16x faster than step=1 with mean error < 0.01 px; the largest
          differences (a few px) are on the rare pixels right next to a segment whose two ends
          moved very differently. step=1 evaluates every pixel exactly.
    """
    p_lines = np.asarray(p_lines, np.float64)
    q_lines = np.asarray(q_lines, np.float64)
    keep = np.linalg.norm(p_lines[:, 1] - p_lines[:, 0], axis=-1) > 1e-6   # zero-length: no direction
    a, b = p_lines[keep, 0], p_lines[keep, 1]
    c, d = q_lines[keep, 0], q_lines[keep, 1]

    h, w = shape[:2]
    gh, gw = -(-(h - 1) // step) + 1, -(-(w - 1) // step) + 1             # grid covers [0, w-1] x [0, h-1]
    Y, X = np.meshgrid(np.arange(gh) * step, np.arange(gw) * step, indexing="ij")
    coarse = rigid_lines_at(np.stack([X, Y], -1).astype(np.float64), a, b, c, d)
    if step == 1:
        return coarse[:h, :w]
    # bilinear fill: pixel (x, y) sits at (x/step, y/step) in the coarse grid
    Yf, Xf = np.mgrid[0:h, 0:w].astype(np.float32) / step
    return np.stack([cv2.remap(coarse[..., k], Xf, Yf, cv2.INTER_LINEAR) for k in range(2)], -1)
