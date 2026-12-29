"""Muscles, tendons and bones under the skin, drawn as real height on a finer mesh of the body (close to the camera only).
A limb is unrolled: u runs along the bone from joint to joint, phi around it (0 front, 90 outside, 180 back, -90 inside). Every entry is a swelling
or a groove: (height mm, u, phi, half length in u, half width in degrees, degrees that the line turns per unit of u)."""
import numpy as np
from body import nz, ARM_L, ARM_R, B_PEL, B_MID, B_CHE, B_NECK, B_HEAD, B_FAL, B_FAR, B_T1L, B_T1R, B_T2L, B_T2R, B_THL, B_THR, B_H0L, B_H0R, B_HHL, B_HHR, B_SHL, B_SHR
from player import NCK, SHL, SHR, ELL, ELR, WRL, WRR, HPL, HPR, KNL, KNR, ANL, ANR

F = np.float32
UPPER = [(2.6, .58, 0, .22, 38, 0), (-2.4, .62, 72, .26, 13, -10), (-2.2, .62, -76, .28, 13, 10), (2.6, .46, 128, .20, 26, 10), (2.2, .48, -150, .20, 24, 0), (-1.8, .78, 176, .14, 20, 0),
         (2.4, .14, 85, .20, 50, 0), (-2.6, .44, 48, .13, 12, 60), (-2.4, .44, 122, .13, 12, -60), (1.2, .92, 0, .06, 14, 0)]
FORE = [(3.0, .20, 48, .17, 26, -60), (2.2, .32, 122, .19, 24, 10), (-2.2, .30, 86, .22, 11, -30), (-2.0, .42, 168, .34, 9, 0), (2.0, .28, -62, .18, 34, 0), (-1.6, .22, -8, .14, 16, 0),
        (.9, .74, -14, .20, 7, 0), (.9, .74, 12, .20, 6, 0), (-2.6, .06, 128, .05, 18, 0), (1.6, .94, 150, .035, 22, 0)]
THIGH = [(2.8, .46, 6, .24, 20, 0), (-1.8, .62, 28, .22, 9, -20), (3.0, .58, 56, .24, 24, 0), (-2.6, .58, 92, .30, 11, 0), (3.6, .865, -38, .075, 22, 0), (-1.8, .70, -14, .16, 9, -40), (-2.2, .46, -72, .26, 13, 40),
         (2.2, .52, 140, .24, 24, 0), (2.0, .52, -150, .24, 24, 0), (-1.8, .60, 178, .26, 11, 0), (-2.2, .90, 34, .05, 15, 0), (4.0, .985, 0, .042, 24, 0), (-2.4, .99, 48, .040, 14, 0), (-2.4, .99, -50, .040, 14, 0)]
SHIN = [(1.6, .055, 0, .035, 11, 0), (1.8, .11, 0, .022, 16, 0), (1.3, .45, -10, .32, 7, 0), (2.0, .28, 26, .20, 17, 0), (-1.8, .36, 52, .26, 9, 0), (1.5, .36, 78, .24, 15, 0), (4.0, .25, -146, .15, 26, 0), (3.2, .22, 148, .14, 24, 0),
        (-2.0, .24, 180, .16, 10, 0), (-2.4, .47, -140, .045, 34, 0), (-2.0, .43, 146, .045, 30, 0), (-1.8, .42, 106, .22, 9, 0), (-1.8, .42, -104, .24, 10, 0), (2.0, .86, 180, .12, 15, 0), (-3.0, .88, 140, .10, 16, 0), (-3.0, .88, -140, .10, 16, 0)]


def _limb(v, a, b, front, side, table):
    d = b - a
    L = np.linalg.norm(d)
    d = d / L
    f = nz(front - d * (front @ d))
    s = np.cross(d, f)
    s = s * np.sign(s @ side)
    q = v - a
    u = q @ d / L
    phi = np.degrees(np.arctan2(q @ s, q @ f))
    h = np.zeros(len(v))
    for z, u0, p0, su, sp, turn in table:
        w = (phi - p0 - turn * (u - u0) + 180) % 360 - 180
        e = (u - u0) / su
        h += z * np.exp(-np.abs(e) ** 2.4 - (w / sp) ** 2)
    return h * 1e-3, u, phi


def _line(v, a, b, r):
    d = b - a
    t = np.clip((v - a) @ d / (d @ d), 0, 1)
    return np.exp(-(((v - a - t[:, None] * d) ** 2).sum(1)) / r ** 2), t


class Relief:
    """finer body mesh of an avatar with its heights"""
    def __init__(s, a):
        from anatomy import phong_sub
        x, k, fem = a.x0, a.pl.k, a.fem
        v0 = np.asarray(a.bv, float)
        v, n, s.t, s.topo = phong_sub(a.bv, a.bn, np.asarray(a.bt), None)
        e = s.topo[0]
        mid = lambda z: np.concatenate([z, (z[e[:, 0]] + z[e[:, 1]]) / 2])
        w = mid(np.asarray(a.bw, float))
        v = v.astype(float)
        g = .72 if fem else 1.
        h = np.zeros(len(v))
        s.bend = []
        for U, FO, SH, EL, WR in ((ARM_L, (B_FAL, B_T1L, B_T2L), SHL, ELL, WRL), (ARM_R, (B_FAR, B_T1R, B_T2R), SHR, ELR, WRR)):
            up, fo = w[:, list(U)].sum(1), w[:, list(FO)].sum(1)
            side = np.array([np.sign(x[SH, 0]), 0, 0.])
            fr = nz(x[WR] - x[EL])
            h1, u1, p1 = _limb(v, x[SH], x[EL], fr, side, UPPER)
            h2, u2, p2 = _limb(v, x[EL], x[WR], -nz(x[SH] - x[EL]) * 0 + np.array([0, 0, 1.]), side, FORE)
            h += g * (h1 * up + h2 * fo)
            b = nz(fr - nz(x[EL] - x[SH]) * (fr @ nz(x[EL] - x[SH])))
            tip = x[EL] - b * .034 * k
            m = (up + fo > .5)
            q = v - tip
            ol = np.exp(-(q ** 2).sum(1) / (.0135 * k) ** 2) * m
            lat = np.cross(nz(x[EL] - x[SH]), b)
            dent = sum(np.exp(-((v - x[EL] + b * .016 * k - lat * sg * .026 * k) ** 2).sum(1) / (.0125 * k) ** 2) for sg in (1, -1)) * m
            below = np.exp(-((u2 - .20) / .13) ** 2) * np.exp(-(((p2 + 180) % 360 - 0 - 0) / 40.) ** 2 * 0) * fo
            back = np.clip(-((v - x[EL]) @ b) / (.03 * k), 0, 1) * fo * np.exp(-((u2 - .24) / .15) ** 2)
            s.bend.append((SH, EL, WR, (.0068 * ol - .0030 * dent - .0042 * back).astype(F)))
        for U, FO, SH, EL, WR in (((B_THL, B_H0L, B_HHL), (B_SHL,), HPL, KNL, ANL), ((B_THR, B_H0R, B_HHR), (B_SHR,), HPR, KNR, ANR)):
            side = np.array([np.sign(x[SH, 0]), 0, 0.])
            z = np.array([0, 0, 1.])
            h += g * (_limb(v, x[SH], x[EL], z, side, THIGH)[0] * w[:, list(U)].sum(1) + _limb(v, x[EL], x[WR], z, side, SHIN)[0] * w[:, list(FO)].sum(1))
        # neck and upper chest
        tr = w[:, [B_CHE, B_NECK, B_HEAD, B_MID] + ARM_L + ARM_R].sum(1) * (n[:, 2] > -.25)
        N = x[NCK]
        front = v[(np.abs(v[:, 0]) < .02) & (n[:, 2] > .3)]
        at = lambda y: front[np.argmin(np.abs(front[:, 1] - y)), 2]
        ny = N[1] - .030 * k
        notch = np.array([0, ny, at(ny)])
        s.notch = notch
        q = v.copy()
        q[:, 0] = np.abs(q[:, 0])
        sh = np.abs(x[SHL if x[SHL, 0] > 0 else SHR])
        P = q * [1, 1, .55]                                              # depth counts less: the lines lie on the surface
        c = lambda *p: np.array(p) * [1, 1, .55]
        a1, a2, a3 = c(.016 * k, ny - .004 * k, notch[2]), c(.070 * k, ny + .012 * k, notch[2] - .012), c(sh[0] - .012 * k, sh[1] + .030 * k, N[2] + .015)
        bone = np.maximum(_line(P, a1, a2, .0088 * k)[0], _line(P, a2, a3, .0088 * k)[0])
        off = np.array([0, .021 * k, 0])
        hol = np.maximum(_line(P, a1 + off + [.022, 0, 0], a2 + off, .0125 * k)[0], _line(P, a2 + off, a3 + off - [.03, 0, 0], .0125 * k)[0])
        low = np.maximum(_line(P, a1 - off + [.03, 0, 0], a2 - off, .012 * k)[0], _line(P, a2 - off, a3 - off - [.02, 0, 0], .012 * k)[0])
        ear = c(.060 * k, N[1] + .112 * k, N[2] + .010)
        scm, t = _line(P, c(.013 * k, ny + .004 * k, notch[2]), ear, .0092 * k)
        gap = _line(P, c(.004 * k, ny + .020 * k, notch[2]), c(.016 * k, ny + .075 * k, notch[2]), .0100 * k)[0]
        larynx = np.exp(-((q[:, 0] / .009) ** 2 + ((q[:, 1] - ny - .062 * k) / .014) ** 2)) * (n[:, 2] > .2)
        pit = np.exp(-(((v - notch) * [1, 1, .4]) ** 2).sum(1) / (.0125 * k) ** 2)
        ster = _line(P, c(0, ny - .03 * k, notch[2]), c(0, ny - .17 * k, notch[2] + .02), .012 * k)[0] * (n[:, 2] > .2)
        pec = np.exp(-(((q[:, 0] - .075 * k) / .045) ** 2 + ((q[:, 1] - ny + .080 * k) / .035) ** 2)) * (n[:, 2] > .2)
        trap = _line(P, c(.030 * k, N[1] + .055 * k, N[2] - .03), c(.105 * k, sh[1] + .045 * k, N[2] - .02), .014 * k)[0]
        h += tr * 1e-3 * ((3.6 if fem else 3.2) * bone - 2.6 * hol - 1.4 * low + (2.8 if fem else 3.4) * scm * (1 - .5 * t) - 1.8 * gap + (.8 if fem else 3.0) * larynx - 4.2 * pit - 1.6 * ster + 1.2 * pec + 1.0 * trap)
        s.h = h.astype(F)
        key = np.round(v * 2e5).astype(np.int64)
        _, i, j = np.unique(key, axis=0, return_index=True, return_inverse=True)
        s.same = i[j.ravel()]
        s.e = e

    def amount(s, X):
        """height for a posture: the point of the elbow comes out as the arm bends"""
        h = s.h.copy()
        for SH, EL, WR, z in s.bend:
            c = nz(X[SH] - X[EL]) @ nz(X[WR] - X[EL])
            f = np.clip((np.degrees(np.arccos(np.clip(-c, -1, 1))) - 12) / 78, 0, 1.15)
            h += z * f
        return h[:, None]

    def __call__(s, p, n, p1, X0, X1, hid, *att):
        from anatomy import phong_sub
        from human import smooth
        a, m, _, _ = phong_sub(p, n, None, s.topo)
        q = (a + m * s.amount(X0)).astype(F)
        nn = nz(m + smooth(q, s.t, s.same) - smooth(a, s.t, s.same)).astype(F)
        b = q if p1 is p else (lambda c: (c + m * s.amount(X1)).astype(F))(phong_sub(p1, n, None, s.topo)[0])
        mid = lambda z: None if z is None else np.concatenate([z, (z[s.e[:, 0]] + z[s.e[:, 1]]) / 2]).astype(z.dtype)
        h = None if hid is None else np.concatenate([hid, hid[s.e].all(1)])
        return q, nn, b, h, s.t, [mid(z) for z in att]
