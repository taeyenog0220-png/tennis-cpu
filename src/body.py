"""Everything about the players' looks, defined in code: sculpted signed-distance bodies turned into
meshes with surface nets, skinning, garments, shoes, hands, heads, hair and racket."""
import math
import numpy as np
from player import (PEL, HPL, HPR, NCK, SHL, SHR, HED, ELL, ELR, WRL, WRR, KNL, KNR, ANL, ANR, TOL, TOR,
                    GRP, TIP, SID, HDL, HEAD_C)

(B_PEL, B_MID, B_CHE, B_HEAD, B_UAL, B_UAR, B_FAL, B_FAR, B_HAL, B_HAR, B_THL, B_THR, B_SHL, B_SHR, B_FOL, B_FOR, B_NECK,
 B_T1L, B_T1R, B_T2L, B_T2R, B_BL, B_BR, B_EL, B_ER, B_KL, B_KR) = range(27)      # half and full twist of the forearms, front of the feet, elbows and knees
(B_U0L, B_U0R, B_UHL, B_UHR, B_H0L, B_H0R, B_HHL, B_HHR, B_GR) = range(27, 36)        # human.py: upper arms and thighs without and with half their twist, the hand on the handle
NF, NB = 27, 36
ARM_L, ARM_R = [B_UAL, B_U0L, B_UHL], [B_UAR, B_U0R, B_UHR]
MIR = np.array([-1., 1, 1])


def nz(a):
    a = np.asarray(a)
    if a.shape == (3,):                                           # single vectors, a hundred times per picture
        x, y, z = a.tolist()
        return a / (math.sqrt(x * x + y * y + z * z) + 1e-12)
    return a / (np.sqrt((a * a).sum(-1, keepdims=True)) + 1e-12)


def cross(a, b):
    """np.cross without its overhead for small arrays"""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape == b.shape == (3,):
        (x, y, z), (u, v, w) = a.tolist(), b.tolist()
        return np.array([y * w - z * v, z * u - x * w, x * v - y * u])
    return a[..., [1, 2, 0]] * b[..., [2, 0, 1]] - a[..., [2, 0, 1]] * b[..., [1, 2, 0]]


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25


def smax(a, b, k):
    return -smin(-a, -b, k)


def rcone(p, a, b, r1, r2):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ba = b - a
    L2 = float(ba @ ba) + 1e-12
    h = np.clip(((p - a) @ ba) / L2, 0, 1)
    d = p - a - h[..., None] * ba
    return np.sqrt((d * d).sum(-1)) - (r1 + (r2 - r1) * h)


def ellip(p, c, r, R=None):
    q = p - np.asarray(c, np.float32)
    if R is not None:
        q = q @ np.asarray(R, np.float32)
    r = np.asarray(r, np.float32)
    k0 = np.sqrt(((q / r) ** 2).sum(-1))
    k1 = np.sqrt(((q / (r * r)) ** 2).sum(-1)) + 1e-9
    return k0 * (k0 - 1) / k1


def rot(ax, deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array({'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]], 'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[ax])


def surface_nets(f, lo, hi, h):
    """mesh the zero level set of f on a grid: one vertex per sign-changing cell, one quad per crossing edge"""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [np.float32(lo[i] + h * np.arange(n[i])) for i in range(3)]
    V = np.empty(n, np.float32)
    for i in range(0, n[0], 24):
        g = np.stack(np.meshgrid(ax[0][i:i + 24], ax[1], ax[2], indexing='ij'), -1)
        V[i:i + 24] = f(g.reshape(-1, 3)).reshape(g.shape[:3])
    S = V < 0
    c = [S[a:n[0] - 1 + a, b:n[1] - 1 + b, d:n[2] - 1 + d] for a in (0, 1) for b in (0, 1) for d in (0, 1)]
    s = sum(x.astype(np.int8) for x in c)
    act = (s > 0) & (s < 8)
    idx = -np.ones(act.shape, np.int64)
    ij = np.argwhere(act)
    idx[act] = np.arange(len(ij))
    acc = np.zeros((len(ij), 3))
    cnt = np.zeros(len(ij))
    I, J, K = ij.T
    for d in range(3):
        o = [e for e in range(3) if e != d]
        for a in (0, 1):
            for b in (0, 1):
                q0 = [I.copy(), J.copy(), K.copy()]
                q0[o[0]] += a
                q0[o[1]] += b
                q1 = [q.copy() for q in q0]
                q1[d] += 1
                v0, v1 = V[tuple(q0)], V[tuple(q1)]
                m = (v0 < 0) != (v1 < 0)
                t = v0[m] / (v0[m] - v1[m])
                p = np.zeros((m.sum(), 3))
                p[:, d], p[:, o[0]], p[:, o[1]] = t, a, b
                acc[m] += p
                cnt[m] += 1
    vert = lo + (ij + acc / cnt[:, None]) * h
    tris = []
    for d in range(3):
        o1, o2 = (d + 1) % 3, (d + 2) % 3
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[d], sl1[d] = slice(0, -1), slice(1, None)
        A, Bv = S[tuple(sl0)], S[tuple(sl1)]
        e = np.argwhere(A != Bv)
        e = e[(e[:, o1] > 0) & (e[:, o2] > 0) & (e[:, o1] < n[o1] - 1) & (e[:, o2] < n[o2] - 1)]
        inn = A[tuple(e.T)]

        def g(a, b):
            q = e.copy()
            q[:, o1] -= a
            q[:, o2] -= b
            return idx[tuple(q.T)]
        q = np.stack([g(1, 1), g(0, 1), g(0, 0), g(1, 0)], 1)
        q[~inn] = q[~inn][:, ::-1]
        tris += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return vert.astype(np.float32), np.concatenate(tris)


def grad(f, p, e=.002):
    g = np.stack([f(p + d) - f(p - d) for d in np.eye(3, dtype=np.float32) * e], -1)
    return nz(g).astype(np.float32)


# --------------------------------------------------------------------------------------------- frames
def _fr(y, z_hint):
    y = nz(y)
    x = nz(cross(y, z_hint))
    return np.stack([x, y, cross(x, y)], -1)


def _roll(R, old, dt):
    # Parallel transport, then let skin rotate about the new long axis. No Euler branch cut.
    a, b, z = old[:, 1], R[:, 1], old[:, 2]
    if a @ b < -.999999:
        return _fr(b, z)
    t = z - (a+b)*((z @ b)/(1+a @ b))
    limit = min(22.*dt, 2.8)
    if t @ R[:, 2] >= math.cos(limit):
        return R
    q = math.copysign(limit, cross(t, R[:, 2]) @ b)
    return _fr(b, math.cos(q)*t + math.sin(q)*cross(b, t))


def _pole(a, z, bend):
    # Close to extension the bending plane loses leverage. Fade to the anatomical pole.
    ref = z-a*(a @ z)
    if ref @ ref < 1e-12:
        ref = np.eye(3)[np.argmin(np.abs(a))]
        ref = ref-a*(a @ ref)
    ref = nz(ref)
    d = bend-a*(a @ bend)
    q = min(1., (d @ d)/.010)
    u = math.atan2(cross(ref, d) @ a, ref @ d)*q*(2.-q)
    return ref*math.cos(u) + cross(a, ref)*math.sin(u)


def frames(X, look=None, rest=False, previous=None, dt=1/60):
    """bone frames (NB,3,3) and origins (NB,3) from the simulated particles"""
    R, T = np.zeros((NF, 3, 3)), np.zeros((NF, 3))
    x = X.astype(float)
    hc = (x[HPL] + x[HPR]) / 2
    spine = nz(x[NCK] - x[PEL])

    def torso(l, y):
        l = nz(l)
        y = nz(y - l * (y @ l))
        return np.stack([l, y, cross(l, y)], -1)
    R[B_PEL] = torso(x[HPL] - x[HPR], spine * .6 + nz(x[PEL] - hc) * .4)
    T[B_PEL] = hc
    R[B_CHE] = torso(x[SHL] - x[SHR], spine)
    T[B_CHE] = x[NCK]
    m = R[B_PEL] * .5 + R[B_CHE] * .5
    R[B_MID] = torso(m[:, 0], spine)
    T[B_MID] = x[PEL] * .5 + x[NCK] * .5
    cf = R[B_CHE][:, 2]
    if look is None:
        lk = cf
    else:
        lk = nz(look - x[HED])
        a = lk @ cf
        if a < .3:                        # neck cannot turn further than ~70 deg
            lat = nz(lk - cf * a + 1e-6)
            lk = cf * .3 + lat * .95
        lk = nz(lk * .80 + cf * .20)
    up = nz(x[HED] - x[NCK])
    lk = nz(lk - up * (lk @ up) * (.6 if look is None else .22))        # the head bows to a low ball, the eyes do the rest
    zz = lk
    xx = nz(cross(up, zz))
    zz2 = nz(zz)
    R[B_HEAD] = np.stack([xx, cross(zz2, xx), zz2], -1)
    T[B_HEAD] = x[HED]
    m = R[B_CHE] * .55 + R[B_HEAD] * .45
    R[B_NECK] = _fr(up, m[:, 2])
    T[B_NECK] = x[NCK]
    for s, (SH, EL, WR, HD, HP, KN, AN, TO, ua, fa, ha, th, sh, fo) in enumerate((
            (SHL, ELL, WRL, HDL, HPL, KNL, ANL, TOL, B_UAL, B_FAL, B_HAL, B_THL, B_SHL, B_FOL),
            (SHR, ELR, WRR, GRP, HPR, KNR, ANR, TOR, B_UAR, B_FAR, B_HAR, B_THR, B_SHR, B_FOR))):
        a, b = nz(x[EL] - x[SH]), nz(x[WR] - x[EL])
        ref = nz((1-2*s)*R[B_CHE][:, 0] - R[B_CHE][:, 1])
        zero = cf - (ref+a)*((cf @ a)/max(1e-9, 1+ref @ a))
        z = _pole(a, zero, b)
        h = cross(a, z)
        R[ua], T[ua] = _fr(-a, z), x[SH]
        R[fa], T[fa] = _fr(-b, cross(h, b)), x[EL]
        # Forearm pronation follows the transverse grip axis, never the shaft.
        tw = 0.
        if s and not rest:
            l = racket_frame(x)[0][:, 0]
            tw = math.atan(.67*(l @ R[fa][:, 0]))
        for tb, q in ((B_T1L + s, .5), (B_T2L + s, 1.)):
            c, n = np.cos(tw * q), np.sin(tw * q)
            R[tb], T[tb] = R[fa] @ np.array([[c, 0, n], [0, 1, 0], [-n, 0, c]]), x[EL]
        c = nz(x[HD] - x[WR])
        R[ha], T[ha] = _fr(-c, cross(nz(h), c)), x[WR]
        pf = R[B_PEL][:, 2]
        a, b = nz(x[KN] - x[HP]), nz(x[AN] - x[KN])
        f = nz(x[TO] - x[AN])
        z = _pole(a, pf + f*.55, -b)
        h = cross(a, z)
        R[th], T[th] = _fr(-a, z), x[HP]
        # Rotate the anterior axis with the tibia, including past 90 degrees of flexion.
        zb = cross(h, b)
        R[sh], T[sh] = _fr(-b, zb), x[KN]
        if previous is not None:
            for j in (ua, fa, th, sh, B_T1L+s, B_T2L+s):
                R[j] = _roll(R[j], previous[j], dt)
        up = nz(-b - f * (-b @ f))
        l = nz(cross(up, f))
        R[fo], T[fo] = np.stack([l, cross(f, l), f], -1), x[AN]
        # toes stay on the ground when the heel comes up
        L = np.linalg.norm(x[TO] - x[AN])
        up = 0. if rest else np.clip(np.arcsin(np.clip((x[AN][1] - x[TO][1]) / L, -1, 1)) - np.arcsin(.055 / .15), 0, .95) * np.clip((.16 - x[TO][1]) / .10, .25, 1)
        c, n = np.cos(up), np.sin(up)
        R[B_BL + s] = R[fo] @ np.array([[1, 0, 0], [0, c, n], [0, -n, c]])
        T[B_BL + s] = x[TO]
        # the flesh around a bent joint belongs to neither bone: it turns half the way, so the elbow and the kneecap keep their roundness and the bend its volume
        for j, p, q, o in ((B_EL + s, ua, fa, EL), (B_KL + s, th, sh, KN)):
            m = R[p] + R[q]
            y = nz(m[:, 1])
            R[j], T[j] = np.stack([nz(m[:, 0] - y * (m[:, 0] @ y)), y, cross(nz(m[:, 0] - y * (m[:, 0] @ y)), y)], -1), x[o]
    return R, T


def front(x, left=False):
    """horizontal direction the chest faces"""
    f = np.cross(x[SHL] - x[SHR], x[NCK] - x[PEL]) * [1, 0, 1]
    return nz(f) * (-1 if left else 1)


def rest_particles(pl):
    """A-pose used for sculpting, consistent with the simulated bone lengths of player `pl`"""
    k = pl.k
    x = np.zeros((21, 3))
    hy = pl.thigh + pl.shank + pl.ankh - .001
    x[HPL], x[HPR] = (pl.hh, hy, 0), (-pl.hh, hy, 0)
    x[PEL] = (0, hy + .09 * k, -.03)
    x[NCK] = x[PEL] + (0, pl.back, .02)
    for s, SH, EL, WR, KN, AN, TO, HP in ((1, SHL, ELL, WRL, KNL, ANL, TOL, HPL), (-1, SHR, ELR, WRR, KNR, ANR, TOR, HPR)):
        x[SH] = x[NCK] + (s * pl.hs, -.035 * k, 0)
        a = nz(np.array([s * .62, -.78, 0.]))
        x[EL] = x[SH] + a * pl.uarm
        x[WR] = x[EL] + nz(a + (0, 0, .16)) * pl.farm
        x[KN] = x[HP] + nz(np.array([s * .03, -1, .035])) * pl.thigh
        x[AN] = x[KN] + nz(np.array([s * .03, -1, -.045])) * pl.shank
        x[TO] = x[AN] + nz(np.array([s * .08, -(pl.ankh - .03) / pl.foot, .93])) * pl.foot
    x[HED] = x[NCK] + (0, .185 * k, .035 * k)
    d = nz(x[WRL] - x[ELL])
    x[HDL] = x[WRL] + d * pl.hand
    d = nz(x[WRR] - x[ELR])
    x[GRP] = x[WRR] + d * pl.hand
    x[TIP], x[SID] = x[GRP] + (0, 0, .615), x[GRP] + (.125, 0, HEAD_C)
    return x


# --------------------------------------------------------------------------------------------- sculpture
def body_prims(pl, x, fem):
    """round cones attached to bones: (bone, a, b, ra, rb, blend). Also the cloth collision proxy."""
    k = pl.k
    P = []

    def c(b, a, e, r1, r2, bl=.03):
        P.append((b, np.array(a, float), np.array(e, float), r1 * k, r2 * k, bl))
    hy, ny = x[HPL][1], x[NCK][1]
    v = lambda X, Y, Z: np.array([X * k, hy + (ny - hy) * Y, Z * k])       # torso coords: Y 0 = hips, 1 = neck base
    for s in (1, -1):
        if fem:
            c(B_PEL, v(s * .055, .02, -.012), v(s * .05, .10, -.012), .106, .095, .05)
            c(B_PEL, v(s * .066, -.06, -.045), v(s * .060, .04, -.040), .088, .080, .04)
            c(B_MID, v(s * .042, .22, 0), v(s * .046, .42, .004), .075, .073, .05)
            c(B_CHE, v(s * .052, .52, .002), v(s * .070, .70, -.004), .081, .084, .05)
            c(B_CHE, v(s * .066, .665, .062), v(s * .066, .68, .060), .058, .058, .035)
            c(B_CHE, v(s * .085, .86, -.012), v(s * .125, .91, -.008), .062, .050, .04)
        else:
            c(B_PEL, v(s * .055, .00, -.006), v(s * .055, .10, -.004), .108, .108, .05)
            c(B_PEL, v(s * .060, -.05, -.045), v(s * .058, .03, -.040), .085, .080, .04)
            c(B_MID, v(s * .048, .20, .002), v(s * .050, .42, .004), .086, .084, .05)
            c(B_CHE, v(s * .062, .52, .000), v(s * .084, .74, -.004), .092, .097, .05)
            c(B_CHE, v(s * .070, .73, .054), v(s * .108, .78, .042), .066, .058, .04)
            c(B_CHE, v(s * .088, .56, -.026), v(s * .126, .78, -.028), .054, .058, .04)
            c(B_CHE, v(s * .080, .88, -.014), v(s * .136, .91, -.010), .064, .054, .04)
        c(B_CHE, v(s * .035, 1.03, -.016), v(s * .130, .945, -.012), .046 if not fem else .036, .044 if not fem else .036, .05)
        SH, EL, WR = (x[SHL], x[ELL], x[WRL]) if s > 0 else (x[SHR], x[ELR], x[WRR])
        ua, fa = (B_UAL, B_FAL) if s > 0 else (B_UAR, B_FAR)
        A, Bn = EL - SH, WR - EL
        z = np.array([0, 0, 1.])
        g = .80 if fem else .97
        c(ua, SH + A * .02, SH + A * .28, .060 * g, .054 * g, .035)
        c(ua, SH + A * .30 + z * .010, SH + A * .78 + z * .008, .046 * g, .038 * g, .03)
        c(ua, SH + A * .28 - z * .014, SH + A * .72 - z * .010, .042 * g, .036 * g, .03)
        c(ua, SH + A * .6, EL, .038 * g, .036 * g, .03)
        c(fa, EL + Bn * .02, EL + Bn * .30, .038 * g, .042 * g, .03)
        c(fa, EL + Bn * .30, EL + Bn * 1.02, .041 * g, .0265 * (1.0 if fem else 1.05), .03)
        HP, KN, AN = (x[HPL], x[KNL], x[ANL]) if s > 0 else (x[HPR], x[KNR], x[ANR])
        th, sh = (B_THL, B_SHL) if s > 0 else (B_THR, B_SHR)
        A, Bn = KN - HP, AN - KN
        g = .91 if fem else 1.02
        c(th, HP + A * .02, HP + A * .45 + z * .006, .092 * g, .080 * g, .04)
        c(th, HP + A * .40 + z * .012, HP + A * .82 + z * .010, .078 * g, .058 * g, .03)
        c(th, HP + A * .35 - z * .018, HP + A * .85 - z * .012, .066 * g, .050 * g, .03)
        c(th, HP + A * .84 + np.array([-s * .018, 0, .016]), HP + A * .90 + np.array([-s * .016, 0, .016]), .040 * g, .038 * g, .03)
        c(sh, KN + z * .010, KN + Bn * .08 + z * .008, .052 * g, .050 * g, .03)
        c(sh, KN + Bn * .10 + z * .002, AN, .046 * g, .031 * g, .03)
        c(sh, KN + Bn * .16 - z * .026, KN + Bn * .42 - z * .022, .042 * g, .040 * g, .03)
        c(sh, KN + Bn * .42 - z * .020, KN + Bn * .85 - z * .012, .036 * g, .024 * g, .03)
    c(B_CHE, v(0, .55, .004), v(0, .82, -.008), .086 if fem else .100, .080 if fem else .096, .05)
    c(B_MID, v(0, .15, .0), v(0, .5, .004), .082 if fem else .096, .082 if fem else .096, .05)
    c(B_PEL, v(0, -.04, .0), v(0, .12, .002), .092, .09, .05)
    c(B_NECK, x[NCK] + (0, -.02, -.008), x[NCK] + (0, .12 * k, .014), .056 if not fem else .046, .052 if not fem else .043, .03)
    return P


def prim_sdf(P, p, only=None):
    d = None
    for b, a, e, r1, r2, k in P:
        if only is not None and b not in only:
            continue
        q = rcone(p, a, e, r1, r2)
        d = q if d is None else smin(d, q, k)
    return d


def weights(P, p, extra=.016):
    D = np.full((len(p), NB), 1e3, np.float32)
    for b, a, e, r1, r2, k in P:
        D[:, b] = np.minimum(D[:, b], rcone(p, a, e, r1, r2))
    w = np.exp(-np.maximum(D - D.min(1, keepdims=True), 0) / extra)
    # smooth spine: distribute along height between pelvis / mid / chest
    return w / w.sum(1, keepdims=True)


def tube(path, rad, sides=10, closed=False, prof=None):
    """sweep an elliptic profile along a polyline -> verts, normals, tris"""
    path = np.asarray(path, float)
    n = len(path)
    tan = nz(np.roll(path, -1, 0) - np.roll(path, 1, 0)) if closed else nz(np.gradient(path, axis=0))
    ref = np.array([0, 0, 1.])
    rad = np.broadcast_to(np.asarray(rad, float).reshape(-1, 2) if np.ndim(rad) > 1 else np.full((n, 2), rad), (n, 2))
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    b = nz(cross(tan, ref))
    c = cross(b, tan)
    V = path[:, None] + b[:, None] * (np.cos(a)[None, :, None] * rad[:, None, :1]) + c[:, None] * (np.sin(a)[None, :, None] * rad[:, None, 1:])
    Nn = nz(b[:, None] * (np.cos(a)[None, :, None] / rad[:, None, :1]) + c[:, None] * (np.sin(a)[None, :, None] / rad[:, None, 1:]))
    m = n if closed else n - 1
    i, j = np.meshgrid(np.arange(m), np.arange(sides), indexing='ij')
    i, j = i.ravel(), j.ravel()
    i1, j1 = (i + 1) % n, (j + 1) % sides
    q = np.stack([i * sides + j, i1 * sides + j, i1 * sides + j1, i * sides + j1], 1)
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return V.reshape(-1, 3).astype(np.float32), Nn.reshape(-1, 3).astype(np.float32), t


RX, RY = .124, .163            # string-bed half axes


def racket_mesh(fine=True):
    """racket frame coords: origin GRP, +y along the racket towards the tip, +x lateral, +z face normal.
    returns list of (verts, normals, tris, part) and strings as polylines"""
    parts = []
    a = np.linspace(0, 2 * np.pi, 144 if fine else 60, endpoint=False)
    hoop = np.stack([np.sin(a) * (RX + .006), HEAD_C + np.cos(a) * (RY + .006), 0 * a], 1)
    parts.append((*tube(hoop, np.broadcast_to([[.0062, .0118]], (len(a), 2)), 20 if fine else 8, True), 'frame'))
    rim = lambda q, d: np.stack([np.sin(q) * (RX + .006 + d), HEAD_C + np.cos(q) * (RY + .006 + d), 0 * q], 1)
    parts.append((*tube(rim(a, .0052), np.broadcast_to([[.0019, .0034]], (len(a), 2)), 10 if fine else 5, True), 'gum'))                          # strip that holds the grommets, in the groove of the frame
    q = np.linspace(-1.05, 1.05, 60 if fine else 20)                               # bumper guard around the head
    w = np.clip((1.05 - np.abs(q)) / .10, .12, 1) ** .5
    parts.append((*tube(rim(q, .0052), np.stack([.0030 * w, .0074 * w], 1), 12 if fine else 6), 'gum'))
    for q in np.linspace(0, 2 * np.pi, 66 if fine else 0, endpoint=False):        # grommets: little sleeves the strings come out of
        e = np.array([np.sin(q) / RX, np.cos(q) / RY, 0])
        e = e / np.linalg.norm(e)
        o = rim(np.array([q]), -.0050)[0]
        parts.append((*tube([o, o - e * .0012, o - e * .0030, o - e * .0032], np.array([[.0021] * 2, [.0020] * 2, [.0016] * 2, [.0004] * 2]), 7), 'gum'))
    y = HEAD_C - RY * .93 - .009                                   # vibration dampener between the two middle mains
    parts.append((*tube([[0, y, -.0036], [0, y, -.0030], [0, y, .0030], [0, y, .0036]], np.array([[.004] * 2, [.0072] * 2, [.0072] * 2, [.004] * 2]), 20 if fine else 8), 'gum'))
    for s in (1, -1):                                              # throat
        u = np.linspace(0, 1, 14)[:, None]
        p0, p1, p2, p3 = np.array([s * .006, .120, 0]), np.array([s * .012, .19, 0]), np.array([s * .050, .235, 0]), np.array([s * .083, HEAD_C - .122, 0])
        c = p0 * (1 - u) ** 3 + 3 * p1 * u * (1 - u) ** 2 + 3 * p2 * u * u * (1 - u) + p3 * u ** 3
        parts.append((*tube(c, np.broadcast_to([[.0072, .0108]], (14, 2)), 10), 'frame'))
    parts.append((*tube([[0, .075, 0], [0, .09, 0], [0, .125, 0], [0, .135, 0]], np.array([[.0135, .0145], [.0135, .0140], [.0145, .0115], [.012, .010]]), 14), 'frame'))
    h = np.linspace(-.085, .085, 40)
    h = np.concatenate([[-.0852, -.0850, -.0845], np.linspace(-.0835, .085, 170 if fine else 12), [.0855, .0856]])
    v, _, t = tube(np.stack([0 * h, h, 0 * h], 1), np.ones((len(h), 2)), 56 if fine else 10)
    v = v.reshape(len(h), -1, 3)
    f = np.arctan2(v[..., 2], v[..., 0])
    b = (f / (np.pi / 4) + .5) % 1 - .5                             # eight bevels under a tape wound upwards, one edge over the turn before
    r = .0142 / np.maximum(np.cos(b * np.pi / 4), .945)
    u = (h[:, None] / .0235 + f / (2 * np.pi)) % 1
    r = r + fine * .0009 * u ** 2 - fine * .0011 * np.exp(-((u - .02) / .035) ** 2) - fine * .0011 * np.exp(-((u - 1.0) / .02) ** 2)
    r = r + .0040 * np.exp(-((h + .083) / .0062) ** 2)[:, None]     # the butt flares
    r[0], r[1], r[2] = 1e-5, r[1] * .86, r[2] * .96
    r[-2:] = [[.0138], [.0100]]
    v = np.stack([np.cos(f) * r, v[..., 1], np.sin(f) * r * 1.08], -1)
    v[0, :, 1] = -.0835
    du, dv = np.gradient(v, axis=0), np.roll(v, -1, 1) - np.roll(v, 1, 1)
    n = nz(np.cross(du, dv))
    n = n * np.sign((n * v * [1, 0, 1]).sum(-1, keepdims=True).mean())
    parts.append((v.reshape(-1, 3).astype(np.float32), n.reshape(-1, 3).astype(np.float32), t, 'grip'))
    parts.append((*tube([[0, .076, 0], [0, .0765, 0], [0, .088, 0], [0, .0885, 0]], np.array([[.0140, .0150], [.0163, .0172], [.0158, .0166], [.0138, .0145]]), 40 if fine else 10), 'gum'))       # rubber collar over the end of the tape
    S = []
    xs = np.linspace(-1, 1, 16)
    xs = np.sign(xs) * np.abs(xs) ** 1.08 * .92
    ys = np.linspace(-1, 1, 19)
    ys = np.sign(ys) * np.abs(ys) ** 1.05 * .93
    for x in xs:
        e = np.sqrt(1 - x * x) * RY
        S.append(((x * RX, HEAD_C - e, 0), (x * RX, HEAD_C + e, 0), 0))
    for y in ys:
        e = np.sqrt(1 - y * y) * RX
        S.append(((-e, HEAD_C + y * RY, 0), (e, HEAD_C + y * RY, 0), 1))
    return parts, S


def racket_frame(x):
    a = nz(x[TIP] - x[GRP])
    l = x[SID] - x[GRP]
    l = nz(l - a * (l @ a))
    return np.stack([l, a, cross(l, a)], -1), x[GRP].astype(float)


# --------------------------------------------------------------------------------------------- garments
def cut(v, t, keep):
    m = keep[t].all(1)
    t = t[m]
    u, inv = np.unique(t, return_inverse=True)
    t = inv.reshape(-1, 3)
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    e, c = np.unique(e, axis=0, return_counts=True)
    e = e[c == 1]                                   # smooth the cut line so hems are clean
    for it in range(80):                            # there and back again (Taubin): steps of the grid go, the length of the hem stays
        a = np.zeros((len(u), 3))
        n = np.zeros(len(u))
        for i, j in ((0, 1), (1, 0)):
            np.add.at(a, e[:, i], v[u][e[:, j]])
            np.add.at(n, e[:, i], 1)
        m = n >= 2
        w = v[u].copy()
        s = .60 if it % 2 == 0 else -.62
        w[m] = w[m] * (1 - s) + a[m] / n[m][:, None] * s
        v[u] = w
    return u, t


def cluster(v, t, h, *att):
    """mesh decimation by vertex clustering on a grid of size h (levels of detail for the real-time game)"""
    q = np.round(np.asarray(v) / h).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.ravel()
    c = np.bincount(inv).astype(float)
    av = lambda a: (np.stack([np.bincount(inv, a[:, i]) for i in range(a.shape[1])], 1) / c[:, None]).astype(np.float32)
    t = inv[np.asarray(t)]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    _, i = np.unique(np.sort(t, 1), axis=0, return_index=True)
    return (av(np.asarray(v, float)), t[np.sort(i)]) + tuple(av(np.asarray(a, float)) for a in att)


def avatar(pl, fem):
    """sculpting takes a while: keep the result on disk, keyed by the source that made it"""
    import hashlib, os, pickle, skin
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.md5(b''.join(open(os.path.join(here, n), 'rb').read() for n in ('body.py', 'anatomy.py', 'face.py', 'player.py', 'sweat.py', 'human.py', 'skin.py', 'beauty.py', 'groom.py')) + repr((pl.k, pl.hs, pl.hh, [(f, os.path.getsize(f)) for f in sorted(__import__('glob').glob('assets/wrap_*.npz'))])).encode())
    fn = f'build/avatar_{int(fem)}_{h.hexdigest()[:10]}.pkl'
    if os.path.exists(fn):
        a = pickle.load(open(fn, 'rb'))
        skin.upload(a)
        return a
    old = __import__('glob').glob(f'build/avatar_{int(fem)}_*.pkl')
    if len(old) == 1 and not os.path.exists('assets'):          # a computer that only draws: it was given the finished player
        a = pickle.load(open(old[0], 'rb'))
        skin.upload(a)
        return a
    a = Avatar(pl, fem)
    skin.upload(a)
    os.makedirs('build', exist_ok=True)
    tmp = f'{fn}.{os.getpid()}'
    with open(tmp, 'wb') as o:
        pickle.dump(a, o, 4)
    os.replace(tmp, fn)
    return a


def tuck(s, g):
    """cloth hides the skin below it completely: there the drawn skin gives way by up to 16 mm, less towards the edges of the garment"""
    from sweat import nearest
    out, s.cov = np.zeros(len(s.bv), np.float32), {}
    for n, q in g.items():
        if n not in ('shirt', 'shorts'):
            continue
        v, t = np.asarray(q[0]), np.asarray(q[1])
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        u, c = np.unique(e, axis=0, return_counts=True)
        rim = v[np.unique(u[c == 1])]
        if n == 'shirt' and s.collar is not None:                   # under the collar the shirt has no open edge
            rim = rim[nearest(rim, s.collar[0])[2] > .035]
        near = (s.bw[:, [B_NECK, B_HEAD]].sum(1) < .12) & (s.bw[:, [B_PEL, B_MID, B_CHE] + ARM_L + ARM_R if n == 'shirt' else [B_PEL, B_THL, B_THR, B_H0L, B_H0R, B_HHL, B_HHR]].sum(1) > .55)
        i = np.where(near & (s.bv[:, 1] > v[:, 1].min() - .01) & (s.bv[:, 1] < v[:, 1].max() + .01))[0]
        d, b = nearest(s.bv[i], v)[2], nearest(s.bv[i], rim)[2]
        a = np.clip((b - d - .008) * .45, 0, .016) * np.clip((.050 - d) / .012, 0, 1)
        out[i] = np.maximum(out[i], a)
        j = i[a > .0015]
        s.cov[n] = (j, *nearest(s.bv[j], v)[:2])                    # the piece of cloth over each covered point of the skin
    return out


class Avatar:
    """All rest-pose geometry of one player"""
    def __init__(s, pl, fem):
        s.pl, s.fem = pl, fem
        x = s.x0 = rest_particles(pl)
        s.left = not fem                                             # he holds the racket in the left hand: his body is computed in a mirror
        P = s.P = body_prims(pl, x, fem)
        import anatomy as N
        import face as H
        f = N.sculpt(pl, x, P, fem)
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(6)                                 # independent parts, sculpted side by side
        go = {n: pool.submit(*q) for n, q in dict(shoe=(N.shoe_mesh, pl, fem), cap=(H.band_mesh,),
                                                  g=(N.garments, pl, x, P, fem)).items()}
        import human
        human.dress(s, f)
        s.ba = N.body_attr(x, s.bv, pl.k)
        s.ba[s.nail > .5] = 2.
        s.eye = N.eye_mesh()
        s.toe = None
        for n in ('cap', 'shoe'):
            setattr(s, n, go[n].result())
        g = go['g'].result()
        s.collar = g.pop('collar', None)
        pool.shutdown()
        q = np.clip((s.shoe[3][:, 2] - .088) / .045, 0, 1)
        s.toe = (q * q * (3 - 2 * q)).astype(np.float32)                    # share of every shoe point that belongs to the toes
        human.hair(s, H, N)
        s.gar = {n: q[:2] for n, q in g.items()}
        s.ga = {n: q[2] for n, q in g.items()}
        s.gw = {n: weights(P, q[0], .03) for n, q in g.items()}
        s.grel = {}
        for n, q in g.items():                                       # how far the true skin stands above the collision bodies: wet cloth settles there
            only = (B_PEL, B_MID, B_CHE, B_UAL, B_UAR) if n == 'shirt' else (B_PEL, B_THL, B_THR)
            s.grel[n] = np.clip(prim_sdf(P, q[0], only) - f(q[0]), -.012, .016).astype(np.float32)
            if fem:
                s.grel[n] = np.minimum(s.grel[n], 0) * 0 + .003      # a lined top and skirted shorts keep their own shape
        lo, y = g['shirt'][0][:, 1].min(), g['shorts'][0][:, 1]
        s.under = (.006 * np.clip((y - lo - .008) / .03, 0, 1)).astype(np.float32)          # the waistband is covered by the shirt
        s.tuck = tuck(s, g)
        s.cw = None if fem else np.eye(NB, dtype=np.float32)[np.full(len(s.collar[0]), B_CHE)] * .75 + np.eye(NB, dtype=np.float32)[np.full(len(s.collar[0]), B_NECK)] * .25
        if not fem:                                                  # the shirt is sewn to its collar: around the neck both go the same way
            from sweat import nearest
            q = np.clip((.045 - nearest(g['shirt'][0], s.collar[0])[2]) / .025, 0, 1)[:, None].astype(np.float32)
            s.gw['shirt'] = s.gw['shirt'] * (1 - q) + s.cw[0] * q
            i, w, _ = nearest(s.collar[0], g['shirt'][0])
            e = np.clip((.050 - (s.collar[3][:, 0] - 1)) / .030, 0, 1)
            s.lie = i, w.astype(np.float32), (e * e * (3 - 2 * e)).astype(np.float32)[:, None]
        s.topo = {}
        s.fine = True
        from sweat import Plan
        s.sweat = Plan(s)

    def fold(s, A, t, shirt, normals=False):
        """the collar for these bones: the stand goes with the neck, the fold lies on the shirt wherever that has moved to"""
        v, _, nn, _ = s.collar
        i, w, e = s.lie
        r = s.gar['shirt'][0]
        go = shirt[i] - s.skin(r, np.repeat(s.cw[:1], len(r), 0), A, t)[i]
        d = (go * w[..., None]).sum(1) * e
        q = s.skin(v, s.cw, A, t, nn) if normals else (s.skin(v, s.cw, A, t), None)
        return (q[0] + d).astype(np.float32), q[1]

    def far(s):
        """same player without single hairs and cloth tessellation, for shots where he or she is a few dozen pixels tall"""
        import copy
        import human
        a = copy.copy(s)
        i, j, a.bt = human.thin(s.bv, s.bt, s.buv, .016, s.bsame, s.bisle)
        a.bv, a.bn, a.bw, a.ba, a.bB, a.tuck, a.buv, a.src = s.bv[i], s.bn[i], s.bw[i], s.ba[i], s.bB[i], s.tuck[i], s.buv[j], s.src[i]
        back = np.full(len(s.bv), -1)
        back[s.bi] = np.arange(len(s.bi))
        a.bi = np.where(back[i] >= 0)[0]
        a.bE = s.bE[back[i][a.bi]]
        a.bsame = np.unique(i, return_index=True, return_inverse=True)[1][np.unique(i, return_inverse=True)[1].ravel()]
        i, j, t = human.thin(s.head[0], s.head[1], s.head[3], .0065, s.hsame, s.hisle)
        a.hsame = np.unique(i, return_index=True, return_inverse=True)[1][np.unique(i, return_inverse=True)[1].ravel()]
        a.head = s.head[0][i], t, s.head[2][i], s.head[3][j]
        D = np.zeros((len(s.face.D), len(s.head[0]), 3), np.float32)
        D[:, s.face.i] = s.face.D.reshape(len(D), -1, 3)
        a.face = human.Mimic(a.head[0], t, D[:, i], a.hsame)
        for n, h in dict(hair=.010, cap=.009, eye=.004, shoe=.010).items():
            m = getattr(s, n) if n != 'hair' else s.hair_far
            r = cluster(m[0], m[1], h, m[2], *m[3:], *([s.toe[:, None]] if n == 'shoe' else []))
            if n == 'hair':                                           # coarser meshes: the hair must still cover the head
                r = (r[0] + nz(r[2]) * .004, *r[1:])
            if n == 'shoe':
                a.toe, r = r[-1][:, 0], r[:-1]
            setattr(a, n, (r[0], r[1], nz(r[2])) + tuple(r[3:]))
        if not s.fem:
            import cloth
            cloth.Mane(s, 170)                                        # picks the guide strands
            a.guide = s.guide
        a.strands, a.fine, a.topo = [], False, {}
        return a

    def sway(s, d):
        """loose hair moved by its guides (d from cloth.Mane): the mass of the hair, then every set of single hairs"""
        from cloth import comb, follow
        if not hasattr(s, 'tied'):
            s.tied = follow(s.guide if d.shape[1] == s.guide.shape[1] else s.guide[:d.shape[0], ::2], s.hair[0], 12), [comb(s.guide, q) for q, _ in s.strands[:-3]]
        (I, W), sets = s.tied
        from face import SK_C, SK_R
        m = (d.reshape(-1, 3)[I] * W[..., None]).sum(1)
        near = np.clip((1.45 - np.linalg.norm((s.hair[0] - SK_C) / SK_R, axis=1)) / .25, 0, 1)      # close to the skull hair can lift but not sink in
        m = m - s.hair[2] * (np.minimum((m * s.hair[2]).sum(1), 0) * near)[:, None]
        if s.fine:                                                    # below the single hairs of the film it is only what shades the scalp: that stays where it grows
            m = m * np.clip((np.linalg.norm((s.hair[0] - SK_C) / SK_R, axis=1) - 1.12) / .35, 0, .8)[:, None]
        return s.hair[0] + m.astype(np.float32), [q + sum(d[I[:, k]] * W[:, k, None, None] for k in range(I.shape[1])) if q.shape[1] == d.shape[1] else q for (q, _), (I, W) in zip(s.strands, sets)]


    def bones(s, X, look=None, previous=None, dt=1/60):
        """rest -> posed transforms for every bone"""
        a, b = frames(X, look, previous=previous, dt=dt)
        R, T = np.zeros((NB, 3, 3)), np.zeros((NB, 3))
        R[:NF], T[:NF] = a, b
        s.hang.full(np.asarray(X, float), R, T)
        A = R @ s.R0.transpose(0, 2, 1)
        return A, T - np.einsum('bij,bj->bi', A, s.T0), R, T

    def skin(s, v, w, A, t, n=None):
        import engine
        return engine.skin(v, n, w, A, t)

    def under_cloth(s, p, cloth, nn):
        """covered skin never stands outside the cloth, however the body bends"""
        if s.fine:
            for n, (j, I, W) in s.cov.items():
                c, m = (cloth[n][I] * W[..., None]).sum(1), nn[j]          # it can only give way inwards, along its own normal
                h = ((p[j] - c) * m).sum(1)
                p[j] -= m * np.clip(h + .007, 0, .040)[:, None].astype(np.float32)
        return p

    def shape(s, R, mood=None):
        """rest shape as the flesh lies when the bones stand like R; mood: pull of the face muscles (human.Mimic.pull)"""
        v = s.bv + (s.bB.reshape(-1, s.bB.shape[-1]) @ (s.flesh.act(R) @ s.flow - s.calm).astype(np.float32)).reshape(-1, 3)
        if mood is not None and len(s.bi):
            v[s.bi] += (s.bE.reshape(-1, s.bE.shape[-1]) @ np.asarray(mood, np.float32)).reshape(-1, 3)
        return v

    def flex(s, R, mood=None):
        """the same with normals, and tucked in below the clothes"""
        from human import smooth
        v = s.shape(R, mood) - s.bn * s.tuck[:, None]
        return v.astype(np.float32), nz(s.bn + smooth(v, s.bt, s.bsame) - smooth(s.bv, s.bt, s.bsame)).astype(np.float32)

    def proxies(s, A, t):
        """posed collision capsules (n,8): a, ra, b, rb"""
        out = np.zeros((len(s.P), 8), np.float32)
        if not hasattr(s, 'caps_'):
            z = list(zip(*s.P))
            s.caps_ = np.array(z[0]), np.array(z[1], float), np.array(z[2], float), np.array(z[3]), np.array(z[4])
        b, a, e, r1, r2 = s.caps_
        A, t = A[b], t[b]
        out[:, :3], out[:, 3] = np.einsum('nij,nj->ni', A, a) + t, r1
        out[:, 4:7], out[:, 7] = np.einsum('nij,nj->ni', A, e) + t, r2
        return out
