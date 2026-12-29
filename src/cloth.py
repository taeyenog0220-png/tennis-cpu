"""Garments (solver in native/cloth.h) and pony-tail strands."""
import copy
import weakref
import numpy as np
from world import W
import ctypes as C
import engine
from engine import F
from player import NCK, SHL, SHR, WRL, WRR, HDL, GRP, TIP, SID
from body import B_PEL, B_MID, B_THL, B_THR, B_NECK, B_CHE, B_FAL, B_FAR, B_HEAD, B_UAL, B_UAR, ARM_L, ARM_R, MIR, nz


class Garment:
    def __init__(s, v, t, pin):
        n = s.n = len(v)
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        opp = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        key = np.sort(e, 1)
        o = np.lexsort((key[:, 1], key[:, 0]))
        key, opp = key[o], opp[o]
        same = (key[1:] == key[:-1]).all(1)
        bend = np.stack([opp[:-1][same], opp[1:][same]], 1)
        edges = np.unique(key, axis=0)
        links = [[] for _ in range(n)]
        L = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
        for (a, b), l in zip(edges.tolist(), L.tolist()):
            links[a].append((b, l)), links[b].append((a, l))
        L = np.linalg.norm(v[bend[:, 0]] - v[bend[:, 1]], axis=1)
        for (a, b), l in zip(bend.tolist(), L.tolist()):
            links[a].append((b, -l)), links[b].append((a, -l))
        K = s.K = max(map(len, links))
        adj = np.full((n, K), -1, np.int32)
        rest = np.zeros((n, K), F)
        for i, l in enumerate(links):
            for j, (b, r) in enumerate(l):
                adj[i, j], rest[i, j] = b, r
        inc = [[] for _ in range(n)]
        for i, tr in enumerate(t.tolist()):
            for a in tr:
                inc[a].append(i)
        s.KT = max(map(len, inc))
        vt = np.full((n, s.KT), -1, np.int32)
        for i, l in enumerate(inc):
            vt[i, :len(l)] = l
        s.d = engine.dll()
        a = engine.Args()
        s.p = C.c_void_p(s.d.c_new(n, K, a(adj, np.int32), a(rest), s.KT, a(vt, np.int32), len(t), a(t, np.int32), a(pin)))
        weakref.finalize(s, s.d.c_free, s.p)
        f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        area = sum(np.bincount(i, np.linalg.norm(f, axis=1) / 6, n) for i in t.T)
        s.d.c_area(s.p, a(np.maximum(area, 1e-9)))

    def reset(s, x):
        s.d.c_reset(s.p, engine.Args()(x))

    def run(s, tgt, a, b, infl, dt, sub, thick, it=4, mu=.35, wind=(0, 0, 0), ks=1., kb=.12, damp=.998):
        q, f = engine.Args(), C.c_float
        s.d.c_run(s.p, q(tgt), q(a), q(b), q(infl), len(a), C.c_double(dt), sub, f(thick), it, f(mu), q(wind), f(ks), f(kb), f(damp), f(W.rho))

    def get(s):
        x, n = np.empty((s.n, 3), F), np.empty((s.n, 3), F)
        engine.quick().c_get(s.p, x.ctypes.data_as(C.c_void_p), n.ctypes.data_as(C.c_void_p))
        return x, n


HANDS = ((WRL, HDL), (WRR, GRP))
BARS = ((0, .10, .613), (.04, .295, .605), (-.04, .295, .605), (.08, .333, .567), (-.08, .333, .567), (.115, .39, .51), (-.115, .39, .51))


def held(X, k):
    """the solid things beyond the limbs that cloth can touch: both hands and the racket (n, 8). The bars of the racket face lie so close that no cloth fits between"""
    a = nz(X[TIP] - X[GRP])
    s = X[SID] - X[GRP]
    s = nz(s - a * (s @ a))
    rod = lambda p, q, r: (*p, r, *q, r)
    return np.array([rod(X[i], X[j], .026 * k) for i, j in HANDS] + [rod(X[GRP] + a * u + s * o, X[GRP] + a * v + s * o, .0115) for o, u, v in BARS], F)


THICK = {'shirt': .0085, 'shorts': .0075}


def cloth_mesh(av, h=.021):
    """One physical discretisation for the two pictures. Keep the avatar's render mesh intact."""
    from body import cluster
    a = copy.copy(av)
    a.gar, a.gw, a.ga, a.grel = {}, {}, {}, {}
    a.groups, a.sweat_index = {}, {}
    for n, (v, t) in av.gar.items():
        # A grid cell across x=0 used to weld the two shorts legs together.
        q = v + np.array([h / 2, 0, 0]) if n == 'shorts' else v
        _, group = np.unique(np.round(q / h).astype(int), axis=0, return_inverse=True)
        a.groups[n] = group.ravel()
        _, y, x, a.gw[n], a.ga[n], g = cluster(q, t, h, v, av.gw[n], av.ga[n], av.grel[n][:, None])
        if n == 'shorts' or h != .021:                        # the sweat lives on its own mesh
            from sweat import nearest
            a.sweat_index[n] = nearest(x, av.sweat.gar[n]['v'], 1)[0][:, 0]
        else:
            a.sweat_index[n] = np.arange(len(x))
        a.gar[n], a.grel[n] = (x, y), g[:, 0]
        if n == 'shirt' and av.collar is not None:                # which points of this mesh carry the collar
            from sweat import nearest
            a.lie = *nearest(av.collar[0], x)[:2], av.lie[2]
    return a


def embedding(v, guide, split, h=.021):
    """Local linear fit in the cut fabric. Reproduce affine strain even along a free edge."""
    from sweat import nearest
    I = nearest(v, guide, 20)[0]
    r = (guide[I] - v[:, None]).astype(float) / h
    w = np.maximum(0, 1 - (r * r).sum(2) / 5.) ** 3
    if split is not None:
        w[(v[:, 1:2] < split) & (v[:, :1] * guide[I, 0] < 0)] = 0
    B = np.concatenate([np.ones_like(r[:, :, :1]), r], 2)
    M = B.transpose(0, 2, 1) * w[:, None]
    H = M @ B + np.diag([1e-9, .006, .006, .006])
    weights = np.linalg.solve(H, M)[:, 0].astype(F)
    return I, weights / weights.sum(1, keepdims=True)


class Wardrobe:
    """clothes of one player"""
    def __init__(s, av, pool=None):
        s.av, s.pool = av, pool
        s.detail = {}
        if av.fine:
            h = .0145                                             # the film folds finer than the game can
            av = cloth_mesh(av, h)
            for n, (v, t) in s.av.gar.items():
                s.detail[n] = embedding(v, av.gar[n][0], av.x0[1, 1] - .11 if n == 'shorts' else None, h)
        s.sim = av
        s.weight = {}
        for n, weight in av.gw.items():
            # A loose hem is supported from the trunk. Thigh twist must not wind it up.
            keep = (B_PEL, B_MID, B_CHE, B_NECK, B_UAL, B_UAR) if n == 'shirt' else (B_PEL, B_THL, B_THR)
            w = np.zeros_like(weight)
            w[:, keep] = weight[:, keep]
            w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
            if n == 'shirt':
                # Let the cuff slide as a tube. Blending the chest into its support
                # collapses it when the arm swings across the trunk.
                v = av.gar[n][0]
                for side, b in enumerate((B_UAL, B_UAR)):
                    root = av.x0[4 + side]
                    axis = av.x0[7 + side] - root
                    u = (v - root) @ axis / (axis @ axis)
                    a = np.clip((u - .09) / .28, 0, 1) * np.clip((w[:, b] - .18) / .38, 0, 1)
                    a = a * a * (3 - 2 * a) * ((v[:, 0] > 0) == (side == 0))
                    w *= 1 - a[:, None]
                    w[:, b] += a
            s.weight[n] = w
        s.limbs = np.array([B_THL, B_THR])
        s.parent = np.array([B_PEL, B_PEL])
        s.g = {}
        k = av.pl.k
        hy, ny = av.x0[1][1], av.x0[NCK][1]
        for n, (v, t) in av.gar.items():
            y = v[:, 1]
            if n == 'shirt':
                low = np.clip((ny - .12 * k - y) / .30, 0, 1)       # a fine knit cut to the body: it lies on chest and flanks and lets their shape be seen, only the hem is free
                pin = np.where(y > ny - .05 * k, .10, .013 - .0105 * low)
                if av.fem:
                    low = np.clip((ny - .12 * k - y) / .25, 0, 1)   # close fit: elastic pull towards the body, weaker at the hem
                    pin = np.where(y > ny - .12 * k, .12, .016 - .010 * low)
            elif n == 'shorts':
                pin = np.where(y > hy + .055, 1., 0.)
                if av.fem:                                    # snug cut: the seat and the inner seam stay with the body
                    seam = np.exp(-(v[:, 0] / .055) ** 2) * np.clip((hy + .02 - y) / .04, 0, 1)
                    pin = np.maximum(pin, .006 + .05 * seam)
            else:
                pin = np.where(y > y.max() - .035, 1., 0.)
            if n == 'shirt':                                          # below the arm the cloth belongs neither to the arm nor to the trunk: only touch and the length of its yarn hold it
                root = av.x0[4:6]
                q = np.minimum(*(np.sqrt((((v - r - (np.sign(r[0]) * .01 * k, -.13 * k, 0)) / (np.array([.085, .15, .14]) * k)) ** 2).sum(1)) for r in root))
                s.free = np.clip((1.25 - q) / .6, 0, 1).astype(F)
                s.free = s.free ** 2 * (3 - 2 * s.free)
                pin = pin * (1 - .9 * s.free)
            s.g[n] = Garment(v, t, pin)
        s.rel = {}
        for n in s.g:                                         # the sewn edges are thicker and stand a little off
            v, t = av.gar[n]
            e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
            u, c = np.unique(e, axis=0, return_counts=True)
            rim = v[np.unique(u[c == 1])]
            d = np.sqrt(((v[:, None] - rim[None]) ** 2).sum(-1).min(1))
            s.rel[n] = (av.grel[n] + (.0100 if av.fem or n != 'shirt' else .0045) * np.clip(1 - d / .075, 0, 1) ** .7).astype(F)
        sewn = 0.
        if not av.fem:                                            # around the neck the shirt is sewn to its collar
            from sweat import nearest
            sewn = np.clip((.045 - nearest(av.gar['shirt'][0], av.collar[0])[2]) / .025, 0, 1)
        s.hold = {n: np.full(len(v), (.9 if n == 'shirt' else .2) * (.5 if av.fem else 1), F) for n, (v, t) in av.gar.items()}      # how firmly wet cloth of this cut clings
        if 'shorts' in s.g:
            y = av.gar['shirt'][0][:, 1]
            s.hold['shirt'] *= .25 + .75 * np.clip((y - av.gar['shorts'][0][:, 1].max()) / .06, 0, 1)
        s.bone = np.array([q[0] for q in av.P] + [-1] * (len(HANDS) + len(BARS)))
        s.infl = {n: np.zeros((len(s.bone), 8), F) for n in s.g}
        if 'shorts' in s.g:                                   # the shirt hangs over the shorts
            for i, pr in enumerate(av.P):
                if pr[0] in (0, 10, 11):
                    s.infl['shirt'][i, [3, 7]] = .011 if av.fem else .012
        a = engine.Args()
        arm = av.gw['shirt'][:, [B_UAL, B_UAR]].sum(1)
        engine.dll().c_part(s.g['shirt'].p, a(arm < .12, np.int32), len(s.bone), a(np.isin(s.bone, (B_UAL, B_UAR)), np.int32))
        if 'shorts' in s.g:                                   # the waistband lies below the shirt: a hand on the hip rests on the shirt, it does not catch the band
            hi = av.gar['shorts'][0][:, 1] > hy - .03
            engine.dll().c_part(s.g['shorts'].p, a(hi, np.int32), len(s.bone), a(np.isin(s.bone, (B_UAL, B_UAR, B_FAL, B_FAR, -1)), np.int32))
        s.tail = Tail(k) if av.fem else Mane(av)
        for n, g in s.g.items():                              # seams and buttons keep a garment on its limb: it can slide, not come off
            y = av.gar[n][0][:, 1]
            ease = np.clip((y.max() - y) / (.40 if n == 'shirt' else .12), 0, 1)
            slack = .010 + (.034 if n == 'shirt' else .030) * ease ** 1.3
            if n == 'shirt':
                slack = slack * (1 - sewn) + .004 * sewn + .30 * s.free
            engine.dll().c_leash(g.p, engine.Args()(slack))
            engine.dll().c_wet(g.p, engine.Args()(np.zeros(len(y), F)), engine.Args()(s.rel[n]))      # dry until somebody sweats; the cloth knows how thick the limb below it really is

    def soak(s, sweat, maps=None):
        """tell the solver how wet each point of the cloth is: heavier, sticks to the true shape of the skin, peels off when pulled hard"""
        a = engine.Args()
        if maps is None and hasattr(s.sim, 'sweat_index'):
            maps = {n: (i[:, None], np.ones((len(i), 1), F)) for n, i in s.sim.sweat_index.items()}
        for n, g in s.g.items():
            engine.quick().c_wet(g.p, a(sweat.see(n, *(maps[n] if maps else (None, None))) * s.hold[n]), a(s.rel[n]))

    def targets(s, A, t):
        # Knee planes flip at extension. A round shorts leg only receives
        # swing from its support. Axial slip is resisted by contact, not a hidden twist spring.
        b, a = s.limbs, A[s.parent]
        y = s.av.R0[b, :, 1]
        mul = lambda M, v: np.einsum('ijk,ik->ij', M, v)
        u, v = mul(a, y), mul(A[b], y)
        K = v[:, :, None] * u[:, None, :] - u[:, :, None] * v[:, None, :]
        Q = a + K @ a + (K @ K @ a) / np.maximum(1 + (u * v).sum(1), 1e-8)[:, None, None]
        A, t = A.copy(), t.copy()
        t[b] += mul(A[b] - Q, s.av.T0[b])
        A[b] = Q
        return {n: s.sim.skin(g[0], s.weight[n], A, t) for n, g in s.sim.gar.items()}

    def reset(s, X, look):
        if s.av.left:
            X, look = X * MIR, look * MIR
        A, t, R, T = s.av.bones(X, look)
        s.axes = R
        for n, x in s.targets(A, t).items():
            s.g[n].reset(x)
        s.last = np.concatenate([s.av.proxies(A, t), held(X, s.av.pl.k)])
        if s.tail:
            s.tail.reset(R[B_HEAD], T[B_HEAD])

    def step(s, X, look, dt, sub, wind=(0, 0, 0), bones=None):
        """Move the boundaries over dt. Hair uses sub, cloth integrates on its own material clock."""
        if s.av.left and bones is None:                                       # a left-handed player lives in the mirror; so does the wind around him
            X, look, wind = X * MIR, look * MIR, np.asarray(wind) * MIR
        A, t, R, T = bones or s.av.bones(X, look, getattr(s, 'axes', None) if 0 < dt < .2 else None, dt)
        s.axes = R
        tg = s.targets(A, t)
        new = np.concatenate([s.av.proxies(A, t), held(X, s.av.pl.k)])
        go = [(g.run, tg[nm], s.last, new, s.infl[nm], dt, sub, THICK[nm], 3, .35, wind, 1., .10) for nm, g in s.g.items()]
        for r in [s.pool.submit(*q) for q in go] if s.pool else [q[0](*q[1:]) for q in go]:
            if s.pool:
                r.result()
        s.last = new
        if s.tail:
            s.tail.step(R[B_HEAD], T[B_HEAD], X, dt, max(1, sub), wind)

    def get(s):
        o = {n: g.get() for n, g in s.g.items()}
        for n, (I, weights) in s.detail.items():
            x = np.einsum('ij,ijk->ik', weights, o[n][0][I])
            o[n] = x, _normals(x, s.av.gar[n][1])
        return {n: a for n, (a, b) in o.items()}, {n: b for n, (a, b) in o.items()}, s.tail.x.copy().astype(F) if s.av.fem else s.tail.d


class Tail:
    """pony tail: 170 inextensible strands"""
    def __init__(s, k, m=170, n=15, seg=.0215):
        r = np.random.default_rng(3)
        a, q = r.uniform(0, 2 * np.pi, m), .013 * np.sqrt(r.random(m))
        from groom import TIE
        s.root = np.stack([q * np.cos(a), TIE[1] + q * np.sin(a), np.full(m, TIE[2] + .002)], 1) * k
        s.dir = nz(np.stack([q * np.cos(a) * 10, -.42 + q * np.sin(a) * 10, np.full(m, -1.)], 1))
        s.m, s.n = m, n
        s.seg = seg * r.uniform(.78, 1.05, m)[:, None]
        s.off = np.stack([np.cos(a), np.sin(a)], 1) * r.random((m, 1))

    def reset(s, R, T):
        p = s.root @ R.T + T
        d = s.dir @ R.T
        i = np.arange(s.n)[None, :, None]
        s.x = p[:, None] + d[:, None] * i * s.seg[:, None]
        s.x[:, :, 1] -= .5 * (i[..., 0] * s.seg) ** 1.2 * .8
        s.x = np.ascontiguousarray(s.x, F)
        s.v = np.zeros_like(s.x)
        s.rt = (p, d)

    def step(s, R, T, X, dt, sub, wind=(0, 0, 0)):
        p1, d1 = s.root @ R.T + T, s.dir @ R.T
        p0, d0 = s.rt
        b = np.array([[*(T + R @ np.array([0, .02, -.015])), .104], [*X[NCK], .085], [*((X[NCK] + X[0]) / 2), .135]])
        q = engine.Args()
        engine.dll().t_step(q(wind), s.m, s.n, q(s.x), q(s.v), q(s.seg), q(p0), q(p1), q(d0), q(d1), q(b), C.c_float(dt / sub), sub)
        s.rt = (p1, d1)


class Mane:
    """long loose hair: guide strands that every hair of the head follows (h_step in native/engine.cpp)"""
    def __init__(s, av, m=170, quick=False):
        from face import SK_C, SK_R
        if not hasattr(av, 'guide'):
            q = av.strands[0][0]
            r = np.random.default_rng(4)
            pick = [int(r.integers(len(q)))]                       # spread evenly over the scalp
            d = np.full(len(q), 9.)
            while len(pick) < m:
                d = np.minimum(d, ((q[:, 0] - q[pick[-1], 0]) ** 2).sum(1))
                pick.append(int(np.argmax(d)))
            av.guide = np.ascontiguousarray(q[pick], F)
        g = av.guide[:56, ::2] if quick else av.guide                   # the live picture shows the mass of the hair: fewer and coarser strands will do
        s.k, s.g, s.hz = av.pl.k, np.ascontiguousarray(g * av.pl.k, F), 260 if quick else 700
        s.m, s.n = s.g.shape[:2]
        s.sk = np.concatenate([np.asarray(SK_C) * s.k, np.asarray(SK_R) * s.k]).astype(F)

    def reset(s, R, T):
        s.x, s.v = np.ascontiguousarray(s.g @ R.T + T, F), np.zeros_like(s.g)
        s.f = R.copy(), T.copy()

    def step(s, R, T, X, dt, sub, wind=(0, 0, 0)):
        q = engine.Args()
        b = np.array([[*(T + R @ np.array([0, -.115, -.022])), .056], [*(X[NCK] + [0, .0, 0]), .080]])
        sub = max(sub, int(np.ceil(dt * s.hz)))
        engine.dll().h_step(q(wind), s.m, s.n, q(s.x), q(s.v), q(s.g), q(s.f[0]), q(s.f[1]), q(R), q(T), q(s.sk), q(b), C.c_float(dt / sub), sub)
        s.f = R.copy(), T.copy()

    @property
    def d(s):
        """how far every guide point has moved, seen from the head"""
        return ((s.x - s.f[1]) @ s.f[0] - s.g).astype(F) / s.k


def follow(guide, p, k=4):
    """binds loose points of the hair to the nearest guide points"""
    g = guide.reshape(-1, 3)
    I, W = np.zeros((len(p), k), np.int32), np.zeros((len(p), k), F)
    for a in range(0, len(p), 2000):
        d = ((p[a:a + 2000, None] - g[None]) ** 2).sum(-1)
        i = np.argpartition(d, k, 1)[:, :k]
        w = 1 / (np.take_along_axis(d, i, 1) + 1e-5)
        I[a:a + 2000], W[a:a + 2000] = i, w / w.sum(1, keepdims=True)
    return I, W


def _net(t, n):
    """directed edges and the open rim of a mesh"""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    u, c = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    rim = np.zeros(n, bool)
    rim[u[c == 1]] = True
    a, b = np.concatenate([u, u[:, ::-1]]).T
    return a, b, np.bincount(a, minlength=n).clip(1), rim


def _normals(x, t):
    f = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    return nz(np.stack([sum(np.bincount(t[:, c], f[:, e], len(x)) for c in range(3)) for e in range(3)], 1)).astype(F)


_KEEP = {}


def covered(av, g):
    """the skin points that lie below a garment. A point whose surroundings are covered is covered too: one forgotten point would stick out as a hole"""
    if (id(av), g, 'cov') not in _KEEP:
        v, j = np.asarray(av.bv, float), np.asarray(av.cov[g][0])
        lo, hi = v[j].min(0) - .03, v[j].max(0) + .03
        i = np.where(((v > lo) & (v < hi)).all(1))[0]
        own = np.isin(i, j)
        d = ((v[i, None] - v[None, i]) ** 2).sum(-1) if len(i) < 6000 else None
        for _ in range(3):
            if d is None:
                share = np.concatenate([(lambda w: (w * own).sum(1) / w.sum(1))(((v[i[a:a + 1500], None] - v[None, i]) ** 2).sum(-1) < .028 ** 2) for a in range(0, len(i), 1500)])
            else:
                share = ((d < .028 ** 2) * own).sum(1) / (d < .028 ** 2).sum(1)
            own |= share > .72
        _KEEP[id(av), g, 'cov'] = np.union1d(j, i[own])
    return _KEEP[id(av), g, 'cov']


def layers(av, c0, c1, n0, p, p1, nn):
    """close to the camera cloth has a thickness: it cannot be folded sharper than that, and what lies below it stays below it,
    wherever the cloth has slid to. Returns both moments of the cloth, its normals, the skin and what is hidden completely"""
    from sweat import nearest
    c0, c1, n0, hid = dict(c0), dict(c1), dict(n0), {}
    for g in ('shirt', 'shorts'):
        if g not in c0:
            continue
        t, N = np.asarray(av.gar[g][1]), len(c0[g])
        if (id(av), g) not in _KEEP:
            q = _net(t, N)
            _KEEP[id(av), g] = (*q, nearest(av.gar[g][0], av.gar[g][0][q[3]])[2])
        a, b, k, rim, _ = _KEEP[id(av), g]
        mean = lambda q: np.stack([np.bincount(a, q[b, e], N) for e in range(3)], 1) / k[:, None]
        w = np.clip((.90 - np.linalg.norm(mean(np.asarray(n0[g])), axis=1)) / .25, 0, 1)
        for _ in range(2):
            w = np.maximum(w, .8 * np.bincount(a, w[b], N) / k)
        w = (.6 * w * ~rim)[:, None]
        x, y = np.asarray(c0[g], float), np.asarray(c1[g], float)
        for _ in range(12):
            x, y = x + w * (mean(x) - x), y + w * (mean(y) - y)
        c0[g], c1[g], n0[g] = x.astype(F), y.astype(F), _normals(x, t)

    def below(q, q1, m, g, gap, deep=.045, face=-.3):
        x, y, nc, rim = c0[g], c1[g], n0[g], _KEEP[id(av), g][3]
        I, W, D = nearest(q, x)
        h = ((q - (x[I] * W[..., None]).sum(1)) * nz((nc[I] * W[..., None]).sum(1))).sum(1) + gap
        edge = rim[I].any(1)
        a, b, k = _KEEP[id(av), g][:3]
        near = I[np.arange(len(q)), np.argmax(rim[I], 1)]          # at the open edge: is it on the side where the cloth goes on? (not "is it higher": a lifted leg lies flat)
        into = nz(np.stack([np.bincount(a, x[b, e], len(x)) for e in range(3)], 1)[near] / k[near, None] - x[near])
        go = np.clip(h, 0, deep) * (~edge | (deep > .05) & (((q - x[near]) * into).sum(1) > -.004)) * ((nc[I[:, 0]] * m).sum(1) > face)
        d = (nz((nc[I] * W[..., None]).sum(1)) * go[:, None]).astype(F)
        return q - d, q1 - d, (_KEEP[id(av), g][4][I].min(1) > .045) & (D < .05)       # last: so deep below the cloth that nobody can see it
    if 'shorts' in c0:
        v, w = av.gar['shirt'][0][:, 1], av.gar['shorts'][0][:, 1]
        x, y, nc = c0['shirt'], c0['shorts'], n0['shorts']                 # the shirt is worn outside: a hem that got caught below the shorts comes out again
        i = np.where(v < w.max() + .02)[0]
        I, W, D = nearest(x[i], y)
        m = nz((nc[I] * W[..., None]).sum(1))
        h = np.clip(.006 - ((x[i] - (y[I] * W[..., None]).sum(1)) * m).sum(1), 0, .09) * (x[i, 1] < y[I[:, 0], 1] + .012) * (D < .09)
        q = np.zeros_like(x)
        q[i] = m * h[:, None]
        a, b, k = _KEEP[id(av), 'shirt'][:3]
        for _ in range(4):
            z = np.stack([np.bincount(a, q[b, e], len(x)) for e in range(3)], 1) / k[:, None]
            q = np.where((np.linalg.norm(z, axis=1) > np.linalg.norm(q, axis=1))[:, None], z, q).astype(F)
        c0['shirt'], c1['shirt'] = x + q, c1['shirt'] + q
        n0['shirt'] = _normals(c0['shirt'], np.asarray(av.gar['shirt'][1]))
        j = np.where(w > v.min() - .02)[0]
        a, b = c0['shorts'].copy(), c1['shorts'].copy()
        no = np.zeros(len(a), bool)
        a[j], b[j], no[j] = below(a[j], b[j], n0['shorts'][j], 'shirt', .008, .09)
        c0['shorts'], c1['shorts'] = a, b
        hid['shorts'] = no
    p, p1, hid['skin'] = p.copy(), p1.copy(), np.zeros(len(p), bool)
    arm = np.stack([av.bw[:, ARM_L].sum(1), av.bw[:, ARM_R].sum(1)], 1)


    def cover(j, g, **k):
        q, q1, no = below(p[j], p1[j], nn[j], g, .008, **k)
        if g == 'shirt':                                          # a folded arm lies against the chest: the cloth there covers the chest, not the arm
            c = av.gw[g][:, [B_UAL, B_UAR]][nearest(p[j], c0[g])[0][:, 0]]
            own = np.clip(np.where(arm[j].max(1) < .5, 1., (c * arm[j]).sum(1) * 4 - .6), 0, 1).astype(F)
            q, q1, no = p[j] + (q - p[j]) * own[:, None], p1[j] + (q1 - p1[j]) * own[:, None], no & (own > .99)
        return q, q1, no
    for g in av.cov:
        j = covered(av, g)
        if g == 'shorts':                                         # the leg just below the hem: when the thigh is lifted the cloth hangs over it
            y = av.gar[g][0][:, 1].min()
            j = np.union1d(j, np.where((av.bv[:, 1] < y + .06) & (av.bv[:, 1] > y - .10) & (av.bw[:, [B_THL, B_THR]].sum(1) > .3))[0])
        p[j], p1[j], hid['skin'][j] = cover(j, g, deep=.085) if g == 'shorts' else cover(j, g)      # a bent thigh pushes far into the wide leg of the shorts
    hid['skin'] &= ~((np.abs(av.bv[:, 0]) < .10) & (av.bv[:, 1] > av.x0[NCK, 1] - .13))      # the open collar lets one look in
    for q in (SHL, SHR):                                          # and so does the wide sleeve of a lifted arm
        hid['skin'] &= ((av.bv - av.x0[q]) ** 2).sum(1) > (.25 * av.pl.k) ** 2
    j = np.where(av.bw[:, [B_CHE] + ARM_L + ARM_R].sum(1) > .5)[0]        # armpits: near the edge of the sleeve, but below cloth when the arm is up
    j = j[~np.isin(j, covered(av, 'shirt'))]
    p[j], p1[j], _ = cover(j, 'shirt', face=.25)
    return c0, c1, n0, p, p1, hid


def comb(guide, q, k=3):
    """binds whole strands (m,n,3) to the guides whose roots are nearest"""
    I, W = follow(guide[:, 0], q[:, 0], k)
    return I, W
