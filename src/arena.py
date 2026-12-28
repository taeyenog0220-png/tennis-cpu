"""The place: stands with moulded seats, wind screens, floodlight masts, street lamps, umpire chair, benches, autumn trees."""
import numpy as np
import ball as B
from body import nz, tube

F = np.float32
MASTS = [(-15.5, -13.), (-15.5, 13.), (15.5, -13.), (15.5, 13.), (-16., 0.), (16., 0.)]


def smooth(v, t):
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    return nz(np.stack([sum(np.bincount(t[:, c], fn[:, d], len(v)) for c in range(3)) for d in range(3)], 1))


def seat_mesh():
    """one-piece plastic bucket: rolled front lip, hollow pan, wrapped back; x across, y up, z towards the court"""
    p = np.array([(.205, -.040), (.214, -.012), (.196, .004), (.13, -.004), (.04, -.014), (-.05, -.012), (-.112, .010), (-.146, .060), (-.166, .15), (-.184, .26), (-.198, .345), (-.212, .362), (-.226, .345)])
    d = nz(np.gradient(p, axis=0))
    nn = np.stack([d[:, 1], -d[:, 0]], 1)
    u = np.array([-1, -.88, -.45, 0, .45, .88, 1])
    back = np.clip((p[:, 1] - .02) / .12, 0, 1)
    out = []
    for th in (0., .011):
        q = p - nn * th * -1.
        z = q[:, None, 0] + (.050 * back[:, None]) * np.abs(u)[None] ** 3
        y = q[:, None, 1] + (.022 * (1 - back[:, None])) * np.abs(u)[None] ** 4
        w = .215 - .020 * np.clip((p[:, 1] - .22) / .14, 0, 1) ** 2
        out.append(np.stack([w[:, None] * u[None] * (1 - .01 * (th > 0)), y, z], -1).reshape(-1, 3))
    v = np.concatenate(out)
    m, n = len(p), len(u)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing='ij')
    a = (i * n + j).ravel()
    q = np.stack([a, a + 1, a + n + 1, a + n], 1)
    k = m * n
    ring = np.concatenate([np.arange(n), np.arange(1, m) * n + n - 1, (m - 1) * n + np.arange(n - 2, -1, -1), np.arange(m - 2, 0, -1) * n])
    r2 = np.roll(ring, -1)
    rim = np.stack([ring, ring + k, r2 + k, r2], 1)
    q = np.concatenate([q, q[:, ::-1] + k, rim])
    t = np.concatenate([q[:, :3], q[:, [0, 2, 3]]])
    n = smooth(v, t)
    if n[3 * 7 + 3][1] < 0:
        t, n = t[:, ::-1], -n
    return v, t, n


def tree(rng, h=9.5, leaves=15000):
    """branches fork by the pipe rule (areas add up) and bend towards the light; leaves sit around the last twigs"""
    A, Bq, Rr, tips = [], [], [], []

    def grow(p, d, l, r, lev):
        n = 3 if lev < 2 else 2
        for _ in range(n):
            d = nz(d + rng.normal(0, .10, 3) + np.array([0, .05, 0]))
            q = p + d * l / n
            A.append(p), Bq.append(q), Rr.append(r)
            p, r = q, r * .95
        if lev >= 6:
            tips.append(p)
            return
        k = 3 if lev < 2 or rng.random() < .3 else 2
        a0 = rng.uniform(0, 6.28)
        e1 = nz(np.cross(d, [.3, .2, 1.]))
        e2 = np.cross(d, e1)
        for i in range(k):
            a = a0 + 6.283 * i / k + rng.normal(0, .25)
            s = np.radians(rng.uniform(22, 44)) * (1.15 if lev == 0 else 1)
            grow(p, nz(d * np.cos(s) + (e1 * np.cos(a) + e2 * np.sin(a)) * np.sin(s)), l * rng.uniform(.70, .84), r * k ** -.5, lev + 1)
    grow(np.zeros(3), np.array([0, 1., 0]), h * .235, h * .020, 0)
    tips = np.array(tips)
    # leaves grow in sprays along the thin twigs and droop a little; the crown closes, light comes through its gaps
    P0, P1, rad = np.array(A), np.array(Bq), np.array(Rr)
    thin = np.where(rad < np.quantile(rad, .72))[0]
    pick = thin[rng.integers(0, len(thin), leaves // 5)]
    u = rng.random((len(pick), 1))
    hub = P0[pick] * (1 - u) + P1[pick] * u + rng.normal(0, 1, (len(pick), 3)) * h * np.array([.020, .015, .020])
    c = np.repeat(hub, 5, 0)
    leaves = len(c)
    c = c + rng.normal(0, 1, (leaves, 3)) * np.array([.115, .075, .115]) - [0, .05, 0]
    n = nz(rng.normal(0, 1, (leaves, 3)) + [0, .5, 0])
    a = nz(np.cross(n, rng.normal(0, 1, (leaves, 3))))
    return np.array(A), np.array(Bq), np.array(Rr), c, a, np.cross(n, a), n


def leaf_quads(s, c, a, b, n, hue, size):
    """slightly folded pointed leaves: two triangles each"""
    L, W = a * size[:, None], b * (size * .62)[:, None]
    f = n * (size * .22)[:, None]
    v = np.stack([c - L, c + W + f - L * .1, c + L, c - W + f - L * .1], 1)
    i = np.arange(len(c))[:, None] * 4
    t = np.concatenate([i + [0, 1, 2], i + [0, 2, 3]])
    nn = np.stack([n, nz(n - b * .35), n, nz(n + b * .35)], 1)
    s.mesh(v.reshape(-1, 3), t, nn.reshape(-1, 3), 'leaf', None, None, np.repeat(hue, 4))


def ry(a):
    c, q = np.cos(a), np.sin(a)
    return np.array([[c, 0, q], [0, 1, 0], [-q, 0, c]])


def stadium(s):
    rng = np.random.default_rng(5)
    for z in (-18.4, 18.4):                                                        # wind screens
        s.box([(0, 1.55, z)], [(9.6, 1.55, .03)], 'screen')
        s.caps([(-9.7, 3.14, z)], [(9.7, 3.14, z)], .030, 'steel')
        x = np.linspace(-9.6, 9.6, 9)
        o = np.stack([x, 0 * x, 0 * x + z + np.sign(z) * .08], 1)
        s.caps(o, o + [0, 3.2, 0], .038, 'steel')
    for x in (-9.6, 9.6):
        s.box([(x, .5, 0)], [(.03, .5, 18.4)], 'board')
        s.caps([(x, 1.04, -18.4)], [(x, 1.04, 18.4)], .028, 'steel')
    # stands: treads, half steps in the aisles, yellow nosings, hand rails, seats
    sv, st, sn = seat_mesh()
    P, Q, C = [], [], []
    for sx in (-1, 1):
        for r in range(9):
            s.box([(sx * (11.4 + r * .85), .25 + r * .22, 0)], [(.43, .25 + r * .22, 19)], 'concrete')
            top = .5 + r * .44
            for sz in (-1, 1):
                x = sx * (11.4 + r * .85 - .43)
                if r:
                    s.box([(x - sx * .21, top - .33, sz * 6.2)], [(.21, .11, .47)], 'concrete')
                    s.box([(x - sx * .40, top - .2175, sz * 6.2)], [(.022, .003, .46)], 'nosing')
                s.box([(x + sx * .024, top + .0025, sz * 6.2)], [(.022, .003, .46)], 'nosing')
            zz = np.arange(-18.4, 18.41, .52)
            zz = zz[np.abs(np.abs(zz) - 6.2) > .74]
            P.append(np.stack([0 * zz + sx * (11.52 + r * .85), 0 * zz + top + .41, zz], 1))
            Q += [ry(-sx * np.pi / 2)] * len(zz)
            C.append(rng.random(len(zz)))
        for sz in (-1, 1):
            a, b = np.array([sx * 11.1, 1.45, sz * 6.2]), np.array([sx * 18.0, 1.45 + .44 * 8.1, sz * 6.2])
            for lo, hi in ((.02, .30), (.36, .64), (.70, .98)):
                u, w = a + (b - a) * lo, a + (b - a) * hi
                s.caps([u, u, w], [w, u - [0, .92, 0], w - [0, .92, 0]], .021, 'steel')
    for sz in (-1, 1):
        for r in range(6):
            s.box([(0, .9 + r * .22, sz * (20.4 + r * .85))], [(9.5, .9 + r * .22, .43)], 'concrete')
            xx = np.arange(-9., 9.01, .52)
            xx = xx[np.abs(xx) > .70]
            P.append(np.stack([xx, 0 * xx + 2.21 + r * .44, 0 * xx + sz * (20.52 + r * .85)], 1))
            Q += [ry(np.pi if sz > 0 else 0.)] * len(xx)
            C.append(rng.random(len(xx)))
    P, Q, C = np.concatenate(P), np.array(Q), np.concatenate(C)
    m = len(sv)
    v = np.einsum('nij,vj->nvi', Q, sv) + P[:, None]
    n = np.einsum('nij,vj->nvi', Q, sn)
    t = (st[None] + m * np.arange(len(P))[:, None, None]).reshape(-1, 3)
    pale = rng.random(len(P)) < .06
    from scene import MATS
    s.mesh(v.reshape(-1, 3), t, n.reshape(-1, 3), np.repeat(np.where(pale, MATS['seat2'], MATS['seat']), len(st)), np.tile(sv, (len(P), 1)), None, np.repeat(C, m))
    k = P - [0, .02, 0]
    bk = np.einsum('nij,j->ni', Q, [0, 0, -1.])
    s.caps(k + bk * .02, k + bk * .02 - [0, .36, 0], .019, 'steel')
    # floodlight masts: tapered galvanised steel, flange, ladder, cross arms, panels with visor and cooling fins
    for (x, z) in MASTS:
        d = nz(np.array([-x * .75, -13.2, -z * .55]))
        o = np.array([x, 13.2, z])
        u = nz(np.cross(d, [0, 1, 0]))
        w = np.cross(u, d)
        R = np.stack([u, w, d], 1)
        s.box([o - d * .10], [(1.60, .90, .05)], 'dark', R)
        s.box([o + w * .93 + d * .06, o - w * .93 + d * .02], [(1.64, .02, .16), (1.64, .02, .10)], 'steel', R)
        s.box([o + u * 1.62 + d * .02, o - u * 1.62 + d * .02], [(.02, .93, .10)], 'steel', R)
        q = np.linspace(-1.5, 1.5, 40)[:, None]
        s.box(o - d * .22 + q * u, [(.007, .80, .075)], 'dark', R)
        s.caps(o - d * .20 + w * np.array([[.45], [-.45]]) - u * 1.7, o - d * .20 + w * np.array([[.45], [-.45]]) + u * 1.7, .045, 'steel')
        bx, bz = o[0] - d[0] * .38, o[2] - d[2] * .38
        y = np.linspace(0, 14.0, 9)
        rr = np.linspace(.17, .085, 9)
        pv, pn, pt = tube(np.stack([0 * y + bx, y, 0 * y + bz], 1), np.stack([rr, rr], 1), 16)
        s.mesh(pv, pt, pn, 'steel')
        s.box([(bx, .03, bz)], [(.30, .03, .30)], 'steel')
        ly = np.arange(2.4, 13.4, .30)
        sd = nz(np.array([-bz, 0, bx]))
        e = np.stack([0 * ly + bx, ly, 0 * ly + bz], 1) + nz(np.array([bx, 0, bz])) * .24
        s.caps(e - sd * .17, e + sd * .17, .010, 'steel')
        s.caps([e[0] - sd * .17, e[0] + sd * .17], [e[-1] - sd * .17, e[-1] + sd * .17], .013, 'steel')
        s.box([(bx, 1.5, bz + .22)], [(.16, .24, .09)], 'steel')
    # street lamps at the corners of the walk: cast post, swan neck, enamel shade, opal bulb
    for x in (-10.5, 10.5):
        for z in (-17.6, 17.6):
            sg = -np.sign(x)
            y = np.array([0, .10, .45, .55, 1.0, 3.6, 3.7])
            rr = np.array([.13, .12, .085, .10, .052, .042, .055])
            pv, pn, pt = tube(np.stack([0 * y + x, y, 0 * y + z], 1), np.stack([rr, rr], 1), 14)
            s.mesh(pv, pt, pn, 'iron')
            a = np.linspace(0, np.pi, 11)
            c = np.stack([x + sg * .28 * (1 - np.cos(a)), 3.7 + .42 * np.sin(a) ** .8, 0 * a + z], 1)
            pv, pn, pt = tube(c, .022, 10)
            s.mesh(pv, pt, pn, 'iron')
            e = c[-1]
            y = np.array([.02, -.02, -.06, -.13, -.155, -.150, -.12, -.05])
            rr = np.array([.02, .06, .075, .20, .235, .228, .19, .06])
            pv, pn, pt = tube(e + np.stack([0 * y, y, 0 * y], 1), np.stack([rr, rr], 1), 24)
            s.mesh(pv, pt, smooth(pv, pt) * np.sign((smooth(pv, pt) * pn).sum(1).mean() + 1e-9), 'iron')
            s.caps([e - [0, .125, 0]], [e - [0, .135, 0]], .062, 'bulbW')
    # umpire chair
    X = 6.75
    for a in (-.32, .32):
        for b in (-.30, .30):
            s.caps([(X + a * 1.5, 0, b * 1.3)], [(X + a, 1.75, b)], .022, 'metal')
        s.caps([(X + a, 1.75, -.30)], [(X + a, 1.75, .30)], .022, 'metal')
        s.caps([(X + .32, 1.8, a)], [(X + .36, 2.55, a)], .02, 'metal')
        s.caps([(X - .34, 2.05, a)], [(X + .34, 2.05, a)], .02, 'metal')
    for i in range(1, 6):
        y = .29 * i
        s.caps([(X - .48 + .09 * y, y, -.36)], [(X - .48 + .09 * y, y, .36)], .016, 'metal')
    s.mesh(sv @ ry(-np.pi / 2).T * 1.25 + [X + .02, 1.84, 0], st, sn @ ry(-np.pi / 2).T, 'seat', sv, None, np.full(len(sv), .5))
    s.box([(X, 1.78, 0)], [(.33, .02, .31)], 'metal')
    from scene import bottle
    for z in (-2.6, 2.6):                                                          # benches with bottles and towel
        for q in range(4):
            s.box([(6.86 + .095 * q, .46, z)], [(.040, .016, .78)], 'wood')
        for q in range(2):
            s.box([(7.24, .66 + .13 * q, z)], [(.014, .048, .78)], 'wood')
        for a in (-.6, .6):
            s.box([(7.0, .22, z + a), (7.225, .55, z + a)], [(.17, .22, .018), (.014, .30, .018)], 'iron')
        s.box([(6.98, .505, z + .35)], [(.15, .018, .22)], 'towel')
        bottle(s, (6.95, .477, z - .35))
        bottle(s, (7.05, .477, z - .47))
    for x in (-1, 1):
        s.caps([(x * (B.POST_X + .07), 0, 0)], [(x * (B.POST_X + .07), 1.10, 0)], .045, 'post')
        s.caps([(x * (B.POST_X + .07), 1.12, 0)], [(x * (B.POST_X + .07), 1.12, 0)], .050, 'metal')
    # trees around the ground
    kinds = [tree(np.random.default_rng(20 + i), h) for i, h in enumerate((9.0, 10.5, 8.0))]
    spots = [(x, z) for z in (-30.5, 28.5) for x in np.linspace(-23, 23, 8)] + [(x, z) for x in (-24.5, 24.5) for z in np.linspace(-20, 20, 7)]
    i = 0
    for x, z in spots:
        x, z = x + rng.normal(0, 1.1), z + rng.normal(0, 1.1)
        A, Bq, Rr, c, da, db, dn = kinds[i % 3]
        i += 1
        R, k, o = ry(rng.uniform(0, 6.28)), rng.uniform(.88, 1.18), np.array([x, 0, z])
        s.caps(A @ R.T * k + o, Bq @ R.T * k + o, Rr * k, 'bark')
        base = rng.uniform(.15, .95)
        leaf_quads(s, c @ R.T * k + o, da @ R.T, db @ R.T, dn @ R.T, np.clip(base + rng.normal(0, .16, len(c)), 0, 1), rng.uniform(.052, .092, len(c)))
    # fallen leaves, stuck to the wet ground outside the playing area
    n = 130
    c = np.stack([rng.uniform(-9.4, 9.4, n), np.full(n, .006), rng.uniform(-18.2, 18.2, n)], 1)
    c = c[(np.abs(c[:, 0]) > 8.3 + rng.normal(0, .5, n)) | (np.abs(c[:, 2]) > 17.1 + rng.normal(0, .4, n))]
    nn = nz(rng.normal(0, .12, c.shape) + [0, 1, 0])
    a = nz(np.cross(nn, rng.normal(0, 1, c.shape)))
    leaf_quads(s, c, a, np.cross(nn, a), nn, np.clip(rng.normal(.5, .25, len(c)), 0, 1), rng.uniform(.03, .05, len(c)))
    s.box([(0, -.02, 60), (0, -.02, -60), (60, -.02, 0), (-60, -.02, 0)], [(80, .015, 41), (80, .015, 41), (50, .015, 19), (50, .015, 19)], 'soil')
