"""Stadium, materials, lights and per-frame scene assembly (meshes + capsules -> arrays for the engine)."""
import ctypes as C
import math
import numpy as np
import ball as B
from body import nz, tube, racket_mesh, racket_frame, Avatar, B_HEAD, B_FAL, B_HAL, B_FOL, B_FOR, B_BL, B_BR, NB, MIR
from anatomy import EYE as EYE_C, phong_sub
from player import GRP
from arena import MASTS, stadium
from world import W, SOLAR

F = np.float32
MATS = {}
_rows = []


def mat(name, col, ty, rough=.6, f0=.04, trans=0., ex=0.):
    MATS[name] = len(_rows)
    _rows.append([*col, ty, rough, f0, trans, ex])


DIFF, SKIN, CLOTH, PLAST, GLASS, EMIT, METAL, BALL, GROUND, HAIR, LIGHT, LED, FACE, EYE, SHOE, SEAT, CONC, LEAF, SCREEN = range(19)
mat('skinA', (.52, .295, .195), SKIN, .52, .027, 0, .185)     # last value: sock height in rest pose
mat('skinB', (.60, .365, .255), SKIN, .50, .032, 0, .132)
mat('faceA', (.52, .295, .195), FACE, .52, .027, 0, 1)
mat('faceB', (.60, .365, .255), FACE, .47, .032, 0, 0)
mat('shirtA', (.77, .78, .79), CLOTH, .80, .1, .10, .9)     # f0 slot: tailoring code
mat('shortsA', (.014, .024, .058), CLOTH, .78, .2, .04, .3)
mat('ball', (.7, .85, .06), BALL, .9, .02)                    # index 6
mat('ball2', (.7, .85, .06), BALL, .9, .02)                   # index 7: spheres using local normals
mat('shirtB', (.62, .175, .135), CLOTH, .82, .3, .13, .5)
mat('shortsB', (.74, .75, .77), CLOTH, .85, .4, .08, .3)
mat('capA', (.014, .020, .040), CLOTH, .85, .0, 0, 0)
mat('capB', (.78, .79, .81), CLOTH, .8, .0, 0, 0)
mat('hairA', (.022, .014, .009), HAIR, .36, .045, 0, 1)
mat('hairB', (.098, .061, .036), HAIR, .42, .045, 0, 1)
mat('strandA', (.031, .0195, .0125), HAIR, .26, .05, 0, 0)
mat('strandB', (.150, .098, .058), HAIR, .32, .05, 0, 0)
mat('lash', (.018, .012, .009), HAIR, .45, .04, 0, 0)
mat('browB', (.150, .085, .045), HAIR, .45, .04, 0, 0)
mat('browA', (.045, .027, .017), HAIR, .45, .04, 0, 0)
mat('shoeA', (.016, .016, .018), SHOE, .48, .04, 0, 1)
mat('shoeB', (.74, .75, .76), SHOE, .42, .04, 0, 2)
mat('eyeA', (.095, .052, .022), EYE, .05, .030)
mat('eyeB', (.070, .074, .050), EYE, .05, .030)
mat('frameA', (.70, .71, .73), PLAST, .16, .06, 0, 3)
mat('frameB', (.012, .013, .016), PLAST, .16, .06)
mat('grip', (.02, .02, .022), DIFF, .75, .03)
mat('gum', (.020, .021, .024), PLAST, .46, .04)
mat('gripB', (.36, .025, .022), DIFF, .7, .03)
mat('string', (.80, .80, .74), PLAST, .25, .05, .3)
mat('stringB', (.80, .80, .74), PLAST, .25, .05, .3)
mat('netcord', (.018, .018, .020), DIFF, .6, .04)
mat('tape', (.74, .75, .76), CLOTH, .8, .0, .10, .3)
mat('post', (.035, .06, .06), METAL, .3, .5)
mat('metal', (.55, .56, .58), METAL, .28, .5)
mat('screen', (.020, .085, .075), SCREEN, .8, .03, 0, 1)
mat('concrete', (.36, .345, .32), CONC, .85, .035)
mat('seat', (.012, .085, .29), SEAT, .35, .045)
mat('seat2', (.30, .32, .34), SEAT, .35, .045)
mat('white', (.62, .63, .65), PLAST, .4, .04)
mat('dark', (.02, .021, .024), PLAST, .4, .04)
mat('water', (.985, .995, 1.), GLASS, 0, 1.333)
mat('glass', (.93, .985, .97), GLASS, 0, 1.5)
mat('bulbW', (1., .62, .30), EMIT, 5.)
mat('bulbC', (.55, .75, 1.), EMIT, 5.)
mat('bulbR', (1., .16, .08), EMIT, 4.)
mat('board', (.016, .070, .064), SCREEN, .8, .03, 0, 0)
mat('steel', (.46, .47, .48), METAL, .42, .5)
mat('iron', (.022, .026, .024), PLAST, .32, .05, 0, 1)
mat('nosing', (.55, .36, .035), DIFF, .7, .04)
mat('wood', (.27, .135, .058), DIFF, .5, .04, 0, 1)
mat('bark', (.085, .062, .048), DIFF, .9, .03, 0, 1)
mat('leaf', (.6, .2, .03), LEAF, .4, .035, 1.)
mat('soil', (.075, .070, .045), DIFF, .95, .03, 0, 1)
mat('towel', (.72, .30, .10), CLOTH, .95, .0, 0, .3)
mat('bandA', (.74, .75, .77), CLOTH, .95, .0, .0, 0)
mat('bandB', (.78, .79, .81), CLOTH, .95, .0, .1, 0)
mat('fuzz', (.66, .82, .06), DIFF, .95, .02, .5)
MAT_TABLE = np.array(_rows, F).reshape(-1, 2, 4)
REFR = {MATS['water'], MATS['glass']}


class Soup:
    """accumulates triangles and capsules for one frame"""
    def __init__(s):
        s.v0, s.v1, s.n, s.r, s.t, s.m, s.at, s.wt = [], [], [], [], [], [], [], []
        s.c = []
        s.o = 0

    def mesh(s, v0, t, n, mat, rest=None, v1=None, attr=None, wet=None):
        v0 = np.asarray(v0, F)
        s.wt.append(np.zeros(len(v0), F) if wet is None else np.asarray(wet, F).ravel())
        s.at.append(np.zeros(len(v0), F) if attr is None else np.asarray(attr, F).ravel())
        s.v0.append(v0)
        s.v1.append(v0 if v1 is None else np.asarray(v1, F))
        s.n.append(np.asarray(n, F))
        s.r.append(np.asarray(v0 if rest is None else rest, F))
        s.t.append(np.asarray(t) + s.o)
        s.m.append(np.full(len(t), MATS[mat], np.int32) if isinstance(mat, str) else np.asarray(mat, np.int32))
        s.o += len(v0)

    def caps(s, a0, b0, r, mat, a1=None, b1=None, ua=None, ub=None):
        a0, b0 = np.asarray(a0, F).reshape(-1, 3), np.asarray(b0, F).reshape(-1, 3)
        a1 = a0 if a1 is None else np.asarray(a1, F).reshape(-1, 3)
        b1 = b0 if b1 is None else np.asarray(b1, F).reshape(-1, 3)
        n = len(a0)
        z = np.zeros(n, F)
        s.c.append((a0, b0, a1, b1, np.broadcast_to(np.asarray(r, F), (n,)).copy(), np.full(n, MATS[mat], np.int32),
                    z if ua is None else np.asarray(ua, F), z if ub is None else np.asarray(ub, F)))

    def flat(s, v, t, mat, rest=None):
        """flat-shaded mesh"""
        v = np.asarray(v, F)[np.asarray(t)]
        n = nz(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]))
        s.mesh(v.reshape(-1, 3), np.arange(len(v) * 3).reshape(-1, 3), np.repeat(n, 3, 0), mat)

    def box(s, c, h, mat, R=None):
        c, h = np.asarray(c, F).reshape(-1, 3), np.asarray(h, F).reshape(-1, 3)
        h = np.broadcast_to(h, c.shape)
        k = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], F)
        q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        t = np.concatenate([q[:, :3], q[:, [0, 2, 3]]])
        v = k[None] * h[:, None]
        if R is not None:
            v = v @ np.asarray(R, F).T
        v = v + c[:, None]
        s.flat(v.reshape(-1, 3), (t[None] + 8 * np.arange(len(c))[:, None, None]).reshape(-1, 3), mat)

    def arrays(s):
        v0, v1, n, r = (np.concatenate(a) if a else np.zeros((0, 3), F) for a in (s.v0, s.v1, s.n, s.r))
        t = np.concatenate(s.t) if s.t else np.zeros((0, 3), int)
        m = np.concatenate(s.m) if s.m else np.zeros(0, np.int32)
        c = [np.concatenate([q[i] for q in s.c]) for i in range(8)] if s.c else [np.zeros((0, 3), F)] * 4 + [np.zeros(0, F), np.zeros(0, np.int32), np.zeros(0, F), np.zeros(0, F)]
        return v0, v1, n, r, t, m, c

    def pack(s):
        """plain arrays for the engine"""
        v0, v1, n, r, t, m, (a0, b0, a1, b1, cr, cm, ua, ub) = s.arrays()
        mv = (np.abs(v0 - v1).max(1) > 1e-6) if len(v0) else np.zeros(0, bool)
        refr = np.isin(m, list(REFR))
        fl = (mv[t].any(1) * 2 + refr).astype(np.int32) if len(t) else np.zeros(0, np.int32)
        cfl = ((np.abs(a0 - a1).max(1) > 1e-6) | (np.abs(b0 - b1).max(1) > 1e-6)) * 2 + np.isin(cm, list(REFR))
        nv, nc = len(v0), len(cr)
        z = lambda a, w=None: np.concatenate([a, (np.zeros(len(a), F) if w is None else w)[:, None]], 1).astype(F)
        vn = np.concatenate([z(n, np.concatenate(s.wt) if s.wt else None), z(a0, ua), z(b0, ub)])
        vr = np.concatenate([z(r, np.concatenate(s.at) if s.at else np.zeros(0, F)), z(a1), z(b1)])
        I = np.empty((len(t) + nc, 4), np.int32)
        I[:len(t), :3], I[:len(t), 3] = t, m
        i = np.arange(nc)
        I[len(t):] = np.stack([nv + i, nv + nc + i, -np.ones(nc), cm], 1)
        return dict(v0=v0, v1=v1, tri=t.astype(np.int32), a0=a0, b0=b0, a1=a1, b1=b1, r=cr, flags=np.concatenate([fl, cfl.astype(np.int32)]), idx=I, vn=vn, vr=vr)


# ------------------------------------------------------------------------------------------------- stadium
def lights(power=(1, 1, 1, 1, 1, 1), w=None, measure=False):
    """six floodlight panels and the sun, as bright as the world w has them now (measure: lamps on, no sun)"""
    w = w or W
    base = 0. if not (measure or w.on) else 9.                      # together about 3000 lux on the court
    out = []
    for (x, z), p in zip(MASTS, power):
        c = np.array([x, 13.2, z])
        d = nz(np.array([-x * .75, -13.2, -z * .55]))
        u = nz(np.cross(d, [0, 1, 0]))
        v = np.cross(u, d)
        hu, hv = 1.55, .85
        col = np.array([1., .97, .92])
        if np.cross(u, v) @ d < 0:                                  # cross(u,v) must point along d
            u = -u
        out.append([[*c, 4 * hu * hv], [*(u * hu), 0], [*(v * hv), 0], [*(col * base * max(p, 1e-3)), 0]])
    D, r = 380., 380. * math.tan(math.radians(.2665))               # the real angular size, so its half shadows are right
    q = w.sun
    u = nz(np.cross(q, [0, 1, 0])) * r
    v = np.cross(u, q) * -1.
    if np.cross(u, v) @ q > 0:
        u = -u
    e = np.zeros(3) if measure or q[1] < -.015 else w.beam * w.UNIT
    out.append([[*(q * D), math.pi * r * r], [*u, 0], [*v, 0], [*(e * D * D / (math.pi * r * r)), 1.]])
    return np.array(out, F)


_sky = [None]


def daylight(w=None):
    """paints the sky of the world w for the film renderer and sets the white balance; -> exposure, by the same rule as native/relight.h"""
    import engine
    w = w or W
    key = tuple(np.round(w.atmos(), 5))
    if _sky[0] is None or _sky[0][0] != key:
        beam, amb, clear = w.sky(2048, 512)
        lamp = np.zeros(3)
        for c, u, v, e in lights(w=w)[:-1].astype(float):
            z = c[:3]
            q = z @ z
            n = nz(np.cross(u[:3], v[:3]))
            lamp += e[:3] * c[3] * max(0., -(n @ z) / math.sqrt(q)) * z[1] / math.sqrt(q) / q
        il = beam * clear * max(w.sun[1], 0.) + engine.dll_sky_light() + lamp
        l = float(il @ [.25, .65, .10])
        alb = .13 + .45 * min(1., w.snow_mm / 5)
        up = float(engine.dll_sky_light() @ [.25, .65, .10]) / (l * alb + 1e-9)                    # how much brighter than the ground the sky is: under a closed layer the camera closes down for it
        seen = (l * alb / math.pi) ** .30 * (l * .041) ** .70 * max(1., up / 3.5) ** .6
        wb = (l / (il + 1e-9)) ** .36 * SOLAR ** -.64                 # film made for daylight, corrected a third of the way towards the light of the hour
        engine.dll().e_wb(*(C.c_float(float(q)) for q in wb))
        _sky[0] = key, clear, .19 / seen * min(1., max(1e-3, seen / .4)) ** .17
    return min(_sky[0][2], 60.)


def through(li):
    """the sun of lights() as the clouds of the sky painted last let it through"""
    li = li.copy()
    li[-1, 3, :3] *= max(_sky[0][1], 1e-4)
    return li


def rim(eye, at, back=1.6, front=.50):
    """film-set lighting plan: masts behind the subject strong, masts behind the camera dim"""
    v = nz((np.asarray(at, float) - eye) * [1, 0, 1])
    c = np.asarray(at, float) * [1, 0, 1]
    return [front + back * max(0., float(nz(np.array([x, 0, z]) - c) @ v)) for x, z in MASTS]


def fall(w, eye, at, t0, t1, reach=7.):
    """what falls through the picture between t0 and t1: (start, end, radius, material) or None. Drop sizes follow Marshall and Palmer, speeds follow from size"""
    if w.rain < .1 and w.snowfall < .05:
        return None
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    f = nz(at - eye)
    box = np.array([12., 6., 12.])
    lo = eye + f * 4.5 - box / 2
    lo[1] = 0
    rng = np.random.default_rng(5)
    snow = w.snowfall > w.rain
    if snow:
        n = int(min(330 * (w.snowfall / 2.5) ** .8, 500) * box.prod())
        d = rng.gamma(9., .00045, n)
        vt = .75 + 90 * d
    else:
        lam = 4.1 * w.rain ** -.21
        n = int(min(8000 / lam * math.exp(-1.1 * lam), 420) * box.prod())
        d = (1.1 + rng.exponential(1 / lam, n)).clip(0, 5) * 1e-3
        vt = 9.65 - 10.3 * np.exp(-600 * d)
    u = np.array(w.mean(2.))
    v = np.stack([u[0] + 0 * vt, -vt, u[2] + 0 * vt], 1)
    p = rng.random((n, 3)) * box + v * t0
    if snow:
        a = rng.uniform(0, 6.28, n)
        q = rng.uniform(1.2, 3., n)
        p += .12 * np.stack([np.sin(a + t0 * q), 0 * a, np.cos(1.7 * a + t0 * q)], 1)
        v = v + .12 * q[:, None] * np.stack([np.cos(a + t0 * q), 0 * a, -np.sin(1.7 * a + t0 * q)], 1)
    p = lo + (p - lo) % box
    e = p - eye
    z = e @ f
    k = (z > .55) & (z < reach) & ((e * e).sum(1) < (z * 1.25 + .1) ** 2) & (p[:, 1] > .004)
    p, v, r = p[k], v[k], d[k] / 2
    return p.astype(F), (p + v * (t1 - t0)).astype(F), r.astype(F), 'white' if snow else 'water'


def bottle(s, at):
    """surface of revolution: glass wall + water core"""
    def rev(prof, nm, m=28):
        prof = np.asarray(prof, float)
        a = np.linspace(0, 2 * np.pi, m, endpoint=False)
        v = np.stack([prof[:, None, 0] * np.cos(a), np.broadcast_to(prof[:, None, 1], (len(prof), m)), prof[:, None, 0] * np.sin(a)], -1)
        d = np.gradient(prof, axis=0)
        nn = nz(np.stack([d[:, 1], -d[:, 0]], 1))
        n = np.stack([nn[:, None, 0] * np.cos(a), np.broadcast_to(nn[:, None, 1], (len(prof), m)), nn[:, None, 0] * np.sin(a)], -1)
        i, j = np.meshgrid(np.arange(len(prof) - 1), np.arange(m), indexing='ij')
        i, j = i.ravel(), j.ravel()
        q = np.stack([i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j], 1)
        s.mesh(v.reshape(-1, 3) + at, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), n.reshape(-1, 3), nm)
    t = np.linspace(0, 1, 12)
    sh = [(.034 - .021 * (3 * u * u - 2 * u ** 3), .150 + .045 * u) for u in t]
    rev([(1e-4, .0), (.030, .0), (.034, .004), (.034, .15)] + sh + [(.013, .215), (1e-4, .216)], 'glass')
    rev([(1e-4, .004), (.029, .004), (.0315, .008), (.0315, .120), (1e-4, .1205)], 'water')
    rev([(1e-4, .216), (.0155, .216), (.0155, .238), (1e-4, .239)], 'white', 20)


# ------------------------------------------------------------------------------------------------- net
class NetSkin:
    """fine twine net (45 mm mesh) hung on the coarse simulated net"""
    def __init__(s, X, rest):
        s.X, s.rest = X, rest
        s.nx = 224
        s.xs = np.linspace(-B.POST_X, B.POST_X, s.nx)
        s.ny = 21
        s.fy = np.linspace(0, 1, s.ny)

    def nodes(s, disp):
        ny = disp.shape[1]
        g = (s.rest + disp)
        u = (s.xs + B.POST_X) / (2 * B.POST_X) * (len(s.X) - 1)
        i = np.minimum(u.astype(int), len(s.X) - 2)
        a = (u - i)[:, None, None]
        c = lambda k: g[np.clip(i + k, 0, len(s.X) - 1)]
        q = .5 * (2 * c(0) + (c(1) - c(-1)) * a + (2 * c(-1) - 5 * c(0) + 4 * c(1) - c(2)) * a ** 2 + (3 * c(0) - c(-1) - 3 * c(1) + c(2)) * a ** 3)
        v = s.fy * (ny - 1)
        j = np.minimum(v.astype(int), ny - 2)
        b = (v - j)[None, :, None]
        d = lambda k: q[:, np.clip(j + k, 0, ny - 1)]
        return .5 * (2 * d(0) + (d(1) - d(-1)) * b + (2 * d(-1) - 5 * d(0) + 4 * d(1) - d(2)) * b ** 2 + (3 * d(0) - d(-1) - 3 * d(1) + d(2)) * b ** 3)

    def add(s, soup, d0, d1):
        p, q = s.nodes(d0), s.nodes(d1)
        r = .0016
        soup.caps(p[:-1, :-1], p[1:, :-1], r, 'netcord', q[:-1, :-1], q[1:, :-1])
        soup.caps(p[:, :-1], p[:, 1:], r, 'netcord', q[:, :-1], q[:, 1:])
        # white band folded over the cord
        def band(p):
            t = p[:, -1]
            dn = nz(p[:, -2] - p[:, -1])
            e = np.array([0, 0, 1.])
            pr = [t + e * .008 + dn * .055, t + e * .009 + dn * .0, t - dn * .010, t - e * .009, t - e * .008 + dn * .055]
            return np.stack(pr, 1)
        a, b = band(p), band(q)
        n = s.nx
        nn = np.broadcast_to(np.array([[0, .05, 1], [0, .5, .8], [0, 1, 0], [0, .5, -.8], [0, .05, -1]]), (n, 5, 3)).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(n - 1), np.arange(4), indexing='ij')
        i, j = i.ravel(), j.ravel()
        k = np.stack([i * 5 + j, (i + 1) * 5 + j, (i + 1) * 5 + j + 1, i * 5 + j + 1], 1)
        soup.mesh(a.reshape(-1, 3), np.concatenate([k[:, [0, 1, 2]], k[:, [0, 2, 3]]]), nz(nn), 'tape', None, b.reshape(-1, 3))
        m = n // 2                                                   # centre strap
        w = np.array([.026, 0, 0])
        for g in (.0045, -.0045):
            c0, c1 = p[m] + [0, 0, g], q[m] + [0, 0, g]
            v0 = np.concatenate([c0 - w, c0 + w])
            v1 = np.concatenate([c1 - w, c1 + w])
            i = np.arange(s.ny - 1)
            k = np.stack([i, i + s.ny, i + s.ny + 1, i + 1], 1)
            soup.mesh(v0, np.concatenate([k[:, [0, 1, 2]], k[:, [0, 2, 3]]]), np.tile([0, 0, np.sign(g)], (len(v0), 1)), 'tape', None, v1)


# ------------------------------------------------------------------------------------------------- players
RK, RKS = racket_mesh()


def _weave():
    """strings as they are strung: every one passes over one and under the next"""
    M, K = [q for q in RKS if q[2] == 0], [q for q in RKS if q[2] == 1]
    A, B = [], []
    for own, other, c, sg in ((M, K, 1, 1), (K, M, 0, -1)):
        for i, (a, b, _) in enumerate(own):
            a, b = np.array(a, float), np.array(b, float)
            at = np.array([(j, q[0][c]) for j, q in enumerate(other) if a[c] < q[0][c] < b[c]])
            p = np.repeat(a[None], len(at), 0)
            p[:, c], p[:, 2] = at[:, 1], sg * .00066 * (-1.) ** (i + at[:, 0])
            p = np.concatenate([a[None], p, b[None]])
            A.append(p[:-1]), B.append(p[1:])
    return np.concatenate(A), np.concatenate(B)


RKW = _weave()


def add_racket(soup, X0, X1, who, strings=True):
    (R0, t0), (R1, t1) = racket_frame(X0), racket_frame(X1)
    for v, n, t, part in RK:
        nm = 'gum' if part == 'gum' else ('frameA', 'frameB')[who] if part == 'frame' else ('grip', 'gripB')[who]
        soup.mesh(v @ R0.T + t0, t, n @ R0.T, nm, v, v @ R1.T + t1)
    if strings:
        a, b = RKW
        soup.caps(a @ R0.T + t0, b @ R0.T + t0, .00066, ('string', 'stringB')[who], a @ R1.T + t1, b @ R1.T + t1)
    return R0, t0


TW = np.random.default_rng(1)
TI, TB = TW.integers(0, 170, (2200, 3)), TW.dirichlet((9., .8, .8), 2200).astype(F)      # render hairs of the tail: blends of simulated strands
TO, TS = TW.normal(0, .0021, (2200, 1, 3)).astype(F), TW.random(2200).astype(F)


def add_player(soup, av, who, X0, X1, look0, look1, *a, **k):
    """everything one player is made of. The cloth comes from Wardrobe, which computes a left-handed player in the mirror as well"""
    if not av.left:
        return _player(soup, av, who, X0, X1, look0, look1, *a, **k)
    n, c = len(soup.v0), len(soup.c)
    if k.get('acc') is not None:
        k['acc'] = k['acc'] * MIR
    Y0 = np.asarray(X0) * MIR
    _player(soup, av, who, Y0, Y0 if X1 is X0 else np.asarray(X1) * MIR, look0 * MIR, look1 * MIR, *a, **k)
    m = MIR.astype(F)
    for i in range(n, len(soup.v0)):
        same = soup.v1[i] is soup.v0[i]
        soup.v0[i] = soup.v0[i] * m
        soup.v1[i] = soup.v0[i] if same else soup.v1[i] * m
        soup.n[i], soup.t[i] = soup.n[i] * m, soup.t[i][:, ::-1]
    for i in range(c, len(soup.c)):
        soup.c[i] = tuple(q * m for q in soup.c[i][:4]) + soup.c[i][4:]


def _folds(av, nm, x, a, b, nn, rt, rv, at, w, still, n, e):
    """a second, finer level of the cloth mesh that carries the folds"""
    from anatomy import phong_sub
    import folds
    key = id(av), nm
    u, q = av.topo.get((nm, 2)) or (None, None)
    if u is None:                                                         # all triangles: which of them are visible changes from picture to picture
        full = av.topo[nm][1]
        _, _, q, (u, _) = phong_sub(a, nn, full)
        av.topo[nm, 2] = u, q
    if len(rt) != len(q) // 4:
        keep = np.zeros(len(av.topo[nm][1]), bool)
        code = lambda t: t[:, 0].astype(np.int64) * len(a) ** 2 + t[:, 1] * len(a) + t[:, 2]
        keep = np.isin(code(av.topo[nm][1]), code(rt))
        q = q[np.tile(keep, 4)]
    topo = u, av.topo[nm, 2][1]
    b = b if still else phong_sub(b, nn, None, topo)[0]
    a, nn, _, _ = phong_sub(a, nn, None, topo)
    mid = lambda z, e: np.concatenate([z, (z[e[:, 0]] + z[e[:, 1]]) / 2]).astype(F)
    rv, at = mid(rv, u), mid(at, u)
    w = None if w is None else mid(w, u)
    h = folds.height(key, av.gar[nm][0], av.gar[nm][1], x, rv, lambda z: mid(mid(z, e), u), at)[:, None]
    p = (a + nn * h).astype(F)
    b = p if still else (b + nn * h).astype(F)
    from cloth import _normals
    return p, b, _normals(p, topo[1]), q, rv, at, w


def _player(soup, av, who, X0, X1, look0, look1, cloth0, cloth1, clothn, tail=None, strings=True, sweat=None, acc=None, life=None, axes=(None, None)):
    import anatomy as N
    AB = 'AB'[who]
    A0, t0, R0, T0 = av.bones(X0, look0, axes[0], 0.)
    still = X1 is X0
    A1, t1, R1, T1 = (A0, t0, R0, T0) if still else av.bones(X1, look1, axes[1], 0.)
    life = np.zeros(12) if life is None else life
    gz = nz(R0[B_HEAD].T @ (np.asarray(look0, float) - T0[B_HEAD])) if look0 is not None else np.array([0, 0, 1.])
    gz = np.clip(gz[:2], (-.4, -.30), (.4, .22))
    bv, bn = av.flex(R0, av.face.pull(life, gz))
    p, n = av.skin(bv, av.bw, A0, t0, bn)
    p1 = p if still else av.under_cloth(av.skin(bv, av.bw, A1, t1), cloth1, n)
    p = av.under_cloth(p, cloth0, n)
    p1 = p if still else p1
    hid, seen = {}, lambda t, h: t if h is None else t[~h[t].all(1)]
    if av.fine:
        from cloth import layers
        cloth0, cloth1, clothn, p, q, hid = layers(av, cloth0, cloth1, clothn, p, p1, n)
        p1 = p if still else q
    see = (lambda w, n: sweat.see(w) if n == len(sweat.p.map[w][0]) else None) if sweat else lambda w, n: None      # coarse far-away players stay plain
    if av.fine:
        if not hasattr(av, 'relief'):
            from muscle import Relief
            av.relief = Relief(av)
        wet = see('skin', len(p))
        q, m, q1, h, bt, (uv, ba, wet) = av.relief(p, n, p1, X0, X1, hid.get('skin'), av.buv, av.ba, wet)
        soup.mesh(q, seen(bt, h), m, 'skin' + AB, uv, q1, ba, wet)
    else:
        soup.mesh(p, seen(av.bt, hid.get('skin')), n, 'skin' + AB, av.buv, p1, av.ba, see('skin', len(p)))
    k = av.pl.k

    def rigid(mesh, b, nm, k=1., rest=None, attr=None, wet=None):
        v, t, nn = mesh[:3]
        v = v * k
        soup.mesh(v @ R0[b].T + T0[b], t, nn @ R0[b].T, nm, mesh[0] if rest is None else rest, v @ R1[b].T + T1[b], attr, wet)
    if av.face is not None:
        hv, hn, op = av.face.mesh(av.head[0], av.head[2], life, gz)
        rigid((hv, av.head[1], hn), B_HEAD, 'face' + AB, k, av.head[3], op, see('face', len(hv)))
    else:
        rigid(av.head, B_HEAD, 'face' + AB, k, av.head[3], None, see('face', len(av.head[0])))
    hair0 = hair1 = None
    if tail is not None and not av.fem:
        hair0 = hair1 = av.sway(tail[0])
        if tail[1] is not tail[0]:
            hair1 = av.sway(tail[1])
        soup.mesh((hair0[0] * k) @ R0[B_HEAD].T + T0[B_HEAD], av.hair[1], av.hair[2] @ R0[B_HEAD].T, 'hair' + AB, av.hair[0], (hair1[0] * k) @ R1[B_HEAD].T + T1[B_HEAD])
        tail = None
    else:
        rigid(av.hair, B_HEAD, 'hair' + AB, k)
    rigid(av.cap, B_HEAD, 'cap' + AB, k, None, None if av.fem else np.full(len(av.cap[0]), .05), None if av.fem or not sweat else np.clip(1.1 - (av.cap[0][:, 1] - .052) / .03, .2, 1) * min(1., sweat.hf.mean() / 40))
    if av.fem:                                                       # hair tie
        from groom import TIE
        q = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        w = .0008 * np.sin(q * 9)
        v, nn, t = tube(np.stack([(.0118 + w) * np.cos(q), TIE[1] + (.0118 + w) * np.sin(q), TIE[2] + .002 * np.sin(q)], 1), .0036, 12, True)
        rigid((v, t, nn), B_HEAD, 'bandB', k, None, np.full(len(v), .05))
    # eyes: turned towards what the player watches, at most 24 degrees out of the head axis
    H0, H1 = R0[B_HEAD], R1[B_HEAD]
    c0, c1 = T0[B_HEAD], T1[B_HEAD]
    g = nz(H0.T @ (np.asarray(look0, float) - c0)) if look0 is not None else np.array([0, 0, 1.])
    lim = np.sin(np.radians(24))
    g = np.array([np.clip(g[0], -lim, lim), np.clip(g[1], -.30, .22), 1.])
    g = nz(g)
    xx = nz(np.cross([0, 1., 0], g))
    G = np.stack([xx, np.cross(g, xx), g], -1)
    ev, et, en = av.eye[:3]
    for sg in (1, -1):
        c = av.eyec * [sg, 1, 1]
        q = (ev @ G.T + c) * k
        soup.mesh(q @ H0.T + c0, et, en @ G.T @ H0.T, 'eye' + AB, ev, q @ H1.T + c1)
    for j, (s, r) in enumerate(av.strands):
        if len(av.strands) - j <= 3 and av.face is not None:                # brows and lashes go with the skin they grow from
            s = av.face.move(s.reshape(-1, 3), life, gz, np.repeat(s[:, :1], s.shape[1], 1).reshape(-1, 3)).reshape(s.shape).astype(F)
        s1 = s
        if hair0 and j < len(hair0[1]):
            s, s1 = hair0[1][j], hair1[1][j]
        a = (s * k) @ H0.T.astype(F) + c0.astype(F)
        b = a if still else (s1 * k) @ H1.T.astype(F) + c1.astype(F)
        last = len(av.strands) - j                                   # the last three sets are brows and lashes
        nm = 'strand' + AB if last > 3 else ('lash' if last < 3 else 'brow' + AB)
        tone = np.repeat((np.arange(len(s)) * .61803 % 1).astype(F), s.shape[1] - 1)
        soup.caps(a[:, :-1], a[:, 1:], r * k, nm, b[:, :-1], b[:, 1:], tone)
    for b in (B_FOL, B_FOR):
        m = -1. if b == B_FOR else 1.                                # mirrored right shoe
        v, t, nn, rest, code = av.shoe
        f = np.array([m, 1, 1], F)
        v, w, ball = v * f, av.toe[:, None], np.array([0, 0, av.pl.foot])
        c = b - B_FOL + B_BL
        g = lambda R, T: (v @ R[b].T + T[b]) * (1 - w) + ((v - ball) @ R[c].T + T[c]) * w
        q = nn * f
        soup.mesh(g(R0, T0), t if m > 0 else t[:, ::-1], nz((q @ R0[b].T) * (1 - w) + (q @ R0[c].T) * w), 'shoe' + AB, rest, g(R1, T1), code)
    add_racket(soup, X0, X1, who, strings)
    # terry wrist bands: both arms for him, racket arm for her
    m = 40 if av.fine else 16
    for w, e in (((9, 7), (10, 8)) if who == 0 else ((10, 8),)):
        a0, a1 = X0[w] + (X0[e] - X0[w]) * .05, X1[w] + (X1[e] - X1[w]) * .05
        b0, b1 = X0[w] + (X0[e] - X0[w]) * (.32 if who == 0 else .27), X1[w] + (X1[e] - X1[w]) * (.32 if who == 0 else .27)
        u = np.array([0, .02, .08, .2, .35, .5, .65, .8, .92, .98, 1])[:, None]
        rr = (.0300 + .0055 * np.sin(np.pi * np.clip(u[:, 0] * .86 + .07, 0, 1)) ** .5 + .0030 * u[:, 0]) * (1 if who == 0 else .88)
        q0, nn, tt = tube(a0 + (b0 - a0) * u, np.stack([rr, rr * .90], 1), m)
        q1 = tube(a1 + (b1 - a1) * u, np.stack([rr, rr * .90], 1), m)[0]
        soup.mesh(q0, tt, nn, 'band' + AB, np.repeat(u, m, 0) * [.07, 0, 0] + np.tile(np.arange(m)[:, None], (len(u), 1)) * [0, .2 / m, 0], q1, np.full(len(q0), .05))
    if av.collar is not None:
        v, t, nn, at = av.collar
        q, m = av.fold(A0, t0, cloth0['shirt'], True)
        soup.mesh(q, t, m, 'shirt' + AB, v, q if still else av.fold(A1, t1, cloth1['shirt'])[0], at)
    for nm, (rv, rt) in av.gar.items():
        a, nn, b, at = cloth0[nm], clothn[nm], cloth1[nm], av.ga[nm]
        w = see(nm, len(a))
        if nm == 'shorts' and len(av.under) == len(a):
            c = clothn[nm] * av.under[:, None]
            a, b = a - c, b - c
        if av.fine:
            a, n2, q, av.topo[nm] = phong_sub(a, nn, rt, av.topo.get(nm))
            b = a if still else phong_sub(b, nn, rt, av.topo[nm])[0]
            e = av.topo[nm][0]
            rv, at = np.concatenate([rv, (rv[e[:, 0]] + rv[e[:, 1]]) / 2]), np.concatenate([at, (at[e[:, 0]] + at[e[:, 1]]) / 2])
            nn, rt = n2, q
            w = None if w is None else np.concatenate([w, (w[e[:, 0]] + w[e[:, 1]]) / 2])
            if nm in hid:
                rt = seen(rt, np.concatenate([hid[nm], hid[nm][e].all(1)]))
            a, b, nn, rt, rv, at, w = _folds(av, nm, cloth0[nm], a, b, nn, rt, rv, at, w, still, len(clothn[nm]), e)
        soup.mesh(a, rt, nn, nm + AB, rv, b, at, w)
    if tail is not None:
        a, b = tail
        if av.fine:
            w = np.linspace(.3, 1, a.shape[1])[None, :, None].astype(F)

            def fine(q):                                             # Catmull-Rom between the simulated particles
                q = (q[TI] * TB[:, :, None, None]).sum(1) + TO * w
                e = np.concatenate([2 * q[:, :1] - q[:, 1:2], q, 2 * q[:, -1:] - q[:, -2:-1]], 1)
                o = np.empty((len(q), 2 * q.shape[1] - 1, 3), F)
                o[:, ::2] = q
                o[:, 1::2] = (9 * (e[:, 1:-2] + e[:, 2:-1]) - e[:, :-3] - e[:, 3:]) / 16
                return o
            a, b = fine(a), fine(b)
            soup.caps(a[:, :-1], a[:, 1:], .00027, 'strandB', b[:, :-1], b[:, 1:], np.repeat(TS, a.shape[1] - 1))
        else:
            soup.caps(a[:, :-1], a[:, 1:], .0024, 'strandB', b[:, :-1], b[:, 1:])


def camera(eye, at, fov, focus=None, lens=0., eye1=None, at1=None, focus1=None, up=(0, 1, 0), w=1280, h=720, seed=0, nl=7, fog=(.95, .95, .95), fogd=None,
           wave=(0, 0, 1, 0), wet=None, t=0., world=None, raw=False):
    """numbers of struct Cam. water, snow, dust and haze come from the world"""
    w0 = world or W
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    eye1 = eye if eye1 is None else np.asarray(eye1, float)
    at1 = at if at1 is None else np.asarray(at1, float)
    f0 = np.linalg.norm(at - eye) if focus is None else focus
    f1 = (np.linalg.norm(at1 - eye1) if focus is None else focus) if focus1 is None else focus1
    c = np.zeros((11, 4), F)
    c[0] = [*eye, math.tan(math.radians(fov) / 2)]
    c[1] = [*eye1, lens]
    c[2], c[3] = [*at, f0], [*at1, f1]
    c[4] = [*up, 1]
    c[5] = [*fog, w0.fog if fogd is None else fogd]
    c[6], c[7] = [w0.rain, w0.d['wind'], *w0.dir], [w0.d['dust'] / 100, w0.snowfall, w0.ice, -1 if raw else w0.year]
    c[8] = wave
    c[9] = [*(w0.wet if wet is None else wet), t, w0.snow_mm]
    c.view(np.int32)[10] = [w, h, seed, nl]
    return c


def quat_rows(q):
    """rows of R^T for a unit quaternion (world normal -> ball frame)"""
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    out = np.zeros((3, 4), F)
    out[:, :3] = R.T
    return out
