"""Hair, grown on the skull it is worn on: a map of the scalp (distance from a middle point in every direction), a hairline on it, and strands that
start at the skin. Frame of the head: metres, +y up, +z nose. His: a short textured cut, longer on top. Hers: combed back into a tail."""
import numpy as np
from body import nz

F = np.float32
MID = np.array([0, .020, .008])
TIE = np.array([0, .052, -.1085])                                          # hers: middle of the hair tie
NA, NE = 144, 73


def st(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Scalp:
    def __init__(s, v):
        """v: points of head and neck in the frame of the head"""
        v = v[~((np.abs(v[:, 0]) > .0745) & (v[:, 1] < .034) & (v[:, 1] > -.062))]                         # without the ears
        d = v - MID
        r = np.linalg.norm(d, axis=1)
        u = d / r[:, None]
        el, az = np.meshgrid(np.linspace(0, np.pi, NE), np.arange(NA) * 2 * np.pi / NA, indexing='ij')
        g = np.stack([np.sin(el) * np.sin(az), np.cos(el), np.sin(el) * np.cos(az)], -1).reshape(-1, 3)
        R = np.empty(len(g))
        for i in range(0, len(g), 1500):
            c = g[i:i + 1500] @ u.T
            j = np.argpartition(-c, 10, 1)[:, :10]
            w = np.exp((np.take_along_axis(c, j, 1) - 1) * 900) + 1e-9
            R[i:i + 1500] = (r[j] * w).sum(1) / w.sum(1)
        R = R.reshape(NE, NA)
        for _ in range(3):
            p = np.concatenate([R[:1], R, R[-1:]])
            R = .4 * R + .15 * (p[:-2] + p[2:] + np.roll(R, 1, 1) + np.roll(R, -1, 1))
        R[0], R[-1] = R[0].mean(), R[-1].mean()
        s.R = R

    def r(s, p):
        d = p - MID
        l = np.linalg.norm(d, axis=-1)
        a = np.arccos(np.clip(d[..., 1] / np.maximum(l, 1e-9), -1, 1)) / np.pi * (NE - 1)
        b = (np.arctan2(d[..., 0], d[..., 2]) % (2 * np.pi)) / (2 * np.pi) * NA
        i, j = np.clip(a.astype(int), 0, NE - 2), b.astype(int) % NA
        a, b, k = a - i, b - np.floor(b), (j + 1) % NA
        return (s.R[i, j] * (1 - a) + s.R[i + 1, j] * a) * (1 - b) + (s.R[i, k] * (1 - a) + s.R[i + 1, k] * a) * b, l

    def far(s, p):
        a, l = s.r(p)
        return l - a

    def normal(s, p):
        e = .003
        return nz(np.stack([s.far(p + np.eye(3)[c] * e) - s.far(p - np.eye(3)[c] * e) for c in range(3)], -1))

    def put(s, p, h=0.):
        """onto the skin (h above it), straight out from the middle"""
        a, l = s.r(p)
        return MID + (p - MID) * ((a + h) / l)[..., None]


AZ = np.array([0, 14, 28, 40, 50, 60, 70, 78, 86, 100, 112, 125, 145, 180.])
#        forehead ....... temple ...... side burn    above the ear   behind it, neck
HERS = [.0780, .0775, .0745, .0665, .0530, .0340, .0060, -.0190, .0020, .0180, -.0080, -.0380, -.0540, -.0590]
HIS = [.0800, .0815, .0830, .0760, .0600, .0400, .0120, -.0180, .0100, .0230, .0000, -.0330, -.0600, -.0680]


def line(p, fem):
    """how far inside the hair a point of the skin lies"""
    a = np.arctan2(p[:, 0], p[:, 2] - MID[2])
    e = np.degrees(np.abs(a))
    y = np.interp(e, AZ, HERS if fem else HIS)
    y = y + .0018 * np.sin(a * 23 + 1.) + .0012 * np.sin(a * 41 + 2.) + .0010 * np.sin(a * 77)
    return p[:, 1] - y


def seeds(s, fem, rng, n):
    u = nz(rng.normal(size=(n * 4, 3)))
    p = s.put(MID + u * .09)
    h = line(p, fem)
    e = np.degrees(np.abs(np.arctan2(p[:, 0], p[:, 2] - MID[2])))
    soft = 1 + .35 * fem * st(25, 45, e) * (1 - st(95, 115, e))             # the hair thins out towards the temples
    ok = rng.random(len(p)) < st(-.0015, .0085 * soft, h) ** 1.4 * .93 + .07 * (h > .0085 * soft)
    return p[ok & (h > -.0015)][:n]


def march(s, p, d0, L, n, way, low):
    """strands from p along way(x, t), never closer to the skin than low(t)"""
    q = np.empty((len(p), n, 3))
    q[:, 0] = p - s.normal(p) * .0004
    x, d = p.astype(float), d0
    for j in range(1, n):
        t = j / (n - 1)
        d = nz(d * .55 + way(x, t) * .45)
        x = x + d * (L / (n - 1))[:, None]
        k = np.maximum(low(t) - s.far(x), 0)
        x = x + s.normal(x) * k[:, None]
        q[:, j] = x
    return q


def tied(s, rng, m=31000, n=20):
    """every hair runs over the skull to the tie; further up lie the hairs that started further away"""
    p = seeds(s, True, rng, m)
    e = p[:0]
    o = np.concatenate([seeds(s, True, rng, 9000) for _ in range(9)])
    e = o[(line(o, True) < .017)][:17000]                                    # closer together along the edge
    p = np.concatenate([p, e])
    m = len(p)
    lay, tone = rng.random(m), rng.normal(0, 1, (m, 3))
    a, r = rng.uniform(0, 2 * np.pi, m), .0105 * np.sqrt(rng.random(m))
    end = TIE + np.stack([r * np.cos(a), r * np.sin(a), 0 * a + .004], 1)
    q = np.empty((m, n, 3))
    x, q[:, 0] = p.astype(float), p
    lock = nz(rng.normal(size=(260, 3)) + [0, .2, 0])
    own = np.exp(90 * (nz(p - MID) @ lock.T - 1))                           # they run into each other, no parting between them
    amp = own @ rng.normal(0, 1, 260) / own.sum(1)                                        # locks lie a little higher or lower than their neighbours
    top = st(.045, .095, p[:, 1])
    rise = .0010 + lay * .0042 + (.0016 + .0060 * top) * (.6 + .4 * lay) + .0007 * amp
    for j in range(1, n):
        t = j / (n - 1)
        d = end - x
        l = np.linalg.norm(d, axis=1)
        nn = s.normal(x)
        g = d - nn * np.minimum((d * nn).sum(1), 0)[:, None] * 0 - nn * ((d * nn).sum(1) * (1 - st(.75, 1., t)))[:, None]
        x = x + nz(g) * (l / (n - j) * (1 + .10 * (1 - t)))[:, None]
        h = rise * st(0, .22, t) + .0006
        f = s.far(x)
        x = x + s.normal(x) * np.where(f < h, h - f, (h - f) * .8 * (1 - st(.62, .95, t)))[:, None]
        q[:, j] = x
    q[:, -1] = end
    for _ in range(3):
        q[:, 1:-1] = .5 * q[:, 1:-1] + .25 * (q[:, :-2] + q[:, 2:])
    w = np.sin(np.linspace(0, np.pi, n))[None, :, None]
    q += w * tone[:, None] * .00045
    # short new hair along the edge, too short for the tail
    b = np.concatenate([seeds(s, True, rng, 9000), seeds(s, True, rng, 9000)])
    b = b[line(b, True) < .006][:900]
    c = nz(end[0] - b)
    nn = s.normal(b)
    side = nz(np.cross(nn, c)) * rng.normal(0, .55, (len(b), 1))
    k = len(b)
    fuzz = march(s, b, nz(c + nn * .35 + side), rng.uniform(.008, .030, k), 7, lambda x, t: nz(nz(TIE - x) + side * (1 + t) + rng.normal(0, .16, (k, 3)) + s.normal(x) * .12), lambda t: .0004 + .0012 * t)
    fly = p[rng.integers(0, m, 330)]                                        # and single hairs that stand off
    k = len(fly)
    z = rng.normal(0, .5, (k, 3))
    fl = march(s, fly, nz(nz(TIE - fly) + .5 * s.normal(fly)), rng.uniform(.03, .08, k), 9, lambda x, t: nz(nz(TIE - x) + z * (.4 + t) + [0, -.3 * t, 0]), lambda t: .003 + .010 * np.sin(np.pi * min(t, .9)))
    return q, fuzz, fl


def cropped(s, rng, m=36000, n=13):
    """his: sides and neck short, the top a few centimetres long, in loose curved locks that go forward and to one side"""
    p = seeds(s, False, rng, m)
    o = np.concatenate([seeds(s, False, rng, 9000) for _ in range(2)])
    p = np.concatenate([p, o[(line(o, False) < .008) & (o[:, 2] > .02)][:3000]])
    m = len(p)
    nn, h = s.normal(p), line(p, False)
    K = 520
    c = nz(rng.normal(size=(K, 3)) + [0, .35, 0])
    own = np.argmax(nz(p - MID) @ c.T, 1)
    f = rng.random(m)
    own = np.where(f < .15, rng.integers(0, K, m) * 0 + own, own)
    top = st(.045, .078, p[:, 1])
    whorl = np.array([.006, .118, -.048])
    turn = p - whorl
    turn = turn - nn * (turn * nn).sum(1, keepdims=True)
    swirl = np.cross(nn, nz(turn))
    fwd = np.array([-.55, 0, .85])
    w1 = top[:, None] * st(-.050, .010, p[:, 2])[:, None]
    base = nz(nz(turn) + .35 * swirl * st(.055, .02, np.linalg.norm(turn, axis=1))[:, None]) * (1 - w1) + fwd * w1 + np.array([0, -.9, -.25]) * (1 - top)[:, None]
    base = nz(base - nn * (base * nn).sum(1, keepdims=True))
    L = (.0050 + .012 * st(.0, .055, h)) * (1 - top) + (.036 + .010 * st(-.02, .06, p[:, 2])) * top
    L = L * rng.uniform(.72, 1.05, m) * rng.uniform(.80, 1.15, K)[own]
    k = rng.normal(0, 1, (K, 3))[own]
    side = np.cross(nn, base)
    ph, fr = rng.uniform(0, 2 * np.pi, K)[own], rng.uniform(.8, 1.5, K)[own]
    lay = rng.random(m) ** .8
    lift = .30 + .75 * top

    def way(x, t):
        N = s.normal(x)
        b = base - N * (base * N).sum(1, keepdims=True)
        curl = np.sin(ph + t * 5.5 * fr) * (.15 + .85 * top)
        up = lift * (1 - 1.25 * t) + .45 * top * np.cos(ph + t * 5.0 * fr)
        return nz(b + side * (curl * .75)[:, None] + N * up[:, None] + k * (.10 + .14 * top)[:, None])
    low = lambda t: .0006 + min(t * 2.2, 1) * (.0010 + lay * (.0022 + .0115 * top))
    q = march(s, p, nz(nn * (.5 + .5 * top)[:, None] + base * .6), L, n, way, low)
    num = np.bincount(own, minlength=K)[:, None] + 1e-9
    t = np.linspace(0, 1, n)
    g = np.stack([np.stack([np.bincount(own, q[:, j, a], K) for a in range(3)], 1) / num for j in range(n)], 1)      # the middle of every lock
    q += (g[own] - q) * (t ** 1.3)[None, :, None] * ((.12 + .40 * top) * (.35 + .65 * rng.random(m)))[:, None, None]
    f = s.far(q.reshape(-1, 3)).reshape(m, n)
    q += (s.normal(q.reshape(-1, 3)).reshape(m, n, 3)) * np.maximum(.0005 - f, 0)[..., None] * (np.arange(n) > 0)[None, :, None]
    return q


def shell(s, fem, full):
    """the mass below the single hairs (full: the hair itself, for the live picture and far away)"""
    ne, na = 96, 180
    el, az = np.meshgrid(np.linspace(1e-3, 2.45, ne), np.arange(na) * 2 * np.pi / na, indexing='ij')
    u = np.stack([np.sin(el) * np.sin(az), np.cos(el), np.sin(el) * np.cos(az)], -1).reshape(-1, 3)
    p = s.put(MID + u * .09)
    h = line(p, fem)
    top = st(.045, .090, p[:, 1])
    if fem:
        rise = .0026 + .0050 * top if full else .0005 + .0040 * top
    else:
        rise = .0035 + .0125 * top if full else .0012 + .0050 * top
    a = .001 if full else (.0105 if fem else .0045)
    lo, w = (.0016, .034) if fem and not full else (.0006, .016)               # hers comes out from under the skin slowly: at the hairline one sees single hairs, not a cap
    p = s.put(p, -lo + (rise + lo) * st(a, a + w, h))
    i, j = np.meshgrid(np.arange(ne - 1), np.arange(na), indexing='ij')
    i, j = i.ravel(), j.ravel()
    k = (j + 1) % na
    q = np.stack([i * na + j, (i + 1) * na + j, (i + 1) * na + k, i * na + k], 1)
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    t = t[(h[t] > a).all(1)]
    w, t = np.unique(t, return_inverse=True)
    t = t.reshape(-1, 3)
    from cloth import _normals
    n = _normals(p, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))
    if ((p - MID) * n).sum() < 0:
        n, t = -n, t[:, ::-1]
    return p[w].astype(F), t, n[w].astype(F)


def grow(a, v):
    """gives avatar a its hair; v: points of head and neck"""
    rng = np.random.default_rng(51 + a.fem)
    s = Scalp(v)
    if a.fem:
        q, fuzz, fly = tied(s, rng)
        a.strands = [(q.astype(F), .00012), (fuzz.astype(F), .00005), (fly.astype(F), .00006)]
        a.hair, a.hair_far = shell(s, True, False), shell(s, True, True)
    else:
        a.strands = [(cropped(s, rng).astype(F), .00011)]
        a.hair, a.hair_far = shell(s, False, False), shell(s, False, True)
    return s
