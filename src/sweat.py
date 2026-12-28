"""Heat and sweat of one player.

Muscular work heats the body, the warm body sweats (more on forehead, back and chest than on the limbs), the film on the skin evaporates,
beads hold it up to about 45 g/m2, the rest runs downhill over the skin; where cloth touches the skin it is soaked up, wicks through the
fabric, drains towards the hem and dries. All amounts are g/m2 (= micrometres of water)."""
import numpy as np
from player import NCK, HPL, HED
from world import W as AIR

F = np.float32
HOLD, FULL = 45., 230.                          # what beads can hold on skin, what the shirt can hold
WARMUP = 900.                                   # seconds of play before the first point


def neighbours(n, t, k=8):
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    e = e[np.argsort(e[:, 0], kind='stable')]
    first = np.searchsorted(e[:, 0], np.arange(n))
    j = np.arange(len(e)) - first[e[:, 0]]
    m = j < k
    a = np.tile(np.arange(n)[:, None], (1, k))
    a[e[m, 0], j[m]] = e[m, 1]
    return a


def nearest(p, q, k=3):
    """k nearest of q for every p, inverse-distance weights, distance of the nearest"""
    I, W, D = np.empty((len(p), k), np.int32), np.empty((len(p), k), F), np.empty(len(p), F)
    q = np.asarray(q, F)
    qq = (q * q).sum(1)
    for i in range(0, len(p), 2000):
        a = np.asarray(p[i:i + 2000], F)
        d = (a * a).sum(1)[:, None] + qq - 2 * a @ q.T
        j = np.argpartition(d, k, 1)[:, :k]
        e = np.sqrt(np.maximum(np.take_along_axis(d, j, 1), 0)) + 1e-4
        I[i:i + 2000], W[i:i + 2000], D[i:i + 2000] = j, (1 / e) / (1 / e).sum(1, keepdims=True), e.min(1)
    return I, W, D


class Plan:
    """what never changes: coarse surfaces, regions, contacts (kept with the avatar on disk)"""
    def __init__(s, av):
        a = av.far()
        k, x = av.pl.k, av.x0
        hy, ny = x[HPL][1], x[NCK][1]
        v = s.v = a.bv
        s.w, s.nb = a.bw, neighbours(len(v), a.bt)
        t, lat = (v[:, 1] - hy) / (ny - hy), np.abs(v[:, 0]) / k
        g = lambda q, c, w: np.exp(-.5 * ((q - c) / w) ** 2)
        back, front = np.clip(-v[:, 2] / .05, 0, 1), np.clip(v[:, 2] / .05, 0, 1)
        trunk = (lat < .21) & (t > -.05)
        r = np.where(trunk, .85 + back * (.9 * g(lat, 0, .07) * g(t, .65, .4) + .3) + front * .65 * g(lat, 0, .06) * g(t, .75, .3), np.where(t > 0, .85, .62))
        r = np.where((t > 1.) & (lat < .09), 1.45, r)
        rng = np.random.default_rng(3)
        q = rng.normal(0, 1, len(v))
        for _ in range(3):
            q = q * .4 + q[s.nb].mean(1) * .6
        s.rate = (r * np.clip(1 + .9 * q / (q.std() + 1e-9) * .35, .35, 1.9)).astype(F)
        # face: more on forehead, temples, nose and upper lip
        h, ht, hn, hr = a.head[:4]
        s.f, s.fnb = h, neighbours(len(h), ht)
        s.frate = (.8 + 1.3 * g(h[:, 1], .045, .022) * (h[:, 2] > 0) + .9 * g(h[:, 1], -.042, .012) * g(h[:, 0], 0, .016) + .7 * g(np.abs(h[:, 0]), .062, .012)).astype(F) * np.clip(1 + .3 * rng.normal(0, 1, len(h)), .4, 1.8)
        s.frate[h[:, 1] > .058] *= .3
        s.gar, s.map = {}, {}
        cover = np.full(len(v), 9., F)
        for n, (gv, gt) in a.gar.items():
            from body import cluster
            gv, gt = cluster(gv, gt, .021)
            I, W, D = nearest(gv, v)
            cover = np.minimum(cover, nearest(v, gv, 1)[2])
            s.gar[n] = dict(v=gv, nb=neighbours(len(gv), gt), I=I, W=W)
            s.map[n] = nearest(av.gar[n][0], gv)[:2]
        s.cover = cover < .034
        s.map['skin'], s.map['face'] = nearest(av.bv, v)[:2], nearest(av.head[0], h)[:2]


class Sweat:
    def __init__(s, av, warm=True):
        s.av, s.p = av, av.sweat
        s.T = 37.0                                                                       # core temperature
        s.h, s.hf = np.zeros(len(s.p.v), F), np.zeros(len(s.p.f), F)
        s.g = {n: np.zeros(len(q['v']), F) for n, q in s.p.gar.items()}
        s.X = None
        s.mass = av.pl.mt
        if warm:
            X = av.x0
            for i in range(int(WARMUP / 3)):
                s.step(3., X, power=520 if i % 10 else 700)

    def step(s, dt, X, look=None, power=None):
        """power: heat set free by the muscles in W; measured from the motion when it is not given"""
        p, X = s.p, np.asarray(X, float)
        if power is None:
            v = np.zeros_like(X) if s.X is None else (X - s.X) / dt
            m = s.av.pl.m[:, None]
            e = .5 * (m * v * v).sum()                                                  # kinetic energy is built and lost about twice a second, at 22 % efficiency
            power = 180 + 2. * e / .22 * .5
        s.X = X.copy()
        cool = 180 * np.clip(s.T - 36.6, 0, 3) * np.clip(1.6 - AIR.d['temp'] / 45 - .5 * max(0, AIR.d['humidity'] / 100 - .6), .3, 1.6)                                          # sweat and air carry away more as the skin gets hotter
        s.T += dt * (min(power, 1400) - cool - 90) / (3500 * s.mass)
        m = np.clip((s.T - 36.9) / 1.1, .0, 1.5) if s.T > 37.05 else 0.
        if power > 400:
            m = max(m, .85)
        sp = 0. if power is None else 2.5
        ev = AIR.sweat_evaporation(max(sp, .4 * AIR.d['wind'] + 1.2)) * .45                 # what the air can take
        rain = AIR.rain * 1000 / 3600 * .30 + AIR.snowfall * .02                           # rain that hits the body
        A, t, R, T = s.av.bones(X * [-1, 1, 1], None if look is None else look * [-1, 1, 1]) if s.av.left else s.av.bones(X, look)
        y = np.einsum('vb,bj,vj->v', p.w, A[:, 1], p.v, optimize=True) + p.w @ t[:, 1]   # height of every skin point now: which way is down
        s.h = s.flow(s.h, y, p.nb, p.rate * (.165 * m) + rain, dt, ev)
        s.hf = s.flow(s.hf, (p.f @ R[3][1]).astype(F), p.fnb, p.frate * (.15 * m) + rain, dt, ev)
        for n, q in p.gar.items():
            g = s.g[n]
            cap = np.clip(1.05 - g / FULL, 0, 1)
            under = (s.h[q['I']] * q['W']).sum(1)
            take = under * (1 - np.exp(-dt * .20)) * cap
            u = g / FULL
            g = g + take * .9
            lap = g[q['nb']].mean(1) - g
            g += lap * min(.45, dt * .011) * np.clip(u * 1.6, .05, 1)
            yy = q['v'][:, 1]
            dn = np.argmin(yy[q['nb']], 1)
            j = q['nb'][np.arange(len(g)), dn]
            run = np.maximum(g - .72 * FULL, 0) * min(1, .05 * dt) * (yy[j] < yy - 1e-3)
            g = g - run
            np.add.at(g, j, run)
            s.g[n] = np.clip(g + rain * dt * .8 - ev * dt * np.clip(u * 2.5, 0, 1), 0, FULL)
        gone = (1 - np.exp(-dt * .20)) * s.p.cover * (.55 if s.g else 0)
        s.h = s.h * (1 - gone).astype(F)

    def __getstate__(s):
        return {k: v for k, v in s.__dict__.items() if k not in ('av', 'p')}        # the avatar is put back by whoever loads it

    @staticmethod
    def flow(h, y, nb, src, dt, ev=.04):
        h = h + (src - ev * np.clip(h / 12, 0, 1)) * dt
        n = max(1, min(3, int(np.ceil(dt * 2))))
        yn = y[nb]
        i = np.argmin(yn, 1)
        j = nb[np.arange(len(h)), i]
        sl = np.clip((y - yn[np.arange(len(h)), i]) / .012, 0, 1)
        for _ in range(n):
            run = np.maximum(h - HOLD * 1.15, 0) * np.minimum(1, dt / n * 1.1) * sl
            h = h - run + np.bincount(j, run, len(h))
        h = np.where((sl <= 0) & (h > 2.6 * HOLD), HOLD * .8, h)                         # nowhere to run: a drop falls off (chin, elbow, finger)
        return np.maximum(h, 0).astype(F)

    def see(s, what, I=None, W=None):
        """wetness 0..~1.2 at the points of a mesh of the avatar"""
        I, W = s.p.map[what] if I is None else (I, W)
        a = {'skin': s.h, 'face': s.hf}.get(what)
        if a is None:
            return np.clip((s.g[what][I] * W).sum(1) / FULL, 0, 1)
        return np.clip((a[I] * W).sum(1) / (HOLD * 1.5), 0, 1.25)


def replay(T, t, avs, dt=.5):
    """sweat of both players at time t of a recorded match"""
    out = []
    for p, av in enumerate(avs):
        s = Sweat(av)
        for q in np.arange(dt, t + 1e-6, dt):
            s.step(dt, T.pose(q, p), T.ball(q)[0])
        out.append(s)
    return out
