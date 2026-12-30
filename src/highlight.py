"""Highlight reel: reads a recorded match, picks the moments, directs the cameras, re-simulates cloth, hair,
water and soft-body impacts for those moments, renders and encodes.

    python src/highlight.py build/match.npz out.mp4 [--spp N] [--preview] [--shots a,b] [--sheet file.png]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import numpy as np
import ball as B
from world import W as world
from player import (Player, PEL, HPL, HPR, NCK, HED, TOL, TOR, ANL, ANR, GRP, TIP, WRR, SHR)
from body import MIR

F = np.float32
WORK = os.environ.get('REEL_WORK', 'build')
FPS = 30
LOT = 30                                     # pictures of one take whose cloth and water lie in one file
NW = 640                                     # ripple grid


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


class Tape:
    """random access to the recorded match"""
    def __init__(s, path):
        d = np.load(path)
        s.X, s.b, s.ni, s.n, s.rest, s.dt = d['x'], d['b'], d['ni'], d['n'], d['rest'], float(d['dt'])
        s.ev = pickle.loads(d['ev'].tobytes())
        s.T = (len(s.X) - 2) * s.dt
        s.weather, s.life = d['weather'], d['life']
        s.G = d['gaze'] if 'gaze' in d else None

    def sky(s, t):
        """state of the world at time t"""
        return s.weather[int(np.clip(t, 0, len(s.weather) - 1))]

    def mood(s, t, p):
        """breath and face of player p at time t"""
        i = np.clip(t / (10 * s.dt), 0, len(s.life) - 1.001)
        k = int(i)
        return s.life[k, p] * (1 - i + k) + s.life[k + 1, p] * (i - k)

    def _i(s, t):
        u = np.clip(t / s.dt - 1, 0, len(s.X) - 2)
        i = int(u)
        return i, u - i

    def pose(s, t, p):
        i, a = s._i(t)
        return s.X[i, p] * (1 - a) + s.X[i + 1, p] * a

    def look(s, t, p):
        """what player p looks at"""
        if s.G is None or not len(s.G):
            return s.ball(t)[0]
        q = min(max(t / s.dt / 10 - .9, 0.), len(s.G) - 1.001)
        i = int(q)
        return (s.G[i, p] * (1 - q + i) + s.G[i + 1, p] * (q - i)).astype(float)

    def ball(s, t):
        i, a = s._i(t)
        # do not blend across an impact: extrapolate from the earlier side
        q = s.b[i, 3:] * (1 - a) + s.b[i + 1, 3:] * a
        return s.b[i, :3] * (1 - a) + s.b[i + 1, :3] * a, q / np.linalg.norm(q)

    def net(s, t):
        i, a = s._i(t)
        k = int(np.clip(np.searchsorted(s.ni, i + a, 'right') - 1, 0, len(s.ni) - 1))          # pictures of the net and the steps they belong to
        q = min(k + 1, len(s.ni) - 1)
        w = np.clip((i + a - s.ni[k]) / max(1, s.ni[q] - s.ni[k]), 0, 1)
        return (s.n[k].astype(F) * (1 - w) + s.n[q].astype(F) * w).astype(F)

    def track(s, p, j, t, sig=.12):
        """gaussian-smoothed particle path: what a camera operator would follow"""
        i, _ = s._i(t)
        w = int(3 * sig / s.dt)
        k = np.clip(np.arange(i - w, i + w + 1, 6), 0, len(s.X) - 1)
        g = np.exp(-.5 * ((k - t / s.dt + 1) * s.dt / sig) ** 2)
        return (s.X[k, p, j] * g[:, None]).sum(0) / g.sum()

    def btrack(s, t, sig=.03):
        i, _ = s._i(t)
        w = int(3 * sig / s.dt) + 1
        k = np.clip(np.arange(i - w, i + w + 1), 0, len(s.X) - 1)
        g = np.exp(-.5 * ((k - t / s.dt + 1) * s.dt / sig) ** 2)
        return (s.b[k, :3] * g[:, None]).sum(0) / g.sum()


# --------------------------------------------------------------------------------------------------- shot list
class Shot:
    def __init__(s, name, frames, t, cam, kind='match', shutter=.5, expo=1., power=None, **kw):
        s.name, s.n, s.cam, s.kind, s.shutter, s.expo = name, frames, cam, kind, shutter, expo
        s.power = power or (1, 1, 1, 1, .6, .6)
        s.t = np.asarray(t, float)                # frames+1 time stamps
        s.kw = kw

    def times(s, f):
        a, b = s.t[f], s.t[f + 1]
        return a, a + (b - a) * s.shutter


def ramp(n, t_mid, frame_mid, slow, fast=1., width=10):
    """time stamps with real-time speed far from frame_mid and `slow` speed around it (smooth speed ramp)"""
    f = np.arange(n + 1)
    a = ease((np.abs(f - frame_mid) - width) / 14.)
    sp = slow + (fast - slow) * a
    t = np.concatenate([[0], np.cumsum(sp[:-1])]) / FPS
    return t_mid + t - np.interp(frame_mid, f, t)


def direct(T):
    """turn the event log into a shot list (exactly 600 frames)"""
    ev = T.ev
    hits = [e for e in ev if e['kind'] == 'hit']
    bnc = [e for e in ev if e['kind'] == 'bounce' and np.linalg.norm(e['vel']) > 6]
    pts = [e for e in ev if e['kind'] == 'point']
    under = {}

    def wx(e):
        """the sky a moment was played under"""
        k = e['point']
        if k not in under:
            w = world.load(T.sky(e['t']))
            under[k] = ('SNOW' if w.snow_mm > 2 or w.snowfall > .3 else 'NIGHT' if w.elev < -2 else 'RAIN' if w.rain > .3 else 'DESERT' if w.d['temp'] > 36 else
                        'CLEAR NOON' if w.elev > 14 or w.cover > .7 else 'SUNRISE' if w.d['hour'] < 12 else 'SUNSET')
        return under[k]
    seen = set()

    def fresh(e, *want):
        """a sky the film has not shown yet is worth more, a wanted one most"""
        return (0 if wx(e) in seen else 1) + 2 * (wx(e) in want)
    nets = [e for e in ev if e['kind'] == 'net']
    byp = lambda p: [h for h in hits if h['point'] == p]
    serves = [h for h in hits if h['serve']]
    okp = {p['point'] for p in pts}
    good = [h for h in serves if h['point'] in okp and any(x['point'] == h['point'] and x['t'] > h['t'] and x['player'] != h['player'] for x in hits)]
    good = good or serves
    sA = max([h for h in good if h['player'] == 0] or good, key=lambda h: h['speed'] / 12 + 2 * fresh(h, 'SUNRISE'))
    seen.add(wx(sA))
    S = []
    f = lambda p: np.array([0, 0, 1. if p == 0 else -1.])
    r = lambda p: np.array([-1. if p == 0 else 1., 0, 0])
    k = lambda p: -1. if p == 0 else 1.                      # his racket is in the left hand
    rk = lambda p: r(p) * k(p)
    ground = lambda v: np.asarray(v) * [1, 0, 1]

    # 1. opening: puddle level behind the server
    p = sA['player']
    t0 = sA['t'] - 3.35
    base = ground(T.track(p, PEL, t0 + 1., .5))

    def c1(t, u):
        a = ease(u) * .5 + u * .5
        eye = base - f(p) * (3.55 - .75 * a) + rk(p) * (-1.45 + .55 * a) + [0, .13 + .10 * a, 0]
        return dict(eye=eye, at=base + f(p) * 3. + rk(p) * .15 + [0, 1.12, 0], fov=44, focus=np.linalg.norm(eye - base) - .1, lens=.012)

    # 2. serve in a speed ramp, low three-quarter view
    def c2(t, u):
        h = T.track(p, NCK, t, .25)
        eye = ground(base) + f(p) * (2.55 - .3 * u) + rk(p) * (2.15 - .9 * u) + [0, .42 + .25 * u, 0]
        k = ease((u - .15) / .5)
        return dict(eye=eye, at=h * [1, 1, 1] + [0, -.16 + .36 * k, 0] + f(p) * .12, fov=39 + 7 * k, focus=np.linalg.norm(eye - h), lens=.014)
    S.append(Shot('serve', 84, ramp(84, sA['t'], 66, .12, .85, 12), c2, power=(1.5, .5, 1.5, .5, 1., 1.), expo=1.05, lift=1.25))

    # 3. macro: ball on the strings (soft body)
    e3 = max(hits, key=lambda h: 3 * fresh(h, 'NIGHT') + h['speed'] / 15 - 40 * np.hypot(*np.clip(np.abs(h['off']) - .03, 0, 1)))
    seen.add(wx(e3))
    S.append(Shot('impact', 60, np.linspace(-.0022, .0085, 61), None, kind='impact', ev=e3, expo=1.0, power=(1.4, .8, 1.4, .8, 1., 1.)))

    # 4. return of serve by the other player, half speed: cloth and hair
    rest = [h for h in hits if not h['serve']] or hits
    ret = [h for h in rest if h['player'] == 1] or rest
    q = [h for h in ret if h['side'] < 0] or ret
    q = max(q, key=lambda h: h['speed'] + 2 * h['run'] + 40 * fresh(h, 'CLEAR NOON'))
    seen.add(wx(q))

    def c4(t, u):
        P = q['player']
        h = T.track(P, PEL, t, .18)
        sd = q['side'] * k(P)
        a = np.radians(38 - 46 * u) * sd
        d = f(P) * np.cos(a) + r(P) * np.sin(a)
        eye = ground(h) + d * 2.75 + [0, .80, 0]
        return dict(eye=eye, at=h + [0, .16, 0] + d * .1 + r(P) * sd * .12, fov=41, focus=np.linalg.norm(eye - h) - .1, lens=.022)
    S.append(Shot('return', 72, ramp(72, q['t'], 34, .22, .75, 12), c4, power=(.6, 1.6, .6, 1.6, 1., 1.), expo=1.05))

    # 5. broadcast wide, real time: best stretch of the longest rally
    best = max([e for e in pts if byp(e['point'])] or pts, key=lambda e: min(e['rally'], 8) + 2.5 * fresh(e, 'RAIN') + e['t'] * 1e-3)
    seen.add(wx(best))
    hh = byp(best['point']) or hits
    i = min(max(1, len(hh) - 4), len(hh) - 1)
    t5 = hh[i]['t'] - .45

    def c5(t, u):
        b = T.btrack(t, .35)
        eye = np.array([-1.6 + b[0] * .08, 5.7 - .9 * u, -21.4 + .8 * u])
        return dict(eye=eye, at=np.array([b[0] * .16, 1.0, -3.0 + b[2] * .05]), fov=42, focus=20., lens=.012)
    S.append(Shot('rally', 84, t5 + np.arange(85) / FPS * 1.0, c5, expo=1.05))

    # 6. sprint, camera on a rail close to the ground
    cand = []
    for h in hits:
        if h['serve'] or h['t'] < 2:
            continue
        a, b = T.pose(h['t'] - 1.05, h['player'])[PEL], T.pose(h['t'] - .1, h['player'])[PEL]
        if abs(h['t'] - q['t']) > .5:
            cand.append((abs(b[0] - a[0]) + 1.6 * fresh(h, 'SNOW'), h))
    run = max(cand or [(0, h) for h in rest if h['t'] > 2] or [(0, hits[-1])], key=lambda c: c[0])[1]
    seen.add(wx(run))

    def c6(t, u):
        P = run['player']
        h = T.track(P, PEL, t, .22)
        eye = ground(h) + f(P) * 3.1 + [np.sign(run['pos'][0] - h[0]) * (.9 - .5 * u), .24 + .10 * u, 0]
        return dict(eye=eye, at=h * [1, 0, 1] + [0, .80, 0], fov=42, focus=np.linalg.norm(eye - h) - .1, lens=.020)
    S.append(Shot('sprint', 60, run['t'] - 1.02 + np.linspace(0, 1.22, 61), c6, power=(.7, 1.5, .7, 1.5, 1., 1.) if run['player'] == 1 else (1.5, .7, 1.5, .7, 1., 1.), expo=1.05, lift=1.1 if T.sky(run['t'])[0] % 24 > 10 and T.sky(run['t'])[0] < 15 and T.sky(run['t'])[4] < 50 else 1.))         # high sun: exposed for the shaded front of the player

    # 7. macro: bounce in the water film next to a line
    line = lambda e: min(abs(abs(e['pos'][0]) - 4.09), abs(abs(e['pos'][2]) - 11.835), abs(abs(e['pos'][2]) - 6.375) if abs(e['pos'][0]) < 4.2 else 9)
    bb = [e for e in bnc if e['vel'][1] < -4 and e['point'] in okp and abs(e['pos'][0]) < 4.3 and abs(e['pos'][2]) < 12]
    def pool(e):
        world.load(T.sky(e['t']))
        return B.film(e['pos'][0], e['pos'][2]) * (world.snow_mm < .5)
    e7 = min(bb or bnc, key=lambda e: line(e) + 4 * (1 - pool(e)) - .4 * fresh(e, 'NIGHT'))      # into standing water, close to a line
    S.append(Shot('bounce', 60, ramp(60, .0, 17, .018, .075, 3) if False else np.concatenate([np.linspace(-.0085, .0, 13), .027 * np.linspace(0, 1, 49)[1:] ** 1.15]), None,
                  kind='bounce', ev=e7, power=(.6, 1.5, .6, 1.5, 1.2, 1.2), expo=1.05))

    # 8. net cord if there was one, otherwise a second serve
    low = [h for h in hits if wx(h) == 'SUNSET' and not h['serve']] or [h for h in hits if wx(h) == 'SUNSET']
    if nets and not low:
        n8 = max(nets, key=lambda e: (e['pos'][1] > .9, np.linalg.norm(e['vel']) - 3 * abs(e['pos'][0])))
        s8 = np.sign(n8['vel'][2])
        o = n8['pos']

        def c8(t, u):
            b = T.btrack(t, .05)
            eye = np.array([o[0] + (1.05 - .25 * u) * (1 if o[0] < 3 else -1), 1.13 - .06 * u, s8 * (1.15 + .1 * u)])
            return dict(eye=eye, at=np.array([o[0], .93, 0]) * (1 - .35 * ease(u)) + np.array([b[0], np.clip(b[1], .5, 1.3), np.clip(b[2], -.6, .8)]) * .35 * ease(u),
                        fov=34, focus=np.linalg.norm(eye - [o[0], .95, 0]) - .02, lens=.012)
        S.append(Shot('net', 48, ramp(48, n8['t'], 14, .10, .30, 12), c8, power=(1.4, .8, 1.4, .8, 1.3, 1.3), expo=1.05))
    else:                                                    # otherwise: straight into the low sun, from the height of the puddles
        g8 = max(low or [q], key=lambda h: h['speed'] - 3 * abs(h['pos'][0]) + 6 * (h['player'] == 0))
        world.load(T.sky(g8['t']))
        sun = world.sun * [1, 0, 1] / np.linalg.norm(world.sun[[0, 2]])
        g = g8['player']

        def c8(t, u):
            h = T.track(g, PEL, t, .25)
            eye = ground(h) - sun * (3.3 - .5 * u) + np.array([-.9 + .5 * u, .16 + .08 * u, 0])
            return dict(eye=eye, at=ground(h) + [0, .98, 0], fov=43, focus=np.linalg.norm(eye - h) - .1, lens=.016)
        S.append(Shot('sun', 48, ramp(48, g8['t'], 24, .30, .60, 10), c8, expo=.95))

    # his best forehand, from the front and a little below
    fh = [h for h in hits if h['player'] == 0 and not h['serve'] and h['side'] > 0 and abs(h['t'] - g8['t'] if not (nets and not low) else 9) > .5 and h['t'] != e3['t']] or hits
    fh = max(fh, key=lambda h: h['speed'] + 6 * any(x['winner'] == 0 and 0 < x['t'] - h['t'] < 2 for x in pts))

    def c10(t, u):
        P = fh['player']
        h = T.track(P, PEL, t, .20)
        a = np.radians(-30 + 34 * u) * k(P)
        d = f(P) * np.cos(a) + r(P) * np.sin(a)
        eye = ground(h) + d * 3.0 + [0, .62 + .12 * u, 0]
        return dict(eye=eye, at=h + [0, .13, 0] + rk(P) * .22, fov=42, focus=np.linalg.norm(eye - h) - .12, lens=.018)
    S.append(Shot('forehand', 72, ramp(72, fh['t'], 40, .16, .8, 12), c10, expo=1.05))

    # 9. last point: winning shot, then the winner lifts the racket while the camera cranes up
    last = pts[-1]
    w = last['winner']
    tl = last['t'] + 1.05

    def c9(t, u):
        h = T.track(w, PEL, t, .4)
        a = ease(u)
        ang = np.radians(42 - 24 * a) * (1 if (r(w) * h)[0] >= 0 else -1)
        d = f(w) * np.cos(ang) + r(w) * np.sin(ang)
        c = T.track(w, HED, t, .3)                        # starts on the face, pulls back to the raised arms
        eye = ground(c) + d * (1.15 + 1.75 * a) + [0, 1.42 - .55 * a, 0]
        return dict(eye=eye, at=c + [0, -.07 - .16 * a, 0], fov=38 + 6 * a, focus=np.linalg.norm(eye - c) - .08, lens=.008 + .004 * a)
    S.append(Shot('win', 60, tl + np.linspace(0, 2.0, 61), c9, power=(.5, 1.7, .5, 1.7, 1., 1.) if w == 1 else (1.7, .5, 1.7, .5, 1., 1.), expo=1.05))
    light(T, S)
    assert sum(s.n for s in S) == 600, sum(s.n for s in S)
    return S


def play(T):
    """half a minute of the match as it is played: two whole rallies, real time, one take each, the camera behind the player as in the game (900 frames)"""
    pts = [e for e in T.ev if e['kind'] == 'point']
    a, b = sorted(sorted(pts, key=lambda e: -e['rally'])[:2], key=lambda e: -e['rally'])

    def behind(p, t1):
        z = -1. if p == 0 else 1.

        def cam(t, u):
            h, q = T.track(p, PEL, t, .45), T.btrack(t, .40)
            eye = np.array([h[0] * .72, 2.45, z * min(abs(h[2]) * .55 + 11.12, 17.9 + .15 * np.tanh(abs(h[2]) * .55 + 11.12 - 17.9))])      # never through the back wall
            return dict(eye=eye, at=np.array([h[0] * .45 + q[0] * .12, .30, z * 1.0]), fov=39, focus=np.linalg.norm(eye - h) + .6, lens=.0045)
        return cam
    S = []
    for name, e, p, n, warm in (('play1', a, 0, 540, True), ('play2', b, 1, 360, False)):
        t1 = e['t'] + .55
        S.append(Shot(name, n, t1 - (n - np.arange(n + 1)) / FPS, behind(p, t1), expo=1.05, warm=warm, lift=1. if warm else .55 if world.load(T.sky(t1 - 5)).elev < -2 else .85))
    light(T, S)
    return S


def game(T):
    """the points the person at the keyboard won (keyplay.py), in the order they were played, real time, seen from the camera of the game"""
    S, hits = [], [e for e in T.ev if e['kind'] == 'hit' and e['serve']]
    pts = [e for e in T.ev if e['kind'] == 'point' and e['winner'] == 0]

    def tv(t, u):
        b = T.btrack(t, .40)
        eye = np.array([0, 5.5, -21.4])
        return dict(eye=eye, at=np.array([1.22 * np.tanh(b[0] * .30 / 1.22), 1.0, -2.6]), fov=44, focus=17., lens=.012)
    for i, e in enumerate(pts):
        a = [h for h in hits if h['t'] < e['t']][-1]['t'] - 2.2
        n = 15 * int(np.ceil((e['t'] + (1.9 if e is pts[-1] else .65) - a) * FPS / 15))
        S.append(Shot(f'game{i + 1}', n, a + np.arange(n + 1) / FPS, tv, expo=1.05, warm=True))
    light(T, S)
    return S


FILMS = dict(reel=direct, play=play, game=game)


def light(T, S):
    import scene
    for s in S:
        s.sky = T.sky(.5 * (s.t[0] + s.t[-1]) if s.cam else s.kw['ev']['t'])
        if s.cam:
            c = s.cam(.5 * (s.t[0] + s.t[-1]), .5)
            if s.kw.get('warm'):                              # the first rally is seen in the last hour of the day
                world.load(s.sky)
                s.sky = world.set(hour=16.9, day=275, cloud=30, precip=0, temp=18).vector()
            s.power = [.9 * q for q in scene.rim(c['eye'], c['at'], **({'front': .95} if s.name in ('serve', 'return', 'win', 'forehand') else {}))]


# --------------------------------------------------------------------------------------------------- water for match shots
class Spray:
    """splash droplets of a match shot: thrown up by bounces and shoes, shaken off balls and strings; ballistic with drag"""
    def __init__(s, T, t0, t1, seed, wet):
        s.T, s.rng = T, np.random.default_rng(seed)
        s.x, s.v, s.r = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        s.rip = []
        s.powder = min(1., world.snow_mm / 6)
        q = []
        for e in T.ev:
            if t0 - .6 < e['t'] < t1 + .05:
                if e['kind'] == 'bounce':
                    q.append((e['t'], 'b', e))
                if e['kind'] in ('hit', 'net'):
                    q.append((e['t'], e['kind'][0], e))
        i0, i1 = max(int((t0 - .8) / T.dt), 1), min(int((t1 + .02) / T.dt), len(T.X) - 2)
        for p in (0, 1):
            for j in (TOL, TOR):
                y = T.X[i0 - 1:i1, p, j, 1]
                vy = np.gradient(y) / T.dt
                dn = np.nonzero((y[1:] < .052) & (y[:-1] >= .052))[0]
                for k in dn:
                    i = i0 + k
                    sp = (T.X[i + 1, p, j] - T.X[i - 5, p, j]) / (6 * T.dt)
                    pv = (T.X[i + 1, p, PEL] - T.X[i - 5, p, PEL]) / (6 * T.dt)
                    q.append((i * T.dt, 'f', dict(pos=T.X[i, p, j], vel=sp, body=pv)))
        s.q = sorted(q, key=lambda a: a[0])

    def emit(s, kind, e):
        g = s.rng
        if kind == 'b':
            sp = np.linalg.norm(e['vel'])
            wet = B.film(e['pos'][0], e['pos'][2])
            n = int(40 * sp * max(wet, s.powder))
            a, el = g.uniform(0, 2 * np.pi, n), np.radians(g.normal(36, 13, n).clip(5, 80))
            d = np.stack([np.cos(a) * np.cos(el), np.sin(el), np.sin(a) * np.cos(el)], 1)
            v = d * (.16 * sp * g.lognormal(-.2, .5, n))[:, None] + e['vel'] * [1, 0, 1] * g.uniform(.03, .35, (n, 1))
            x = e['pos'] * [1, 0, 1] + d * [.02, 0, .02] + [0, .003, 0]
            r = .0005 * (5.) ** (g.random(n) ** 2.2)
            s.rip.append((e['pos'][0], e['pos'][2], .035, wet))
        elif kind == 'f':
            bv = np.linalg.norm(e['body'][[0, 2]])
            imp = abs(min(e['vel'][1], 0)) + .5 * bv
            wet = B.film(e['pos'][0], e['pos'][2])
            n = int(min(60 * imp, 520) * max(wet, s.powder))
            a, el = g.uniform(0, 2 * np.pi, n), np.radians(g.normal(27, 13, n).clip(4, 75))
            d = np.stack([np.cos(a) * np.cos(el), np.sin(el), np.sin(a) * np.cos(el)], 1)
            v = d * (.42 * (imp + .4) * g.lognormal(-.2, .5, n))[:, None] + e['body'] * [1, 0, 1] * g.uniform(.05, .6, (n, 1))
            x = e['pos'] * [1, 0, 1] + d * [.055, 0, .085] + [0, .004, 0]
            r = .0006 * (5.) ** (g.random(n) ** 2.2)
            s.rip.append((e['pos'][0], e['pos'][2], .07, wet * (.5 + .25 * min(imp, 4))))
        else:
            n = int((260 if kind == 'h' else 420) * min(1., world.wet[0]) * (world.d['temp'] > 0))
            if kind == 'h':
                out = e['vout'] / np.linalg.norm(e['vout'])
                x = e['pos'] + g.normal(0, .028, (n, 3))
                v = e['u'] * g.uniform(.05, .55, (n, 1)) + g.normal(0, 2.4, (n, 3)) + out * g.uniform(0, 6, (n, 1))
            else:                                                       # beads hanging on the net are shaken loose
                x = np.stack([e['pos'][0] + g.normal(0, .16, n), e['pos'][1] - np.abs(g.normal(0, .13, n)), g.normal(0, .015, n)], 1)
                v = e['vel'] * [.05, .05, .13] * g.uniform(0, 1, (n, 1)) + g.normal(0, .7, (n, 3))
            r = .0003 * (5.) ** (g.random(n) ** 2.2)
            if kind == 'h':                                             # sweat flung off the racket arm and the head
                X0, X1 = s.T.pose(e['t'] - .02, e['player']), s.T.pose(e['t'], e['player'])
                j = np.array([WRR, 8, HED])[g.choice(3, 90, p=[.5, .25, .25])]
                x = np.concatenate([x, X1[j] + g.normal(0, .035, (90, 3))])
                v = np.concatenate([v, (X1[j] - X0[j]) / .02 * g.uniform(.4, .9, (90, 1)) + g.normal(0, .6, (90, 3))])
                r = np.concatenate([r, .0004 * 3. ** (g.random(90) ** 2)])
        s.x, s.v, s.r = np.concatenate([s.x, x]), np.concatenate([s.v, v]), np.concatenate([s.r, r])

    def advance(s, t, h):
        while s.q and s.q[0][0] <= t:
            s.emit(*s.q.pop(0)[1:])
        if len(s.x):
            sp = np.linalg.norm(s.v, axis=1, keepdims=True)
            s.v += h * (np.array([0, -9.81, 0]) - .5 * 1.2 * .55 * sp * s.v / ((120 if s.powder else 1000) * 4 / 3 * s.r[:, None]))      # powder snow is light: the air stops it
            s.x += h * s.v
            dead = s.x[:, 1] < s.r
            for g in np.nonzero(dead)[0][:20]:
                s.rip.append((s.x[g, 0], s.x[g, 2], .006, .5 * min(1, s.r[g] / .001)))
            s.x, s.v, s.r = s.x[~dead], s.v[~dead], s.r[~dead]


class Ripples:
    """capillary-wave height field on the puddles"""
    def __init__(s, cx, cz, size, c=.42):
        s.org, s.size, s.c = (cx - size / 2, cz - size / 2), size, c
        s.a, s.b = np.zeros((NW, NW), F), np.zeros((NW, NW), F)
        s.dx = size / NW
        s.acc = 0.
        g = (np.arange(NW) + .5) * s.dx
        s.g = g

    def poke(s, x, z, rad, amp):
        x, z = x - s.org[0], z - s.org[1]
        rad = max(rad, 2.2 * s.dx)
        w = int(3 * rad / s.dx) + 2
        i, j = int(x / s.dx), int(z / s.dx)
        i0, i1, j0, j1 = max(i - w, 1), min(i + w, NW - 1), max(j - w, 1), min(j + w, NW - 1)
        if i0 >= i1 or j0 >= j1:
            return
        q = ((s.g[i0:i1] - x)[None] ** 2 + (s.g[j0:j1] - z)[:, None] ** 2) / rad ** 2
        k = -(1 - q) * np.exp(-q) * amp * .0011
        s.a[j0:j1, i0:i1] += k
        s.b[j0:j1, i0:i1] += k

    def advance(s, h):
        hs = .5 * s.dx / s.c
        s.acc += h
        while s.acc >= hs:
            s.acc -= hs
            c2 = (s.c * hs / s.dx) ** 2
            b = s.b
            l = np.zeros_like(b)
            l[1:-1, 1:-1] = b[1:-1, :-2] + b[1:-1, 2:] + b[:-2, 1:-1] + b[2:, 1:-1] - 4 * b[1:-1, 1:-1]
            n = b + (b - s.a) * .994 + c2 * l
            s.a, s.b = b, n


def prepare(shot, path, out):
    """run the secondary simulations of a match shot and cache what every frame needs"""
    from still import make_players
    from cloth import Wardrobe
    T = Tape(path)
    world.load(shot.sky)
    av = make_players()
    W = [Wardrobe(a) for a in av]
    from sweat import replay
    sweat = replay(T, max(shot.t[0], 0.), av)
    world.load(shot.sky)
    for p in (0, 1):
        W[p].soak(sweat[p])
    look = T.look
    need = []
    for f in range(shot.n):
        a, b = shot.times(f)
        need += [(a, f, 0), (b, f, 1)]
    t0, t1 = shot.t[0], shot.t[-1]
    vis = [0, 1]
    t = t0 - .45
    for p in vis:
        W[p].reset(T.pose(t, p), look(t, p))
    sp = Spray(T, t0, t1, int(shot.t[0] * 1000) % 65536, True)
    sp.q = [q for q in sp.q if q[0] > t]
    c = shot.cam(.5 * (t0 + t1), .5)
    e = np.asarray(c['eye'])
    d = np.asarray(c['at']) - e
    size = 7.0
    mid = e + d / np.linalg.norm(d) * 3.0
    rp = Ripples(mid[0], mid[2], size)
    out_c = [[{}, {}] for _ in range(shot.n)]
    axes = [[{}, {}] for _ in range(shot.n)]
    wave = np.zeros((shot.n, NW, NW), np.float16)
    drops = []
    for tn, f, k in need:
        while t < tn - 1e-9:
            h = min(1 / 600., tn - t)
            t += h
            for p in vis:
                W[p].step(T.pose(t, p), look(t, p), h, max(1, int(np.ceil(h * 1200 - 1e-6))), wind=world.blow(T.pose(t, p)[NCK][0], 1.2, T.pose(t, p)[NCK][2], t))
            sp.advance(t, h)
            for r in sp.rip:
                rp.poke(*r)
            sp.rip = []
            rp.advance(h)
        for p in vis:
            pos, nn, tl = W[p].get()
            axes[f][k][p] = W[p].axes       # workers can shade the pictures in any order
            out_c[f][k][p] = (pos, nn if k == 0 else None, tl, (W[p].tail.x * MIR).astype(F) if p == 0 and k == 0 else None)
        if k == 0:
            wave[f] = rp.b
            keep = (sp.x.copy(), sp.v.copy(), sp.r.copy())
        else:
            x, v, r = keep
            drops.append((x.astype(F), (x + v * (tn - shot.times(f)[0])).astype(F), r.astype(F)))
    for a in range(0, shot.n, LOT):
        q = slice(a, a + LOT)
        pickle.dump(dict(cloth=out_c[q], axes=axes[q], wave=wave[q], drops=drops[q], powder=sp.powder, org=rp.org, size=size, sweat=sweat), open(out.replace('.pkl', f'_{a // LOT}.pkl'), 'wb'), 4)


# --------------------------------------------------------------------------------------------------- frame assembly (worker processes)
_G = {}


def _init(path, w, h, film='reel'):
    import scene as S
    from still import make_players
    _G['T'] = Tape(path)
    _G['av'] = make_players()
    _G['far'] = [a.far() for a in _G['av']]
    _G['S'] = S
    _G['net'] = S.NetSkin(np.linspace(-B.POST_X, B.POST_X, 97), _G['T'].rest)
    _G['wh'] = (w, h)
    _G['shots'] = FILMS[film](_G['T'])


def _cache(shot, k):
    if _G.get('cn') != (shot.name, k):
        _G['cn'], _G['cv'] = (shot.name, k), pickle.load(open(WORK + f'/sim_{shot.name}_{k}.pkl', 'rb'))
    return _G['cv']


def _common(shot, soup, cam, lights, wave, wn, rows):
    S = _G['S']
    fr = soup.pack()
    fr.update(mats=S.MAT_TABLE, lights=S.lights(lights), sky=shot.sky, wave=wave, wn=wn, ballrot=rows, cam=cam, expo=shot.expo)
    return fr


def build_frame(a):
    si, f, seed = a
    shot = _G['shots'][si]
    world.load(shot.sky)
    S, T, (w, h) = _G['S'], _G['T'], _G['wh']
    if shot.kind != 'match':
        import macro
        return si, f, macro.frame(_G, shot, f, seed)
    c = _cache(shot, f // LOT)
    fl = f % LOT
    ta, tb = shot.times(f)
    u0, u1 = f / shot.n, (f + shot.shutter) / shot.n
    soup = S.Soup()
    _G['net'].add(soup, T.net(ta), T.net(tb))
    b0, q = T.ball(ta)
    b1, _ = T.ball(tb)
    tm = .5 * (shot.t[0] + shot.t[-1])                 # one decision per shot, so nothing pops
    near = [np.linalg.norm(T.pose(tm, p)[PEL] - shot.cam(tm, .5)['eye']) < 9 * max(1, w / 1280) ** 1.4 for p in (0, 1)]
    for p in (0, 1):
        pos0, nn, tl0, _ = c['cloth'][fl][0][p]
        pos1, _, tl1, _ = c['cloth'][fl][1][p]
        av = _G['av'][p] if near[p] else _G['far'][p]
        sw = c['sweat'][p] if near[p] else None
        if sw:
            sw.p = _G['av'][p].sweat
        acc = (T.pose(ta + .02, p) - 2 * T.pose(ta, p) + T.pose(ta - .02, p)) / 4e-4           # what the muscles work against
        axes = tuple(t[p] for t in c['axes'][fl]) if 'axes' in c else (None, None)
        S.add_player(soup, av, p, T.pose(ta, p), T.pose(tb, p), T.look(ta, p), T.look(tb, p), pos0, pos1, nn, None if tl0 is None else (tl0, tl1), sweat=sw, acc=acc, life=T.mood(ta, p), axes=axes)
    soup.caps([b0], [b0], B.R, 'ball', [b1], [b1])
    x0, x1, r = c['drops'][fl]
    if len(r):
        soup.caps(x0, x0, r, 'white' if c['powder'] else 'water', x1, x1)
    c0, c1 = shot.cam(ta, u0), shot.cam(tb, u1)
    rain = S.fall(world, c0['eye'], c0['at'], ta, tb)
    cam = S.camera(c0['eye'], c0['at'], c0['fov'], c0['focus'], c0['lens'], c1['eye'], c1['at'], c1['focus'], w=w, h=h, seed=seed, wave=(*c['org'], c['size'], 1.), t=ta)
    return si, f, dict(_common(shot, soup, cam, shot.power, c['wave'][fl].astype(F), NW, S.quat_rows(q)), fall=rain)


def _prep(a):
    shot_name, path, film = a
    T = Tape(path)
    s = [x for x in FILMS[film](T) if x.name == shot_name][0]
    world.load(s.sky)
    t = time.time()
    out = WORK + f'/sim_{s.name}.pkl'
    if s.kind == 'match':
        prepare(s, path, out)
    else:
        import macro
        macro.prepare(s, path, out, T)
    return s.name, time.time() - t


def meter(R, expo):
    """what a camera operator does before the take: look at the middle of the picture and open or close the lens"""
    g = 1.
    for _ in range(5):
        a = R.finish(expo * g, frame=1).astype(float)
        h, w = a.shape[:2]
        l = a[h // 5:, w // 5:-w // 5] @ [.25, .65, .10] / 255
        g = float(np.clip(g * (.47 / max(l.mean(), .02)) ** 1.1, .6, 2.6))
    return g ** .8


def _unblock(it, sem):
    """if a worker raises, wake the feeder thread so the pool can shut down and the error is shown"""
    try:
        yield from it
    except BaseException:
        import traceback
        traceback.print_exc()
        sem.release(100000)
        raise


PIECE = 30                                   # pictures of a piece; two more on each side are traced to clean its ends


def spans(shots):
    """(take, first, behind last) of every piece; no piece crosses a cut"""
    o = []
    for i, s in enumerate(shots):
        m = max(1, round(s.n / PIECE))
        q = [round(s.n * j / m) for j in range(m + 1)]
        o += [(i, a, b) for a, b in zip(q, q[1:])]
    return o


def pieces(A, shots, R, ctx, w, h):
    """traces whole pieces. Neighbouring pictures of a take are carried over to each other (engine.merge), so every picture is made from the paths of five"""
    import threading
    import engine
    import scene
    import draw
    gain = json.load(open(WORK + '/meter.json'))
    sp, base = spans(shots), np.cumsum([0] + [s.n for s in shots])
    os.makedirs(WORK + '/pieces', exist_ok=True)
    for k in map(int, A.piece.split(',')):
        out = WORK + f'/pieces/{A.film}_{k:03d}.mkv'
        if os.path.exists(out):
            continue
        t0 = time.time()
        i, a, b = sp[k]
        s = shots[i]
        fs = list(range(max(0, a - 2), min(s.n, b + 2)))
        px, cams, dep = {}, {}, {}
        todo = [(i, f, int(base[i] + f)) for f in fs]
        pr = draw.writer(out + '.part.mkv', w, h, FPS, master=True)
        nxt = a
        with ctx.Pool(A.workers, _init, (A.match, w, h, A.film)) as pool:
            sem = threading.Semaphore(A.workers + 2)

            def feed():
                for j in todo:
                    sem.acquire()
                    yield j
            for _, f, fr in _unblock(pool.imap(build_frame, feed()), sem):
                sem.release()
                n = int(base[i] + f)
                world.load(fr['sky'])
                expo = fr['expo'] * scene.daylight(world) * gain[s.name] * s.kw.get('lift', 1.)
                fr['lights'] = scene.through(fr['lights'])
                R.scene(fr)
                R.render(int(A.spp * (1.25 if s.kind != 'match' else 1)), A.bounces)
                px[f], dep[f], cams[f] = R.finish(expo, frame=n, k=A.clean or .55), R.depth().astype(np.float16), np.asarray(fr['cam'], F)
                while nxt < b and (nxt + 2 in px or f == fs[-1]):
                    q = [g for g in range(nxt - 2, nxt + 3) if g in px]
                    if s.kind == 'match':
                        im = engine.merge(np.stack([px[g] for g in q]), np.stack([cams[g] for g in q]), q.index(nxt), dep[nxt].astype(F))
                    else:
                        im = px[nxt]
                    pr.stdin.write(im.tobytes())
                    nxt += 1
                    for g in [g for g in px if g < nxt - 2]:
                        del px[g], dep[g], cams[g]
                print(f'{A.film} piece {k} {s.name} {f} {(time.time() - t0) / (fs.index(f) + 1):.1f}s/picture', flush=True)
        pr.stdin.close()
        if pr.wait():
            raise SystemExit('the piece could not be stored')
        os.replace(out + '.part.mkv', out)


def join(A, shots):
    import draw
    import imageio_ffmpeg
    import subprocess
    w, h = map(int, A.size.split('x'))
    N, sp = sum(s.n for s in shots), spans(shots)
    lst = WORK + f'/{A.film}.txt'
    open(lst, 'w').write(''.join(f"file 'pieces/{A.film}_{k:03d}.mkv'\n" for k in range(len(sp))))
    rd = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-f', 'concat', '-i', lst, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    pr = draw.writer(A.out, w, h, FPS)
    if A.keys:
        from keyshow import Overlay
        show, at = Overlay(w, h, A.match, A.keys), np.concatenate([s.t[:-1] for s in shots])
    for n in range(N):
        b = rd.stdout.read(w * h * 3)
        assert len(b) == w * h * 3, f'picture {n} is missing'
        if A.keys:
            b = show.draw(np.frombuffer(b, np.uint8).reshape(h, w, 3).copy(), at[n]).tobytes()
        if n > N - 13:                                        # out into the dark at the very end
            b = (np.frombuffer(b, np.uint8) * (1 - (n - N + 13) / 13.)).astype(np.uint8).tobytes()
        pr.stdin.write(b)
    assert not rd.stdout.read(1)
    pr.stdin.close()
    pr.wait()
    print('wrote', A.out, N, 'pictures')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('match')
    ap.add_argument('out')
    ap.add_argument('--spp', type=int, default=24)
    ap.add_argument('--size', default='1280x720')
    ap.add_argument('--shots', default='')
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--sheet', default='')
    ap.add_argument('--frames', default='')
    ap.add_argument('--nosim', action='store_true')
    ap.add_argument('--simonly', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--film', default='reel', choices=list(FILMS))
    ap.add_argument('--piece', default='', help='i,j,..: trace only these pieces of PIECE pictures, clean each picture with its neighbours in time and store the pieces')
    ap.add_argument('--join', action='store_true', help='put the finished pieces together')
    ap.add_argument('--keys', default='', help='with --join: draw the keys of this file and the score over the pictures (keyshow.py)')
    ap.add_argument('--clean', type=float, default=0, help='strength of the denoiser')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--bounces', type=int, default=5)
    A = ap.parse_args()
    import draw
    if os.environ.get('DUMP'):
        import faulthandler
        faulthandler.dump_traceback_later(float(os.environ['DUMP']), exit=True)
    os.makedirs(WORK + '/frames', exist_ok=True)
    T = Tape(A.match)
    shots = FILMS[A.film](T)
    if A.join:
        return join(A, shots)
    names = A.shots.split(',') if A.shots else [s.name for s in shots]
    t0 = time.time()
    ctx = mp.get_context('spawn')
    from still import make_players
    import engine
    engine.dll()                                       # compile once, before the workers need it
    make_players()                                     # sculpt once and cache, before the workers need the players
    if not A.nosim:
        with ctx.Pool(4) as pool:
            for n, dt in pool.imap_unordered(_prep, [(n, A.match, A.film) for n in names]):
                print(f'  secondary simulation {n}: {dt:.0f}s', flush=True)
        print(f'simulation of all shots {time.time() - t0:.0f}s', flush=True)
    if A.simonly:
        return
    if os.name == 'nt':                                # keep the computer awake while this process renders
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    import engine
    import scene
    w, h = map(int, A.size.split('x'))
    engine.threads(os.cpu_count())
    st = scene.Soup()
    scene.stadium(st)
    R = engine.Renderer(w, h, st.pack())
    base = np.cumsum([0] + [s.n for s in shots])
    jobs = [(i, f, int(base[i] + f)) for i, s in enumerate(shots) if s.name in names for f in range(0, s.n, A.step)]
    if A.frames:
        fs = [int(x) for x in A.frames.split(',')]
        jobs = [(i, f, int(base[i] + f)) for i, s in enumerate(shots) if s.name in names for f in fs if f < s.n]
    if A.piece:
        return pieces(A, shots, R, ctx, w, h)
    fp = lambda n: WORK + f'/frames/{n:04d}.npy'
    todo = [j for j in jobs if not (A.resume and os.path.exists(fp(j[2])))]
    t1 = time.time()
    gain = json.load(open(WORK + '/meter.json')) if A.resume and os.path.exists(WORK + '/meter.json') else {}
    imgs = []
    full = A.step == 1 and not A.frames and w == 1280
    with ctx.Pool(A.workers, _init, (A.match, w, h, A.film)) as pool:
        import threading
        sem = threading.Semaphore(A.workers + 3)          # bound the queue: frames are ~100 MB each

        def feed():
            for j in todo:
                sem.acquire()
                yield j
        for k, (si, f, fr) in enumerate(_unblock(pool.imap(build_frame, feed()), sem)):
            sem.release()
            n = int(base[si] + f)
            fade = 0.
            if n > 582:
                fade = (n - 582) / 17
            world.load(fr['sky'])
            expo = fr['expo'] * scene.daylight(world)
            fr['lights'] = scene.through(fr['lights'])
            tr = time.time()
            R.scene(fr)
            R.render(int(A.spp * (1.25 if shots[si].name in ('bounce', 'impact') else 1)), A.bounces)     # splashes need more rays
            nm = shots[si].name
            if nm not in gain:
                gain[nm] = meter(R, expo)
                old = json.load(open(WORK + '/meter.json')) if os.path.exists(WORK + '/meter.json') else {}
                json.dump({**old, **gain}, open(WORK + '/meter.json', 'w'))      # the other takes keep theirs
            expo *= gain[nm] * shots[si].kw.get('lift', 1.)
            img = R.finish(expo, frame=n, fade=(0, 0, 0, fade if full else 0), **({'k': A.clean} if A.clean else {}))
            if full:
                np.save(fp(n), img)
            else:
                imgs.append(img)
            if k % 20 == 0 or not full:
                print(f'{shots[si].name} {f}  {k + 1}/{len(todo)}  {(time.time() - t1) / (k + 1):.2f}s/frame, this one traced in {time.time() - tr:.1f}s', flush=True)
    print(f'rendering {time.time() - t1:.0f}s', flush=True)
    if A.sheet:
        c = min(4, len(imgs))
        while len(imgs) % c:
            imgs.append(np.zeros_like(imgs[0]))
        draw.png(A.sheet, np.concatenate([np.concatenate(imgs[i:i + c], 1) for i in range(0, len(imgs), c)]))
        return
    pr = draw.writer(A.out, w, h, FPS if A.step == 1 else FPS / A.step)
    for i, j in enumerate(jobs):
        pr.stdin.write((np.load(fp(j[2])) if full else imgs[i]).tobytes())
    pr.stdin.close()
    pr.wait()
    print('wrote', A.out, f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
