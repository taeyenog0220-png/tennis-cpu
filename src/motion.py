"""Compares the way the players move with measurements of real ones.

    python src/motion.py build/match.npz [more.npz ...]

Reference values
  F  Landlinger et al. 2010, J Sports Sci Med 9:643 - forehand of six ATP professionals, 400 Hz motion capture
  S  Kovacs & Ellenbecker 2011, Sports Health 3:504 - the serve in eight stages (Olympic professionals)
  M  Mecheri et al. 2019, J Sports Sci - split step of world-class players
  B  Genevois/Fraczek group 2013, J Hum Kinet (PMC3588639) - one- and two-handed backhand
  V  frames of the 2018 Davis Cup tie Uruguay - Mexico, Wikimedia Commons (CC BY-SA 4.0): read off by eye, +-15 %
"""
import pickle
import sys
import numpy as np
from player import (PEL, HPL, HPR, NCK, SHL, SHR, ELL, ELR, WRL, WRR, KNL, KNR, ANL, ANR, TOL, TOR, GRP, TIP, HDL, HED)

LEFTY = (True, False)
WANT = (  # stroke, name, reference, tolerance, unit, source
    ('forehand', 'hips turned back (from facing the net)', 83, 15, 'deg', 'F'),
    ('forehand', 'shoulders turned back', 106, 15, 'deg', 'F'),
    ('forehand', 'shoulders ahead of the hips, most', 27, 10, 'deg', 'F'),
    ('forehand', 'fastest hip turn', 541, 120, 'deg/s', 'F'),
    ('forehand', 'time of it before the hit', 75, 30, 'ms', 'F'),
    ('forehand', 'fastest shoulder turn before the hit', 57, 30, 'ms', 'F'),
    ('forehand', 'racket head speed', 33, 6, 'm/s', 'F'),
    ('forehand', 'elbow bent at the hit', 45, 20, 'deg', 'V'),
    ('forehand', 'hand to the side of the shoulder at the hit', .25, .12, 'm', 'V'),
    ('forehand', 'hand before the shoulder at the hit', .35, .12, 'm', 'V'),
    ('forehand', 'hits with a locked or wrapped arm', 0, 10, '%', 'V'),
    ('forehand', 'knees bent at the hit', 38, 12, 'deg', 'V'),
    ('forehand', 'free hand away from the middle of the chest at the hit', .62, .15, 'm', 'V'),
    ('backhand', 'shoulders ahead of the hips, most', 25, 10, 'deg', 'B'),
    ('serve', 'toss released to hit', 950, 150, 'ms', 'V'),
    ('serve', 'feet apart when the toss leaves', .55, .15, 'm', 'V'),
    ('serve', 'feet apart at the lowest point', .30, .12, 'm', 'V'),
    ('serve', 'front knee bent, most', 70, 20, 'deg', 'V'),
    ('serve', 'trunk off vertical at the hit', 42, 12, 'deg', 'S'),
    ('serve', 'elbow bent at the hit', 20, 12, 'deg', 'S'),
    ('serve', 'front knee bent at the hit', 24, 14, 'deg', 'S'),
    ('serve', 'free hand above the shoulder .3 s before the hit', .45, .2, 'm', 'V'),
    ('serve', 'rear foot kicked up after landing', .75, .3, 'm', 'V'),
    ('split', 'take-off before the other one hits', 40, 50, 'ms', 'M'),
    ('split', 'landing after it', 160, 60, 'ms', 'M'),
    ('ready', 'feet apart, waiting for the ball', .75, .15, 'm', 'V'),
    ('ready', 'knees bent, waiting for the ball', 45, 15, 'deg', 'V'),
)


def bend(X, a, b, c):
    """0 when the limb is straight"""
    u, v = X[:, b] - X[:, a], X[:, c] - X[:, b]
    return np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)))


def turn(X, l, r, fz, H):
    """angle of a left-right line from facing the net, positive towards the racket's side"""
    d = X[:, r] - X[:, l]
    f = np.stack([d[:, 2], -d[:, 0]], 1) * 1.                       # the way the chest looks when l is on the left
    a = np.arctan2(f[:, 0] * fz, f[:, 1] * fz)
    return np.degrees(np.unwrap(a)) * -1 * H


def smooth(a, n=9):
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(a, n // 2, 'edge'), k / k.sum(), 'valid')


def feet(X):
    return np.hypot(*(X[:, TOL] - X[:, TOR])[:, [0, 2]].T)


def collect(paths):
    out = {}
    add = lambda k, n, v: out.setdefault((k, n), []).append(float(v))
    for path in paths:
        d = np.load(path)
        X, dt = d['x'].astype(float), float(d['dt'])
        ev = pickle.loads(d['ev'].tobytes())
        hits = [e for e in ev if e['kind'] == 'hit']
        toss = [e for e in ev if e['kind'] == 'toss']
        n = lambda t: int(round(t / dt))
        for e in hits:
            i, k = e['player'], e['k']
            fz, H = (1 if i == 0 else -1), (-1 if LEFTY[i] else 1)
            a, b = max(0, k - n(.9)), min(len(X) - 1, k + n(.8))
            P, m = X[a:b, i].copy(), k - a
            L, R = (SHL, SHR), (HPL, HPR)
            if H < 0:                                                 # stored for the racket's side: mirror him
                P[..., 0] *= -1
            hip, sh = turn(P, *R, fz, 1), turn(P, *L, fz, 1)
            if fz < 0:
                pass
            hip -= 360 * round(hip[m] / 360)
            sh -= 360 * round(sh[m] / 360)
            side = 1 if e.get('serve') or e['side'] > 0 else -1
            hip, sh = hip * side, sh * side
            c = P[:, GRP] + (P[:, TIP] - P[:, GRP]) * (.45 / .615)
            sp = np.linalg.norm(np.diff(c, axis=0), axis=1) / dt
            if e.get('serve'):
                q = [t for t in toss if t['player'] == i and 0 < k - t['k'] < n(1.6)]
                if not q:
                    continue
                r = max(0, q[-1]['k'] - a)
                add('serve', 'toss released to hit', (k - q[-1]['k']) * dt * 1e3)
                w = feet(P)
                kb = bend(P, HPL, KNL, ANL)
                low = r + int(np.argmin(P[r:m, PEL, 1]))
                add('serve', 'feet apart when the toss leaves', w[r])
                add('serve', 'feet apart at the lowest point', w[low])
                add('serve', 'front knee bent, most', kb[r:m].max())
                add('serve', 'front knee bent at the hit', kb[m])
                u = P[m, NCK] - P[m, PEL]
                add('serve', 'trunk off vertical at the hit', np.degrees(np.arccos(u[1] / np.linalg.norm(u))))
                add('serve', 'elbow bent at the hit', bend(P[m:m + 1], SHR, ELR, WRR)[0])
                j = m - n(.3)
                add('serve', 'free hand above the shoulder .3 s before the hit', P[j, HDL, 1] - P[j, SHL, 1])
                add('serve', 'rear foot kicked up after landing', P[m:, TOR, 1].max())
                continue
            if e.get('run', 0) > 3.5:                                  # the laboratory strokes were hit standing
                continue
            kind = 'forehand' if side > 0 else 'backhand'
            back = slice(max(0, m - n(.6)), m)
            add(kind, 'hips turned back (from facing the net)', hip[back].max())
            add(kind, 'shoulders turned back', sh[back].max())
            add(kind, 'shoulders ahead of the hips, most', (sh - hip)[back].max())
            for q, name in ((hip, 'hip'), (sh, 'sh')):
                w = -np.gradient(smooth(q, 15), dt)
                j = int(np.argmax(w[m - n(.3):m + n(.05)])) + m - n(.3)
                if name == 'hip':
                    add(kind, 'fastest hip turn', w[j])
                    add(kind, 'time of it before the hit', (m - j) * dt * 1e3)
                else:
                    add(kind, 'fastest shoulder turn before the hit', (m - j) * dt * 1e3)
            add(kind, 'racket head speed', sp[max(0, m - n(.1)):m].max())
            if kind == 'forehand':                                    # an arm that is locked straight or wrapped around the chest gets hurt
                s_ = P[m, SHR] - P[m, SHL]
                s_ = s_ / np.linalg.norm(s_)
                up_ = P[m, NCK] - P[m, PEL]
                f_ = np.cross(up_, s_)
                f_ = f_ / np.linalg.norm(f_)
                f_ = f_ * np.sign(f_[2] * fz)
                h_, el = P[m, WRR] - P[m, SHR], bend(P[m:m + 1], SHR, ELR, WRR)[0]
                add(kind, 'elbow bent at the hit', el)
                add(kind, 'hand to the side of the shoulder at the hit', h_ @ s_)
                add(kind, 'hand before the shoulder at the hit', h_ @ f_)
                add(kind, 'knees bent at the hit', (bend(P[m:m + 1], HPL, KNL, ANL)[0] + bend(P[m:m + 1], HPR, KNR, ANR)[0]) / 2)
                add(kind, 'free hand away from the middle of the chest at the hit', np.linalg.norm(P[m, HDL] - P[m, NCK] + [0, .12, 0]))
                add(kind, 'hits with a locked or wrapped arm', 100 * (el < 15 or h_ @ s_ < .02))
            o = 1 - i                                                 # the one who waits
            Q = X[max(0, k - n(.35)):k + n(.45), o]
            low = np.minimum(Q[:, TOL, 1], Q[:, TOR, 1])
            up = np.flatnonzero(low > .045)
            z = k - max(0, k - n(.35))
            if len(up):
                g = np.split(up, np.flatnonzero(np.diff(up) > 3) + 1)
                g = max(g, key=len)
                if len(g) > n(.05) and abs(g[0] - z) < n(.2):
                    add('split', 'take-off before the other one hits', (z - g[0]) * dt * 1e3)
                    add('split', 'landing after it', (g[-1] - z) * dt * 1e3)
            j = max(0, z - n(.2))
            v = np.linalg.norm((Q[j + 5, PEL] - Q[j, PEL])[[0, 2]]) / (5 * dt)
            if v < 1.5:
                add('ready', 'feet apart, waiting for the ball', feet(Q[j:j + 1])[0])
                add('ready', 'knees bent, waiting for the ball', (bend(Q[j:j + 1], HPL, KNL, ANL)[0] + bend(Q[j:j + 1], HPR, KNR, ANR)[0]) / 2)
    return out


def report(paths):
    got, bad = collect(paths), 0
    print(f"{'stroke':9}{'':56}{'real':>8}{'+-':>6}{'ours':>9}{'n':>5}")
    for k, name, ref, tol, unit, src in WANT:
        v = got.get((k, name))
        if not v:
            print(f'{k:9}{name:56}{ref:8}{tol:6}{"-":>9}{0:5}')
            continue
        m = float(np.mean(v) if unit == '%' else np.median(v))
        ok = abs(m - ref) <= tol
        bad += not ok
        print(f'{k:9}{name:56}{ref:8}{tol:6}{m:9.2f}{len(v):5}  {unit} [{src}]{"" if ok else "   <--"}')
    print('outside:', bad, 'of', len(WANT))
    return bad


if __name__ == '__main__':
    report(sys.argv[1:] or ['build/match.npz'])
