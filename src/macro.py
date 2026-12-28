"""Macro shots built on the soft-body impact simulations: strings and court."""
import os
import pickle
import numpy as np
import ball as B
import impact as I
from body import racket_frame, nz
from player import GRP, TIP, SID

F = np.float32
WORK = os.environ.get('REEL_WORK', 'build')


def prepare(shot, path, out, T):
    e = shot.kw['ev']
    if shot.kind == 'impact':
        p, t = e['player'], e['t']
        R, o = racket_frame(T.pose(t - .001, p).astype(float))
        if R[:, 2] @ e['n'] < 0:                                   # the hitting face looks along +z in racket coordinates
            R = R @ np.diag([-1., 1, -1])
        vin = R.T @ (e['vin'] - e['u'])
        off = (float(np.clip(e['off'][1], -.03, .03)), float(np.clip(e['off'][0], -.04, .04)))
        q = T.ball(t - .002)[1]
        from scene import quat_rows
        R0 = R.T @ quat_rows(q)[:, :3].T
        d = I.racket_impact(vin, R.T @ e['win'], off, R0)
        d.update(R=R, o=o, R0=R0, u=e['u'])
    else:
        from scene import quat_rows
        q = T.ball(e['t'] - .002)[1]
        d = I.ground_impact(e['pos'], e['vel'], e['w'], quat_rows(q)[:, :3].T)
        d.update(pos=np.array(e['pos']))
        # ripple field of the film around the impact, sampled at the shot's frame times
        from highlight import Ripples, NW
        rp = Ripples(e['pos'][0], e['pos'][2], .85, c=.55)
        W, tt, k = [], -.011, 0
        rip = d['rip'][np.argsort(d['rip'][:, 0])]
        for f in range(shot.n):
            tn = shot.times(f)[0]
            while tt < tn:
                h = min(2e-4, tn - tt)
                tt += h
                while k < len(rip) and rip[k, 0] <= tt:
                    rp.poke(*rip[k, 1:3], rip[k, 3], rip[k, 4] * (.35 if rip[k, 3] > .003 else .6))
                    k += 1
                rp.advance(h)
            W.append(rp.b.astype(np.float16))
        d.update(wave=np.array(W), org=rp.org, size=rp.size)
    u, f = I.icosphere(4)
    rng = np.random.default_rng(4)                                 # felt: fibres rooted on the shell
    n = 60000
    tr = rng.integers(0, len(f), n)
    a, b = rng.random(n), rng.random(n)
    m = a + b > 1
    a[m], b[m] = 1 - a[m], 1 - b[m]
    root = u[f[tr, 0]] * (1 - a - b)[:, None] + u[f[tr, 1]] * a[:, None] + u[f[tr, 2]] * b[:, None]
    sm = I.seam_mask(nz(root))
    k = sm > .075
    ln = rng.uniform(.0009, .0030, n) * (1 - .6 * (sm < .12))
    d['fuzz'] = dict(tr=tr[k], a=a[k], b=b[k], ln=ln[k], t=rng.normal(0, 1, (k.sum(), 3)), up=rng.uniform(.15, .8, k.sum()))
    d['f'], d['u'] = f, u
    d.pop('u') if shot.kind == 'impact' and False else None
    if shot.kind == 'impact':
        d['vel'] = np.array(e['u'])
    pickle.dump(d, open(out, 'wb'), 4)


def lerp(d, key, t):
    T = d['t']
    i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2))
    a = float(np.clip((t - T[i]) / (T[i + 1] - T[i]), 0, 1))
    return d[key][i] * (1 - a) + d[key][i + 1] * a


def ball_mesh(d, x):
    """vertices, normals and felt fibres of the deformed ball"""
    f = d['f']
    n = np.zeros_like(x)
    fn = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(f[:, k], fn[:, a], len(x))
    n = nz(n)
    z = d['fuzz']
    w = np.stack([1 - z['a'] - z['b'], z['a'], z['b']], 1)
    tr = f[z['tr']]
    p = (x[tr] * w[..., None]).sum(1)
    nn = nz((n[tr] * w[..., None]).sum(1))
    # fibre directions are fixed in the material frame of each triangle
    e1 = nz(x[tr[:, 1]] - x[tr[:, 0]])
    e2 = np.cross(nn, e1)
    t = z['t']
    dr = nz(e1 * t[:, :1] + e2 * t[:, 1:2])
    dr = nz(dr + nn * z['up'][:, None])
    return n, p, p + dr * z['ln'][:, None]


def rig(d, shot):
    """camera path (u -> eye, at) of a macro shot and the map from simulation to world coordinates"""
    from highlight import ease
    if shot.kind == 'impact':
        R, o = d['R'], d['o']
        k = lambda v, t=0: v @ R.T + o
        c = d['ball'][np.searchsorted(d['t'], .0015)].mean(0)
        ctr = k(c[None], 0)[0]
        zz, yy, xx = R[:, 2], R[:, 1], R[:, 0]
        from scene import MASTS
        def dark(s):                                              # the floodlights must not stand right behind the ball
            v = nz(-(zz * .15 + s * .29 - yy * .06))
            return max(float(nz(np.array([x, 13.2, z]) - ctr) @ v) for x, z in MASTS)
        side = min((xx, -xx), key=dark)
        def cam(u):
            q = ease(u)
            eye = ctr + zz * (.115 + .07 * q) + side * (.300 - .02 * q) - yy * (.12 - .10 * q) + np.array([0, .02, 0])
            at = ctr + zz * (.012 + .030 * q)
            return eye, at
    else:
        k = lambda v, t=0: v
        o = d['pos'] * [1, 0, 1]
        vd = nz(shot.kw['ev']['vel'] * [1, 0, 1])
        sd = np.cross([0, 1, 0], vd)
        if (o + sd)[0] * o[0] > o[0] ** 2:
            sd = -sd
        def cam(u):
            q = u
            eye = o + sd * (.46 - .05 * q) + vd * (.20 + .06 * q) + np.array([0, .052 + .012 * q, 0])
            at = o + vd * (.010 + .13 * ease((u - .25) / .7)) + np.array([0, .034 + .020 * ease((u - .3) / .6), 0])
            return eye, at
    return cam, k


def frame(G, shot, f, seed):
    from highlight import NW
    S, T, (w, h) = G['S'], G['T'], G['wh']
    if G.get('mn') != shot.name:
        G['mn'], G['mv'] = shot.name, pickle.load(open(WORK + f'/sim_{shot.name}.pkl', 'rb'))
    d = G['mv']
    ta, tb = shot.times(f)
    u = f / shot.n
    soup = S.Soup()
    cam, k = rig(d, shot)
    G['net'].add(soup, np.zeros_like(T.rest), np.zeros_like(T.rest))
    x0, x1 = lerp(d, 'ball', ta).astype(float), lerp(d, 'ball', tb).astype(float)
    dr0, dr1 = lerp(d, 'drops', ta).astype(float), lerp(d, 'drops', tb).astype(float)
    if shot.kind == 'impact':
        R = d['R']
        parts, _ = S.racket_mesh(3)
        who = shot.kw['ev']['player']
        for v, n, t, part in parts:
            soup.mesh(k(v, 0), t, n @ R.T, ('frameA', 'frameB')[who] if part == 'frame' else ('grip', 'gripB')[who], v)
        bed = I.StringBed()
        a0, b0 = bed.lines(lerp(d, 'z', ta), lerp(d, 'dx', ta), lerp(d, 'dy', ta))
        a1, b1 = bed.lines(lerp(d, 'z', tb), lerp(d, 'dx', tb), lerp(d, 'dy', tb))
        soup.caps(k(a0, 0), k(b0, 0), .00068, ('string', 'stringB')[who], k(a1, 0), k(b1, 0))
        X0, X1, D0, D1 = k(x0, 0), k(x1, 0), k(dr0, 0), k(dr1, 0)
        fov, lens, wave, wn, wp = 31, .0042, np.zeros(16, F), 4, (0, 0, 1, 0)
    else:
        X0, X1, D0, D1 = x0, x1, dr0, dr1
        m = (D0[:, 1] > 0) & (D1[:, 1] > 0)
        D0, D1 = D0[m], D1[m]
        rad = d['dr'][m]
        fov, lens, wave, wn, wp = 24, .0050, d['wave'][f].astype(F), NW, (*d['org'], d['size'], 1.)
    n, p0, q0 = ball_mesh(d, X0)
    _, p1, q1 = ball_mesh(d, X1)
    soup.mesh(X0, d['f'], n, 'ball', d['u'] * 1., X1)
    soup.caps(p0, q0, .000045, 'fuzz', p1, q1)
    soup.caps(D0, D0, d['dr'] if shot.kind == 'impact' else rad, 'water', D1, D1)
    (e0, a0), (e1, a1) = cam(u), cam(u + shot.shutter / shot.n)
    fo = lambda e, a, X: np.linalg.norm(X.mean(0) - e) - .022
    cm = S.camera(e0, a0, fov, fo(e0, a0, X0), lens, e1, a1, fo(e1, a1, X1), w=w, h=h, seed=seed, wave=wp, t=ta - shot.t[0] + 1.)
    fr = soup.pack()
    ec, ac = cam(.5)
    fr.update(mats=S.MAT_TABLE, sky=shot.sky, lights=S.lights([.9 * q for q in S.rim(ec, ac, 1.7, .4)]), wave=wave, wn=wn, ballrot=S.quat_rows((1, 0, 0, 0)), cam=cm, expo=shot.expo)
    return fr
