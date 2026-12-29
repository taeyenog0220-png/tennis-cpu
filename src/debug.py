"""Debug film: only what the solvers compute, no renderer. Same cuts and cameras as the reel.
particles + constraints of the players, cloth and net springs, hair strands, wave grid, droplets, soft ball and strings.

    python src/debug.py build/match.npz debug.mp4 [--frames a,b,c --sheet x.png]
"""
import argparse
import multiprocessing as mp
import pickle
import numpy as np
import ball as B
import highlight as H
from draw import Cam, Canvas, png, writer

BON = np.array([(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (0, 3), (1, 11), (2, 12), (11, 13), (12, 14), (13, 15), (14, 16), (3, 6), (4, 7), (5, 8),
                (7, 9), (8, 10), (10, 17), (9, 20), (17, 18), (17, 19), (18, 19)])
COL = np.array([(255, 150, 90), (90, 230, 210)], float)
G = {}


def edges(t):
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    return np.unique(e, axis=0)


def init(path, w, h):
    from still import make_players
    import impact
    G['T'] = H.Tape(path)
    G['shots'] = H.direct(G['T'])
    G['wh'] = (w, h)
    G['gar'] = [{n: edges(g[1]) for n, g in a.gar.items()} for a in make_players()]
    G['ico'] = edges(impact.icosphere(4)[1])
    H._G.update(cn=None)


def court(cv, cam):
    x, z, s, c = B.HALF_W, B.HALF_L, B.SERVICE, 5.485
    L = [(-c, -z, c, -z), (-c, z, c, z), (-c, -z, -c, z), (c, -z, c, z), (-x, -z, -x, z), (x, -z, x, z), (-x, -s, x, -s), (-x, s, x, s), (0, -s, 0, s)]
    g = np.arange(-20, 20.1, 1.)
    q = lambda a: ([[i[0], 0, i[1]] for i in a], [[i[2], 0, i[3]] for i in a])
    cv.lines(cam, *q([(a, -20, a, 20) for a in g] + [(-20, a, 20, a) for a in g]), (22, 30, 48))
    cv.lines(cam, *q(L), (80, 100, 140))


def frame(a):
    si, f = a
    s, T, (w, h) = G['shots'][si], G['T'], G['wh']
    if s.kind == 'match':                                         # cloth and water lie in files of LOT pictures each
        d, fl = H._cache(s, f // H.LOT), f % H.LOT
    else:
        if H._G.get('cn') != s.name:
            H._G['cn'], H._G['cv'] = s.name, pickle.load(open(H.WORK + f'/sim_{s.name}.pkl', 'rb'))
        d, fl = H._G['cv'], f
    cv = Canvas(w, h, (7, 9, 16))
    t, u = s.times(f)[0], f / s.n
    if s.kind == 'match':
        c = s.cam(t, u)
        cam = Cam(c['eye'], c['at'], c['fov'], w, h)
        court(cv, cam)
        # wave field: every 8th grid line, height x 25
        W = d['wave'][fl].astype(float)[::8, ::8]
        g = (np.arange(H.NW)[::8] + .5) * d['size'] / H.NW
        P = np.stack([np.broadcast_to(g + d['org'][0], W.shape), W * 25, np.broadcast_to((g + d['org'][1])[:, None], W.shape)], -1)
        hot = np.clip(np.abs(W) * 25 / .02, 0, 1)[..., None]
        col = np.array([14, 34, 60.]) + hot * np.array([60, 150, 200.])
        cv.lines(cam, P[:, :-1], P[:, 1:], col[:, 1:].reshape(-1, 3))
        cv.lines(cam, P[:-1], P[1:], col[1:].reshape(-1, 3))
        N = T.rest + T.net(t)                                     # net: the 97 x 9 nodes that are simulated
        cv.lines(cam, N[:-1], N[1:], (70, 90, 130))
        cv.lines(cam, N[:, :-1], N[:, 1:], (70, 90, 130))
        p, z = cam.proj(N.reshape(-1, 3))
        cv.points(p[z > .1], (190, 205, 240))
        for i in (0, 1):
            pos, _, tail, guide = d['cloth'][fl][0][i]
            if i == 0:                                            # he is computed in the mirror
                pos, tail = {n: x * H.MIR for n, x in pos.items()}, guide
            for n, e in G['gar'][i].items():
                x = pos[n]
                cv.lines(cam, x[e[:, 0]], x[e[:, 1]], COL[i] * (.17 if n == 'shirt' else .26), 0, True)
            if tail is not None:
                cv.lines(cam, tail[:, :-1], tail[:, 1:], (150, 90, 160))
            X = T.pose(t, i)
            cv.lines(cam, X[BON[:, 0]], X[BON[:, 1]], (235, 235, 240), 1)
            p, z = cam.proj(X)
            cv.points(p[z > .1], (255, 230, 60), 3)
        k = np.arange(1, 40) * .012
        p, z = cam.proj(np.array([T.ball(max(t - q, 0))[0] for q in k]))
        cv.points(p[z > .1], (110, 140, 20), 1)
        b = T.ball(t)[0]
        p, z = cam.proj(b[None])
        if z[0] > .1:
            cv.points(p, (215, 255, 40), int(np.clip(cam.k * B.R / z[0], 2, 40)))
        x = d['drops'][fl][0]
    else:
        import macro
        pth, k = macro.rig(d, s)
        cam = Cam(*pth(u), 31 if s.kind == 'impact' else 24, w, h)
        X = k(macro.lerp(d, 'ball', t).astype(float))
        if s.kind == 'impact':
            import impact
            q, r = impact.StringBed().lines(macro.lerp(d, 'z', t), macro.lerp(d, 'dx', t), macro.lerp(d, 'dy', t))
            q, r = k(q), k(r)
            cv.lines(cam, q, r, (110, 150, 230), 1)
            p, _ = cam.proj(q)
            cv.points(p, (255, 255, 255), 2)
        else:
            court(cv, cam)
            W = d['wave'][f].astype(float)[::8, ::8]
            g = (np.arange(H.NW)[::8] + .5) * d['size'] / H.NW
            P = np.stack([np.broadcast_to(g + d['org'][0], W.shape), W * 4, np.broadcast_to((g + d['org'][1])[:, None], W.shape)], -1)
            cv.lines(cam, P[:, :-1], P[:, 1:], (30, 80, 120))
            cv.lines(cam, P[:-1], P[1:], (30, 80, 120))
        e = G['ico']
        vis = ((X - X.mean(0)) @ cam.f)[e].mean(1) < .004         # near side only, else the mesh is unreadable
        e = e[vis]
        st = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1)
        s0 = np.linalg.norm(d['u'][e[:, 0]] - d['u'][e[:, 1]], axis=1) * B.R
        q = np.clip((st / s0 - 1) * 6, -1, 1)[:, None]            # strain colour: red stretched, blue compressed
        cv.lines(cam, X[e[:, 0]], X[e[:, 1]], np.where(q > 0, np.array([170, 220, 40]) * (1 - q) + np.array([255, 70, 40]) * q,
                                                        np.array([170, 220, 40]) * (1 + q) - np.array([60, 120, 255]) * q))
        x = k(macro.lerp(d, 'drops', t).astype(float))
        x = x[x[:, 1] > 0]
    if len(x):
        p, z = cam.proj(x)
        cv.points(p[z > .02], (120, 210, 255), 0 if s.kind == 'match' else 1)
    return cv.out()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('match')
    ap.add_argument('out')
    ap.add_argument('--sheet', default='')
    ap.add_argument('--workers', type=int, default=4)
    A = ap.parse_args()
    sh = H.direct(H.Tape(A.match))
    jobs = [(i, f) for i, s in enumerate(sh) for f in range(s.n)]
    if A.sheet:
        jobs = [(i, int(s.n * k)) for i, s in enumerate(sh) for k in (.3, .62)][:18]
    with mp.get_context('spawn').Pool(A.workers, init, (A.match, 1280, 720)) as pool:
        im = pool.imap(frame, jobs, 4)
        if A.sheet:
            im = [q[::2, ::2] for q in im]
            im += [im[0] * 0] * (-len(im) % 4)
            return png(A.sheet, np.concatenate([np.concatenate(im[i:i + 4], 1) for i in range(0, len(im), 4)]))
        w = writer(A.out, 1280, 720, H.FPS, 17)
        for q in im:
            w.stdin.write(q.tobytes())
        w.stdin.close()
        w.wait()
    print('wrote', A.out)


if __name__ == '__main__':
    main()
