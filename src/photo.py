"""Photographs of any moment of play, path-traced with the renderer of the film.

    python src/photo.py build/match.npz out.png --time 9.3 --who 0 --view face|body|back|low|court [--spp 64]
Used by the photo mode of the game (key P) as well."""
import argparse
import time
import numpy as np
import ball as B
import engine
import scene as S
from world import W
from body import front, nz
from player import HED, NCK, PEL

F = np.float32
VIEWS = dict(face=(.85, .02, 25, .10), body=(2.3, .10, 38, .55), back=(2.6, -.25, 38, 2.9), low=(3.6, -.75, 40, .45), court=(6.5, .6, 42, .8))


class Studio:
    def __init__(s, w=1280, h=720, av=None, say=lambda t: None):
        from still import make_players
        s.w, s.h = w, h
        say('preparing the studio')
        s.av = av or make_players()
        o = S.Soup()
        S.stadium(o)
        s.R = engine.Renderer(w, h, o.pack())
        s.X = np.linspace(-B.POST_X, B.POST_X, 97)
        nh = np.array([B.net_height(q) for q in s.X])
        rest = np.zeros((97, 9, 3))
        rest[:, :, 0], rest[:, :, 1] = s.X[:, None], .03 + (nh - .03)[:, None] * np.arange(9) / 8
        s.net = S.NetSkin(s.X, rest)

    def moment(s, hist, net=None, near=(True, True), sweat=None, drops=None, life=None):
        """hist: list of (t, x (2,21,3), ball (7,)) up to the moment of the picture; the clothes are simulated along it"""
        from cloth import Wardrobe
        eyes = lambda q, p: q[3][p] if len(q) > 3 else q[2][:3]        # what each player looks at; the ball if nobody says
        t0, x0, b0 = hist[0][:3]
        wd = [Wardrobe(a) for a in s.av]
        s.sweat = sweat
        for p, w in enumerate(wd):
            if sweat:
                w.soak(sweat[p])
            w.reset(x0[p], eyes(hist[0], p))
            for _ in range(25):
                w.step(x0[p], eyes(hist[0], p), 1 / 120., 6)
            tl = t0
            for q in hist[1:]:
                t, x = q[:2]
                w.step(x[p], eyes(q, p), t - tl, max(1, int(np.ceil((t - tl) * 1100))))
                tl = t
        s.hist = hist[-1][:3]
        t, x, b = s.hist
        o = S.Soup()
        s.net.add(o, *(2 * [np.zeros((97, 9, 3)) if net is None else net]))
        far = [None if n else a.far() for a, n in zip(s.av, near)]
        for p in (0, 1):
            pos, nn, tl = wd[p].get()
            S.add_player(o, far[p] or s.av[p], p, x[p], x[p], eyes(hist[-1], p), eyes(hist[-1], p), pos, pos, nn, None if tl is None else (tl, tl), life=None if life is None else life[p], **({'sweat': sweat[p]} if sweat else {}))
        o.caps([b[:3]], [b[:3]], B.R, 'ball')
        if drops is not None and len(drops[1]):
            o.caps(drops[0], drops[0], drops[1], 'water')
        s.soup, s.pack = o, None
        s.quat = b[3:]

    def size(s, w, h):
        s.w, s.h = w, h
        s.R.size(w, h)

    def shoot(s, eye, at, fov=35, focus=None, lens=.012, spp=64, bounces=5, power=(1, 1, 1, 1, 1, 1), expo=1., seed=1):
        cam = S.camera(eye, at, fov, focus, lens, w=s.w, h=s.h, seed=seed, t=W.t)
        fall = S.fall(W, eye, at, W.t, W.t + 1 / 60)
        if s.pack is None:
            s.pack = s.soup.pack()
        s.expo = S.daylight()
        fr = dict(s.pack, fall=fall, mats=S.MAT_TABLE, lights=S.through(S.lights(power)), wave=np.zeros(16, F), wn=4, ballrot=S.quat_rows(s.quat), cam=cam)
        s.R.scene(fr)
        s.R.render(spp, bounces)
        return s.R.finish(expo * s.expo, frame=seed)


def history(T, t, span=.7):
    return [(q, np.stack([T.pose(q, p) for p in (0, 1)]).astype(float), np.concatenate(T.ball(q)), np.stack([T.look(q, p) for p in (0, 1)])) for q in np.arange(t - span, t + 1e-6, 1 / 240)]


def view(x, who, name, turn=0.):
    d, up, fov, a = VIEWS[name]
    h, c = x[who][HED], x[who][NCK]
    f = front(x[who], who == 0)
    a = a + turn
    r = np.array([f[2], 0, -f[0]])
    at = h + [0, -.03, 0] if name == 'face' else (c + x[who][PEL]) / 2 + [0, .12 if name != 'low' else -.10, 0]
    eye = at + (f * np.cos(a) + r * np.sin(a)) * d + [0, up, 0]
    eye[1] = max(eye[1], .12)
    return eye, at, fov


class Orbit:
    """camera of the photo mode: circles around a player"""
    def __init__(s, x):
        s.x, s.who, s.a, s.e, s.d, s.fov = x, 0, .6, .10, 2.8, 38.

    def move(s, keys, dt):
        o = s.who, s.a, s.e, s.d
        s.a += dt * 1.3 * (('right' in keys) - ('left' in keys))
        s.e = min(1.2, max(-.35, s.e + dt * .8 * (('up' in keys) - ('down' in keys))))
        s.d = min(9., max(.55, s.d * (1 + dt * 1.1 * (('s' in keys) - ('w' in keys)))))
        s.who = 0 if '1' in keys or 'n1' in keys else 1 if '2' in keys or 'n2' in keys else s.who
        return o != (s.who, s.a, s.e, s.d)

    def get(s):
        x = s.x[s.who]
        c, h = (x[NCK] + x[PEL]) / 2, x[HED] + [0, -.02, 0]
        k = np.clip((s.d - .8) / 1.6, 0, 1)                           # close up it looks at the face
        at = h * (1 - k) + c * k
        eye = at + s.d * np.array([np.sin(s.a) * np.cos(s.e), np.sin(s.e), np.cos(s.a) * np.cos(s.e)])
        return np.clip(eye, [-9.3, .10, -18.1], [9.3, 9., 18.1]), at, s.fov


def main():
    A = argparse.ArgumentParser()
    A.add_argument('match'), A.add_argument('out')
    A.add_argument('--time', type=float, default=9.), A.add_argument('--who', type=int, default=0), A.add_argument('--view', default='body')
    A.add_argument('--spp', type=int, default=64), A.add_argument('--turn', type=float, default=0.), A.add_argument('--size', default='1280x720')
    A = A.parse_args()
    import draw
    from highlight import Tape
    w, h = map(int, A.size.split('x'))
    t0 = time.time()
    T = Tape(A.match)
    st = Studio(w, h)
    hist = history(T, A.time)
    try:
        from sweat import replay
        sw = replay(T, A.time, st.av)
    except ImportError:
        sw = None
    st.moment(hist, T.net(A.time), sweat=sw)
    t1 = time.time()
    ims = []
    for n in A.view.split(','):
        eye, at, fov = view(hist[-1][1], A.who, n, A.turn)
        ims.append(st.shoot(eye, at, fov, spp=A.spp, lens=.010 if n != 'face' else .006))
    draw.png(A.out, np.concatenate(ims, 0 if w > h else 1))
    print(f'setup {t1 - t0:.1f}s, {len(ims)} pictures {time.time() - t1:.1f}s')


if __name__ == '__main__':
    main()
