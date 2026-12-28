"""Live picture of a match (used by game.py): players, clothes, ball and net posed from the physics state and drawn by native/game.h."""
import ctypes as C
import glob
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import ball as B
import engine
import scene as S
from anatomy import EYE as EYE_C
from body import cross, B_FOL, B_FOR, B_BL, B_FAL, B_HAL, B_HEAD, MIR, NB, nz, racket_frame, tube
from anatomy import activation, wrist
from cloth import Mane, Tail, Wardrobe, cloth_mesh
from sweat import FULL, HOLD, Sweat
from still import make_players
from world import W

F = np.float32
EYE = np.array([0, 5.5, -21.4])                         # the TV camera stands still and pans
AIM = (0, 1.0, -2.6)
PLATE = dict(at=AIM, ty=.42, aspect=2024 / 1040, focus=17.)
FOV, FOCUS, LENS = 44., 17., .012
KEY = .16                                               # how bright the camera likes its pictures
PAN = 1.22                                              # metres: the plate ends here
NBX = NB + 10                                           # skinning bones + head, 2 shoes, left hand, racket, 2 eyes, toes, forearm of the left hand
HEAD, FOL, FOR, HAL, RK, EL, ER, TOEL, TOER, FAL = range(NB, NBX)
U13 = np.linspace(0, 1, 13)[:, None]
UB = np.array([0, .02, .08, .2, .35, .5, .65, .8, .92, .98, 1])[:, None]


RING = np.linspace(0, 2 * np.pi, 16, endpoint=False)
CS, SN = np.cos(RING)[None, :, None], np.sin(RING)[None, :, None]


def sweep(c, ra, rb):
    """points and normals of an elliptic tube along the polyline c (the triangles never change)"""
    g = np.empty_like(c)
    g[1:-1], g[0], g[-1] = c[2:] - c[:-2], c[1] - c[0], c[-1] - c[-2]
    g = nz(g)
    b = nz(cross(g, np.array([0, 0, 1.])))
    d = cross(b, g)
    ra, rb = ra[:, None, None], rb[:, None, None]
    b, d = b[:, None] * CS, d[:, None] * SN
    return (c[:, None] + b * ra + d * rb).reshape(-1, 3), nz(b / ra + d / rb).reshape(-1, 3)


class Rig:
    """all moving meshes in one vertex list: first the skinned ones, then those whose points come from a solver"""
    def __init__(s, av):
        s.v, s.n, s.bi, s.bw, s.vr, s.tri, s.mat, s.cap, s.cr, s.cm = ([] for _ in range(10))
        s.nf = [0, 0]
        s.o, s.raw, s.at = 0, [], {}                      # at: where each part starts
        for p in (0, 1):
            s.player(av[p], p)
        s.ns = s.o
        for p in (0, 1):
            s.loose(av[p], p)

    def add(s, v, n, t, nm, rest=None, attr=None, bi=None, bw=None, bone=None):
        k = len(v)
        s.v.append(np.asarray(v, F)), s.n.append(np.asarray(n, F))
        if bone is not None:
            bi, bw = np.full((k, 4), bone), np.tile([1., 0, 0, 0], (k, 1))
        if bi is not None:
            s.bi.append(np.asarray(bi, np.int32)), s.bw.append(np.asarray(bw, F))
        r = np.zeros((k, 4), F)
        r[:, :3] = v if rest is None else rest
        if attr is not None:
            r[:, 3] = np.asarray(attr).ravel()
        s.vr.append(r)
        if t is not None:
            s.tri.append(np.asarray(t, np.int32) + s.o)
            s.mat.append(np.full(len(t), S.MATS[nm], np.int32))
        s.o += k
        return s.o - k

    def caps(s, a, b, r, nm):
        s.cap.append(np.stack([a, b], 1).astype(np.int32)), s.cr.append(np.full(len(a), r, F)), s.cm.append(np.full(len(a), S.MATS[nm], np.int32))

    def player(s, av, p):
        AB, k, o = 'AB'[p], av.pl.k, p * NBX
        i = np.argsort(-av.bw, 1)[:, :4]
        w = np.take_along_axis(av.bw, i, 1)
        s.at['skin', p] = s.add(av.bv - av.bn * av.tuck[:, None], av.bn, av.bt, 'skin' + AB, av.bv, av.ba, i + o, w / w.sum(1, keepdims=True))
        v, t, n, r = av.head[:4]
        s.nf[p] = len(s.v)
        s.at['face', p] = s.add(v * k, n, t, 'face' + AB, r, None, bone=o + HEAD)
        s.at['hair', p] = s.add(av.hair[0] * k, av.hair[2], av.hair[1], 'hair' + AB, av.hair[0], bone=o + HEAD)
        s.add(av.cap[0] * k, av.cap[2], av.cap[1], 'cap' + AB, av.cap[0], None if av.fem else np.full(len(av.cap[0]), .05), bone=o + HEAD)
        if av.fem:
            q = np.linspace(0, 2 * np.pi, 20, endpoint=False)
            v, n, t = tube(np.stack([.0125 * np.cos(q), .068 + .0125 * np.sin(q), -.1335 + .003 * np.sin(q)], 1), .0052, 8, True)
            s.add(v * k, n, t, 'bandB', v, np.full(len(v), .05), bone=o + HEAD)
        ev, et, en = av.eye[:3]
        for b in (EL, ER):
            s.add(ev, en, et, 'eye' + AB, ev, bone=o + b)
        v, t, n, rest, code = av.shoe
        for b, m in ((FOL, 1.), (FOR, -1.)):
            f = np.array([m, 1, 1], F)
            w = av.toe
            s.add(v * f, n * f, t if m > 0 else t[:, ::-1], 'shoe' + AB, rest, code, np.tile([o + b, o + b - FOL + TOEL, 0, 0], (len(v), 1)), np.stack([1 - w, w, 0 * w, 0 * w], 1))
        w = wrist(av.handL[0])
        s.add(av.handL[0], av.handL[2], av.handL[1], 'skin' + AB, av.handL[0] + [0, 2, 0], av.handL[3], np.tile([o + HAL, o + FAL, 0, 0], (len(w), 1)), np.stack([1 - w, w, 0 * w, 0 * w], 1))
        s.add(av.handR[0], av.handR[2], av.handR[1], 'skin' + AB, av.handR[0] + [0, 2, 0], av.handR[3], bone=o + RK)
        for v, n, t, part in S.racket_mesh(False)[0]:
            s.add(v, n, t, 'gum' if part == 'gum' else ('frameA', 'frameB')[p] if part == 'frame' else ('grip', 'gripB')[p], v, bone=o + RK)
        e = np.array([[q[0], q[1]] for q in S.RKS]).reshape(-1, 3)
        a = s.add(e, e * 0 + [0, 0, 1], None, None, bone=o + RK)
        i = np.arange(len(S.RKS))
        s.caps(a + 2 * i, a + 2 * i + 1, .00075, ('string', 'stringB')[p])

    def loose(s, av, p):
        """wrists, wrist bands, garments, pony tail: positions are given every picture"""
        AB, z = 'AB'[p], lambda n: np.zeros((n, 3), F)
        t = tube(np.linspace([0, 0, 0], [0, .1, 0], 13), .02, 16)[2]
        for _ in (0,):
            m = 13 * 16
            s.add(z(m) + [0, p, .01] + np.random.default_rng(1).random((m, 3)) * .01, z(m), t, 'skin' + AB, z(m) + [.3, 1.5, 0] + np.stack([np.arange(m) % 16 * .009, np.arange(m) // 16 * .009, np.zeros(m)], 1))
        t = tube(np.linspace([0, 0, 0], [0, .1, 0], 11), .02, 16)[2]
        for _ in range(2 if p == 0 else 1):
            m = 11 * 16
            s.add(z(m), z(m), t, 'band' + AB, np.repeat(UB, 16, 0) * [.07, 0, 0] + np.tile(np.arange(16)[:, None], (11, 1)) * [0, .2 / 16, 0], np.full(m, .05))
        for nm, (v, t) in av.gar.items():
            s.at[nm, p] = s.add(v, z(len(v)), t, nm + AB, v, av.ga[nm])
        if av.collar is not None:
            v, t, n, at = av.collar
            s.add(v, n, t, 'shirt' + AB, v, at)
        if av.fem:
            m, n = TAIL
            a = s.add(z(m * n), z(m * n), None, None)
            i = a + np.arange(m * n).reshape(m, n)
            s.caps(i[:, :-1].ravel(), i[:, 1:].ravel(), .0020, 'strandB')

    def arrays(s):
        t, cap = np.concatenate(s.tri), np.concatenate(s.cap)
        nc, nv = len(cap), s.o
        I = np.empty((len(t) + nc, 4), np.int32)
        I[:len(t), :3], I[:len(t), 3] = t, np.concatenate(s.mat)
        i = np.arange(nc)
        I[len(t):] = np.stack([nv + i, nv + nc + i, -np.ones(nc), np.concatenate(s.cm)], 1)
        return s.ns, nv, np.concatenate(s.v), np.concatenate(s.n), np.concatenate(s.bi), np.concatenate(s.bw), np.concatenate(s.vr), t, cap, np.concatenate(s.cr), I


TAIL = 60, 15
CALM = np.zeros(12)
NX = 97
XS = np.linspace(-B.POST_X, B.POST_X, NX)
NH = np.array([B.net_height(q) for q in XS])
REST = np.zeros((NX, 9, 3))
REST[:, :, 0] = XS[:, None]
REST[:, :, 1] = .03 + (NH - .03)[:, None] * np.arange(9) / 8


BEST = 1024                                             # samples per picture element of the ready-made light


def fetch(key, say):
    """light that was measured outside (cloud/README.md). Only when cloud/source.txt names a repository; nothing about this computer or its user is sent"""
    try:
        repo = open('cloud/source.txt').read().split()[0]
    except (OSError, IndexError):
        return []
    import urllib.request
    fn = f'build/light_{key}_{BEST}.bin'
    say('FETCHING THE LIGHT OF THE COURT')
    try:
        q = urllib.request.Request(f'https://github.com/{repo}/releases/download/light/{os.path.basename(fn)}', headers={'User-Agent': 'tennis'})
        with urllib.request.urlopen(q, timeout=20) as r, open(fn + '.part', 'wb') as f:
            while b := r.read(1 << 20):
                f.write(b)
        os.replace(fn + '.part', fn)
        return [fn]
    except OSError as e:
        print('ready-made light not available:', e, '- this computer measures it itself', flush=True)
        return []


def urgent():
    """the picture waits for this thread: it goes before the many drawing threads"""
    k = C.WinDLL('kernel32')
    k.GetCurrentThread.restype = C.c_void_p
    k.SetThreadPriority(C.c_void_p(k.GetCurrentThread()), 2)


class Stage:
    first0 = None

    def __init__(s, w, h, say=lambda t: None, spp=56):
        s.w, s.h = w, h
        s.d, s.dq = engine.dll(), engine.quick()
        engine.threads(max(2, (os.cpu_count() or 4) - 3))
        say('SCULPTING THE PLAYERS')
        s.av = [cloth_mesh(a.far()) for a in make_players()]
        s.sweat = [Sweat(a) for a in s.av]
        s.wetted = 0.
        s.pool = ThreadPoolExecutor(2, initializer=urgent)
        s.wd = [Wardrobe(a, s.pool) for a in s.av]
        s.wd[0].tail = Mane(s.av[0], quick=True)
        s.wd[1].tail = Tail(s.av[1].pl.k, m=TAIL[0], n=TAIL[1])
        s.E = C.c_void_p(s.d.e_new(16, 16))
        s.was, s.faded = np.zeros((2, 2, 3)), 0
        s.rig, s.G, s.spp = Rig(s.av), None, spp
        s.resize(w, h, say)
        s.seen = time.perf_counter()
        s.wait = 0
        s.q, s.ms, s.frame_ms = 4, np.zeros(8, F), 20.
        s.rest, s.head, s.turn = [None, None], [None, None], 0
        s.rest_pose()

    def resize(s, w, h, say=lambda t: None):
        if s.G is not None:
            if s.job is not None:
                s.job.result()
            s.d.g_free(s.G)
        s.w, s.h = w, h
        s.G = C.c_void_p(s.d.g_new(C.c_void_p(s.d.e_scene(s.E)), w, h))
        s.plate(say, s.spp)
        a = engine.Args()
        ns, nv, v, n, bi, bw, vr, t, cap, cr, I = s.rig.arrays()
        s.ns, s.nv = ns, nv
        s.d.g_rig(s.G, ns, nv, a(v), a(n), a(bi, np.int32), a(bw), a(vr), len(t), a(t, np.int32), len(cap), a(cap, np.int32), a(cr), a(I, np.int32))
        s.outs = [np.zeros((h, w, 4), np.uint8) for _ in range(3)]
        s.t, s.wait, s.frame_ms = None, 0, 20.
        if s.first0 is not None:
            s.first = s.first0

    def plate(s, say, spp):
        """how the empty stadium passes on light (native/relight.h): the heavy part, done once and kept on disk or fetched ready-made (cloud/)"""
        here = os.path.dirname(os.path.abspath(__file__))
        h = int(np.ceil(s.h * PLATE['ty'] / np.tan(np.radians(FOV / 2)) / 2)) * 2            # one picture element of the plate for one on the screen
        h = max(748, min(1664, h))
        s.pw, s.ph = int(h * PLATE['aspect'] / 2) * 2, h
        src = b''.join(open(os.path.join(here, n), 'rb').read() for n in ('arena.py', 'native/shade.h', 'native/film.h', 'native/bvh.h'))
        g = open(os.path.join(here, 'native/relight.h'), 'rb').read()
        key = hashlib.md5(src + g[g.index(b'constexpr int SS'):g.index(b'// ---', g.index(b'void measure('))] + repr((EYE.tolist(), sorted(PLATE.items()), s.pw, s.ph)).encode()).hexdigest()[:10]
        fn = f'build/light_{key}_{spp}.bin'
        have = sorted(glob.glob(f'build/light_{key}_*.bin'), key=lambda f: -int(f[:-4].rsplit('_', 1)[1]))
        if not have or have[0] < fn and int(have[0][:-4].rsplit('_', 1)[1]) < BEST:
            have = fetch(key, say) + have                          # somebody else may have done the heavy work already
        r = engine.Renderer.__new__(engine.Renderer)
        r.d, r.p = s.d, s.E
        from world import World
        dry = World(wind=0, precip=0)
        a = engine.Args()
        s.d.e_frame(s.E, a(S.MAT_TABLE), len(S.MAT_TABLE), a(S.lights(w=dry, measure=True)), 7, a(s.cam(dry, True)), a(np.zeros(16)), 4, a(S.quat_rows((1, 0, 0, 0))))
        o = S.Soup()
        S.stadium(o)
        r.geo(0, o.pack())                                # stays: stands and trees shade the players
        if not any(s.d.g_load(s.G, f.encode()) for f in have if int(f[:-4].rsplit('_', 1)[1]) >= spp):
            say('MEASURING THE LIGHT OF THE COURT - ONLY THE FIRST TIME')
            n = s.ph // 2
            for y in range(0, n, 32):
                s.d.g_measure(s.G, spp, S.MATS['netcord'], y, min(n, y + 32))
                say(f'MEASURING THE LIGHT OF THE COURT  {100 * min(n, y + 32) // n}%')
            s.d.g_measured(s.G, spp, S.MATS['netcord'])
            os.makedirs('build', exist_ok=True)
            tmp = f'{fn}.{os.getpid()}'
            s.d.g_save(s.G, tmp.encode())
            os.replace(tmp, fn)
        s.sig, s.expo, s.relit = None, 1., ThreadPoolExecutor(1)
        s.job = None
        s.light(W, wait=True)

    def cam(s, w, raw=False):
        return S.camera(EYE, PLATE['at'], 2 * np.degrees(np.arctan(PLATE['ty'])), focus=PLATE['focus'], lens=LENS, w=s.pw, h=s.ph, world=w, raw=raw)

    def light(s, w, wait=False):
        """follow the world: when sun, sky, water, snow or lamps have changed enough to be seen, light the stadium anew in the background"""
        if s.job is not None:
            if not s.job.done():
                return
            s.expo = s.job.result()
            s.job = None
        damp, lvl = w.wet
        sig = np.array([*(w.sun * 60), w.cover * 25, np.log(w.aer) * 12, w.rain ** .5 * 2, w.snowfall ** .5 * 4, damp * 12, lvl * 40 * damp, 14 * w.snow_mm / (w.snow_mm + 4), w.d['dust'] / 6, 50. * w.on, w.year * 8, np.log(w.fog) * 5, w.ice * 5,
                        w.air * 20, 8 * s.d.sky_shade(C.c_float(w.drift)) if not wait and w.elev > 0 else 8.])
        if s.sig is not None and not wait and np.abs(sig - s.sig).max() < 1:
            return
        if wait:
            s.sig = None
        first, s.sig = s.sig is None, sig
        a = engine.Args()
        at, cam, li, on = w.atmos(), s.cam(w), S.lights(w=w), float(w.on)

        def go():
            s.d.e_mine(0 if wait else -4)
            q = engine.Args()
            o = np.zeros(7, F)
            s.d.sky_make(q(at), 1024, 256, o.ctypes.data_as(C.c_void_p))
            return s.d.g_relight(s.G, C.c_void_p(s.d.e_scene(s.E)), q(cam), q(li), 7, C.c_float(on), C.c_float(KEY), C.c_float(1. if first else .6), 0 if wait else 4)
        s.lit = getattr(s, 'lit', 0) + 1
        if wait:
            s.expo = go()
            s.sig[-1] = 8 * s.d.sky_shade(C.c_float(w.drift)) if w.elev > 0 else 8.
        else:
            s.job = s.relit.submit(go)

    def rest_pose(s):
        """the ray tree is built once around the upright rest pose and only stretched afterwards"""
        x = np.stack([a.x0 * (MIR if a.left else 1) + [3. * i, 0, 0] for i, a in enumerate(s.av)])
        s.first = s.first0 = s.pose(x, np.array([0, 1.5, 30.]), 0.)
        s.t = None

    def pose(s, x, look, t, life=None):
        """advance clothes and hair to time t and hand all vertex positions to the engine's next picture (returned, not yet applied)"""
        M = np.zeros((2 * NBX, 3, 4), F)
        raw, rn = [], []
        s.cut = False
        dt = 0 if s.t is None else t - s.t
        for p in (0, 1):
            av, wd, X, lk = s.av[p], s.wd[p], np.asarray(x[p], float), look
            r0 = len(raw)
            if av.left:
                X, lk = X * MIR, look * MIR
            jump = s.t is not None and (np.abs(np.asarray(x[p]) - s.X[p]).max() > 1.2 or np.linalg.norm(np.asarray(x[p])[0] - s.X[p][0]) > max(.12, 11 * dt))
            prev = getattr(wd, 'axes', None) if s.t is not None and 0 <= dt < .5 and not jump else None
            A, tr, R, T = av.bones(X, lk, prev, dt)
            wd.axes = R
            o, k = p * NBX, av.pl.k
            M[o:o + NB, :, :3], M[o:o + NB, :, 3] = A, tr
            H, c0 = R[B_HEAD], T[B_HEAD]
            r, q = racket_frame(X)
            for b, m, z in ((HEAD, H, c0), (FOL, R[B_FOL], T[B_FOL]), (FOR, R[B_FOR], T[B_FOR]), (HAL, R[B_HAL], T[B_HAL]), (FAL, R[B_FAL], T[B_HAL]), (RK, r, q)):
                M[o + b, :, :3], M[o + b, :, 3] = m, z
            for j in (0, 1):
                m = R[B_BL + j]
                M[o + TOEL + j, :, :3], M[o + TOEL + j, :, 3] = m, T[B_BL + j] - m @ [0, 0, av.pl.foot]
            g = nz(H.T @ (lk - c0))                       # eyes follow the ball
            g = nz(np.array([np.clip(g[0], -.4, .4), np.clip(g[1], -.30, .22), 1.]))
            xx = nz(cross([0, 1., 0], g))
            E = np.stack([xx, cross(g, xx), g], -1)
            for b, sg in ((EL, 1), (ER, -1)):
                M[o + b, :, :3], M[o + b, :, 3] = k * H @ E, k * H @ (EYE_C * [sg, 1, 1]) + c0
            for w, e, h in ((10, 8, r @ np.array([-.031, -.006, -.006]) + q),):
                d = nz(X[w] - X[e])
                a, b = X[w] - d * .035, X[w] + d * .012
                c = a * (1 - U13) ** 3 + 3 * (a * .55 + b * .45) * U13 * (1 - U13) ** 2 + 3 * b * U13 * U13 * (1 - U13) + h * U13 ** 3
                rr = np.interp(U13[:, 0], (0, .3, .55, .8, 1), (.0215, .0225, .0235, .0225, .0190)) * (1.03 if p == 0 else .84)
                v, n = sweep(c, rr, rr)
                raw.append(v), rn.append(n)
            for w, e in (((9, 7), (10, 8)) if p == 0 else ((10, 8),)):
                a, b = X[w] + (X[e] - X[w]) * .05, X[w] + (X[e] - X[w]) * (.32 if p == 0 else .27)
                rr = (.0300 + .0055 * np.sin(np.pi * np.clip(UB[:, 0] * .86 + .07, 0, 1)) ** .5 + .0030 * UB[:, 0]) * (1 if p == 0 else .88)
                v, n = sweep(a + (b - a) * UB, rr, rr * .90)
                raw.append(v), rn.append(n)
            if s.head[p] is None or (s.wait + p) % (2 if s.q > 1 else 4) == 1:            # faces every other picture
                s.head[p] = (av.face.move(av.head[0][av.face.i], life[p] if life is not None else CALM, g[:2]) * k).astype(F)
            s.cut |= jump
            if s.t is None or not 0 <= dt < .5 or jump:
                wd.reset(np.asarray(x[p], float), look)
                for _ in range(40):
                    wd.step(X, lk, 1 / 240, 1, bones=(A, tr, R, T))
            elif dt > 0:
                n = max(3, min(4 if s.q < 2 else 12, int(np.ceil(dt * 130))))      # a slow computer must not get more work the slower it is
                u = np.array(W.blow(x[p][3][0], 1.2, x[p][3][2], t))
                wd.step(X, lk, dt, n, wind=u * MIR if av.left else u, bones=(A, tr, R, T))
            cx, cn, tail = wd.get()
            for nm in av.gar:
                raw.append(cx[nm]), rn.append(cn[nm])
            if av.collar is not None:
                v, n = av.skin(av.collar[0], av.cw, A, tr, av.collar[2])
                raw.append(v), rn.append(n)
            v = av.bv + av.bn * (av.mus @ activation(X).astype(F) - av.tuck)[:, None]
            s.rest[p] = v.astype(F)
            if not av.fem:
                s.hair = av.sway(tail)[0] * k
            else:
                raw.append(tail.reshape(-1, 3)), rn.append(np.zeros((tail.shape[0] * tail.shape[1], 3), F))
            if av.left:                                    # back out of the mirror
                M[o:o + NBX, 0] *= -1
                for q in range(r0, len(raw)):
                    raw[q], rn[q] = raw[q] * MIR, rn[q] * MIR
        if s.t is None or t - s.wetted > .25 or t < s.wetted:          # one player's sweat every quarter of a second
            q = s.turn = 1 - s.turn
            s.sweat[q].step(.5, x[q], look)
            s.wetted = t
            s.wd[q].soak(s.sweat[q])
        s.X, s.t = np.array(x, float), t
        return M, np.concatenate(raw).astype(F), np.concatenate(rn).astype(F), s.cut

    def traces(s, ball):
        """shoes and ball leave marks: deep ones in snow, which new snow fills again; faint scuffs on a dry court; none on a wet one"""
        snow = min(1., W.snow_mm / 3)
        dry = W.wet[0] < .3
        q = []
        if snow > .05 or dry:
            for p in (0, 1):
                for j in (15, 16):                                     # heel to toe
                    a, b = s.X[p][j - 2], s.X[p][j]
                    if min(a[1], b[1]) < (.075 if snow > .05 else .040) and (snow > .05 or np.linalg.norm(b - s.was[p][j - 15]) > .05):
                        d = b - a
                        q.append([(a[0] + b[0]) / 2, (a[2] + b[2]) / 2, .155, .052, np.arctan2(d[2], d[0]), snow if snow > .05 else .16])
                    s.was[p][j - 15] = b
            if ball[1] < B.R * 1.6:
                q.append([ball[0], ball[2], .035, .035, 0, snow if snow > .05 else .30])
        s.faded += 1
        fade = s.faded % 30 == 0
        if q or fade:
            keep = 1. if not fade else .5 if not dry and snow <= .05 else max(.6, 1 - .012 * (1 + 4 * W.snowfall))
            s.dq.g_trace(s.G, len(q), engine.Args()(np.array(q or [[0] * 6], F)), C.c_float(keep), C.c_float(snow))

    def draw(s, posed, net, ball0, ball1, quat, at):
        a = engine.Args()
        at = [PAN * np.tanh(at[0] / PAN), AIM[1], AIM[2]]
        t = time.perf_counter()
        if s.first is not None:
            s.dq.g_pose(s.G, *map(a, s.first[:3]), 1)
            s.first = None
        for p in (0, 1):
            s.dq.g_rest(s.G, s.rig.at['skin', p], len(s.rest[p]), a(s.rest[p]))
            q = s.rig.v[s.rig.nf[p]].copy()
            q[s.av[p].face.i] = s.head[p]
            s.dq.g_rest(s.G, s.rig.at['face', p], len(q), a(q))
        s.dq.g_rest(s.G, s.rig.at['hair', 0], len(s.hair), a(s.hair))
        q = s.sweat[s.turn]
        for n, w in (('skin', q.h / (HOLD * 1.5)), ('face', q.hf / (HOLD * 1.5)), *((n, g / FULL) for n, g in q.g.items())):
            if n in q.av.sweat_index:
                w = w[q.av.sweat_index[n]]
            s.dq.g_wet(s.G, s.rig.at[n, s.turn], len(w), a(np.clip(w, 0, 1.25)))
        for _ in range(1 + posed[3]):                          # a new point begins elsewhere: that is a cut, not a movement
            s.dq.g_pose(s.G, *map(a, posed[:3]), 0)
        if np.linalg.norm(np.subtract(ball1, ball0)) > 3:
            ball0 = ball1
        s.outs = s.outs[1:] + s.outs[:1]                       # the last picture may still be on its way to the window
        out = s.outs[0]
        ms = s.ms.ctypes.data_as(C.c_void_p)
        u = W.blow(0., 4., -8., s.t or 0.)
        now = time.perf_counter()
        s.traces(ball1)
        s.dq.g_air(s.G, a([W.rain, W.snowfall, *u, min(.1, now - s.seen), max(0., W.ground - W.d['temp']) * (W.wet[0] < .3), np.hypot(u[0], u[2]), W.wet[0], max(1 / 400, min(1 / 60, s.expo * .004))]))
        s.seen = now
        s.d.g_draw(s.G, a(at), a([np.tan(np.radians(FOV / 2)), FOCUS, LENS]), a([*(.5 * (ball0 + ball1)), *ball1, B.R * 1.2]), a(S.quat_rows(quat)), a(net), a(NH), C.c_float(B.POST_X), int(s.q),
                   out.ctypes.data_as(C.c_void_p), ms)
        s.frame_ms += .1 * ((time.perf_counter() - t) * 1000 - s.frame_ms)
        s.wait += 1
        if s.wait > 12:                                        # hold the frame rate: fewer or more samples on what moves
            d = (s.frame_ms < (19 if s.q == 1 else 16)) - (s.frame_ms > (25 if s.q == 2 else 22))
            if d and 1 <= s.q + d <= 4:                        # 4 at most: heat spent early is missing two minutes later
                s.q, s.wait = s.q + d, 0
        return out
