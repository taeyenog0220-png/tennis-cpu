"""Playable 1-vs-1 match.  python src/game.py [--ai | --two | --demo] [--games 2] [--quality quick|full|none]

The physics runs in its own process at 600 Hz (the very same code that makes the film), the sound in another (sound.py). This one poses the players, simulates
their clothes, ray-traces the picture on the CPU (native/game.h) and hands the finished pixels to the window (GDI blit).
When the match is over the recorded physics is handed to highlight.py, which renders the reel of that match.

  player 1 : W A S D move, F drive (topspin), G flat, V slice, B lob
  TAB : dials of the world (sun, clouds, rain, warmth, wind, lamps, ball, racket ...), turned with the mouse while the match goes on
  P : photo mode (time stops; arrows and W S move the camera, Enter saves a picture in photos/)
  player 2 : arrow keys move, 1/2/3/4 (number row or numeric pad) or  ,  .  /  M  = drive, flat, slice, lob
Hold a stroke key as the ball comes: the player steps in and swings. The direction held at that moment aims the shot.
"""
import argparse
import collections
import ctypes
import glob
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from world import W as world

F = np.float32
NS = 2 * 21 * 3 + 7 + 8 + 24 + 97 * 9 * 3 + 6        # poses, ball + spin, (score, t, server, message, winner, points), breath and faces, net displacement
W, H = 1280, 720                                 # units of everything written on the picture
SIZES = (720, 1080, 1440)
LENGTHS = ((5, 0, 'FIRST TO 5 POINTS'), (0, 1, 'ONE GAME'), (0, 2, 'FIRST TO 2 GAMES'), (0, 4, 'FIRST TO 4 GAMES'), (0, 6, 'FIRST TO 6 GAMES'))
WHY = ('', 'serve', 'fault', 'out', 'net', 'ace', 'winner', 'double fault')
REEL = 'highlight_game.mp4'


def simulate(st, seq, inp, quit_, seed, target, two, path, speed=1., tmax=1e9, hold=None, games=0, vec=None, cmd=None, ears=None, hear=None, heard=None):
    """fixed-step physics locked to the wall clock"""
    from match import Match
    from world import PRESETS, W as world
    world.load(vec[:])
    import engine
    engine.awake()
    k = ctypes.windll.kernel32                      # the physics must never wait for the picture
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x80)
    keys = [dict(move=(0, 0)), dict(move=(0, 0)) if two else None]
    if not two and two is not None and inp is None:
        keys = [None, None]
    m = Match(seed, target, humans=tuple(keys), games=games)
    out = np.frombuffer(st, F)
    t0 = time.perf_counter()
    kinds = (None, None, 'flat', 'slice', 'lob')
    behind, sent = 0., heard.value
    while not m.done and not quit_.value and m.t < tmax:
        while not cmd.empty():                           # somebody turns a dial: from now on other laws hold
            c, a = cmd.get()
            if c == 'set':
                world.set(**a)
            else:
                world.set(**dict(dict(gust=35, lamps=0), **PRESETS[a])).balance(.5)
        if hold is not None and hold.value:              # photo mode: time stands still
            t1 = time.perf_counter()
            while hold.value and not quit_.value:
                time.sleep(.01)
            t0 += time.perf_counter() - t1
        if inp is not None:
            for i in (0, 1):
                if keys[i] is not None:
                    a = inp[4 * i:4 * i + 4]
                    n = max(1., float(np.hypot(a[0], a[1])))
                    keys[i].update(move=(a[0] / n, a[1] / n), dirx=a[0], hit=a[2] > 0, kind=kinds[int(a[2])])
        for _ in range(6):
            m.step()
        for e in m.heard:
            if hear.value and sent - heard.value < 30:              # a full queue would stop the physics: what cannot be played in time is not sent
                ears.put(e)
                sent += 1
        m.heard.clear()
        vec[:] = world.vector()
        seq.value += 1
        out[:126] = np.stack([p.x for p in m.P]).ravel()
        out[126:133] = np.concatenate([m.bp, m.bq])
        why = 0
        if m.phase == 'over':
            pt = next(q for q in reversed(m.events) if q['kind'] == 'point')
            why = WHY.index(pt['why'])
        elif m.phase == 'refault':
            why = 2
        elif m.phase == 'serve' and m.stage == 0 and m.humans[m.server] is not None:
            why = 1
        out[133:141] = m.score[0], m.score[1], m.t, m.server, why, getattr(m, 'winner', 0), *(m.pts if games else (-1, -1))
        out[141:165] = np.concatenate([q.out for q in m.life])
        out[165:2784] = (m.net.x - m.net.rest).ravel()
        out[2784:2790] = np.concatenate([p.look if p.look is not None else m.bp for p in m.P])
        seq.value += 1
        lag = (time.perf_counter() - t0) * speed - m.t
        if lag < 0:
            time.sleep(-lag / speed)
        elif lag > .1:                             # slow computer: slow motion instead of skipping physics
            t0 += (lag - .1) / speed
            behind += lag - .1
    if path and not quit_.value:
        m.save(path)
    print(f'match over {m.score}, {m.t:.0f}s, slowed by {behind:.1f}s', flush=True)


class View:
    """the live picture; the next instant is posed on a second thread while this one is being drawn"""
    def __init__(s, w, h, say):
        from stage import Stage, urgent
        s.g = Stage(w, h, say)
        s.th = ThreadPoolExecutor(1, initializer=urgent)
        s.busy = collections.deque()
        s.ball = None
        s.t = np.zeros(2)                               # seconds spent waiting for the pose, reading input

    def pose(s, x, b, net, t, at, tag=None, life=None, look=None):
        x, b, net = np.array(x, float), np.array(b, float), np.array(net, float).reshape(97, 9, 3)
        s.busy.append((s.th.submit(s.g.pose, x, b[:3] if look is None else np.array(look, float).reshape(2, 3), t, life), b, net, at, tag))

    def draw(s, meanwhile=None):
        f, b, net, at, tag = s.busy.popleft()
        t = time.perf_counter()
        posed = f.result()
        t1 = time.perf_counter()
        if meanwhile:
            meanwhile()
        s.t += (t1 - t, time.perf_counter() - t1)
        s.g.light(world)
        o = b[:3] if s.ball is None or np.abs(s.ball - b[:3]).max() > 3 else s.ball
        s.ball = b[:3]
        return s.g.draw(posed, net, o, b[:3], b[3:], at), tag

    def close(s):
        s.th.shutdown()


class BMI(ctypes.Structure):
    _fields_ = [('size', ctypes.c_uint32), ('w', ctypes.c_int32), ('h', ctypes.c_int32), ('planes', ctypes.c_uint16), ('bpp', ctypes.c_uint16),
                ('comp', ctypes.c_uint32), ('isize', ctypes.c_uint32), ('a', ctypes.c_int32), ('b', ctypes.c_int32), ('c', ctypes.c_uint32), ('d', ctypes.c_uint32)]


def blit(hwnd, img, W, H, fit={}):
    """shows a picture in the window: one to one, or enlarged by our own filter, with black beside it"""
    h, w = img.shape[:2]
    k = min(W / w, H / h)
    if abs(k - 1) < .02:
        k = 1.
    a, b = min(W, int(w * k)), min(H, int(h * k))
    if a < 8 or b < 8:
        return
    if k != 1.:
        import engine
        if fit.get('n') != (a, b):
            fit['n'], fit['a'] = (a, b), np.zeros((b, a, 4), np.uint8)
        p = lambda q: q.ctypes.data_as(ctypes.c_void_p)
        img = np.ascontiguousarray(img)
        engine.dll().e_enlarge(p(img), w, h, p(fit['a']), a, b)
        img = fit['a']
    u, g = ctypes.windll.user32, ctypes.windll.gdi32
    u.GetDC.restype = ctypes.c_void_p
    dc = ctypes.c_void_p(u.GetDC(ctypes.c_void_p(hwnd)))
    h, w = img.shape[:2]
    x, y = (W - a) // 2, (H - b) // 2
    for r in ((0, 0, W, y), (0, y + b, W, H - y - b), (0, y, x, b), (x + a, y, W - x - a, b)):
        if r[2] > 0 and r[3] > 0:
            g.PatBlt(dc, *r, 0x42)
    bi = BMI(40, w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    g.StretchDIBits(dc, x, y, a, b, 0, 0, a, b, img.ctypes.data_as(ctypes.c_void_p), ctypes.byref(bi), 0, 0x00CC0020)
    u.ReleaseDC(ctypes.c_void_p(hwnd), dc)


# keys are read as physical keys, so they work whatever input language is active
VK = dict(tab=0x09, f11=0x7A, up=0x26, down=0x28, left=0x25, right=0x27, esc=0x1B, enter=0x0D, comma=0xBC, period=0xBE, slash=0xBF, **{c: ord(c.upper()) for c in 'abcdefghijklmnopqrstuvwxyz0123456789'},
          **{f'n{i}': 0x60 + i for i in range(10)})
K1 = dict(w=(1, 1), s=(1, -1), a=(0, 1), d=(0, -1)), dict(f=1, g=2, v=3, b=4)
K2 = dict(up=(1, 1), down=(1, -1), left=(0, 1), right=(0, -1)), {'1': 1, '2': 2, '3': 3, '4': 4, 'n1': 1, 'n2': 2, 'n3': 3, 'n4': 4, 'comma': 1, 'period': 2, 'slash': 3, 'm': 4}
RED, WHITE, GOLD, GREY = (255, 96, 84), (255, 255, 255), (255, 214, 90), (190, 200, 215)


def pressed(hwnd):
    """names of the keys held down while our window is in front"""
    u = ctypes.windll.user32
    u.GetForegroundWindow.restype = u.GetAncestor.restype = ctypes.c_void_p
    if u.GetForegroundWindow() != u.GetAncestor(ctypes.c_void_p(hwnd), 2):
        return set()
    return {k for k, v in VK.items() if u.GetAsyncKeyState(v) & 0x8001}              # held now, or tapped since the last look


def call(a, b):
    """how the umpire counts"""
    if a >= 3 and b >= 3:
        return 'AD' if a > b else '40' if a == b else ''
    return ('0', '15', '30', '40')[min(a, 3)]


class Closed(Exception):
    pass


class Game:
    def __init__(s, A):
        import tkinter as tk
        from match import Match
        s.A, s.tk = A, tk
        ctypes.windll.shcore.SetProcessDpiAwareness(1)            # real picture elements, not enlarged ones
        s.root = tk.Tk()
        s.root.title('Tennis')
        s.root.configure(bg='black')
        s.root.geometry(f'{W}x{H}')
        if A.size == 0:
            s.root.state('zoomed')
        s.fr = tk.Frame(s.root, bg='')
        s.fr.pack(fill='both', expand=True)
        s.open = True
        import engine
        s.out = ThreadPoolExecutor(1, initializer=lambda: engine.dll().e_mine(4))       # enlarging the picture must not wait for the drawing threads
        s.root.protocol('WM_DELETE_WINDOW', lambda: setattr(s, 'open', False))
        for n, f in (('<Button-1>', s.down), ('<B1-Motion>', s.drag), ('<Motion>', s.drag), ('<ButtonRelease-1>', lambda e: s.dials.release()), ('<MouseWheel>', s.roll)):
            s.fr.bind(n, f)
        from dials import Dials
        s.dials, s.cmd = Dials(), None
        s.dials.size = 0 if A.size == 0 else 1 + SIZES.index(A.size)
        s.res, s.slow, s.want, s.len = 720, 0, None, next((i for i, q in enumerate(LENGTHS) if q[:2] == ((A.target, 0) if A.target else (0, A.games))), 2)
        ctx = s.ctx = mp.get_context('spawn')
        if A.weather:
            s.act(('preset', A.weather.upper()))
        s.vec, s.vol, s.bye, s.heard, s.ears = ctx.RawArray('d', world.vector()), ctx.RawValue('d', .8), ctx.RawValue('i', 0), ctx.RawValue('l', 0), ctx.SimpleQueue()
        import sound
        s.snd = ctx.Process(target=sound.serve, args=(s.ears, s.vec, s.vol, s.bye, s.heard), daemon=True)
        s.hear = ctx.RawValue('i', 0)
        if not A.mute:
            s.snd.start()
            s.hear.value = 1
        s.tick()
        m = Match(1)
        s.idle = np.stack([p.x for p in m.P]), np.array([0, 1, -12., 1, 0, 0, 0]), np.zeros((97, 9, 3), F)
        s.old = set(VK)
        s.res = s.best()
        s.v = View(s.res * 16 // 9, s.res, s.say)
        s.root.lift()
        s.root.focus_force()

    # ---------------------------------------------------------------- dials
    def spot(s, e):
        """window position -> units of the picture"""
        w, h = s.size
        k = min(w / W, h / H)
        return (e.x - (w - W * k) / 2) / k, (e.y - (h - H * k) / 2) / k

    def down(s, e):
        s.act(s.dials.press(*s.spot(e), world))

    def drag(s, e):
        s.act(s.dials.move(*s.spot(e)))

    def roll(s, e):
        s.act(s.dials.wheel(*s.spot(e), 1 if e.delta > 0 else -1, world))

    def act(s, a):
        """a dial was turned: tell whoever keeps the world"""
        from world import PRESETS
        if hasattr(s, 'vol'):
            s.vol.value = (s.dials.volume / 100) ** 2 * 1.5
        if a is None:
            return
        if a[0] == 'size':
            s.want = s.best()
        elif s.cmd is not None:
            s.cmd.put(a)
        elif a[0] == 'set':
            world.set(**a[1])
        else:
            world.set(**dict(dict(gust=35, lamps=0), **PRESETS[a[1]])).balance(.5)

    def best(s):
        """height of the picture: the one chosen, or the largest up to 1080 that fits the window (1440 heats this computer until it slows down)"""
        if s.dials.size:
            return SIZES[s.dials.size - 1]
        return max([q for q in SIZES[:2] if q <= s.size[1] * 1.02 and q * 16 / 9 <= s.size[0] * 1.02] or [720])

    def fit(s, fps=None):
        """another size of the picture when the window or the button asks for it, or when the computer cannot keep up"""
        if fps is not None and s.dials.size == 0 and s.res > 720:
            s.slow = s.slow + 1 if fps < 29 else 0
            if s.slow >= 5:
                s.want = SIZES[SIZES.index(s.res) - 1]
                print(f'{fps:.0f} pictures a second: the picture goes from {s.res} to {s.want} lines', flush=True)
        if s.want and s.want != s.res:
            while s.v.busy:
                s.v.draw()
            s.res, s.slow = s.want, 0
            s.v.g.resize(s.res * 16 // 9, s.res, s.say)
        s.want = None

    def say(s, text):
        """message while the game gets ready"""
        from text import write
        print(text.lower(), '...', flush=True)
        img = np.zeros((s.res, s.res * 16 // 9, 4), np.uint8)
        write(img, W / 2, H / 2 - 10, text, 3, WHITE, .5)
        for _ in range(3):
            s.tick()
            s.show(img)

    def tick(s):
        s.root.update()
        if not s.open:
            raise Closed
        s.hwnd, s.size = s.fr.winfo_id(), (s.fr.winfo_width(), s.fr.winfo_height())

    def keys(s):
        """held keys and those that went down since the last call"""
        k = pressed(s.fr.winfo_id())
        new, s.old = k - s.old, k
        return k, new

    def show(s, img):
        blit(s.hwnd, img, *s.size)

    def menu(s):
        from text import panel, write
        t0 = s.clk = time.time()
        s.cmd = None

        def feed():
            t = time.time() - t0
            s.v.pose(*s.idle, t, np.array([1.8 * np.sin(t * .15), 0, -2.6]))
        while True:
            s.tick()
            _, new = s.keys()
            if 'tab' in new:
                s.dials.open = not s.dials.open
            if 'f11' in new:
                s.full()
            if 'l' in new:
                s.len = (s.len + 1) % len(LENGTHS)
            s.fit()
            world.step(min(.1, time.time() - s.clk))
            world.derive()
            s.clk = time.time()
            s.vec[:] = world.vector()
            for k, m in (('1', 'ai'), ('n1', 'ai'), ('2', 'two'), ('n2', 'two'), ('3', 'demo'), ('n3', 'demo'), ('esc', None)):
                if k in new:
                    while s.v.busy:
                        s.v.draw()
                    return m
            if not s.v.busy:
                feed()
            img, _ = s.v.draw(feed)
            img = img.copy()
            if s.dials.open:
                write(img, 30, 676, 'TAB  BACK TO THE MENU', 2.2, WHITE)
                s.dials.draw(img, world)
                s.show(img)
                continue
            panel(img, 0, 0, W, H, .45)
            c = W / 2
            write(img, c, 70, 'TENNIS', 12, WHITE, .5)
            for i, q in enumerate(('1  PLAYER VS COMPUTER', '2  TWO PLAYERS', '3  WATCH THE COMPUTER')):
                write(img, c - 260, 214 + 46 * i, q, 4, GOLD)
            y = 386
            for x, q in ((400, 'MOVE'), (580, 'DRIVE'), (730, 'FLAT'), (870, 'SLICE'), (1020, 'LOB')):
                write(img, x, y, q, 3, GREY)
            for i, (q, col) in enumerate(((('PLAYER 1', 'W A S D', 'F', 'G', 'V', 'B'), RED), (('PLAYER 2', 'ARROWS', '1 OR ,', '2 OR .', '3 OR /', '4 OR M'), WHITE))):
                for x, z in zip((160, 400, 580, 730, 870, 1020), q):
                    write(img, x, y + 36 + 36 * i, z, 3, col)
            for i, q in enumerate(('HOLD A SHOT KEY AS THE BALL COMES: YOUR PLAYER STEPS IN AND SWINGS', 'HOLD LEFT OR RIGHT TO AIM    A SHOT KEY ALSO SERVES    P  PHOTO MODE    F11  WHOLE SCREEN',
                                   f'L  LENGTH OF THE MATCH: {LENGTHS[s.len][2]}', 'TAB  DIALS: TIME, SUN, RAIN, SNOW, WIND, WARMTH, LAMPS, BALL, RACKET', 'ESC  QUIT')):
                write(img, c, 506 + 36 * i, q, 2, GOLD if i in (2, 3) else GREY, .5)
            s.show(img)

    def play(s, mode):
        """one match; returns the final score or None when it was stopped"""
        from text import panel, write
        A = s.A
        ctx, s.cmd = s.ctx, s.ctx.SimpleQueue()
        target, games, _ = LENGTHS[s.len]
        s.goal = target or games
        st, seq, inp, quit_, hold = ctx.RawArray('f', NS), ctx.RawValue('l', 0), ctx.RawArray('f', 8), ctx.RawValue('i', 0), ctx.RawValue('i', 0)
        s.hist, s.snap = collections.deque(maxlen=32), False
        seed = A.seed if A.seed is not None else int(time.time()) % 100000
        pr = ctx.Process(target=simulate, args=(st, seq, None if mode == 'demo' else inp, quit_, seed, target, mode == 'two', PATH, 1., A.seconds, hold, games, s.vec, s.cmd, s.ears, s.hear, s.heard))
        pr.start()
        state = np.frombuffer(st, F)
        b = np.array([0, 1, -12.])
        names = {'ai': ('YOU', 'CPU'), 'two': ('P1', 'P2'), 'demo': ('RED', 'WHITE')}[mode]
        sc = np.zeros(8)
        s.stopped = False

        def feed():
            k, new = s.keys()
            s.snap = s.snap or 'p' in new
            if 'tab' in new:
                s.dials.open = not s.dials.open
            if 'f11' in new:
                s.full()
            if 'esc' in new:
                s.stopped = True
            for i, (mv, hit) in enumerate((K1, K2)):
                d = [0, 0]
                for q, (ax, sg) in mv.items():
                    d[ax] += sg * (q in k)
                inp[4 * i:4 * i + 3] = d[0], d[1], max([v for q, v in hit.items() if q in k] or [0])
            for _ in range(50):                                    # consistent snapshot of the shared state
                q = seq.value
                a = state.copy()
                if q == seq.value and q % 2 == 0:
                    break
            x, bb, life = a[:126].reshape(2, 21, 3), a[126:133], a[141:165].reshape(2, 12).astype(float)
            v = s.vec[:]
            if v != s.old_vec:
                s.old_vec = v
                world.load(v)
            b[:] += (bb[:3] - b) * .05                             # the camera operator follows the ball lazily
            if not s.hist or a[135] > s.hist[-1][0]:
                s.hist.append((float(a[135]), x.astype(float), bb.astype(float), a[165:2784].copy(), life, a[2784:2790].reshape(2, 3).astype(float)))
            s.v.pose(x, bb, a[165:2784], float(a[135]), np.array([b[0] * .30, 0, -2.6]), a[133:141], life, a[2784:2790])

        def present(img, sc):
            tennis = sc[6] >= 0
            panel(img, 20, 20, 300 if tennis else 250, 96)
            for i, (nm, col) in enumerate(zip(names, (RED, WHITE))):
                write(img, 50, 32 + 32 * i, nm, 3, col)
                write(img, 220 if tennis else 236, 32 + 32 * i, str(int(sc[i])), 3, WHITE, 1)
                if tennis:
                    write(img, 288, 32 + 32 * i, call(int(sc[6 + i]), int(sc[7 - i])), 3, GOLD, 1)
                if int(sc[3]) == i:
                    write(img, 28, 32 + 32 * i, '>', 3, GOLD)
            why, win = WHY[int(sc[4])], int(sc[5])
            if why == 'serve':
                write(img, W / 2, 130, 'PRESS F TO SERVE' if int(sc[3]) == 0 else 'PLAYER 2: PRESS 1 TO SERVE', 4, GOLD, .5)
            elif why == 'fault':
                write(img, W / 2, 126, 'FAULT', 6, WHITE, .5)
            elif why:
                if max(sc[:2]) >= s.goal:
                    write(img, W / 2, 116, f'{names[win]} WIN{"" if names[win] == "YOU" else "S"} {int(sc[win])}:{int(sc[1 - win])}', 8, GOLD, .5)
                else:
                    write(img, W / 2, 116, why, 7, WHITE, .5)
                    write(img, W / 2, 182, f'{"GAME" if tennis and sc[6] == sc[7] == 0 else "POINT"} {names[win]}', 4, (RED, WHITE)[win], .5)
            if s.dials.open:
                s.dials.draw(img, world)
            else:
                write(img, W - 20, H - 24, 'TAB  DIALS', 1.5, GREY, 1)
            s.show(img)
        t0, n, spent, shown = None, 0, np.zeros(2), None
        s.old_vec, tick, cnt, lit, last = None, None, 0, s.v.g.lit, 0.
        s.dials.open |= A.dials
        s.rates = []
        try:
            while pr.is_alive() and not s.stopped:
                s.tick()
                if s.hear.value and not s.snd.is_alive():
                    s.hear.value = 0
                    while not s.ears.empty():
                        s.ears.get()
                if seq.value == 0:
                    time.sleep(.01)
                    continue
                t0 = t0 or time.time()
                if not s.v.busy:
                    feed()
                t1 = time.perf_counter()
                img, sc = s.v.draw(feed)
                t2 = time.perf_counter()
                if shown:
                    shown.result()
                shown = s.out.submit(present, img, sc)               # text and copy to the window while the next picture is being made
                s.last = img
                n += 1
                cnt += 1
                now = time.perf_counter()
                if tick is None:
                    tick, cnt = now + 1., 0                        # the first second does not count
                elif now - tick > 1.:
                    s.rates.append((cnt / (now - tick), s.v.g.lit - lit, s.v.g.q, s.v.g.frame_ms, s.v.t[0]))
                    lit = s.v.g.lit
                    tick, cnt = now, 0
                    if s.want or len(s.rates) > 2:
                        shown.result()
                        s.fit(s.rates[-1][0])
                        if not s.v.busy:
                            tick = None
                            continue
                if s.snap:
                    hold.value = 1
                    shown.result()
                    t1 = time.time()
                    s.photo()
                    s.snap, hold.value, tick = False, 0, None
                    t0 += time.time() - t1
                    continue
                spent += (t2 - t1, time.perf_counter() - t2)
                nap = 1 / 32.5 - (time.perf_counter() - last)          # steady: a cool computer that races ahead is a hot, slow one a minute later
                if nap > .001:
                    time.sleep(nap)
                last = max(last + 1 / 32.5, time.perf_counter() - .004)
        finally:
            quit_.value = int(s.stopped or not s.open)
            if shown:
                shown.result()
            pr.join(20)
            if t0:
                print(f'{n} pictures, {n / (time.time() - t0):.1f} per second, {s.v.g.q} samples, light computed anew {s.v.g.lit} times', flush=True)
                q = np.sort([v for v, *_ in s.rates[2:]] or [0])
                print(f'  {s.res} lines; seconds below 30 pictures: {int((q < 29.5).sum())} of {len(q)}, slowest second {q[0]:.1f}', flush=True)
                print('  ms per picture: draw %.1f, text and window %.1f, of draw: waiting for the pose %.1f, input %.1f' % (*(spent / n * 1e3), *(s.v.t / n * 1e3)), flush=True)
                print('  second by second:', *(f'{v:.0f}{"*" * k}' for v, k, *_ in s.rates), flush=True)
                print('  samples and ms:', *(f'{q}/{t:.0f}' for _, _, q, t, _ in s.rates), flush=True)
                print('  seconds waited for the pose, summed:', *(f'{r[4]:.1f}' for r in s.rates[::10]), flush=True)
                print('  stages', s.v.g.ms.round(1).tolist(), flush=True)
        s.cmd = None
        while s.v.busy:
            s.v.draw()
        if A.shot:
            from draw import png
            png(A.shot, s.last[..., [2, 1, 0]])
        return None if s.stopped else (int(sc[0]), int(sc[1]))

    def photo(s):
        """time stands still: walk around the players with the camera of the film and take pictures"""
        from photo import Orbit, Studio
        from draw import png
        from text import panel, write

        def wait(fn, text, img):
            f = s.out.submit(fn)
            a = img.copy()
            panel(a, 0, H - 60, W, H, .6)
            write(a, W / 2, H - 42, text, 3, GOLD, .5)
            while not f.done():
                s.tick()
                s.keys()
                s.show(a)
                time.sleep(.03)
            return f.result()

        def ready():
            if not hasattr(s, 'studio'):
                s.studio = Studio(W, H)
            h = [(*q[:3], q[5]) for q in s.hist]
            s.studio.moment(h, s.hist[-1][3].reshape(97, 9, 3), sweat=s.v.g.sweat, life=s.hist[-1][4])
        img = s.last
        wait(ready, 'SETTING UP THE CAMERA', img)
        R = s.res * 16 // 9, s.res
        cam, n, t = Orbit(s.hist[-1][1]), 0, time.time()
        tapped = set()
        while True:
            s.tick()
            k, new = s.keys()
            new, tapped = new | tapped, set()
            if 'p' in new or 'esc' in new:
                return
            if cam.move(k, min(.25, time.time() - t)):
                n = 0
            t = time.time()
            eye, at, fov = cam.get()
            if 'enter' in new:
                s.studio.size(*R)
                rgb = wait(lambda: s.studio.shoot(eye, at, fov, spp=48), 'TAKING THE PICTURE', img)
                os.makedirs('photos', exist_ok=True)
                fn = time.strftime('photos/tennis_%Y%m%d_%H%M%S.png')
                png(fn, rgb)
                img = np.dstack([rgb[..., ::-1], np.full(rgb.shape[:2], 255, np.uint8)]).copy()
                panel(img, 0, H - 60, W, H, .6)
                write(img, W / 2, H - 42, 'SAVED IN THE FOLDER PHOTOS    ANY KEY  GO ON', 3, GOLD, .5)
                s.show(img)
                while not s.keys()[1]:
                    s.tick()
                    time.sleep(.03)
                n, t = 0, time.time()
                continue
            if n < 4:                                                   # quick while the camera moves, finer when it rests
                s.studio.size(*((W // 2, H // 2) if n < 2 else (W, H)))
                f = s.out.submit(s.studio.shoot, eye, at, fov, spp=(3, 8, 6, 16)[n], bounces=3 if n == 0 else 4)
                while not f.done():                                     # no key gets lost meanwhile
                    s.tick()
                    tapped |= s.keys()[1]
                    time.sleep(.01)
                rgb = f.result()
                n += 1
                img = np.dstack([rgb[..., ::-1], np.full(rgb.shape[:2], 255, np.uint8)]).copy()
                panel(img, 0, H - 44, W, H, .55)
                write(img, W / 2, H - 34, 'ARROWS TURN   W S DISTANCE   1 2 PLAYER   ENTER PICTURE   P BACK', 2, GREY, .5)
                s.show(img)
            else:
                time.sleep(.02)

    def film(s):
        """render the reel of the match just played, showing the newest finished frame"""
        from text import panel, write
        os.makedirs('build/game/frames', exist_ok=True)
        for f in glob.glob('build/game/frames/*.npy'):
            os.remove(f)
        print('rendering the highlight reel of this match ->', REEL, flush=True)
        env = dict(os.environ, REEL_WORK='build/game')
        opt = ['--spp', '12', '--bounces', '4'] if s.A.quality == 'quick' else ['--spp', '32']
        pr = subprocess.Popen([sys.executable, os.path.join('src', 'highlight.py'), PATH, REEL, *opt], env=env)
        bg, seen, t1 = s.last.copy(), 0, None
        s.old = set(VK)
        try:
            while pr.poll() is None:
                s.tick()
                _, new = s.keys()
                if 'esc' in new:
                    return False
                fs = sorted(glob.glob('build/game/frames/*.npy'))
                if len(fs) != seen:
                    try:
                        a = np.load(fs[-1])
                        bg = np.dstack([a[..., ::-1], np.full(a.shape[:2], 255, np.uint8)]).copy()
                        seen = len(fs)
                        t1 = t1 or (time.time(), seen)
                    except (OSError, ValueError, EOFError):          # still being written
                        pass
                img = bg.copy()
                panel(img, 0, H - 116, W, H, .7)
                write(img, W / 2, H - 100, 'MAKING YOUR HIGHLIGHT FILM', 4, GOLD, .5)
                u = img.shape[0] / H
                a, b = int((H - 58) * u), int((H - 48) * u)
                img[a:b, int(100 * u):int((W - 100) * u), :3] = 60
                img[a:b, int(100 * u):int((100 + (W - 200) * seen / 600) * u), :3] = (90, 214, 255)
                left = '' if t1 is None or seen < t1[1] + 5 else f'ABOUT {int((time.time() - t1[0]) / (seen - t1[1]) * (600 - seen) / 60) + 1} MIN LEFT    '
                write(img, W / 2, H - 36, f'{seen}/600    {left}ESC  SKIP', 2, GREY, .5)
                s.show(img)
                time.sleep(.1)
            if pr.returncode:
                raise RuntimeError('the highlight film could not be rendered')
            return True
        finally:
            if pr.poll() is None:                                     # skipped or window closed: stop our own renderer and its workers
                subprocess.run(['taskkill', '/PID', str(pr.pid), '/T', '/F'], capture_output=True)

    def full(s):
        """the whole screen, or a window"""
        s.root.attributes('-fullscreen', not s.root.attributes('-fullscreen'))
        s.tick()
        s.want = s.best()

    def run(s):
        A = s.A
        first = 'two' if A.two else 'demo' if A.demo else 'ai' if A.ai else None
        while True:
            mode = first or s.menu()
            if mode is None:
                return
            if s.play(mode) is not None and A.quality != 'none' and s.film():
                os.startfile(os.path.abspath(REEL))
            if first:
                return


PATH = 'build/game/match.npz'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ai', action='store_true', help='skip the menu: play against the computer')
    ap.add_argument('--two', action='store_true', help='skip the menu: two people on one keyboard')
    ap.add_argument('--demo', action='store_true', help='skip the menu: computer against computer')
    ap.add_argument('--target', type=int, default=0, help='play to this many points instead of games')
    ap.add_argument('--games', type=int, default=2)
    ap.add_argument('--weather', default='', help='start with this preset, e.g. RAIN')
    ap.add_argument('--size', type=int, default=0, choices=(0, *SIZES), help='lines of the picture; 0: as large as the window and the computer allow')
    ap.add_argument('--mute', action='store_true')
    ap.add_argument('--dials', action='store_true', help='start with the dials open (testing)')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--quality', default='quick', choices=('quick', 'full', 'none'), help='highlight film: 12 or 32 samples per pixel, or no film')
    ap.add_argument('--seconds', type=float, default=1e9, help='stop early (testing)')
    ap.add_argument('--shot', default='', help='save the last picture as png (testing)')
    A = ap.parse_args(argv)
    sys.setswitchinterval(.002)                        # the drawing thread must not wait 5 ms for its turn
    import engine
    engine.awake()
    os.makedirs('build/game', exist_ok=True)
    print('preparing the court ...', flush=True)
    g = None
    try:
        g = Game(A)
        g.run()
    except Closed:
        pass
    finally:
        if g is not None:
            g.bye.value = 1
            if g.snd.is_alive():
                g.snd.join(3)
            g.v.close()
            g.root.destroy()


if __name__ == '__main__':
    main()
