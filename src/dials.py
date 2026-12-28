"""The control panel of the world: knobs and buttons drawn by hand, turned with the mouse while the match goes on (TAB opens it)."""
import ctypes as C
import math
import numpy as np
import engine
from text import write
from world import BALLS, DIALS, LAMPS, PRESETS, RACKETS

NAME = dict(hour='TIME', day='DAY OF YEAR', latitude='LATITUDE', heading='COURT FACES', cloud='CLOUDS', precip='RAIN, SNOW', temp='WARMTH', humidity='HUMIDITY', altitude='ALTITUDE', wind='WIND',
            winddir='BLOWS TO', gust='GUSTS', dust='DUST', lamps='LAMPS', ball='BALL', racket='RACKET', tension='STRINGS', speed='WEATHER PACE', clock='CLOCK PACE')
MONTH = 'JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split()
X0, Y0, PW, PH = 640, 20, 624, 602                            # the panel, in units of a 1280x720 picture
CW, CH = 122, 96                                              # one knob with its texts
SIZES = ('AUTO', '720', '1080', '1440')
GOLD, WHITE, GREY = (255, 214, 90), (240, 244, 250), (150, 165, 185)
EXTRA = ('volume', '%', 0., 100., 5., 80.)
ALL = DIALS + [EXTRA]
WIDE = ('speed', 'clock', 'altitude')                         # ranges so wide that the knob is finer at the low end


def shown(n, v):
    if n == 'hour':
        return f'{int(v)}:{int(v % 1 * 60):02d}'
    if n == 'day':
        m = min(11, int((v - 1) / 30.44))
        return f'{int(v - m * 30.44) or 1} {MONTH[m]}'
    if n in ('heading', 'winddir'):
        return ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')[int((v + 22.5) / 45) % 8] + f' {int(v)}'
    if n == 'latitude':
        return f'{abs(int(v))} {"N" if v >= 0 else "S"}'
    if n in ('lamps', 'ball', 'racket'):
        q = dict(lamps=LAMPS, ball=[b[0] for b in BALLS], racket=[r[0] for r in RACKETS])[n]
        return q[int(v + .5)]
    unit = {d[0]: d[1] for d in ALL}[n]
    return (f'{v:.1f}' if n in ('wind',) else f'{v:.0f}') + (' ' + unit.upper() if unit else '')


def turn(n, lo, hi, v):
    u = (v - lo) / (hi - lo)
    return max(0., u) ** .5 if n in WIDE else u


class Dials:
    def __init__(s):
        s.open, s.key, s.grab, s.hot = False, None, None, None
        s.size, s.volume = 0, 80.
        s.cell = {}
        s.knob = {d[0]: (14 + CW * (i % 5) + CW / 2 - 7, 128 + CH * (i // 5)) for i, d in enumerate(ALL)}
        s.btn = [(n, 14 + 150 * (i % 4), 14 + 34 * (i // 4), 144, 28) for i, n in enumerate(PRESETS)]
        s.btn += [('SIZE ' + n, 14 + 150 * i, 560, 144, 28) for i, n in enumerate(SIZES)]
        s.said = ''

    def values(s, W):
        return dict(W.d, volume=s.volume)

    # ---------------------------------------------------------------- mouse; returns what to do: ('set', {..}), ('preset', name), ('size', i) or None
    def at(s, x, y):
        x, y = x - X0, y - Y0
        for n, bx, by, w, h in s.btn:
            if bx <= x < bx + w and by <= y < by + h:
                return 'button', n
        for n, (cx, cy) in s.knob.items():
            if abs(x - cx) < CW / 2 and -20 < y - cy + 24 < CH - 18:
                return 'knob', n
        return None

    def press(s, x, y, W):
        q = s.at(x, y)
        if not s.open or q is None:
            return None
        if q[0] == 'button':
            if q[1].startswith('SIZE '):
                s.size = SIZES.index(q[1][5:])
                return 'size', s.size
            s.said = q[1]
            return 'preset', q[1]
        d = next(d for d in ALL if d[0] == q[1])
        s.grab = d, x, y, turn(d[0], d[2], d[3], s.values(W)[d[0]])
        return None

    def move(s, x, y):
        s.hot = s.at(x, y) if s.open else None
        if s.grab is None:
            return None
        d, gx, gy, u = s.grab
        return s.to(d, u + ((x - gx) + (gy - y)) / 180.)

    def wheel(s, x, y, k, W):
        q = s.at(x, y)
        if not s.open or q is None or q[0] != 'knob':
            return None
        d = next(d for d in ALL if d[0] == q[1])
        v = s.values(W)[d[0]]
        st = max(d[4], .06 * v if d[0] in WIDE else 0)
        return s.put(d, v + k * st)

    def release(s):
        s.grab = None

    def to(s, d, u):
        n, _, lo, hi, _, _ = d
        if n in ('heading', 'winddir', 'hour'):
            u %= 1.
        u = min(1., max(0., u))
        return s.put(d, lo + (hi - lo) * (u * u if n in WIDE else u))

    def put(s, d, v):
        n, _, lo, hi, st, _ = d
        if n in ('heading', 'winddir'):
            v %= 360
        if n == 'hour':
            v %= 24
        v = min(hi, max(lo, round(v / st) * st))
        if n == 'volume':
            s.volume = v
            return None
        s.said = ''
        return 'set', {n: v}

    # ---------------------------------------------------------------- picture
    def draw(s, img, W):
        if not s.open:
            return
        u = img.shape[0] / 720
        L = s.paint(u, W)
        engine.dll().e_blend(img.ctypes.data_as(C.c_void_p), img.shape[1], img.shape[0], L.ctypes.data_as(C.c_void_p), L.shape[1], L.shape[0], int(X0 * u), int(Y0 * u))

    def paint(s, u, W):
        v = s.values(W)
        if s.key != u:
            s.key, s.cell = u, {}
            s.L = np.zeros((int(PH * u), int(PW * u), 4), np.float32)
            s.out = np.zeros(s.L.shape, np.uint8)
            h, w = s.L.shape[:2]
            y, x = np.mgrid[:h, :w] + .5
            r = 14 * u
            q = np.hypot(np.maximum(np.abs(x - w / 2) - w / 2 + r, 0), np.maximum(np.abs(y - h / 2) - h / 2 + r, 0)) - r
            s.L[..., :3] = (30, 20, 13)
            s.L[..., 3] = np.clip(.5 - q, 0, 1) * .80
            s.back = s.L.copy()
            s.flush(u, 0, 0, PW, PH)
        for d in ALL:
            n = d[0]
            t = shown(n, v[n]), round(turn(n, d[2], d[3], v[n]) * 270), s.hot == ('knob', n) or bool(s.grab and s.grab[0][0] == n)
            if s.cell.get(n) != t:
                s.cell[n] = t
                s.dial(u, n, *s.knob[n], turn(n, d[2], d[3], v[n]), *t[::2])
        for n, x, y, w, h in s.btn:
            on = n == s.said or n == 'SIZE ' + SIZES[s.size]
            t = on, s.hot == ('button', n)
            if s.cell.get(n) != t:
                s.cell[n] = t
                s.button(u, n, x, y, w, h, *t)
        damp, _ = W.wet
        t = (f'SUN {W.elev:.0f} DEG   COURT {W.ground:.0f} C   AIR {W.rho:.2f} KG/M3   {"WET" if damp > .3 else "DRY"}' + (f'   SNOW {W.snow_mm:.0f} MM' if W.snow_mm > .5 else f'   WATER {W.water:.1f} MM'),
             f'BALL RISES TO {100 * W.ground_e(-7.06) ** 2 * 2.54:.0f} CM FROM 254   SOUND {W.c:.0f} M/S   SIGHT {min(99, 3.9 / W.fog / 1000):.0f} KM')
        if s.cell.get('law') != t:
            s.cell['law'] = t
            s.clear(u, 10, 512, PW - 20, 40)
            for i, q in enumerate(t):
                write(s.L, PW / 2, 516 + 18 * i, q, 1.45, GREY, .5, u, False)
            s.flush(u, 10, 512, PW - 20, 40)
        return s.out

    def box(s, u, x, y, w, h):
        return slice(max(0, int(y * u)), int((y + h) * u)), slice(max(0, int(x * u)), int((x + w) * u))

    def clear(s, u, *b):
        b = s.box(u, *b)
        s.L[b] = s.back[b]

    def flush(s, u, *b):
        b = s.box(u, *b)
        q = s.L[b]
        s.out[b] = np.concatenate([q[..., :3], q[..., 3:] * 255], -1).clip(0, 255).astype(np.uint8)

    def over(s, q, a, c):
        a = np.clip(a, 0, 1)[..., None]
        q[..., :3] = q[..., :3] * (1 - a) + np.array(c[::-1], np.float32) * a
        q[..., 3:] = np.maximum(q[..., 3:], a)

    def dial(s, u, n, cx, cy, t, text, hot):
        b = cx - CW / 2, cy - 42, CW, CH - 2
        s.clear(u, *b)
        sl = s.box(u, *b)
        q = s.L[sl]
        y, x = np.mgrid[sl[0].start:sl[0].start + q.shape[0], sl[1].start:sl[1].start + q.shape[1]] + .5
        x, y = x / u - cx, y / u - cy
        r, a = np.hypot(x, y), np.arctan2(x, -y)
        aa = lambda d: d * u + .5
        R = 21.
        ring = n in ('heading', 'winddir', 'hour')
        A = lambda t: (2 * math.pi * t if ring else math.radians(-135 + 270 * t))
        s.over(q, aa(1.7 - np.abs(r - R - 5)) * ((np.abs(a) < math.radians(135)) | ring), (70, 80, 98))
        w = (a % (2 * math.pi) < A(t)) if ring else (a > math.radians(-135)) & (a < A(t))
        s.over(q, aa(1.7 - np.abs(r - R - 5)) * w, GOLD)
        s.over(q, aa(R - r), (62, 70, 86) if not hot else (88, 98, 118))
        s.over(q, aa(R - 1.2 - r) * np.clip(.5 - y / 60 - x / 90, 0, 1) * .55, (128, 142, 165))                    # brushed metal lit from the upper left
        dx, dy = math.sin(A(t)), -math.cos(A(t))
        k = np.clip(x * dx + y * dy, 9, R - 3.5)
        s.over(q, aa(1.6 - np.hypot(x - dx * k, y - dy * k)), WHITE)
        write(s.L, cx, cy - 41, NAME.get(n, n), 1.25, GREY, .5, u, False)
        write(s.L, cx, cy + 34, text, 1.6, WHITE if not hot else GOLD, .5, u, False)
        s.flush(u, *b)

    def button(s, u, n, bx, by, w, h, on, hot):
        s.clear(u, bx, by, w, h)
        sl = s.box(u, bx, by, w, h)
        q = s.L[sl]
        y, x = np.mgrid[sl[0].start:sl[0].start + q.shape[0], sl[1].start:sl[1].start + q.shape[1]] + .5
        x, y = np.abs(x / u - bx - w / 2) - w / 2 + 7, np.abs(y / u - by - h / 2) - h / 2 + 7
        d = 6.5 - np.hypot(np.maximum(x, 0), np.maximum(y, 0))
        s.over(q, d * u, (150, 112, 30) if on else (78, 88, 108) if hot else (52, 60, 76))
        write(s.L, bx + w / 2, by + h / 2 - 6, n, 1.6, WHITE, .5, u, False)
        s.flush(u, bx, by, w, h)
