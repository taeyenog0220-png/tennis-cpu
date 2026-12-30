"""The keys of a match played with keyplay.py, drawn over its pictures: eight key caps that sink and light up while they are held, and the score.
Everything is drawn at the size of the picture from distances to the edges, so it is sharp at any size; the letters come from a font of the computer.

    Overlay(w, h, match, 'src/keys/match7.txt').draw(img, t)        img: (h, w, 3) RGB bytes, changed in place;  t: second of the match
"""
import subprocess
import numpy as np
from keyplay import read

FONT = 'C:/Windows/Fonts/malgunbd.ttf'
GOLD, WHITE, RED = (255, 206, 84), (245, 247, 250), (255, 120, 104)
# key, centre (units of a 1280x720 picture), what it does
KEYS = (('w', 122, 562, '앞'), ('a', 55, 629, '왼쪽'), ('s', 122, 629, '뒤'), ('d', 189, 629, '오른쪽'),
        ('f', 987, 629, '드라이브'), ('g', 1063, 629, '플랫'), ('v', 1139, 629, '슬라이스'), ('b', 1215, 629, '로브'))
CAP, SINK = 60., 5.                                        # width of a cap, how deep it goes
_text = {}


def text(txt, px):
    """coverage 0..1 of a line of text, trimmed; px: height of the font"""
    if (txt, px) not in _text:
        import imageio_ffmpeg
        w, h = int(px * (len(txt) + 2) * 1.1) // 2 * 2, int(px * 2) // 2 * 2
        font = FONT.replace(':', '\\:')
        r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-f', 'lavfi', '-i', f'color=black:s={w}x{h}', '-vf',
                            f"drawtext=fontfile='{font}':text='{txt}':fontcolor=white:fontsize={px}:x=(w-tw)/2:y=(h-th)/2", '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], stdout=subprocess.PIPE, check=True)
        m = np.frombuffer(r.stdout, np.uint8).reshape(h, w).astype(np.float32)
        m = np.clip((m - 16) / 219, 0, 1) if m.max() < 240 else np.clip((m - m.min()) / (255 - m.min()), 0, 1)
        y, x = np.nonzero(m > .02)
        _text[txt, px] = m[y.min():y.max() + 1, x.min():x.max() + 1]
    return _text[txt, px]


def box(x, y, cx, cy, hw, hh, r):
    """signed distance to a rectangle with round corners"""
    a, b = np.abs(x - cx) - hw + r, np.abs(y - cy) - hh + r
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r


class Layer:
    """colour and coverage of a small part of the picture"""
    def __init__(s, x0, y0, x1, y1, u):
        s.x0, s.y0, s.u = int(x0 * u), int(y0 * u), u
        n, m = int(x1 * u) - s.x0, int(y1 * u) - s.y0
        s.c, s.a = np.zeros((m, n, 3), np.float32), np.zeros((m, n), np.float32)
        s.y, s.x = np.mgrid[:m, :n].astype(np.float32)
        s.x, s.y = (s.x + s.x0 + .5) / u, (s.y + s.y0 + .5) / u

    def over(s, color, m):
        """color: one or a picture of them (light, 0..255, not premultiplied)"""
        s.c = s.c * (1 - m[..., None]) + np.asarray(color, np.float32) * m[..., None]
        s.a = s.a * (1 - m) + m

    def shape(s, d, color, a=1., soft=0.):
        s.over(color, np.clip(.5 - d * s.u / (1 + soft * s.u), 0, 1) * a)

    def write(s, txt, cx, cy, size, color, a=1., align=.5):
        m = text(txt, int(round(size * s.u)))
        x, y = int(round(cx * s.u - align * m.shape[1])) - s.x0, int(round(cy * s.u - m.shape[0] / 2)) - s.y0
        f = np.zeros_like(s.a)
        q = f[max(0, y):y + m.shape[0], max(0, x):x + m.shape[1]]
        q[:] = m[max(0, -y):, max(0, -x):][:q.shape[0], :q.shape[1]]
        s.over(color, f * a)

    def onto(s, img):
        q = img[s.y0:s.y0 + s.a.shape[0], s.x0:s.x0 + s.a.shape[1]]
        q[:] = np.clip(q * (1 - s.a[..., None]) + s.c + .5, 0, 255).astype(np.uint8)


def cap(key, cx, cy, what, p, u):
    """one key; p: 0 up .. 1 down"""
    L = Layer(cx - 48, cy - 62, cx + 48, cy + 64, u)
    x, y, w, g = L.x, L.y, CAP / 2, np.array(GOLD, np.float32)
    L.shape(box(x, y, cx, cy + 5, w, w, 10), (0, 0, 0), .55, 9.)                       # shadow on the table
    if p > 0:
        d = np.maximum(box(x, y, cx, cy + 2, w, w, 10), 0)
        L.over(g, .75 * p * np.exp(-(d / 5.) ** 1.3) * np.clip((13.5 - d) / 4, 0, 1))              # it glows
    body = np.array((30, 33, 40), np.float32) * (1 - p) + g * .55 * p
    L.shape(box(x, y, cx, cy + 3, w, w, 9), body)                                      # skirt
    ty = cy - 3 + SINK * p
    t = np.clip((y - ty + w) / (2 * w), 0, 1)[..., None]
    top = (np.array((86, 92, 104), np.float32) * (1 - t) + np.array((54, 58, 68), np.float32) * t) * (1 - p) + (np.array((255, 226, 132), np.float32) * (1 - t) + g * t) * p
    d = box(x, y, cx, ty, w - 4, w - 5, 7)
    L.shape(d, top)
    L.shape(np.abs(d + .7) - .45, (255, 255, 255), .30 + .35 * p)                      # bevel catching the light
    L.write(key.upper(), cx, ty, 30, np.array(WHITE) * (1 - p) + np.array((40, 26, 0)) * p)
    ly = cy - 45 if key == 'w' else cy + 49
    for dx, dy in ((.8, .8), (-.6, .6), (0, 1.2)):
        L.write(what, cx + dx, ly + dy, 15, (0, 0, 0), .6)
    L.write(what, cx, ly, 15, np.array(WHITE) * (1 - p) + g * p)
    return L


class Overlay:
    def __init__(s, w, h, match, keys):
        import highlight
        s.u, s.P, s.T, s.memo = h / 720, read(keys), highlight.Tape(match), {}

    def down(s, k, t):
        """how far the key is down: 50 ms on the way down, 90 ms up"""
        q = max((min(1., (t - a) / .05) if t < b else max(0., min(1., (b - a) / .05) - (t - b) / .09) for a, b, c in s.P if c == k and t >= a), default=0.)
        return round(q * 8) / 8

    def score(s, t):
        from game import call
        n, win, why, since = [0, 0], None, '', 9.
        for e in s.T.ev:
            if e['kind'] == 'point' and e['t'] <= t:
                n[e['winner']] += 1
                win, why, since = e['winner'], e['why'], t - e['t']
        return call(n[0], n[1]), call(n[1], n[0]), win, why, since

    def draw(s, img, t):
        u = s.u
        for k, cx, cy, what in KEYS:
            q = (k, s.down(k, t))
            if q not in s.memo:
                s.memo[q] = cap(k, cx, cy, what, q[1], u)
            s.memo[q].onto(img)
        a, b, win, why, since = s.score(t)
        if (a, b) not in s.memo:
            L = Layer(20, 20, 236, 106, u)
            L.shape(box(L.x, L.y, 128, 62, 104, 38, 10), (12, 18, 30), .80)
            for i, (nm, col, n) in enumerate((('CLAUDE', RED, a), ('컴퓨터', WHITE, b))):
                y = 46 + 32 * i
                L.write(nm, 50, y, 19, col, align=0)
                L.write(n, 218, y, 23, GOLD, align=1)
            L.shape(np.hypot(L.x - 38, L.y - 46) - 3.6, GOLD)                         # who serves
            s.memo[a, b] = L
        s.memo[a, b].onto(img)
        if win is not None and since < 2.2:
            f = round(min(1., since / .15) * 8) / 8
            q = (why, win, f)
            if q not in s.memo:
                L = Layer(440, 84, 840, 204, u)
                L.shape(box(L.x, L.y, 640, 144, 152, 54, 12), (12, 18, 30), .74 * f)       # the trees behind are as yellow as the letters
                for dx, dy in ((1.5, 1.5), (-1, 1), (0, 2.4)):
                    L.write({'ace': 'ACE', 'winner': 'WINNER'}.get(why, why.upper()), 640 + dx, 128 + dy, 52, (0, 0, 0), .45 * f)
                L.write({'ace': 'ACE', 'winner': 'WINNER'}.get(why, why.upper()), 640, 128, 52, WHITE, f)
                L.write(('CLAUDE' if win == 0 else '컴퓨터') + ' 득점', 641, 177, 22, (0, 0, 0), .6 * f)
                L.write(('CLAUDE' if win == 0 else '컴퓨터') + ' 득점', 640, 176, 22, GOLD, f)
                s.memo[q] = L
            s.memo[q].onto(img)
        return img


if __name__ == '__main__':                                 # python src/keyshow.py match keys picture.png seconds out.png
    import sys
    import imageio_ffmpeg
    from draw import png
    m, k, p, t, o = sys.argv[1:]
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-i', p, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE, check=True).stdout
    h = int(np.sqrt(len(r) / 3 * 9 / 16) + .5)
    a = np.frombuffer(r, np.uint8).reshape(h, -1, 3).copy()
    png(o, Overlay(a.shape[1], h, m, k).draw(a, float(t)))
