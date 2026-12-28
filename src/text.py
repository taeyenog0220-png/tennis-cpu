"""Letters for the score, the menu and the dials of the game (the film has no text): a 5x7 dot pattern defined in code whose dots are joined to round
strokes, drawn smoothly at any size. All coordinates are in units of a 1280x720 picture, whatever its real size."""
import numpy as np

G = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:.,/-+!<>%', '''
01110 10001 10001 11111 10001 10001 10001|11110 10001 10001 11110 10001 10001 11110|01110 10001 10000 10000 10000 10001 01110
11110 10001 10001 10001 10001 10001 11110|11111 10000 10000 11110 10000 10000 11111|11111 10000 10000 11110 10000 10000 10000
01110 10001 10000 10111 10001 10001 01111|10001 10001 10001 11111 10001 10001 10001|01110 00100 00100 00100 00100 00100 01110
00111 00010 00010 00010 00010 10010 01100|10001 10010 10100 11000 10100 10010 10001|10000 10000 10000 10000 10000 10000 11111
10001 11011 10101 10101 10001 10001 10001|10001 11001 10101 10011 10001 10001 10001|01110 10001 10001 10001 10001 10001 01110
11110 10001 10001 11110 10000 10000 10000|01110 10001 10001 10001 10101 10010 01101|11110 10001 10001 11110 10100 10010 10001
01111 10000 10000 01110 00001 00001 11110|11111 00100 00100 00100 00100 00100 00100|10001 10001 10001 10001 10001 10001 01110
10001 10001 10001 10001 10001 01010 00100|10001 10001 10001 10101 10101 11011 10001|10001 10001 01010 00100 01010 10001 10001
10001 10001 01010 00100 00100 00100 00100|11111 00001 00010 00100 01000 10000 11111|01110 10001 10011 10101 11001 10001 01110
00100 01100 00100 00100 00100 00100 01110|01110 10001 00001 00110 01000 10000 11111|11110 00001 00001 01110 00001 00001 11110
00010 00110 01010 10010 11111 00010 00010|11111 10000 11110 00001 00001 10001 01110|00110 01000 10000 11110 10001 10001 01110
11111 00001 00010 00100 01000 01000 01000|01110 10001 10001 01110 10001 10001 01110|01110 10001 10001 01111 00001 00010 01100
00000 00100 00000 00000 00000 00100 00000|00000 00000 00000 00000 00000 00000 00100|00000 00000 00000 00000 00100 00100 01000
00001 00010 00010 00100 01000 01000 10000|00000 00000 00000 11111 00000 00000 00000|00000 00100 00100 11111 00100 00100 00000
00100 00100 00100 00100 00100 00000 00100|00010 00100 01000 10000 01000 00100 00010|01000 00100 00010 00001 00010 00100 01000
11001 11010 00010 00100 01000 01011 10011'''.replace('\n', '|').strip('|').split('|')))
G = {k: np.array([[c == '1' for c in r] for r in v.split()]) for k, v in G.items()}
_mask = {}


def strokes(g):
    """joins neighbouring dots of the pattern"""
    p = {(x, y) for y, r in enumerate(g) for x, c in enumerate(r) if c}
    o = []
    for x, y in p:
        n = 0
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            if (x + dx, y + dy) in p and not (dx and dy and ((x + dx, y) in p or (x, y + dy) in p)):
                o.append((x, y, x + dx, y + dy))
                n += 1
        if not n:
            o.append((x, y, x, y))
    return np.array(o, float)


SEG = {k: strokes(g) for k, g in G.items()}


def glyph(c, k, f):
    """one letter, k picture elements per dot, starting the fraction f of an element later"""
    if (c, k, f) not in _glyph:
        y, x = np.mgrid[:int(np.ceil(7 * k)) + 2, :int(np.ceil(5 * k)) + 3]
        px, py = (x + .5 - f) / k - .5, (y + .5) / k - .5
        a, b, e, g = (q[:, None, None] for q in SEG[c].T)
        dx, dy = e - a, g - b
        t = np.clip(((px - a) * dx + (py - b) * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0, 1)
        d = np.hypot(px - a - dx * t, py - b - dy * t).min(0)
        _glyph[c, k, f] = np.clip((.47 - d) * k + .5, 0, 1).astype(np.float32)
    return _glyph[c, k, f]


_glyph = {}


def mask(txt, k):
    """coverage 0..1 of the text, k: picture elements per dot"""
    k = round(k * 8) / 8
    if (txt, k) not in _mask:
        if len(_mask) > 500:
            _mask.clear()
        m = np.zeros((int(np.ceil(7 * k)) + 2, int(np.ceil(6 * k * len(txt))) + 3), np.float32)
        for i, c in enumerate(txt):
            if c in SEG:
                x = i * 6 * k
                q = glyph(c, k, round(x % 1 * 4) / 4 % 1)
                s = m[:, int(x + .125):][:, :q.shape[1]]
                np.maximum(s, q[:, :s.shape[1]], out=s)
        _mask[txt, k] = m
    return _mask[txt, k]


def put(img, m, x, y, color):
    a, b = max(0, y), max(0, x)
    q = img[a:y + m.shape[0], b:x + m.shape[1]]
    if q.size:
        m = m[a - y:, b - x:][:q.shape[0], :q.shape[1], None]
        q[..., :3] = q[..., :3] * (1 - m) + np.array(color[2::-1], np.float32) * m
        if q.shape[2] == 4 and q.dtype != np.uint8:
            q[..., 3:] = np.maximum(q[..., 3:], m)


def layer(txt, k, color, shadow):
    """text as colour and coverage in bytes, for the live picture"""
    q = (txt, k, color, shadow)
    if q not in _layer:
        if len(_layer) > 400:
            _layer.clear()
        m = mask(txt, k)
        o = int(max(1, k / 2)) if shadow else 0
        a = np.zeros((m.shape[0] + o, m.shape[1] + o), np.float32)
        a[o:, o:] = m * .8 * bool(o)
        b = np.zeros_like(a)
        b[:m.shape[0], :m.shape[1]] = m
        c = b + a * (1 - b)
        out = np.empty((*a.shape, 4), np.uint8)
        out[..., :3] = (np.array(color[2::-1], np.float32) * (b / np.maximum(c, 1e-6))[..., None]).astype(np.uint8)
        out[..., 3] = c * 255
        _layer[q] = out
    return _layer[q]


_layer = {}


def write(img, x, y, txt, k=2, color=(255, 255, 255), align=0., u=None, shadow=True):
    """img: (h, w, 4) BGRA; align 0 left, .5 centred, 1 right"""
    u = u or img.shape[0] / 720
    txt = txt.upper()
    if img.dtype == np.uint8 and img.shape[2] == 4 and img.flags.c_contiguous:
        import ctypes as C
        import engine
        q = layer(txt, round(k * u * 8) / 8, tuple(color), shadow)
        engine.quick().e_blend(img.ctypes.data_as(C.c_void_p), img.shape[1], img.shape[0], q.ctypes.data_as(C.c_void_p), q.shape[1], q.shape[0], int(x * u - align * mask(txt, k * u).shape[1]), int(y * u))
        return
    m = mask(txt, k * u)
    x, y = int(x * u - align * m.shape[1]), int(y * u)
    if shadow:
        put(img, m * .8, x + int(max(1, k * u / 2)), y + int(max(1, k * u / 2)), (0, 0, 0))
    put(img, m, x, y, color)


def panel(img, x0, y0, x1, y1, a=.55):
    import ctypes as C
    import engine
    u = img.shape[0] / 720
    x0, y0 = max(0, int(x0 * u)), max(0, int(y0 * u))
    w, h = min(img.shape[1], int(x1 * u)) - x0, min(img.shape[0], int(y1 * u)) - y0
    q = _layer.get((w, h, a))
    if q is None:
        q = _layer[w, h, a] = np.full((h, w, 4), (34, 18, 10, int(a * 255)), np.uint8)
    engine.quick().e_blend(img.ctypes.data_as(C.c_void_p), img.shape[1], img.shape[0], q.ctypes.data_as(C.c_void_p), w, h, x0, y0)
