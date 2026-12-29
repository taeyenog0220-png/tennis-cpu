"""The skin of the players as pictures in the layout of the scan mesh: colour from photographs (wrap.py), mixed from every character that is there, with the
places that were covered by clothes filled in, and a map that tells for every picture element where on the body it lies (metres), which the water, pore and
vein patterns of the renderer need."""
import glob
import os
import numpy as np
import engine
from body import nz

F = np.float32
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TONE = {False: (.56, .345, .245), True: (.570, .338, .252)}                     # linear colour of the forearm of him and her
MOUTH, EYES = ((.2510, .3085), (.034, .0185)), (((.1935, .1765), (.0185, .0095)), ((.3085, .1765), (.0185, .0095)))
SPOT = dict(tooth=(.02, .46), gum=(.05, .46), mouth=(.08, .46), tongue=(.11, .46))      # unused corner of the head picture: plain colours


def lin(c):
    c = np.asarray(c, F) / 255
    return np.where(c < .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype(F)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c < .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055) * 255


def blur(a, n):
    """binomial blur, n rounds, on both axes"""
    for _ in range(n):
        for ax in (0, 1):
            a = .5 * a + .25 * (np.roll(a, 1, ax) + np.roll(a, -1, ax))
    return a


def soft(a, k):
    """wide blur by way of a small picture"""
    h, w = a.shape[:2]
    q = a.reshape(h // k, k, w // k, k, -1).mean((1, 3))
    q = blur(q, 2)
    y, x = (np.arange(h) + .5) / k - .5, (np.arange(w) + .5) / k - .5
    i, j = np.clip(np.floor(y).astype(int), 0, h // k - 2), np.clip(np.floor(x).astype(int), 0, w // k - 2)
    fy, fx = np.clip(y - i, 0, 1)[:, None, None].astype(F), np.clip(x - j, 0, 1)[None, :, None].astype(F)
    g = lambda a, b: q[i + a][:, j + b]
    return ((g(0, 0) * (1 - fx) + g(0, 1) * fx) * (1 - fy) + (g(1, 0) * (1 - fx) + g(1, 1) * fx) * fy).reshape(a.shape).astype(F)


def hole(M, spot):
    """triangles that close an opening (mouth, eyes): the scan has no inside"""
    (cu, cv), (a, b) = spot
    c = M.uv[M.tuv].mean(1)
    return ((c[:, 0] - cu) / a) ** 2 + ((c[:, 1] - cv) / b) ** 2 < 1


def sources(fem):
    """wrapped characters and how much each of them gives to this player"""
    out = []
    for f in sorted(glob.glob(f'{ROOT}/assets/wrap_*.npz')):
        z = np.load(f)
        w = float(z['share'][int(fem)]) if 'share' in z else 1.
        out.append((w, z))
    s = sum(w for w, _ in out) or 1.
    return [(w / s, z) for w, z in out if w > 0]


def paint(M, w, fem, pos, headpos, eye, mou, rim):
    """w: bone weights of the scan points, pos/headpos: rest position of the points on the body and in the head frame -> [body, head] pictures (N, N, 4) uint8 and maps"""
    import wrap
    from human import rings_blur
    from body import B_HEAD, B_NECK, B_HAL, B_GR
    src = sources(fem)
    tid, wt = wrap.layout(M, None, wrap.BN)
    hd = w[:, B_HEAD] > .9995
    hid, hwt = wrap.layout(M, hd, wrap.HN, wrap.HEADBOX)
    ok, hok = tid >= 0, hid >= 0
    at = lambda q, tid, wt, ok: np.einsum('nk,nkj->nj', wt[ok], q[M.tri[tid[ok]]]).astype(F)
    rng = np.random.default_rng(12 + fem)
    # ---- body
    col, use = np.zeros((*ok.shape, 3), F), np.zeros(ok.shape, F)
    p = np.zeros((*ok.shape, 3), F)
    p[ok] = at(pos, tid, wt, ok)
    hand = np.zeros(ok.shape, F)
    hand[ok] = at(w[:, [B_HAL, B_GR]].sum(1)[:, None], tid, wt, ok)[:, 0]
    nk = w[:, B_NECK] > .7 * w[:, B_NECK].max()
    neck = np.zeros(ok.shape, F)
    neck[ok] = at(w[:, [B_NECK, B_HEAD]].sum(1)[:, None], tid, wt, ok)[:, 0]
    throat = (neck > .45) & (p[..., 2] > pos[nk][:, 2].mean() - .01)         # beard or not, the front of the neck is skin
    for share, z in src:
        c = wrap.spread(lin(z['body']), ok)[0]
        r, g, b = np.moveaxis(soft(c, 8), -1, 0)
        s = (r > g * 1.35) & (g > b * 1.08) & (r > .20) & (r < .95) & (g > .12) & ok          # what looks like skin is skin: cloth, socks and shade are not
        s &= (p[..., 1] > .20) & (hand < .5)
        s |= throat & (r < g * 2.6) & (b < g * 1.05)
        bad = np.clip(soft((~s).astype(F)[..., None], 8)[..., 0] * 5, 0, 1)
        s = soft(soft(s.astype(F)[..., None], 16), 8)[..., 0]
        s = np.clip((s - .86) / .13, 0, 1) * (1 - bad)
        col += share * c * s[..., None]
        use += share * s
        if share == max(q for q, _ in src):                                    # colour is the mean of all, the fine structure that of one: a mean has no pores
            one, s1 = c, s
    c0 = col / np.maximum(use, 1e-3)[..., None]
    if len(src) > 1:
        c0 = np.where(s1[..., None] > .9, soft(c0, 8) * one / np.maximum(soft(one, 8), .02), c0)
    low = soft(c0 * use[..., None], 16) / np.maximum(soft(use[..., None], 16), 1e-2)
    detail = np.where(use[..., None] > .5, c0 / np.maximum(low, .02), 1.)
    # wide colour, continued over the mesh where nothing was seen
    vm = np.zeros(len(M.base), np.int64)
    vm[M.tri.ravel()] = np.arange(M.tri.size)
    uv = M.uv[M.tuv.ravel()[vm]]
    N = wrap.BN
    i, j = np.clip((uv[:, 1] * N).astype(int), 0, N - 1), np.clip((uv[:, 0] * N).astype(int), 0, N - 1)
    vc, vu = low[i, j], (use[i, j] > .6).astype(F) * (~hd)
    vc = rings_blur(M.tri, vc * vu[:, None], vu)
    base = np.zeros_like(col)
    base[ok] = at(vc, tid, wt, ok)
    # fine structure of real skin from the thigh, laid over the filled places in mirrored tiles
    T = detail[int(.76 * N):int(.76 * N) + 256, int(.55 * N):int(.55 * N) + 256]
    T = T / T.mean((0, 1))
    T = np.concatenate([np.concatenate([T, T[:, ::-1]], 1), np.concatenate([T[::-1], T[::-1, ::-1]], 1)])
    y, x = np.mgrid[:N, :N]
    tile = T[y % 512, x % 512] * .5 + T[(x * 7 // 8 + 91) % 512, (y * 7 // 8 + 37) % 512] * .5
    k = np.clip(use * 1.4 - .2, 0, 1)[..., None]
    q = soft(np.clip((neck - .25) / .3, 0, 1)[..., None].astype(F), 8) * (.92 if fem else .70)          # shaved throat: the wide colour is that of the clean skin around it
    clean = np.median(vc[(w[:, B_NECK] < .1) & (~hd) & (pos[:, 1] > pos[nk][:, 1].mean() - .22)], 0)
    low, base = low * (1 - q) + clean * q, base * (1 - q) + clean * q
    detail = 1 + (detail - 1) * (1 - .6 * q)
    c = (low * detail * k + base * tile * (1 - k)) if len(src) else np.ones_like(col) * TONE[fem]
    # hands: redder knuckles and finger tips
    J = lambda n: at_joint(M, pos, w, n)
    red = np.zeros(ok.shape, F)
    for s_ in 'lr':
        for f in ('index', 'middle', 'ring', 'pinky', 'thumb'):
            for q, r_, a in ((1, .010, .5), (2, .008, .7), (3, .007, .5)):
                d = ((p - J(f'{s_}_{f}{q}')) ** 2).sum(-1)
                red = np.maximum(red, a * np.exp(-d / r_ ** 2))
    red *= hand > .3
    c *= 1 - red[..., None] * np.array([.02, .16, .17], F)
    ref = np.median(base[ok & (hand > .2) & (hand < .8)], 0) if (ok & (hand > .2) & (hand < .8)).any() else np.array(TONE[fem], F)
    c = c * np.array(TONE[fem], F) / np.maximum(ref, .02)
    body = finish(c, ok, detail)
    # ---- head
    hc = np.zeros((*hok.shape, 3), F)
    for share, z in src:
        hc += share * wrap.spread(lin(z['head']), hok)[0]
    if not len(src):
        hc[:] = TONE[fem]
    elif len(src) > 1:
        one = wrap.spread(lin(max(src, key=lambda q: q[0])[1]['head']), hok)[0]
        hc = soft(hc, 8) * np.clip(one / np.maximum(soft(one, 8), .02), .4, 1.8)
    hp = np.zeros((*hok.shape, 3), F)
    hp[hok] = at(headpos, hid, hwt, hok)
    import beauty
    hc = beauty.skin(hc, hp, hok, fem, eye, mou, soft, rim)
    cheek = hok & (np.abs(np.abs(hp[..., 0]) - .040) < .010) & (np.abs(hp[..., 1] - eye[1] + .034) < .010) & (hp[..., 2] > .04)
    hc = hc * np.array(TONE[fem], F) / np.median(hc[cheek], 0) * np.array([1.06, .955, .93] if fem else [1.05, .975, .90], F)          # face and body have one complexion
    # towards the edge of this picture its colour runs into that of the body
    R, e = wrap.rings(M.tri, len(w)), (~hd).astype(float)[:, None]
    for _ in range(26):
        e = np.where(hd[:, None], np.stack([np.bincount(R[0], e[R[1], 0], len(e))], 1) / R[2][:, None], 1.)
    m = np.zeros((*hok.shape, 1), F)
    m[hok] = at(np.clip(e * 1.05, 0, 1), hid, hwt, hok)
    uv = np.zeros((*hok.shape, 2))
    uv[hok] = np.einsum('nk,nkj->nj', hwt[hok], M.uv[M.tuv[hid[hok]]])
    hc = hc * (1 - m) + wrap.look(c, uv[..., [0, 1]].reshape(-1, 2) * [1, -1] + [0, 1]).reshape(hc.shape) * m
    fine_ = hc / np.maximum(soft(hc, 8), .02)
    head = finish(hc, hok, fine_)
    for n, q in dict(tooth=(.66, .60, .49), gum=(.42, .13, .12), mouth=(.10, .018, .016), tongue=(.40, .125, .115)).items():
        a, b = int(SPOT[n][0] / .5 * wrap.HN), int(SPOT[n][1] / .5 * wrap.HN)
        head[b - 26:b + 26, a - 26:a + 26, :3] = srgb(np.array(q, F))
        head[b - 26:b + 26, a - 26:a + 26, 3] = 128
    small = lambda q, o: shrink(*wrap.spread(q, o, 8))
    return [body, head], [small(p, ok), small(hp, hok)]


def shrink(q, o):
    n = len(q) // 2
    a, b = q.reshape(n, 2, n, 2, 3), o.reshape(n, 2, n, 2).astype(F)
    s = b.sum((1, 3))
    return np.ascontiguousarray(((a * b[:, :, :, :, None]).sum((1, 3)) / np.maximum(s, 1)[..., None]).astype(F))


def at_joint(M, pos, w, n):
    """where a joint of the scan lies in the rest pose: middle of the ring of skin around it"""
    d = np.linalg.norm(M.base - M.T0[M.j[n]], axis=1)
    i = np.argsort(d)[:14]
    return pos[i].mean(0)


def finish(c, ok, detail):
    """colour with a relief in the fourth channel: what is darker than its surroundings lies deeper (pores, creases)"""
    import wrap
    h = np.clip(128 + 260 * (np.clip(detail.mean(-1), .5, 1.5) - 1), 0, 255)
    q, _ = wrap.spread(np.concatenate([srgb(c), h[..., None]], -1), ok, 24)
    return np.ascontiguousarray(np.clip(q + .5, 0, 255).astype(np.uint8))


def mouth(s, M, rim):
    """teeth, gums, tongue and the dark behind them, in the frame of the head. rim: points of the lips around the opening
    -> points, triangles, normals, picture coordinates, share of the jaw's movement"""
    c = rim.mean(0)
    front, half = rim[:, 2].max() - .0085, .0255
    out = []

    def patch(P, uv, jaw):
        """P (a, b, 3): grid"""
        a, b = P.shape[:2]
        i = np.arange(a * b).reshape(a, b)
        t = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
        v = P.reshape(-1, 3)
        f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        n = nz(np.stack([sum(np.bincount(t[:, k], f[:, e], len(v)) for k in range(3)) for e in range(3)], 1))
        if n[:, 2].mean() < 0:
            n, t = -n, t[:, ::-1]
        out.append((v, t, n, np.tile(uv, (len(v), 1)), np.full(len(v), jaw)))
    arch = lambda x, back: front - back - .034 * (np.abs(x) / half) ** 2.3
    for up, W, H in ((1, (.0084, .0066, .0076, .0068, .0066, .0095), (.0098, .0086, .0098, .0082, .0076, .0070)), (0, (.0052, .0058, .0066, .0068, .0070, .0100), (.0086, .0086, .0094, .0080, .0074, .0068))):
        back, y0 = (0., c[1] + .0012) if up else (.0022, c[1] - .0010)
        for sg in (1, -1):
            x = 0.
            for w_, h in zip(W, H):
                a, b = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9), indexing='ij')
                e = 1 - .10 * np.abs(a) ** 4
                X = x + w_ / 2 * (1 + a * .965)
                Z = arch(X, back) + .0014 * (1 - np.abs(a) ** 3.0) * (1 - np.abs(b) ** 3.5) - .0012 * np.abs(a) ** 6
                Y = y0 + (1 if up else -1) * h * (.5 + .5 * b * e)
                patch(np.stack([sg * X, Y, Z], -1), SPOT['tooth'], 1 - up)
                x += w_ * .97 * (1 - .28 * (x / half) ** 2)
        a, b = np.meshgrid(np.linspace(-1, 1, 40), np.linspace(0, 1, 6), indexing='ij')
        X = a * half * 1.05
        patch(np.stack([X, y0 + (1 if up else -1) * (.0076 + .012 * b + .0012 * np.cos(X / .0072 * 6.28)), arch(np.clip(X, -half, half), back) + .0006 + .0014 * np.sin(b * 3)], -1), SPOT['gum'], 1 - up)
    a, b = np.meshgrid(np.linspace(-1, 1, 14), np.linspace(-1, 1, 14), indexing='ij')
    patch(np.stack([a * .019, c[1] - .0085 - .0040 * (a ** 2 + np.clip(b, 0, 1) ** 4 * 1.6) + .0012 * np.abs(a) ** .5, front - .030 + .022 * b], -1), SPOT['tongue'], .9)
    patch(np.stack([a * .024, c[1] - .002 + b * .021, front - .044 + .012 * (a ** 2)], -1), SPOT['mouth'], .5)
    k = np.cumsum([0] + [len(q[0]) for q in out])
    return (np.concatenate([q[0] for q in out]).astype(F), np.concatenate([q[1] + i for q, i in zip(out, k)]), np.concatenate([q[2] for q in out]).astype(F),
            np.concatenate([q[3] for q in out]).astype(F), np.concatenate([q[4] for q in out]).astype(F))


def upload(av):
    """hands the pictures to the renderer: page 0, 1 = bodies, 2, 3 = heads"""
    a = engine.Args()
    for i in (0, 1):
        engine.dll().e_skin_page(i * 2 + int(av.fem), av.pics[i].shape[0], a(av.pics[i], np.uint8), av.maps[i].shape[0], a(av.maps[i]))
