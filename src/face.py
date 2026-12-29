"""The heads of the two players. The surface of a face is lofted through horizontal cross sections (distance from the axis of the
head for ten heights and ten directions, numbers from average adult anthropometry), so cheeks, temples and jaw flow into each
other; nose, lids, lips and ears are modelled on it. Metres, eyes at y = .0085, +z forward. Nobody in particular."""
import numpy as np
from body import nz, smin, smax, rcone, ellip, rot, surface_nets, grad

F = np.float32
EYE = np.array([.0318, .0085, .0668])
RE = .0119
AZ = np.array([0, 10, 20, 32, 45, 58, 70, 90, 120, 180.])
Z0 = -.010
# height: distance from the axis (mm) towards the ten directions
ROWS = [(.094, 65, 65, 64.5, 63, 60, 57, 55, 53.5, 60, 70), (.070, 84, 84, 83, 79.5, 75, 70.5, 68, 66.5, 75, 90), (.045, 93, 93, 91.5, 87.5, 80.5, 74, 71, 70.5, 81, 97), (.028, 96, 97, 95.5, 90.5, 82.5, 75, 71, 71, 80, 97),
        (.0085, 88, 88.5, 86, 82, 76.5, 72.5, 70.2, 70, 77, 91), (-.012, 87, 87.5, 88, 84.5, 79, 73.5, 70.3, 69, 72, 80), (-.032, 90, 89, 86, 79, 72, 68.5, 66.8, 65.5, 64, 64), (-.047, 92.5, 91, 84.5, 74, 66.8, 64, 62.5, 62, 58, 55),
        (-.062, 92.5, 90.5, 82.5, 71, 64, 61.5, 60.5, 58.5, 50, 46), (-.080, 89, 87, 79, 68, 60, 56.5, 53, 44, 38, 40), (-.096, 93, 90.5, 79.5, 63, 49, 40, 34, 28, 30, 36), (-.109, 82, 79, 66, 45, 30, 24, 22, 20, 26, 34)]
SOFT = {-.012: (1, 1, 1.01, 1.01, 1.0, .985, .975, .97, .98, 1), -.032: (1, 1, 1.01, 1.01, .99, .975, .96, .95, .97, 1), -.047: (1, 1, 1, .985, .97, .95, .945, .94, .95, 1), -.062: (1, 1, .985, .965, .945, .92, .91, .90, .92, 1),
        -.080: (.99, .985, .96, .935, .91, .88, .87, .87, .9, 1), -.096: (.965, .955, .92, .89, .88, .88, .88, .9, .95, 1), -.109: (.93, .92, .90, .90, .90, .9, .92, .95, 1, 1),
        .028: (.980, .975, .975, .98, .985, .98, .98, .98, 1, 1), .045: (.99, .99, .99, .99, .99, .985, .98, .98, 1, 1)}


def spline(x, Y, q):
    """natural cubic spline through the rows of Y"""
    n, h = len(x), np.diff(x)
    A, B = np.eye(n), np.zeros_like(Y)
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        B[i] = 6 * ((Y[i + 1] - Y[i]) / h[i] - (Y[i] - Y[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, B)
    i = np.clip(np.searchsorted(x, q) - 1, 0, n - 2)
    t, k = (q - x[i])[:, None], h[i][:, None]
    return Y[i] + t * ((Y[i + 1] - Y[i]) / k - k * (2 * M[i] + M[i + 1]) / 6) + t * t * M[i] / 2 + t ** 3 * (M[i + 1] - M[i]) / (6 * k)


def warp(p, fem):
    """her face is shorter below the eyes; -> coordinates of the common face"""
    q = np.array(p, F)
    if fem:
        q[:, 1] = np.where(q[:, 1] < 0, q[:, 1] * 1.10, q[:, 1])
    return q


def table(fem):
    R = np.array(sorted(ROWS))
    y, r = R[:, 0], R[:, 1:] / 1000
    if fem:
        r = np.stack([a * np.array(SOFT.get(h, np.ones(10))) for h, a in zip(y, r)])
    a = np.concatenate([-AZ[3:0:-1], AZ, 360 - AZ[-2:-5:-1]])                       # mirror at both ends: no crease on the middle line
    b = np.concatenate([r[:, 3:0:-1], r, r[:, -2:-5:-1]], 1)
    f = spline(a, b.T, np.arange(0, 181.)).T                                        # rows x 181
    return y[0], y[-1], spline(y, f, np.linspace(y[0], y[-1], 401)).astype(F)


def lid_open(q, fem):
    """almond of the eye opening in the mirrored (x>0) face; negative inside. The upper lid is highest towards the nose, the lower one deepest outside"""
    X, Y = q[:, 0] - EYE[0] + .0010, q[:, 1] - EYE[1]
    Y = Y - X * (.115 if fem else .075)
    w = .0140
    u = np.clip(X / w, -1, 1)
    up = (.0050 if fem else .0042) * np.clip(1 - np.abs(u + .10 * (1 - u * u)) ** 2.3, 0, 1) ** .78
    lo = (.0045 if fem else .0043) * np.clip(1 - np.abs(u - .14 * (1 - u * u)) ** 2.2, 0, 1) ** .90
    return np.maximum(np.maximum(Y - up, -Y - lo), np.abs(X) - w)


def head_sdf(fem):
    g = 0 if fem else 1
    y0, y1, T = table(fem)
    tz = -.0035 * fem

    def loft(q):
        y = q[:, 1]
        z = q[:, 2] - Z0
        rho = np.sqrt(q[:, 0] ** 2 + z * z) + 1e-6
        a = np.clip(np.degrees(np.arctan2(q[:, 0], z)), 0, 179.99)
        v = np.clip((y - y0) / (y1 - y0), 0, .99999) * 400
        i, j = v.astype(int), a.astype(int)
        fv, fa = v - i, a - j
        r = (T[i, j] * (1 - fa) + T[i, j + 1] * fa) * (1 - fv) + (T[i + 1, j] * (1 - fa) + T[i + 1, j + 1] * fa) * fv
        d = (rho - r) * .93
        over = np.maximum(y - y1, 0) + np.maximum(y0 - y, 0)
        return np.where(over > 0, np.sqrt(np.maximum(d, 0) ** 2 + over ** 2) + np.minimum(d, 0) * 0, d).astype(F)

    def f(p):
        q = warp(p, fem)
        q[:, 0] = np.abs(q[:, 0])
        d = smin(loft(q), ellip(q, (0, .032, -.013), (.0735, .087, .097)), .016)
        d = smin(d, rcone(q, (0, -.078, .008), (0, -.088, .058), .027 - .003 * fem, .017), .022)                            # floor of the mouth
        # brow ridge and orbit
        d = smin(d, rcone(q, (.013, .0265, .0825 - .001 * fem), (.031, .0295, .0770 - .001 * fem), .0046 + .0010 * g, .0048 + .0007 * g), .017)
        d = smin(d, rcone(q, (.031, .0295, .0770 - .001 * fem), (.0480, .0215, .0580), .0048 + .0007 * g, .0046), .017)
        d = smax(d, -ellip(q, (.0305, .0110, .0950), (.0185, .0105 + .0012 * fem, .0180)), .014)
        e = np.sqrt(((q - EYE.astype(F)) ** 2).sum(1))
        d = smin(d, e - (RE + .0017), .0060)                                                                        # lids lie on the ball
        X, Y = q[:, 0] - EYE[0], q[:, 1] - EYE[1]
        ins = q[:, 2] > .055
        fold = Y - X * .06 - (.0094 + .0012 * fem) * np.clip(1 - (X / .0205) ** 2, 0, 1) ** .55
        d = d + .0012 * np.exp(-(fold / .0009) ** 2) * (np.abs(X) < .0175) * ins                                      # fold of the upper lid
        d = d + .0006 * np.exp(-((Y + .0098 + .10 * X - 18 * X * X) / .0022) ** 2) * (np.abs(X) < .016) * ins           # under the eye
        op = np.maximum(np.maximum(lid_open(q, fem), .062 - q[:, 2]), RE - .0014 - e)
        d = smax(d, -op, .0011)
        d = smin(d, ellip(q, (.0174, .0074, .0738), (.0022, .0018, .0022)), .0020)                                   # caruncle
        # nose
        w = .94 if g else .82
        d = smin(d, rcone(q, (0, .0160, .0800), (0, -.0210, .0958 + tz * .7), .0056 * w, .0062 * w), .016)
        d = smin(d, ellip(q, (.0065 * w, -.0190, .0830), (.0105 * w, .0200, .0120)), .014)
        d = smin(d, ellip(q, (.0028 * w, -.0280 + .0016 * fem, .1010 + tz), (.0062 * w, .0062, .0074)), .0085)
        d = smin(d, ellip(q, (.0116 * w, -.0337, .0920 + tz * .5), (.0055 * w, .0062, .0088), rot('y', -16)), .0060)
        d = smin(d, rcone(q, (0, -.0335, .1010 + tz), (0, -.0398, .0905), .0032, .0042), .0045)
        d = smax(d, -ellip(q, (.0063 * w, -.0402, .0945 + tz * .7), (.0031 * w, .0042, .0056), rot('y', -20)), .0022)
        d = d + .0012 * np.exp(-((q[:, 0] - .0186 * w) / .0022) ** 2 - ((q[:, 1] + .0335) / .0062) ** 2) * (q[:, 2] > .07)
        nl = q[:, 0] - (.0210 + (-.036 - q[:, 1]) * .60)
        d = d + .0006 * np.exp(-(nl / .0036) ** 2) * np.exp(-((q[:, 1] + .046) / .010) ** 2) * (q[:, 2] > .05)
        # mouth: philtrum, lips with a bow, soft corners
        d = d + .0011 * np.exp(-(q[:, 0] / .0026) ** 2 - ((q[:, 1] + .0475) / .0055) ** 2) * (q[:, 2] > .07) - .0006 * np.exp(-((q[:, 0] - .0052) / .0018) ** 2 - ((q[:, 1] + .0490) / .0055) ** 2) * (q[:, 2] > .07)
        fl = 1.12 if fem else .94
        U = [(.0, -.0581, .0806), (.0050, -.0572, .0805), (.0140, -.0589, .0768), (.0250, -.0618, .0672)]
        for a, b, r0, r1 in ((0, 1, .0044, .0046), (1, 2, .0046, .0037), (2, 3, .0037, .0014)):
            d = smin(d, rcone(q, U[a], U[b], r0 * fl, r1 * fl), .0045)
        L = [(.0, -.0673, .0793), (.0090, -.0669, .0782), (.0170, -.0650, .0740), (.0245, -.0624, .0674)]
        for a, b, r0, r1 in ((0, 1, .0060, .0056), (1, 2, .0056, .0040), (2, 3, .0040, .0014)):
            d = smin(d, rcone(q, L[a], L[b], r0 * fl, r1 * fl), .0050)
        X = q[:, 0]
        my = -.0620 + .0007 * np.exp(-(X / .004) ** 2) - .0008 * np.exp(-((X - .008) / .005) ** 2) + .0014 * np.clip(X / .025, 0, 1.2) ** 2
        d = d + .0026 * np.exp(-((q[:, 1] - my) / .0010) ** 2) * np.clip((.0285 - X) / .005, 0, 1) * (q[:, 2] > .055)
        d = d + .0010 * np.exp(-((X - .0275) / .0030) ** 2 - ((q[:, 1] + .0612) / .0034) ** 2) * (q[:, 2] > .05)
        d = d + .0012 * np.exp(-((q[:, 1] + .0795) / .0050) ** 2 - (X / .015) ** 2) * (q[:, 2] > .06)
        # ears: helix, antihelix, concha, lobe, tragus
        c = np.array([.0700, .0030, -.0130])
        l = (q - c.astype(F)) @ (rot('y', 14) @ rot('x', -10)).astype(F) * (1.08 if g else 1.18)
        ring = np.sqrt((l[:, 1] / 1.62) ** 2 + l[:, 2] ** 2) - .0162
        ear = np.sqrt((ring * 1.25) ** 2 + (l[:, 0] - .0075) ** 2) - .0031
        ear = np.where((l[:, 1] < -.010) & (l[:, 2] > .004), ear + .003, ear)
        ear = smin(ear, ellip(l, (.0030, 0, .0), (.0042, .0250, .0155)), .003)
        ear = smin(ear, ellip(l, (.0060, -.0265, .0015), (.0036, .0085, .0070)), .004)
        ring2 = np.sqrt((l[:, 1] / 1.55) ** 2 + (l[:, 2] + .001) ** 2) - .0098
        ear = smin(ear, np.where(l[:, 2] < .003, np.sqrt((ring2 * 1.2) ** 2 + (l[:, 0] - .0065) ** 2) - .0022, .02), .002)
        ear = smax(ear, -ellip(l, (.0095, -.005, .0035), (.0065, .0110, .0075)), .003)
        ear = smin(ear, ellip(l, (.0045, -.0055, .0135), (.0035, .0050, .0035)), .003)
        d = smin(d, ear, .0045)
        return smin(d, rcone(q, (0, -.040, -.014), (0, -.085, -.012), .047 if g else .038, .043 if g else .033), .026)       # neck
    return f


def head_mesh(fem):
    f = head_sdf(fem)
    v, t = surface_nets(f, (-.10, -.140, -.125), (.10, .130, .130), .00205)
    return v, t, grad(f, v, .0008), warp(v, fem)


# ------------------------------------------------------------------------------------------------- hair
def hairline(p, fem):
    """height above the hairline as a function of azimuth around the head"""
    az = np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 2] + .010))
    A = (0, 14, 28, 40, 52, 64, 74, 82, 92, 104, 118, 140, 180)
    H = (.0715, .0725, .0745, .0725, .0600, .0420, .0220, -.0020, .0260, .0300, -.0050, -.0520, -.0620)
    return p[:, 1] - np.interp(az, A, H) + (.011 if fem else 0.)


SK_C, SK_R = np.array([0, .0325, -.0130]), np.array([.0745, .0875, .0975])


def crop_hair(rng, m=27000, n=13):
    """his hair: short at the sides and in the neck, longer on top, parted on one side and swept over; a few locks fall on the forehead"""
    f = head_sdf(False)

    def edge(p):
        az = np.arctan2(p[:, 0], p[:, 2] + .010)
        return hairline(p, False) + .0022 * np.sin(az * 19 + 1) + .0014 * np.sin(az * 47)
    p = SK_C + nz(rng.normal(size=(m * 4, 3)) + [0, .25, .1]) * SK_R
    p = p[rng.random(len(p)) < _st(-.002, .010, edge(p)) ** 1.5][:m]
    e = SK_C + nz(rng.normal(size=(60000, 3)) + [0, .5, .8]) * SK_R                         # the first rows at the forehead stand closer
    h = edge(e)
    e = e[(rng.random(len(e)) < _st(-.001, .008, h)) & (h < .018) & (e[:, 2] > .0)][:6000]
    lk = SK_C + nz(rng.normal(size=(40000, 3)) * [.9, .5, .3] + [0, .6, .8]) * SK_R         # those that fall forward
    h, K = edge(lk), np.array([-.021, -.008, .012, .027])
    near = np.abs(lk[:, :1] - K[None])
    lk = lk[(h > .002) & (h < .014) & (near.min(1) < .0062)][:1150]
    fall = np.r_[np.zeros(len(p) + len(e)), np.ones(len(lk))] > 0
    p = np.concatenate([p, e, lk])
    p = p - f(p.astype(F))[:, None] * grad(f, p.astype(F), .001)
    m = len(p)
    nn = grad(f, p.astype(F), .002).astype(float)
    c0 = nz(rng.normal(size=(420, 3)) + [0, .45, .1])
    own = np.empty(m, int)
    for i in range(0, m, 4000):
        own[i:i + 4000] = np.argmax(nz(p[i:i + 4000] - SK_C) @ c0.T, 1)
    own[fall] = 420 + np.argmin(np.abs(p[fall][:, :1] - K[None]), 1)
    loose = rng.random(m) ** .7
    lock, size = rng.normal(0, 1, (424, 3))[own], rng.uniform(.84, 1.12, 424)[own]
    part = -.030
    top = _st(.050, .088, p[:, 1] + .10 * np.clip(-p[:, 2] - .04, 0, 1) * 0)
    front = _st(-.02, .065, p[:, 2])
    side = np.tanh((p[:, 0] - part) / .006)
    comb = np.stack([np.where(side > 0, .80 - .25 * front, -.75), .10 * front, -.62 - .15 * front], 1)
    down = np.stack([p[:, 0] * 3., -1. + 0 * top, -.42 + 0 * top], 1)
    way = nz(comb * top[:, None] + down * (1 - top[:, None])) + lock * (.10 + .10 * top[:, None])
    L = (.0085 + .011 * _st(.0, .055, p[:, 1])) * (1 - top) + (.034 + .032 * front) * top
    L *= rng.uniform(.80, 1.05, m) * size
    up = nn * (.35 + .75 * top)[:, None] + np.array([0, .25, .10]) * (front * top)[:, None]
    L[fall] = rng.uniform(.018, .066, fall.sum()) * size[fall]
    q = np.empty((m, n, 3))
    q[:, 0] = p
    d, s, ds = nz(up + way * .45), np.zeros(m), L / (n - 1)
    lay = rng.random(m) ** .8                                                             # which layer of the hair it belongs to
    bend = np.where(np.arange(424) % 2, 1., -1.)[own]
    for j in range(1, n):
        s = s + ds
        t = s / L
        g = np.clip(t * 1.3, 0, 1)[:, None]
        out = np.clip(np.abs(q[:, j - 1, 0]) / .060, 0, 1)[:, None] ** 2                 # over the side it follows the head down
        to = nz(way * (1 - .5 * out * g) + [0, -.55, 0] * g * top[:, None] + [0, -1.3, 0] * out * g)
        if fall.any():
            z = np.stack([.22 * bend * np.sin(t * 2.6) + .62, .55 - 2.1 * t, .75 - .75 * t], 1)
            to[fall] = nz(z[fall] + lock[fall] * .16 + (loose[fall, None] - .5) * [.55, 0, 0])
        d = nz(d * .62 + to * .42)
        x = q[:, j - 1] + d * ds[:, None]
        low = .0009 + np.clip(s / .022, 0, 1) * (.0016 + lay * (.0024 + .0135 * top * (1 - .75 * np.clip(np.abs(q[:, j - 1, 0]) / .068, 0, 1) ** 2)))
        low[fall] = .0010 + .0050 * np.sin(np.pi * np.clip(t[fall], 0, 1)) + .0012 * lay[fall]
        for _ in range(2):
            X = x.astype(F)
            x = x + np.maximum(low - f(X), 0)[:, None] * grad(f, X, .001)
        q[:, j] = x
    num = np.bincount(own, minlength=424)[:, None] + 1e-9
    tip = np.stack([np.bincount(own, q[:, -1, a], 424) for a in range(3)], 1) / num
    t = np.linspace(0, 1, n)
    pull = (tip[own] - q[:, -1]) * np.where(fall, .30 * loose, (.34 * top + .08) * (.4 + .6 * loose))[:, None]
    q += pull[:, None] * (t ** 1.6)[None, :, None]                                          # locks run together towards their ends
    return q


def framing(rng, n=9):
    """hers: fine strands that slipped out of the tail and frame the face"""
    f = head_sdf(True)
    out = []
    for sg in (1, -1):
        for az, L, k in ((8, .108, 46), (17, .114, 78), (28, .108, 84), (39, .096, 60)):              # the parted fringe: up, outwards, and down past the temples
            a = np.radians(np.abs(az + rng.normal(0, 3., k)))
            p = np.stack([sg * np.sin(a) * .07, .0655 - .012 * (a / .7) ** 2 + rng.normal(0, .0016, k), np.cos(a) * .085 - .012], 1).astype(F)
            for _ in range(10):
                p = p - ((f(p) - .0002)[:, None] * grad(f, p, .001)).astype(F)
            q, x = [p], p.astype(float)
            l, loose = L * rng.uniform(.42, 1.10, k) ** 1.0, rng.normal(0, 1, (k, 1))
            for j in range(1, n):
                t = j / (n - 1)
                d = nz(np.array([sg * (.50 + .75 * np.sin(np.pi * min(t * 1.25, 1)) - .35 * t), .55 - 2.6 * t ** .8, .50 - 1.0 * t]) + loose * [.10, .05, .08] + rng.normal(0, .03, (k, 3)))
                x = x + d * (l / (n - 1))[:, None]
                X = x.astype(F)
                x = x + np.maximum(.0012 + (.0060 + .0016 * loose[:, 0]) * np.sin(np.pi * min(t * .8 + .1, 1)) - f(X), 0)[:, None] * grad(f, X, .001)
                X = x.astype(F)
                x = x - np.maximum(f(X) - (.0085 + .0025 * loose[:, 0].clip(-1.5, 1.5)) * (.35 + .65 * np.sin(np.pi * min(t * .9 + .1, 1))), 0)[:, None] * grad(f, X, .001)      # it lies along the face
                q.append(x)
            q = np.stack(q, 1)
            q = q + (q.mean(0) - q) * (np.linspace(0, 1, n) ** 1.5 * .30)[None, :, None]
            out.append(q)
        for az, y, L, k in ((52, .054, .092, 40), (58, .048, .108, 50), (66, .036, .070, 26)):
            a = np.radians(az + rng.normal(0, 2.6, k))
            u = np.stack([sg * np.sin(a), np.full(k, .1), np.cos(a)], 1)
            p = np.stack([u[:, 0] * .07, y + .10 * (np.degrees(a) - az) / 57 * -.5 + rng.normal(0, .0012, k), u[:, 2] * .085 - .012], 1).astype(F)
            for _ in range(10):
                p = p - ((f(p) - .0002)[:, None] * grad(f, p, .001)).astype(F)
            q, x = [p], p.astype(float)
            ph, l = rng.uniform(0, 1.2), L * rng.uniform(.80, 1.05, k)
            for j in range(1, n):
                t = j / (n - 1)
                d = nz(np.array([sg * (.38 - .80 * t + .30 * np.sin(5 * t + ph)), .15 - 1.6 * t ** .6, .30 - .55 * t]) + rng.normal(0, .06, (k, 1, 1))[:, 0] * [1, 0, .5] + rng.normal(0, .03, (k, 3)))
                x = x + d * (l / (n - 1))[:, None]
                X = x.astype(F)
                x = x + np.maximum(.0012 + .0045 * np.sin(np.pi * t) - f(X), 0)[:, None] * grad(f, X, .001)
                q.append(x)
            q = np.stack(q, 1)
            c = q.mean(0)
            q = q + (c - q) * (np.linspace(0, 1, n) ** 1.5 * .34)[None, :, None]
            out.append(q)
    return np.concatenate(out)


def fringe(fem, rng):
    """eyebrows and lashes: three sets, brows first"""
    f = head_sdf(fem)
    out = []
    n = 340 if fem else 430
    t = rng.random(n)
    th = (.0019 if fem else .0031) * (1 - .62 * t ** 1.5) * (.25 + .75 * np.minimum(t / .30, 1))
    X = .0125 + .0355 * t
    Y = (.0268 if fem else .0238) + (.0058 if fem else .0040) * np.sin(np.clip(t * 1.22, 0, 1.3) * np.pi / 1.62) - .0030 * t ** 3 + rng.normal(0, .55, n).clip(-1.2, 1.2) * th
    p = np.stack([X, Y, np.full(n, .1)], 1)
    for _ in range(12):
        p[:, 2] -= f(p.astype(F)) * .9
    a = np.radians(np.interp(t, (0, .25, 1), (74, 34, -12))) + rng.normal(0, .18, n)
    d = np.stack([np.cos(a), np.sin(a), -.30 * np.ones(n)], 1)
    e = p + d * rng.uniform(.0045, .0078, (n, 1)) * (1 if fem else .95)
    e = e.astype(F)
    for _ in range(3):
        e = e - ((f(e) - .0008)[:, None] * grad(f, e, .001)).astype(F)
    q = np.stack([p, (p + e) / 2 + (0, 0, .0006), e], 1)
    out.append((np.concatenate([q, q * [-1, 1, 1]]), .00011 if fem else .00010))
    n = 90
    for up in (1, 0):
        X = np.linspace(-.0118, .0126, n)
        s = np.linspace(-.008, .008, 161)                                                # the rim of the lid, found on the opening itself
        P = np.zeros((n, 161, 3), F)
        P[..., 0], P[..., 1] = X[:, None] + EYE[0], s[None] + EYE[1]
        o = lid_open(P.reshape(-1, 3), fem).reshape(n, 161) < 0
        i = np.where(o.any(1), (160 - np.argmax(o[:, ::-1], 1)) if up else np.argmax(o, 1), 80)
        Yl = s[i]
        z = np.sqrt(np.maximum((RE + .0016) ** 2 - X ** 2 - Yl ** 2, 1e-9))
        p = EYE + np.stack([X, Yl, z], 1)
        L = ((.0070 if fem else .0056) if up else .0032) * (.70 + .30 * np.clip(X / .012, -1, 1)) * rng.uniform(.8, 1.1, n)
        d = nz(np.stack([X * 30, np.full(n, .05 if up else -.55), np.full(n, .95)], 1) + rng.normal(0, .13, (n, 3)))
        e = p + d * L[:, None] + np.stack([0 * X, (.50 if up else -.1) * L, 0 * X], 1)
        q = np.stack([p, p + d * L[:, None] * .55, e], 1)
        out.append((np.concatenate([q, q * [-1, 1, 1]]), .00007 if up else .000045))
    return out


def strands(fem):
    import anatomy as N
    rng = np.random.default_rng(21 + fem)
    a = N.hair_strands(True)[:-3] + [(framing(rng), .00010)] if fem else [(crop_hair(rng), .00011)]
    return [(q.astype(F), r) for q, r in a + fringe(fem, rng)]


def hair_base(fem, full=False):
    """the mass of the hair: closes the gaps between the strands, and is the hair itself for players far away"""
    if fem:
        import anatomy as N
        return N.hair_base(True)
    f = head_sdf(False)

    def g(p):
        h = hairline(p, False)
        q = np.abs(p) * np.array([1, 0, 0], F) + p * np.array([0, 1, 1], F)
        az = np.arctan2(p[:, 0], p[:, 2] + .010)
        h = h + .0022 * np.sin(az * 19 + 1) + .0014 * np.sin(az * 47)
        T = _st(.050, .088, p[:, 1])
        rise = (.0040 + .0110 * T) if full else (.0012 + .0050 * T)
        d = smax(f(p) - .0003 - rise * np.clip((h - .006) / .022, 0, 1), ((.004 if full else .0075) - h) * .8, .003)
        d = smax(d, -ellip(q, (.080, .000, -.006), (.012, .030, .018)), .003)
        return d
    v, t = surface_nets(g, (-.105, -.170, -.150), (.105, .140, .11), .0034)
    return v, t, grad(g, v, .001)


def band_mesh():
    """her thin elastic band: over the top of the head and down behind the ears"""
    f = head_sdf(True)

    def g(p):
        x = p - np.array([0, .03, -.004], F)
        y = np.abs(x[:, 2] * .97 + x[:, 1] * -.22 - .012 * np.sin(x[:, 0] * 0))
        d = f(p)
        up = .0066 + .0050 * np.clip((p[:, 1] - .05) / .05, 0, 1)
        return smax(smax(d - up - .0014, up - .0012 - d, .0008), smax(y - .0046, .020 - p[:, 1], .001), .0012)
    v, t = surface_nets(g, (-.100, -.08, -.10), (.100, .145, .08), .0019)
    return v, t, grad(g, v, .0008)


# ------------------------------------------------------------------------------------------------- the moving face
def _st(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Face:
    """moves points of the face: lids turn around the eyeball, the jaw turns around its joints below the ears, brows and lips are pulled along the skin.
    Works on any points in head coordinates (mesh, brows, lashes)"""
    def __init__(s, v, t, fem):
        s.fem, s.v = fem, v
        s.i = np.where(v[:, 2] > -.045)[0]
        m = np.zeros(len(v), bool)
        m[s.i] = True
        s.t = t[m[t].any(1)]
        u = np.linspace(-.0128, .0128, 65)
        y = np.linspace(-.008, .008, 321)
        P = np.zeros((65, 321, 3), F)
        P[..., 0], P[..., 1] = u[:, None] + EYE[0], y + EYE[1]
        o = lid_open(P.reshape(-1, 3), fem).reshape(65, 321) < 0
        ok = o.any(1)
        s.u, s.up, s.lo = u, np.where(ok, y[320 - np.argmax(o[:, ::-1], 1)], 0), np.where(ok, y[np.argmax(o, 1)], 0)

    def move(s, p, q, gaze=(0., 0.), root=None):
        """p (n,3) -> moved. q: numbers of life.py. root: the skin point that carries p (hairs)"""
        blink, squint, brow, jaw, smile, stretch = (float(q[k]) for k in (3, 4, 5, 6, 7, 8))
        p = np.array(p, float)
        r = p if root is None else np.asarray(root, float)
        g = warp(r, s.fem).astype(float)
        ax, sg = np.abs(g[:, 0]), np.sign(g[:, 0])
        front = _st(.02, .05, g[:, 2])
        d = np.zeros_like(p)
        # brows: down and together, or up
        b = front * np.exp(-((g[:, 1] - .027) / .013) ** 2) * np.exp(-((ax - .026) / .022) ** 2)
        d[:, 1] += b * brow * .0078
        inn = front * np.exp(-((g[:, 1] - .024) / .012) ** 2) * np.exp(-((ax - .011) / .010) ** 2)
        d[:, 0] -= sg * inn * max(0., -brow) * .0042
        d[:, 1] -= inn * max(0., -brow) * .0030
        d[:, 2] += inn * max(0., -brow) * .0018
        # cheeks rise when the eyes narrow or the mouth smiles
        ck = front * np.exp(-((g[:, 1] + .020) / .014) ** 2 - ((ax - .038) / .017) ** 2)
        a = .55 * squint + .8 * max(0., smile) + .6 * stretch
        d[:, 1] += ck * a * .0058
        d[:, 2] += ck * a * .0036
        d[:, 0] += sg * ck * a * .0012
        # corners of the mouth
        c = front * np.exp(-((g[:, 1] + .060) / .015) ** 2 - ((ax - .027) / .012) ** 2)
        d[:, 0] += sg * c * (.0078 * max(0., smile) + .0056 * stretch)
        d[:, 1] += c * (.0080 * smile - .0012 * stretch)
        d[:, 2] -= c * (.0024 * max(0., smile) + .0020 * stretch)
        ul = front * np.exp(-((g[:, 1] + .054) / .008) ** 2) * np.exp(-(ax / .020) ** 2)
        d[:, 1] += ul * (.0042 * stretch + .0022 * max(0., smile))
        ll = front * np.exp(-((g[:, 1] + .070) / .007) ** 2) * np.exp(-(ax / .021) ** 2)
        d[:, 1] -= ll * .0030 * stretch                                                       # strain bares the lower teeth
        # the skin gathers where it is pushed together: folds run across the pull of the muscle below
        out = nz(g - [0, -.005, -.010])
        W = np.zeros(len(g))
        rows = lambda x, x0, gap, w, n: sum(np.exp(-((x - x0 - i * gap) / w) ** 2) for i in range(n))
        hi, lo = max(0., brow), max(0., -brow)
        fr = front * np.exp(-(ax / .040) ** 4)
        W -= .0011 * hi * fr * rows(g[:, 1] - 2.2 * ax * ax * np.cos(ax * 60), .046, .0088, .0013, 3)                      # frontalis: long folds across the forehead
        W += .0006 * hi * fr * rows(g[:, 1] - 2.2 * ax * ax * np.cos(ax * 60), .0504, .0088, .0026, 2)
        gl = front * np.exp(-((g[:, 1] - .030) / .011) ** 2)
        W -= .0015 * lo * gl * np.exp(-((ax - .0068 - .10 * (g[:, 1] - .024)) / .0014) ** 2)                               # corrugator: two upright folds between the brows
        W += .0012 * lo * gl * np.exp(-(ax / .0040) ** 2)
        W -= .0008 * lo * front * np.exp(-((g[:, 1] - .0150) / .0012) ** 2 - (ax / .009) ** 2)                             # procerus: across the root of the nose
        nar = max(squint, .8 * max(0., smile), .7 * stretch)
        px, py = ax - .0475, g[:, 1] - .0060
        an = np.arctan2(py, px + 1e-9)
        W -= .0008 * nar * _st(.035, .045, g[:, 2] + .5 * (ax - .03)) * np.exp(-((np.hypot(px, py) - .0085) / .0060) ** 2) * (px > 0) * np.clip(sum(np.exp(-((an - q0) / .10) ** 2) for q0 in (-.62, -.12, .38)), 0, 1)      # crow's feet
        W -= .0007 * nar * front * np.exp(-((g[:, 1] + .0095 - 14 * (ax - .031) ** 2) / .0014) ** 2 - ((ax - .031) / .013) ** 2)      # pouch under the eye
        t = np.clip((-.031 - g[:, 1]) / .034, 0, 1)
        nl = ax - (.0205 + .0165 * t ** .85)                                                                              # from the wing of the nose around the corner of the mouth
        fo = front * _st(-.026, -.034, g[:, 1]) * _st(-.076, -.062, g[:, 1])
        pull_ = max(max(0., smile), .95 * stretch, .45 * squint)
        W += pull_ * fo * (.0026 * np.exp(-((nl - .0075) / .0060) ** 2) - .0013 * np.exp(-(nl / .0030) ** 2))
        W -= .0012 * max(0., -smile) * front * np.exp(-((ax - .029 - .25 * (-.066 - g[:, 1])) / .0020) ** 2 - ((g[:, 1] + .070) / .0070) ** 2)      # drawn down corners
        W += .0014 * max(0., -smile) * front * np.exp(-(ax / .014) ** 2 - ((g[:, 1] + .083) / .008) ** 2)                   # chin pushed up
        al = front * np.exp(-((ax - .0125) / .0050) ** 2 - ((g[:, 1] + .034) / .0060) ** 2)
        d[:, 0] += sg * al * (.0020 * min(1., stretch + jaw))                                                               # wings of the nose open for the air
        d += out * np.array([1, 1, 1]) * W[:, None]
        if stretch > .02:                                                                     # platysma: cords of the strained neck
            nk = _st(-.092, -.112, g[:, 1]) * _st(-.02, .02, g[:, 2])
            d += out * (stretch * nk * (.0030 * np.exp(-((ax - .021) / .0042) ** 2)))[:, None]
        # jaw: everything below the line between the lips and the ear lobes turns about the jaw joint
        if jaw > .002:
            my = -.0620 + .0014 * np.clip(ax / .025, 0, 1.2) ** 2 + .30 * np.clip(ax - .030, 0, .04)
            soft = .0009 + .032 * _st(.018, .040, ax)
            w = _st(soft, -soft, g[:, 1] - my) * _st(-.045, .012, g[:, 2])
            t = w * jaw * .22
            y, z = r[:, 1] + .012, r[:, 2] + .004
            d[:, 1] += y * (np.cos(t) - 1) - z * np.sin(t) + 0
            d[:, 2] += z * (np.cos(t) - 1) + y * np.sin(t)
            d[:, 1] += ul * jaw * .0016
        o = p + d
        # lids: turn about the centre of the eyeball
        E = EYE * np.stack([np.where(sg == 0, 1, sg), 1 + 0 * ax, 1 + 0 * ax], 1)
        X, Y, Z = ax - EYE[0], r[:, 1] - EYE[1], r[:, 2] - EYE[2]
        R = np.sqrt(X * X + Y * Y + Z * Z)
        m = (np.abs(X) < .0165) & (np.abs(Y) < .0135) & (Z > 0) & (R > RE - .0007) & (R < RE + .0075)
        if m.any():
            x, y = X[m], Y[m] - X[m] * (.115 if s.fem else .075)
            up, lo = np.interp(x + .0010, s.u, s.up - s.u * (.115 if s.fem else .075)), np.interp(x + .0010, s.u, s.lo - s.u * (.115 if s.fem else .075))
            gap = up - lo
            fall = _st(.0165, .0125, np.abs(x))
            down = gap * min(1., blink * .96 + (1 - blink) * (.24 * squint + np.clip(-gaze[1] * .8, -.12, .55)))       # the upper lid follows the look
            rise = gap * (.24 * squint * (1 - blink) + .04 * blink) + 0 * gap
            mid = .5 * (up + lo)
            dy = np.where(y > mid, -down * _st(.0118, .0, y - up), rise * _st(-.0090, .0, y - lo)) * fall
            q0, z0 = Y[m], Z[m]
            rad = np.sqrt(q0 * q0 + z0 * z0)
            th = np.arctan2(q0, z0)
            t1 = np.arcsin(np.clip((q0 + dy) / rad, -1, 1))
            t1 = np.where(np.abs(q0) < rad * .999, t1, th) - th
            P = p[m] - E[m]                                                          # hairs swing with their root
            c1, s1 = np.cos(t1), np.sin(t1)
            Q = np.stack([P[:, 0], P[:, 1] * c1 + P[:, 2] * s1, P[:, 2] * c1 - P[:, 1] * s1], 1)
            o[m] = Q + E[m] + d[m]
        return o

    def mesh(s, v, n, q, gaze):
        """moved vertices and normals of the head, how far the lips are open there"""
        o, nn = np.array(v, F), np.array(n, F)
        o[s.i] = s.move(v[s.i], q, gaze)
        fn = lambda a: np.cross(a[s.t[:, 1]] - a[s.t[:, 0]], a[s.t[:, 2]] - a[s.t[:, 0]])
        a, b = fn(o), fn(np.asarray(v))
        acc = lambda f: nz(np.stack([sum(np.bincount(s.t[:, c], f[:, e], len(v)) for c in range(3)) for e in range(3)], 1))
        k = np.zeros(len(v), bool)
        k[s.i] = True
        nn[k] = nz(nn[k] + (acc(a) - acc(b))[k]).astype(F)
        return o, nn, np.full(len(v), min(1., float(q[6]) * 1.6 + .25 * float(q[8]) + .3 * max(0., float(q[7]))), F)
