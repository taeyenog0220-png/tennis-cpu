"""Detailed sculpture of the two athletes: muscles, faces, eyes, hair strands, hands, shoes, tailoring.
All of it is formulas (signed distances, lofted cross sections, gaussian muscle bumps); nothing is loaded."""
import numpy as np
from body import (nz, smin, smax, rcone, ellip, rot, surface_nets, grad, prim_sdf, cut, B_PEL, B_MID, B_CHE, B_NECK, B_THL, B_THR, B_UAL, B_UAR)
from player import (PEL, HPL, HPR, NCK, SHL, SHR, HED, ELL, ELR, WRL, WRR, KNL, KNR, ANL, ANR)

F = np.float32


# ------------------------------------------------------------------------------------------------- limbs and torso
def limb(p, a, b, side, T, Rx, Rz, bumps, front=(0, 0, 1.)):
    """lofted limb from a to b. T: stations 0..1, Rx/Rz: lateral and front-back radii there.
    bumps: (t, angle, height, st, sangle) with angle 0 = front, 90 = outer side, 180 = back"""
    L = np.linalg.norm(b - a)
    u = (b - a) / L
    z = nz(np.asarray(front) - u * (np.asarray(front) @ u))
    x = np.cross(u, z)
    x = x * np.sign(x[0] * side + 1e-9)
    q = (p - a).astype(F)
    t = q @ u.astype(F) / L
    q = q - np.clip(t, 0, 1)[:, None] * (u * L).astype(F)
    rho = np.sqrt((q * q).sum(1)) + 1e-6
    th = np.arctan2(q @ x.astype(F), q @ z.astype(F))
    rx, rz = np.interp(t, T, Rx), np.interp(t, T, Rz)
    r = 1 / np.sqrt((np.sin(th) / rx) ** 2 + (np.cos(th) / rz) ** 2)
    near = rho < r + .05
    tn, hn = t[near], th[near]
    e = np.zeros(len(tn), F)
    for t0, an, h, st, sa in bumps:
        d = np.abs(hn - np.radians(an))
        d = np.minimum(d, 2 * np.pi - d)
        e += h * np.exp(-.5 * ((tn - t0) / st) ** 2 - .5 * (d / np.radians(sa)) ** 2)
    r[near] += e
    return (rho - r) * .92


THIGH = ((0, .2, .4, .6, .8, .92, 1), (.088, .086, .080, .071, .061, .056, .054), (.090, .090, .083, .073, .062, .057, .055))
THIGH_B = [(.42, 8, .0065, .22, 26), (.55, 62, .0070, .20, 24), (.80, -48, .0095, .075, 24), (.76, 52, .0050, .08, 22), (.45, 165, .0070, .22, 24),
           (.50, -160, .0065, .22, 24), (.60, 104, -.0035, .22, 10), (.30, -75, .0050, .2, 30), (.985, 0, .0075, .035, 34), (.90, 0, -.0040, .025, 40), (.95, 118, .0035, .06, 12), (.95, -118, .0035, .06, 12)]
SHANK = ((0, .1, .25, .4, .6, .8, .93, 1), (.052, .049, .051, .048, .039, .0315, .0305, .0315), (.054, .051, .054, .051, .042, .0350, .0345, .0360))
SHANK_B = [(.24, -142, .0110, .10, 30), (.21, 140, .0085, .10, 28), (.20, 180, -.0030, .11, 11), (.46, 112, .0040, .12, 24), (.46, -112, .0040, .12, 24),
           (.30, 40, .0040, .16, 20), (.075, 0, .0050, .028, 24), (.82, 180, .0070, .12, 15), (.86, 128, -.0040, .08, 20), (.86, -128, -.0040, .08, 20),
           (.985, 88, .0065, .022, 20), (.970, -88, .0070, .022, 20), (.45, -28, -.0020, .2, 22)]
UPARM = ((0, .15, .35, .55, .8, 1), (.049, .050, .045, .0425, .0385, .0380), (.050, .051, .047, .0455, .0400, .0360))
UPARM_B = [(.10, 82, .0125, .15, 48), (.12, 20, .0060, .13, 28), (.12, 150, .0060, .14, 28), (.40, 88, -.0050, .05, 34), (.56, -8, .0110, .16, 34), (.42, 158, .0085, .16, 30),
           (.48, -160, .0070, .18, 28), (.66, 86, -.0030, .13, 14), (.62, -82, -.0030, .16, 16), (.70, 180, -.0030, .06, 22), (1.0, 180, .0060, .04, 24), (.98, -88, .0050, .03, 20), (.98, 88, .0040, .03, 20)]
FOARM = ((0, .18, .4, .65, .85, 1), (.0385, .0420, .0375, .0310, .0275, .0275), (.0370, .0410, .0355, .0280, .0225, .0205))
FOARM_B = [(.15, 62, .0075, .13, 32), (.22, -55, .0060, .15, 32), (.25, 150, .0045, .18, 26), (.30, 105, -.0025, .16, 12), (.92, 6, .0016, .10, 7), (.92, -14, .0014, .10, 6),
           (.97, 140, .0040, .025, 20), (.55, 0, -.0020, .2, 14)]


def scale(prof, bumps, g, b):
    return prof[0], [r * g for r in prof[1]], [r * g for r in prof[2]], [(t, a, h * b, st, sa) for t, a, h, st, sa in bumps]


def sculpt(pl, x, P, fem):
    """full-detail body surface as a distance function"""
    k = pl.k
    hy, ny = x[HPL][1], x[NCK][1]
    H = ny - hy
    v = lambda X, Y, Z: np.array([X * k, hy + H * Y, Z * k])
    ga, gl = (.80, .905) if fem else (1.08, 1.02)
    ba, bl = (.60, .90) if fem else (1.12, 1.26)
    Y = np.array([-.30, -.15, 0, .12, .28, .42, .56, .70, .82, .91, .97, 1.03]) * H + hy
    if fem:
        X = np.array([.120, .160, .172, .160, .130, .122, .132, .146, .142, .122, .080, .052]) * k
        Z = np.array([.080, .108, .112, .104, .090, .084, .092, .100, .092, .074, .060, .050]) * k
        zc = np.array([-.012, -.020, -.018, -.008, .002, .004, .002, .000, -.006, -.012, -.012, -.010]) * k
    else:
        X = np.array([.118, .152, .158, .149, .136, .137, .154, .174, .178, .158, .092, .062]) * k
        Z = np.array([.085, .106, .107, .097, .090, .092, .103, .113, .108, .087, .070, .058]) * k
        zc = np.array([-.010, -.016, -.012, -.004, .002, .004, .000, -.004, -.010, -.014, -.014, -.012]) * k

    def torso(p):
        y = p[:, 1]
        rx, rz, z0 = np.interp(y, Y, X), np.interp(y, Y, Z), np.interp(y, Y, zc)
        z = p[:, 2] - z0
        a, b = np.abs(p[:, 0]) / rx, np.abs(z) / rz
        n = 2.35
        g = (a ** n + b ** n) ** (1 / n) + 1e-6
        d = np.sqrt(p[:, 0] ** 2 + z * z) * (1 - 1 / g)
        over = np.maximum(y - Y[-1], 0) + np.maximum(Y[0] - y, 0)
        d = np.sqrt(np.maximum(d, 0) ** 2 + over ** 2) + np.minimum(d, 0) * (over == 0)
        t = (y - hy) / H
        lat = np.abs(p[:, 0]) / k
        G = lambda q, c, s: np.exp(-.5 * ((q - c) / s) ** 2)
        fr, bk = np.clip(z / rz * 2, 0, 1), np.clip(-z / rz * 2, 0, 1)
        m = np.zeros_like(d)
        m -= .010 * bk * G(lat, 0, .012) * np.clip((t + .02) / .1, 0, 1) * np.clip((1.02 - t) / .2, 0, 1)                      # spine furrow
        m += .007 * bk * G(lat, .034, .016) * G(t, .28, .22)                                                              # erectors
        m += .008 * bk * G(lat, .100, .040) * G(t, .78, .10)                                                               # shoulder blades
        m += .020 * bk * G(lat, .070, .042) * G(t, -.12, .13)                                                              # glutes
        if fem:
            m += .004 * fr * G(lat, .0, .10) * G(t, .95, .03)
        else:
            m += .0085 * fr * G(lat, .080, .042) * G(t, .775, .070)                                                         # pectorals
            m -= .008 * fr * G(lat, 0, .011) * G(t, .62, .26)
            m -= .005 * fr * G(lat, .085, .050) * G(t, .665, .018)
            m += .0060 * fr * G(lat, .036, .017) * (.45 + .55 * np.cos((t - .055) * 2 * np.pi / .145)) * G(t, .36, .17)
            m -= .0045 * fr * G(lat, .070, .009) * G(t, .34, .18)
            m += .0050 * fr * G(lat, .105, .022) * G(t, .22, .12)               # abdominals
            m += .002 * np.clip(1 - fr - bk, 0, 1) * G(t, .66, .11)
        m += .0045 * fr * np.exp(-.5 * ((t - (.925 + .20 * lat)) / .012) ** 2) * np.clip((lat - .015) / .02, 0, 1) * (lat < .16)          # collar bones
        m -= .006 * fr * G(lat, 0, .012) * G(t, .955, .025)                                                                # notch
        return d - m * k

    def body(p):
        d = torso(p)
        if fem:
            q = p.copy()
            q[:, 0] = np.abs(q[:, 0])
            d = smin(d, ellip(q, v(.068, .655, .066), np.array([.060, .056, .050]) * k), .030 * k)
        for s, SH, EL, WR, HP, KN, AN in ((1, SHL, ELL, WRL, HPL, KNL, ANL), (-1, SHR, ELR, WRR, HPR, KNR, ANR)):
            m = p[:, 0] * s > -.03
            q = p[m]
            e = d[m]
            u = limb(q, x[SH], x[EL], s, *scale(UPARM, UPARM_B, ga * k, ba * k))
            f = limb(q, x[EL], x[WR], s, *scale(FOARM, FOARM_B, ga * k * (1.03 if fem else 1), ba * k))
            arm = smin(u, f, .012)
            # trapezius slope, front deltoid / chest web and lat web to the arm
            e = smin(e, rcone(q, v(s * .030, 1.05, -.022), v(s * .135, .945, -.014), (.030 if fem else .042) * k, (.028 if fem else .036) * k), .045 * k)
            e = smin(e, arm, .042 * k)
            t = limb(q, x[HP] + (0, .0, 0), x[KN], s, *scale(THIGH, THIGH_B, gl * k, bl * k))
            c = limb(q, x[KN], x[AN], s, *scale(SHANK, SHANK_B, (gl * .97 if fem else 1.0) * k, bl * k))
            leg = smin(t, c, .012)
            d[m] = smin(e, leg, .035 * k)
        # neck with sternomastoid cords and larynx
        n0, n1 = x[NCK] + (0, -.03 * k, -.010 * k), x[NCK] + (0, .150 * k, .016 * k)
        d = smin(d, rcone(p, n0, n1, (.047 if fem else .058) * k, (.042 if fem else .052) * k), .035 * k)
        q = p.copy()
        q[:, 0] = np.abs(q[:, 0])
        d = smin(d, rcone(q, x[NCK] + np.array([.012, -.020, .040]) * k, x[NCK] + np.array([.050, .115, -.004]) * k, .0085 * k, .012 * k), .014 * k)
        if not fem:
            d = smin(d, ellip(p, x[NCK] + np.array([0, .062, .056]) * k, np.array([.009, .013, .010]) * k), .012 * k)
        # clothes hang on the collision body: never let the skin reach through them
        dp = prim_sdf(P, p)
        up = np.interp(p[:, 1], (ny - .22 * k, ny - .15 * k), (-.001, .001 if fem else .005))          # chest: free above the neck line
        kh = x[KNL][1] + (.19 * k if fem else .06)
        slack = np.where(p[:, 1] > hy + .02, np.interp(np.abs(p[:, 0]) / k, (.15, .20), (0, 1)) * (.012 - up) + up, np.interp(p[:, 1], (kh, kh + .05), (.012, -.003))).astype(F)
        d = smax(d, dp - slack, .005)
        tor = prim_sdf(P, p, (B_PEL, B_MID))
        return smax(d, np.where(p[:, 1] < x[KNL][1] + .10, -1., np.minimum(tor, dp) - .005 - .03 * np.clip((np.abs(p[:, 0]) - .20 * k) / .03, 0, 1)
                                - .03 * np.clip((p[:, 1] - (ny - .16 * k)) / .05, 0, 1)), .004)
    return body


def body_attr(x, v, k):
    """0..1 blush at knees, elbows and shins"""
    a = np.zeros(len(v), F)
    for j, r in ((KNL, .050), (KNR, .050), (ELL, .038), (ELR, .038)):
        a = np.maximum(a, np.exp(-((v - x[j]) ** 2).sum(1) / (r * k) ** 2 * .6))
    return a[:, None]


# Muscles: (name, limb, station, angle, height, spread along, spread around, slide). A muscle keeps its volume: shorter means thicker, and its belly moves
# towards the origin (slide, as a share of the limb). The narrow ones are tendons: they come out of the skin only under load.
MUSCLES = [('biceps', 'u', .54, -8, .0125, .15, 32, -.10), ('triceps lateral', 'u', .38, 138, .0070, .15, 26, -.05), ('triceps long', 'u', .44, -152, .0075, .17, 28, -.05), ('brachialis', 'u', .72, 62, .0040, .12, 20, -.05),
           ('deltoid front', 'u', .10, 22, .0060, .12, 24, 0.), ('deltoid side', 'u', .11, 78, .0080, .13, 26, 0.), ('deltoid back', 'u', .12, 138, .0060, .13, 26, 0.),
           ('flexors', 'f', .22, -55, .0062, .14, 34, -.05), ('extensors', 'f', .20, 78, .0062, .14, 30, -.05), ('brachioradialis', 'f', .10, 28, .0065, .12, 18, -.03),
           ('rectus', 't', .46, 4, .0070, .20, 22, -.05), ('vastus lateralis', 't', .56, 60, .0080, .18, 26, -.04), ('vastus medialis', 't', .80, -46, .0095, .075, 22, -.03), ('hamstrings', 't', .50, 178, .0085, .20, 42, -.06), ('adductors', 't', .24, -84, .0045, .16, 28, 0.),
           ('gastrocnemius medial', 's', .24, -146, .0105, .10, 27, -.035), ('gastrocnemius lateral', 's', .21, 144, .0085, .095, 25, -.035), ('soleus', 's', .48, 180, .0040, .13, 46, 0.), ('tibialis', 's', .30, 34, .0045, .17, 15, 0.),
           ('biceps tendon', 'u', .97, -6, .0045, .055, 10, 0.), ('triceps tendon', 'u', .86, 180, -.0030, .09, 24, 0.), ('wrist tendon a', 'f', .90, 8, .0020, .10, 6, 0.), ('wrist tendon b', 'f', .90, -13, .0018, .10, 5, 0.), ('back of hand', 'f', .95, 176, .0014, .07, 12, 0.),
           ('hamstring tendon a', 't', .95, 148, .0060, .07, 9, 0.), ('hamstring tendon b', 't', .95, -150, .0060, .07, 9, 0.), ('iliotibial band', 't', .78, 96, -.0040, .16, 9, 0.), ('quadriceps tendon', 't', .90, 2, -.0035, .035, 22, 0.),
           ('achilles', 's', .86, 180, .0040, .09, 11, 0.), ('patellar tendon', 's', .035, 0, .0040, .030, 11, 0.)]
NM = len(MUSCLES)


def muscle_table(x, v, w):
    """bulge of every skin point for each limb muscle; the second half tells how the bulge changes when the belly slides along the limb"""
    D = np.zeros((len(v), 4 * NM), F)
    J = dict(u=((SHL, ELL, 4, 23), (SHR, ELR, 5, 24)), f=((ELL, WRL, 6, 23, 17, 19), (ELR, WRR, 7, 24, 18, 20)), t=((HPL, KNL, 10, 25), (HPR, KNR, 11, 26)), s=((KNL, ANL, 12, 25), (KNR, ANR, 13, 26)))
    for i, (_, lb, t0, an, h, st, sa, slide) in enumerate(MUSCLES):
        for j, (a, b, *bone) in enumerate(J[lb]):
            side = 1 if j == 0 else -1
            u = x[b] - x[a]
            L = np.linalg.norm(u)
            u = u / L
            z = nz(np.array([0, 0, 1.]) - u * u[2])
            c = np.cross(u, z)
            c = c * np.sign(c[0] * side + 1e-9)
            q = v - x[a]
            t = q @ u / L
            th = np.arctan2(q @ c, q @ z)
            d = np.abs(th - np.radians(an))
            d = np.minimum(d, 2 * np.pi - d)
            e = (t - t0) / st
            g = h * np.exp(-.5 * e ** 2 - .5 * (d / np.radians(sa)) ** 2) * np.clip(w[:, bone].sum(1) * 1.6, 0, 1)
            D[:, 2 * i + j] = g
            D[:, 2 * NM + 2 * i + j] = g * np.clip(e, -2.5, 2.5) / st * slide
    return D


def activation(X, acc=None):
    """what every limb muscle does: thickness from its present length (volume is kept), plus tension from what the limb has to accelerate (m/s2, gravity included)"""
    a = np.zeros((NM, 2))
    ang = lambda p, q, r: np.arccos(np.clip(nz(X[p] - X[q]) @ nz(X[r] - X[q]), -1, 1))
    pull = lambda j, m: 0. if acc is None else min(1., np.linalg.norm(acc[j] + [0, 9.81, 0]) * m)
    swell = lambda short: (1 - np.clip(short, -.25, .45)) ** -.5 - 1                 # radius of a spindle of constant volume that got shorter by this share
    ix = {m[0]: i for i, m in enumerate(MUSCLES)}
    up = nz(X[NCK] - X[PEL])
    out = nz(X[SHL] - X[SHR])
    fwd = np.cross(out, up)
    for j in (0, 1):
        SH, EL, WR, HP, KN, AN, TO = ((SHL, ELL, WRL, HPL, KNL, ANL, 15), (SHR, ELR, WRR, HPR, KNR, ANR, 16))[j]
        e, k, f = np.pi - ang(SH, EL, WR), np.pi - ang(HP, KN, AN), ang(KN, AN, TO)
        arm, leg = pull(WR, 1 / 260.), pull(HP, 1 / 45.)
        ua, th = nz(X[EL] - X[SH]), nz(X[KN] - X[HP])
        raised, ahead, hip = np.clip(ua @ up + 1, 0, 1.6), ua @ fwd, th @ fwd                    # arm away from the side; arm and thigh in front of the body
        m = lambda n, v: a.__setitem__((ix[n], j), v)
        S = 3.4                                                                              # the table gives the height of a muscle that has shortened by a third
        m('biceps', S * swell(.17 * e - .10) + .55 * arm * np.clip(e, .3, 1)), m('brachialis', S * swell(.14 * e - .08) + .5 * arm)
        for n, q in (('triceps lateral', .14), ('triceps long', .12)):
            m(n, S * swell(.16 - q * e) + .6 * arm * np.clip(1.6 - e, 0, 1))
        m('deltoid front', .8 * raised * np.clip(.5 + ahead, 0, 1) + .4 * arm), m('deltoid side', .7 * raised + .3 * arm), m('deltoid back', .8 * raised * np.clip(.5 - ahead, 0, 1) + .4 * arm)
        g = .60 if j else .12                                                    # the right hand holds the racket
        m('flexors', g + .7 * arm), m('extensors', g * .9 + .7 * arm), m('brachioradialis', .35 * g + S * swell(.13 * e - .06) + .4 * arm)
        kn = np.clip(k / 1.3, 0, 1)
        m('rectus', S * swell(.10 * hip + .04 - .09 * k) + .75 * leg * (.3 + kn)), m('vastus lateralis', .25 + .9 * leg * (.3 + kn) - .25 * kn), m('vastus medialis', .35 * (1 - kn) + .9 * leg * (.2 + kn))
        m('hamstrings', S * swell(.15 * k - .12 * hip - .05) + .4 * leg), m('adductors', .3 + .5 * leg)
        pt = np.clip((f - 1.6) / .7, -.4, 1)                                           # pointed foot: the calf is short
        for n, q in (('gastrocnemius medial', 1.), ('gastrocnemius lateral', .9)):
            m(n, q * (S * swell(.20 * pt + .05 * k) + .55 * leg))
        m('soleus', .5 * max(pt, 0) + .5 * leg), m('tibialis', .5 * np.clip(-pt * 2, 0, 1) + .3 * (1 - leg))
        m('biceps tendon', np.clip(e - .5, 0, 1) * (.35 + .65 * arm)), m('triceps tendon', .8 * np.clip(1 - e, 0, 1))
        m('wrist tendon a', g + .8 * arm), m('wrist tendon b', g + .8 * arm), m('back of hand', g + .5 * arm)
        for n in ('hamstring tendon a', 'hamstring tendon b'):
            m(n, np.clip(k - .25, 0, 1) * (.5 + .5 * leg))
        m('iliotibial band', .3 + .7 * leg), m('quadriceps tendon', leg * (1 - .5 * kn)), m('achilles', .4 + .6 * leg), m('patellar tendon', .3 + .7 * leg * kn)
    a = np.clip(a, -.45, 1.3)
    return np.concatenate([a.ravel(), (a * np.clip(a, 0, 1.3)).ravel()])




# ------------------------------------------------------------------------------------------------- head
RE = .0119


def eye_mesh(n=26):
    """unit eyeball around its own centre, +z = gaze, with the corneal bulge"""
    a, b = np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    A, Bb = np.meshgrid(a, b, indexing='ij')
    r = RE * (1 + .055 * np.exp(-(A / .42) ** 4))
    v = np.stack([r * np.sin(A) * np.cos(Bb), r * np.sin(A) * np.sin(Bb), r * np.cos(A)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(2 * n), indexing='ij')
    i, j = i.ravel(), j.ravel()
    m = 2 * n
    q = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + (j + 1) % m, i * m + (j + 1) % m], 1)
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    nn = np.stack([sum(np.bincount(t[:, c], fn[:, d], len(v)) for c in range(3)) for d in range(3)], 1)
    nn = nz(nn)
    nn[:m], nn[-m:] = (0, 0, 1), (0, 0, -1)
    return v.astype(F), t, nn.astype(F)


# ------------------------------------------------------------------------------------------------- hair
from face import hairline, head_sdf, head_mesh, lid_open, EYE, RE          # noqa: E402


SK_C, SK_R = np.array([0, .0325, -.0130]), np.array([.0757, .0880, .0982])
KNOT = np.array([0, .070, -.119])


def project(f, p, off, it=5):
    """walk points onto the iso-surface f = off"""
    p = np.asarray(p, F)
    for _ in range(it):
        p = p - ((f(p) - off)[:, None] * grad(f, p, .001)).astype(F)
    return p


def hair_strands(fem):
    """individual hairs as capsule chains in head coordinates: (points m,n,3), radius"""
    rng = np.random.default_rng(11 + fem)
    f = head_sdf(fem)
    u = nz(rng.normal(size=(110000, 3)))
    p = SK_C + u * SK_R
    h = hairline(p, fem)
    out = []
    if fem:
        m = h > rng.uniform(-.0035, .006, len(h)) ** 1
        q = p[m & (h < .014) & (p[:, 2] > -.03)]
        p = np.concatenate([p[m][:24000], q[:6000]])
        p = project(f, p, .0008, 3).astype(float)
        a = nz((p - SK_C) / SK_R)
        b = nz((KNOT - SK_C) / SK_R)
        n = 9
        w = np.arccos(np.clip(a @ b, -1, 1))[:, None, None]
        t = np.linspace(0, 1, n)[None, :, None]
        s = (np.sin((1 - t) * w) * a[:, None] + np.sin(t * w) * b) / np.sin(w)
        crown = np.clip((p[:, 1:2, None] - .05) / .06, 0, 1) * np.sin(np.pi * t)
        lift = 1.030 + .035 * rng.random((len(p), 1, 1)) ** 2 + .030 * t ** 3 + .045 * crown      # combed back loosely, with some height
        lift = np.where(t < .12, 1.010 + .02 * t / .12, lift)
        q = SK_C + s * SK_R * lift
        q += rng.normal(0, .0007, (len(p), 1, 3)) * np.sin(np.pi * t) + .0006 * np.sin(t * 9 + rng.uniform(0, 6, (len(p), 1, 1)))
        q = q + rng.normal(0, .0050, (len(p), 1, 3)) * t ** 4
        low = np.where(t < .1, .0012, .0026 + .0022 * rng.random((len(p), 1, 1)))
        low = np.broadcast_to(low, (len(p), n, 1)).reshape(-1)
        Q = q.reshape(-1, 3).astype(F)
        for _ in range(3):                                         # comb over the skull, never through it
            Q = Q + np.maximum(low - f(Q), 0)[:, None].astype(F) * grad(f, Q, .001)
        q = Q.reshape(-1, n, 3).astype(float)
        out.append((q, .00012))
        # fly-aways and baby hair at the temples
        m = rng.choice(len(p), 240, replace=False)
        g = q[m] + nz(q[m] - SK_C) * (.012 * t ** 2 * rng.random((240, 1, 1))) + rng.normal(0, .004, (240, 1, 3)) * t
        out.append((g, .00014))
        # knot wound around the band
        k = 900
        th, ph = rng.uniform(0, 2 * np.pi, (k, 1)), rng.uniform(-.8, .8, (k, 1))
        tt = np.linspace(0, 1.6, 7)[None]
        r = .0125 + .0035 * rng.random((k, 1)) - .003 * ph ** 2
        loop = np.stack([r * np.cos(th + tt), r * np.sin(th + tt), np.broadcast_to(ph * .010, (k, 7)) + 0], -1) + KNOT + (0, -.002, -.010)
        out.append((loop, .00030))
    else:
        u = nz(rng.normal(size=(150000, 3)))
        p = SK_C + u * SK_R
        h = hairline(p, fem)
        az = np.arctan2(p[:, 0], p[:, 2] + .010)
        edge = .0040 * np.sin(az * 23) + .0030 * np.sin(az * 57 + 1)
        band = np.abs(p[:, 1] - band_line(p)) < .0150
        m = (h > rng.uniform(-.002, .007, len(h)) + edge * (p[:, 2] > .02)) & ~band
        p = project(f, p[m][:21000], .0002, 3).astype(float)
        nn = grad(f, p.astype(F), .002).astype(float)
        up = np.clip((p[:, 1:2] - band_line(p)[:, None] - .010) / .030, 0, 1)                 # 0 short sides .. 1 long top
        up = up * up * (3 - 2 * up)
        c0 = nz(rng.normal(size=(700, 3)) + [0, .8, 0])                                        # locks: neighbouring hairs share a direction
        own = np.empty(len(p), int)
        for i in range(0, len(p), 3000):
            own[i:i + 3000] = np.argmax(nz(p[i:i + 3000] - SK_C) @ c0.T, 1)
        lock = rng.normal(0, 1, (700, 3))[own]
        down = np.array([0, -1., -.30])
        comb = np.stack([.55 + .25 * np.sin(p[:, 0] * 60), np.full(len(p), .10), -.95 + 0 * p[:, 0]], 1)     # swept back from the forehead and to one side
        comb = nz(comb + lock * .30)
        dr = nz(down * (1 - up) + comb * up + rng.normal(0, .10, p.shape))
        dr = nz(dr - nn * (dr * nn).sum(1, keepdims=True))
        front = np.clip((p[:, 2:3] - .015) / .06, 0, 1) * up
        L = (.0105 + .036 * up + .012 * front) * rng.uniform(.72, 1.08, (len(p), 1)) * (1 + .16 * lock[:, :1]) * np.clip((p[:, 1:2] + .075) / .05, .35, 1)
        n = 8
        t = np.linspace(0, 1, n)
        rise = (.26 + .55 * up + .75 * front)
        q = np.empty((len(p), n, 3))
        q[:, 0] = p
        dd = nz(nn * rise + dr * .75)
        for j in range(1, n):
            q[:, j] = q[:, j - 1] + dd * L / (n - 1)
            dd = nz(dd + (dr * .30 - nn * .12 * (1 + front) + np.array([0, -.05, 0]) + lock * .05 * up) + rng.normal(0, .035, dd.shape))
        tip = np.zeros((700, 3))
        cnt = np.bincount(own, minlength=700)[:, None] + 1e-9
        for a in range(3):
            tip[:, a] = np.bincount(own, q[:, -1, a], 700)
        tip = (tip / cnt)[own]
        q += (tip[:, None] - q) * (t ** 2)[None, :, None] * (.42 * up)[:, None]
        Q = q.reshape(-1, 3).astype(F)
        low = np.maximum(.0004 + .0022 * t[None, :] * rng.random((len(p), 1)), 0).reshape(-1) + .0052 * (np.abs(Q[:, 1] - band_line(Q)) < .0175)
        for _ in range(3):
            Q = Q + np.maximum(low - f(Q), 0)[:, None].astype(F) * grad(f, Q, .001)
        out.append((Q.reshape(-1, n, 3).astype(float), .000050 * 2.6))
    # eyebrows: short hairs along an arc, growing outwards
    n = 330 if fem else 600
    t = rng.random(n)
    th = (.0017 if fem else .0029) * (1 - .65 * t ** 1.6) * (.5 + .5 * np.minimum(t / .12, 1))
    X = .0135 + .0345 * t
    Yb = (.0275 if fem else .0243) + (.0062 if fem else .0033) * np.sin(np.clip(t * 1.25, 0, 1.3) * np.pi / 1.55) - (.0035 * t ** 3 if fem else .0012 * t ** 3 - .0028 * t) + rng.uniform(-1, 1, n) * th
    p = np.stack([X, Yb, np.full(n, .1)], 1)
    for _ in range(9):                                             # drop onto the skin along z
        p[:, 2] -= f(p.astype(F))
    ang = np.radians(np.interp(t, (0, .25, 1), (72, 30, -14))) + rng.normal(0, .16, n)
    d = np.stack([np.cos(ang), np.sin(ang), -.32 * np.ones(n)], 1)
    L = rng.uniform(.0045, .0075, (n, 1)) * (1 if fem else .85)
    e = p + d * L
    e = project(f, e, .0009, 2)
    q = np.stack([p, (p + e) / 2 + (0, 0, .0006), e], 1)
    out.append((np.concatenate([q, q * [-1, 1, 1]]), .00013 if fem else .00011))
    # lashes on both lid rims
    n = 74
    for up in (1, 0):
        X = np.linspace(-.0138, .0140, n) * (1 if fem else 1.045)
        s = np.clip(1 - (X / (.0148 if fem else .0155)) ** 2, 0, 1)
        Yl = ((.0049 if fem else .0056) * s ** .62) if up else (-(.0039 if fem else .0036) * s ** .85)
        Yl = Yl + X * .10
        z = np.sqrt(np.maximum((RE + .0014) ** 2 - X ** 2 - Yl ** 2, 1e-9))
        p = EYE + np.stack([X, Yl, z], 1)
        L = ((.0078 if fem else .0055) if up else .0040) * (.7 + .3 * np.clip(X / .012, -1, 1)) * rng.uniform(.8, 1.1, n)
        d = np.stack([X * 26, np.full(n, .02 if up else -.55), np.full(n, .95)], 1)
        d = nz(d + rng.normal(0, .13, d.shape))
        e = p + d * L[:, None] + np.stack([0 * X, (.45 if up else -.1) * L, 0 * X], 1)
        q = np.stack([p, p + d * L[:, None] * .55, e], 1)
        out.append((np.concatenate([q, q * [-1, 1, 1]]), .000095 if up else .00006))
    return [(a.astype(F), r) for a, r in out]


def hair_base(fem):
    """dark underlayer that closes the gaps between the strands"""
    f = head_sdf(fem)

    def g(p):
        h = hairline(p, fem)
        d = f(p) - .0002 - (.0022 + .0040 * fem * np.clip((p[:, 1] - .07) / .04, 0, 1)) * np.clip((h - .002) / .02, 0, 1)
        if fem:
            d = np.minimum(d, ellip(p, KNOT + (0, -.002, -.008), (.0135, .0135, .0160)))
        d = smax(d, (.0025 - h) * .8, .002)
        ear = ellip(np.abs(p) * [1, 0, 0] + p * [0, 1, 1], (.080, .000, -.012), (.010, .034, .024))
        return smax(d, -ear, .002)
    v, t = surface_nets(g, (-.095, -.070, -.150), (.095, .130, .10), .0030)
    return v, t, grad(g, v, .001)


def band_line(p):
    """height of the middle of the sweat band on the head"""
    return .0665 + .10 * (np.clip(p[:, 2], -.12, .10) - .09) * 1.45


def band_mesh():
    """terry sweat band around the forehead"""
    hs = head_sdf(False)

    def f(p):
        d0 = np.maximum(hs(p), ellip(p, (0, .036, -.012), (.0740, .0890, .0990)) * .0 - 9)
        y = np.abs(p[:, 1] - band_line(p))
        th = .0034 + .0010 * np.sqrt(np.clip(1 - (y / .0165) ** 2, 0, 1))
        ear = ellip(np.abs(p) * [1, 0, 0] + p * [0, 1, 1], (.082, .004, -.012), (.014, .036, .024))
        return smax(smax(smax(d0 - th, -d0 - .001, .001), y - .0165, .0022), -ear, .002)
    v, t = surface_nets(f, (-.095, -.020, -.125), (.095, .110, .125), .0021)
    return v, t, grad(f, v, .0008)


def cap_mesh():
    """six-panel cap with a curved bill"""
    hs = head_sdf(False)

    def f(p):
        q = p
        r = (.0830, .0930, .1055)
        hd = hs(p) - .0042
        az = np.arctan2(p[:, 0], p[:, 2] + .013)
        seam = np.abs(((az / (np.pi / 3) + .5) % 1) - .5) * (np.pi / 3) * np.hypot(p[:, 0], p[:, 2] + .013)
        d0 = smin(ellip(q, (0, .036, -.010), r), np.where(p[:, 1] > .035, hd, .05), .008)
        d = d0 + .0007 * np.exp(-(seam / .0014) ** 2) - .0006 * np.exp(-((seam - .0045) / .0022) ** 2)
        rim = .0500 + .10 * np.clip(-p[:, 2] - .02, 0, .1) * -.35
        d = smax(d, rim - p[:, 1], .0015)
        d = np.where(np.abs(p[:, 1] - rim - .012) < .0008, d + .0005, d)                           # sweat-band stitch line
        y = .0580 - 5.6 * p[:, 0] ** 2 - .16 * (p[:, 2] - .075) - .9 * (p[:, 2] - .075) ** 2
        rr = np.sqrt((p[:, 0] / .0760) ** 2 + ((p[:, 2] - .070) / .0920) ** 2)
        s2 = np.sqrt(1 + (11.2 * p[:, 0]) ** 2)
        b = smax(np.abs(p[:, 1] - y) / s2 - .0021, (rr - 1) * .070, .0020)
        b = np.maximum(b, -(d0 + .001))
        d = smin(d, b, .003)
        return np.minimum(d, ellip(p, (0, .1300, -.013), (.0065, .0035, .0065)))
    v, t = surface_nets(f, (-.095, .010, -.130), (.095, .140, .175), .0019)
    return v, t, grad(f, v, .0008)


def visor_mesh():
    """open sun visor: padded band and bill"""
    hs = head_sdf(True)

    def f(p):
        d0 = smin(ellip(p, (0, .036, -.013), (.0805, .0925, .1030)), np.where(p[:, 1] > .030, hs(p) - .0060, .05), .008)
        lift = .0600 + .10 * (p[:, 2] + .02) * .18
        w = .0165 + .0050 * np.clip((p[:, 2] - .02) / .07, 0, 1)
        d = smax(smax(d0 - .0010, -d0 - .0065, .001), np.abs(p[:, 1] - lift) - w, .0020)
        y = .0610 - 5.2 * p[:, 0] ** 2 - .20 * (p[:, 2] - .075) - .9 * (p[:, 2] - .075) ** 2
        rr = np.sqrt((p[:, 0] / .0770) ** 2 + ((p[:, 2] - .068) / .0900) ** 2)
        s2 = np.sqrt(1 + (10.4 * p[:, 0]) ** 2)
        b = smax(np.abs(p[:, 1] - y) / s2 - .0021, (rr - 1) * .070, .0020)
        b = np.maximum(b, -(d0 + .0008))
        return smin(d, b, .0035)
    v, t = surface_nets(f, (-.095, .005, -.130), (.095, .105, .175), .0019)
    return v, t, grad(f, v, .0008)


# ------------------------------------------------------------------------------------------------- hands
def hand_mesh(grip, k=1., fem=False):
    """returns verts, tris, normals, attribute (0..1 knuckle blush, 2 = finger nail)"""
    P, nails, kn = [], [], []
    g = .90 if fem else 1.03
    if grip:
        R0 = .0172
        for i, y in enumerate((.033, .011, -.011, -.031)):
            r = np.array([.0092, .0096, .0092, .0080])[i] * g
            A = np.radians([158, 118, 78, 38, 2, -36, -72, -100])
            rr = R0 + r * .86
            q = [np.array([np.cos(a) * (rr + .003 * (j in (1, 4))), y + .012 - .0052 * j * .55, np.sin(a) * (rr + .003 * (j in (1, 4)))]) for j, a in enumerate(A)]
            for j in range(len(q) - 1):
                P.append((q[j], q[j + 1], r * (1.10 if j in (1, 4) else .97), r * (.97 if j != 3 else 1.06), .0035))
            kn += [q[1], q[4]]
            o = nz(np.array([np.cos(A[-1]), 0, np.sin(A[-1])]))
            nails.append((q[-1] * .55 + q[-2] * .45 + o * r * .95, r * .78))
            P.append(((-.034, y * .90 + .010, .012 - .0015 * i), (-.036, y * .55 - .020, .002), r * 1.12, r * 1.15, .012))      # metacarpals
            kn.append(np.array([-.036, y * .90 + .010, .018]))
        P.append(((-.031, .024, -.008), (-.034, -.030, -.004), .0150 * g, .0165 * g, .012))
        P.append(((-.022, -.030, -.020), (-.010, .008, -.029), .0165 * g, .0140 * g, .012))           # thenar
        P.append(((-.010, .008, -.029), (.010, .034, -.0285), .0118 * g, .0102 * g, .006))
        P.append(((.010, .034, -.0285), (.026, .050, -.0140), .0102 * g, .0088 * g, .004))
        kn.append(np.array([.010, .036, -.038]))
        nails.append((np.array([.0265, .0520, -.0220]), .0085 * g))
        lo, hi = (-.085, -.11, -.06), (.06, .08, .055)
    else:
        for a in (-.0070, .0070):                                     # wrist: flat, the ends of ulna and radius side by side; it reaches into the forearm
            P.append(((a * 1.1, .058, -.001), (a, -.004, 0), .0188 * g, .0178 * g, .010))
        P.append(((-.0125, .010, -.010), (-.0120, .004, -.010), .0085 * g, .0080 * g, .008))          # head of the ulna
        P.append(((0, -.002, 0), (.002, -.020, .001), .0190 * g, .0190 * g, .014))
        for i, (X, L) in enumerate(((-.0270, .070), (-.0090, .080), (.0090, .075), (.0255, .058))):
            r = np.array([.0088, .0091, .0088, .0078])[i] * g
            a0 = np.array([X * .55, -.022, .0015])
            a = np.array([X, -.086 + .006 * (i == 3) - .003 * (i == 1), .002])
            b = a + (X * .16, -L * .46, .011 + .004 * i)
            c = b + (X * .02, -L * .30, .018 + .003 * i)
            e = c + (-X * .02, -L * .20, .014)
            P.append((a0, a, .0105 * g, .0100 * g, .013))
            P += [(a, b, r * 1.02, r * .93, .006), (b, c, r * 1.02, r * .86, .003), (c, e, r * .92, r * .80, .003)]
            kn += [a + (0, 0, -.009), b + (0, 0, -.007), c + (0, 0, -.006)]
            bk = nz(np.cross(e - c, [1., 0, 0]))
            bk = bk * np.sign(-bk[2] + 1e-9)
            nails.append((e * .75 + c * .25 + bk * r * .75, r * .80))
        P.append(((-.012, -.020, .010), (-.030, -.052, .016), .0165 * g, .0125 * g, .014))
        P.append(((-.030, -.052, .016), (-.043, -.078, .024), .0108 * g, .0098 * g, .005))
        P.append(((-.043, -.078, .024), (-.047, -.102, .033), .0098 * g, .0082 * g, .003))
        nails.append((np.array([-.0535, -.0985, .0285]), .0080 * g))
        P.append(((.014, -.030, .008), (.017, -.066, .009), .0135 * g, .0120 * g, .014))                 # hypothenar
        lo, hi = (-.08, -.19, -.035), (.06, .082, .080)

    def f(p):
        d = None
        for a, b, r1, r2, bl in P:
            q = rcone(p, a, b, r1, r2)
            d = q if d is None else smin(d, q, bl)
        for c, r in nails:                                           # nail plates stand slightly proud with a cuticle groove
            e = np.sqrt(((p - c.astype(F)) ** 2).sum(1))
            d = d + .0005 * np.exp(-((e - r) / .0009) ** 2) - .0003 * (e < r)
        return d
    v, t = surface_nets(f, lo, hi, .0024)
    n = grad(f, v, .0008)
    at = np.zeros(len(v), F)
    for c in kn:
        at = np.maximum(at, .85 * np.exp(-((v - c) ** 2).sum(1) / .0085 ** 2))
    for c, r in nails:
        at = np.where(((v - c) ** 2).sum(1) < r * r, 2., at)
    return (v * k).astype(F), t, n.astype(F), at[:, None]


def wrist(v):
    """share of every point of the open hand that turns with the forearm"""
    t = np.clip((v[:, 1] + .016) / .044, 0, 1)
    return (t * t * (3 - 2 * t)).astype(F)


# ------------------------------------------------------------------------------------------------- shoes
# a tennis shoe, built the way one is made: last and outline, cup sole, upper with welded overlays, padded collar, tongue, laces. Metres of a common size; z from heel to toe
OUTLINE = [(-.0795, 0, 0), (-.0770, .0140, 0), (-.0690, .0245, 0), (-.0540, .0325, 0), (-.0300, .0355, .0005), (.0000, .0352, .0010), (.0300, .0362, .0016), (.0600, .0405, .0030), (.0900, .0462, .0045), (.1150, .0485, .0055), (.1380, .0465, .0056),
           (.1600, .0400, .0046), (.1770, .0300, .0034), (.1890, .0180, .0024), (.1950, .0080, .0020), (.1965, 0, .0020)]                          # z, half width, middle line
CREST = [(-.08, .135), (.018, .135), (.040, .1160), (.060, .0985), (.080, .0835), (.105, .0690), (.130, .0600), (.150, .0550), (.170, .0490), (.185, .0420), (.20, .0340)]          # height of the upper over z


def _outline():
    """signed distance to the outline of the sole on a grid"""
    o = np.array(OUTLINE)
    u = np.linspace(0, len(o) - 1, 160)
    r = np.stack([np.interp(u, np.arange(len(o)), o[:, c]) for c in range(3)], 1)
    for _ in range(14):
        r[1:-1] = r[1:-1] * .5 + (r[:-2] + r[2:]) * .25
    p = np.concatenate([np.stack([r[:, 2] + r[:, 1], r[:, 0]], 1), np.stack([r[:, 2] - r[:, 1], r[:, 0]], 1)[::-1]])
    gx, gz = np.linspace(-.075, .085, 161), np.linspace(-.11, .23, 341)
    G = np.stack(np.meshgrid(gx, gz, indexing='ij'), -1).reshape(-1, 2)
    e, d = p - np.roll(p, 1, 0), np.full(len(G), 9.)
    ins = np.zeros(len(G), bool)
    for i in range(len(p)):
        a, b = p[i - 1], e[i]
        q = G - a
        t = np.clip(q @ b / (b @ b + 1e-12), 0, 1)
        d = np.minimum(d, ((q - t[:, None] * b) ** 2).sum(1))
        c = p[i]
        ins ^= ((a[1] > G[:, 1]) != (c[1] > G[:, 1])) & (G[:, 0] < b[0] * (G[:, 1] - a[1]) / (c[1] - a[1] + 1e-12) + a[0])
    d = np.sqrt(d) * np.where(ins, -1, 1)
    return d.reshape(161, 341).astype(F)


def shoe_parts(x, y, z):
    """welded overlays: how deep a point lies inside each (negative: outside). The same lines are drawn by shade.h"""
    ax = np.abs(x - .003)
    toe = z - .1545 + 7. * (x - .005) ** 2
    heel = np.minimum(-.034 - z + .55 * (y - .035), .0790 - y)
    s = z + .80 * y
    bar = np.minimum(np.minimum(.0036 - np.abs(((s - .0060) / .0185 + .5) % 1 - .5) * .0185, np.minimum(s - .0415, .1360 - s)), np.minimum(ax - .0230, .0800 - y))
    eye = np.minimum(.0052 - np.abs(ax - .0195), np.minimum(z - .0330, np.minimum(.0980 - z, y - .050)))
    return toe, heel, bar, eye


def shoe_mesh(pl, fem):
    """upright shoe tilted into the foot frame. 4th item: rest coordinates (metres / k), 5th: part code 0 shoe, 2 laces, 3 lining"""
    from body import tube
    k = pl.k
    h, L = pl.ankh, pl.foot
    tilt = np.arcsin((h - .03 * k) / L)
    O = _outline()
    cz, cy = np.array(CREST).T
    zz = np.linspace(-.08, .20, 281)
    cs = np.interp(zz, cz, cy)
    for _ in range(60):
        cs[1:-1] = cs[1:-1] * .5 + (cs[:-2] + cs[2:]) * .25
    st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

    def flat(x, z):
        i, j = np.clip((x + .075) / .001, 0, 159.99), np.clip((z + .11) / .001, 0, 339.99)
        a, b = i.astype(int), j.astype(int)
        i, j = i - a, j - b
        return (O[a, b] * (1 - i) + O[a + 1, b] * i) * (1 - j) + (O[a, b + 1] * (1 - i) + O[a + 1, b + 1] * i) * j
    rise = lambda z: .0135 * np.clip((z - .125) / .075, 0, 1) ** 2 + .0050 * np.clip((-z - .050) / .030, 0, 1) ** 2              # toe spring, bevelled heel

    def upper(x, y, z, od):
        """the shape of the foot: every horizontal slice is the outline, drawn in the more the closer it is to the crest"""
        top = np.interp(z, zz, cs)
        t = np.clip((y - .012) / (top - .012), 0, 1.4)
        w = np.interp(z, (.0, .10, .16, .196), (.0400, .0480, .0440, .0230))
        n = np.interp(z, (.02, .08, .16), (1.75, 1.95, 2.5))
        ins = w * (1 - np.clip(1 - t ** n, 0, 1) ** (1 / n)) + np.maximum(t - 1, 0) * .06
        waist = .0050 * st(.035, .075, y) * np.exp(-((z + .012) / .034) ** 2)                 # hollow below the ankles
        heel = .0045 * st(-.045, -.070, z) * np.exp(-((y - .086) / .018) ** 2)                 # the heel cup closes above the heel bone
        return (od + ins + .0022 + waist + heel) * .80

    def f(p):
        q = (p / k).astype(F)
        x, y, z = q.T
        od = flat(x, z)
        u = upper(x, y, z, od)
        toe, heel, bar, eye = shoe_parts(x, y, z)
        rim = .0745 + .0165 * st(-.030, -.074, z) + .20 * np.maximum(z - .004, 0)                 # edge of the collar: low at the ankles, a tab at the back, up to the tongue
        d = u - .0011 * st(-.0005, .0005, np.maximum(np.maximum(toe, heel), np.maximum(bar * 1., eye)))
        d = d + .0005 * np.exp(-((np.maximum(toe, heel) + .0022) / .0006) ** 2)
        d = d - .0034 * np.exp(-((y - rim + .011) / .0085) ** 2) * st(.040, .018, z)                             # padding of the collar
        ax = np.abs(x - .003)
        e = ((z - .0385) / .0112 + .5) % 1 - .5
        ey = np.sqrt((ax - .0195) ** 2 + (e * .0112) ** 2)
        on = (z > .0330) & (z < .0960) & (y > .05)
        d = d + np.where(on, .0016 * st(.0021, .0014, ey) - .0007 * np.exp(-((ey - .0027) / .0006) ** 2), 0)          # eyelets
        slot = np.maximum(np.maximum(ax - .0135 - .03 * np.maximum(.10 - z, 0), .0270 - z), z - .0985)                          # the opening over the tongue
        d = smax(d, -np.maximum(slot, -(u + .0032)), .0016)
        # hollow for the foot, cut along the collar
        hol = np.maximum(u + .0062, z - .052)
        d = smax(d, -np.maximum(hol, .040 - y), .0040)
        d = smax(d, y - rim, .0050)
        # tongue: padded, a little longer than the laces, its edge bound
        c = np.interp(z, zz, cs)
        t0 = np.array([.003, .1190, .0350])
        t1 = np.array([.003, .0790, .0830])
        ab = t1 - t0
        s = np.clip((q - t0.astype(F)) @ ab / (ab @ ab), 0, 1)
        r = q - t0.astype(F) - s[:, None] * ab.astype(F)
        nn = np.array([0, ab[2], -ab[1]]) / np.hypot(ab[1], ab[2])
        out, side = r @ nn.astype(F), r[:, 0]
        along = np.sqrt(np.maximum((r * r).sum(1) - out ** 2 - side ** 2, 0))
        hw = .0195 - .0035 * s
        ton = np.sqrt((np.maximum(np.abs(side) - hw + .004, 0)) ** 2 + (np.maximum(np.abs(out - .0010 + 14. * side ** 2) - .0010, 0) * 1.0) ** 2 + along ** 2) - .0034
        ton = ton + .0006 * np.exp(-((np.abs(side) - hw + .0026) / .0006) ** 2)
        d = smin(d, ton, .0016)
        # cup sole: side walls lean outwards, one groove, a wavy line, tread below
        lift = rise(z)
        top = .0275 + .0045 * st(.0, -.06, z) + .0050 * st(.150, .185, z)
        yy = y - lift
        wall = od - .0022 + .0024 * np.clip((yy - .004) / .024, 0, 1) - .0016 * np.exp(-((yy - .0070) / .0040) ** 2)
        wall = wall + .0011 * np.exp(-((yy - .0185 - .0016 * np.sin(z * 95)) / .0010) ** 2)
        for g in (.0110, .0135):
            wall = wall + .0006 * np.exp(-((yy - g) / .0006) ** 2) * st(.055, .075, z)                                # flex lines at the ball of the foot
        cup = smax(wall, y - top, .0030)
        cup = smax(cup, .0002 - yy, .0024)
        herr = np.abs(((z + .55 * np.abs(((x / .014) % 1) - .5) * .014 * 2) / .0052) % 1 - .5) * .0052                 # herringbone
        cup = np.maximum(cup, np.where(herr < .0009, .0022 - yy, -1.) * np.where(od < -.0025, 1, 0) - np.where(od < -.0025, 0, 1.))
        arch = .0035 * np.exp(-((z - .022) / .022) ** 2)
        cup = smax(cup, arch - yy, .0020)
        return smin(d, cup, .0012) * k
    v, t = surface_nets(f, (-.052 * k, -.003, -.084 * k), (.060 * k, .128 * k, .200 * k), .0017)
    n = grad(f, v, .0007)
    rest = v / k
    x, y, z = rest.T
    code = np.where((upper(x, y, z, flat(x, z)) < -.0036) & (y > .034) & (z < .050) & (np.abs(x - .003) < .035), 3., 0.)
    # laces: flat bands from eyelet to eyelet, lying on tongue and overlays, tied in a bow

    def lay(q, up=.0013):
        q = np.array(q, float)
        for _ in range(6):                                          # drop onto the shoe from above
            g = grad(f, (q * k).astype(F), .001)
            q -= (f((q * k).astype(F)) / k - up)[:, None] * g * .9
        return q
    V, N_, T = [rest], [n], [t]

    def band(path, w=.0021, th=.0008):
        a, b, c = tube(np.asarray(path), np.broadcast_to([[w, th]], (len(path), 2)), 10)
        T.append(c + sum(len(q) for q in V))
        V.append(a), N_.append(b)
    zs = .0385 + .0112 * np.arange(6)
    ev = lambda sg, z0: np.array([.003 + sg * .0195, np.interp(z0, zz, cs) - .004, z0])
    u = np.linspace(0, 1, 11)[:, None]
    for i in range(5):
        for j, sg in enumerate((1, -1)):
            a, b = ev(sg, zs[i]), ev(-sg, zs[i + 1])
            q = a * (1 - u) + b * u
            q[:, 1] += .006 * np.sin(np.pi * u[:, 0])
            band(lay(q, .0011 + (.0016 * np.sin(np.pi * u[:, 0]) if j else 0)))
    a, b = ev(1, zs[5]), ev(-1, zs[5])
    q = a * (1 - u) + b * u
    q[:, 1] += .006 * np.sin(np.pi * u[:, 0])
    band(lay(q))
    kn = lay([[.003, .118, .046]], .0042)[0]
    for sg in (1, -1):
        w = np.linspace(0, 1, 23)[:, None]
        loop = kn + np.concatenate([sg * (.0300 * np.sin(np.pi * w) + .002), -.0140 * np.sin(np.pi * w) - .002 * w, .0125 * np.sin(2 * np.pi * w) + .004 * np.sin(np.pi * w)], 1)
        end = kn + np.concatenate([sg * .0230 * w, -.0200 * w ** 1.6 - .001, .0230 * w], 1)
        for c in (loop, end):
            for _ in range(4):
                g = grad(f, (c * k).astype(F), .001)
                c = c + (np.maximum(.0014 - f((c * k).astype(F)) / k, 0))[:, None] * g
            band(c, .0019, .0008)
    a, b, c = tube(kn + np.array([[-.0050, 0, 0], [-.0040, 0, 0], [0, .0004, 0], [.0040, 0, 0], [.0050, 0, 0]]), np.array([[.0012, .0012], [.0030, .0030], [.0036, .0034], [.0030, .0030], [.0012, .0012]]), 12)
    T.append(c + sum(len(q) for q in V))
    V.append(a), N_.append(b)
    code = np.concatenate([code, np.full(sum(len(q) for q in V[1:]), 2.)])
    rest, n, t = np.concatenate(V).astype(F), np.concatenate(N_), np.concatenate(T)
    R = rot('x', np.degrees(tilt))
    v2 = (rest * k - [0, h, 0]) @ R
    return v2.astype(F), t, (n @ R).astype(F), rest, code.astype(F)[:, None]


# ------------------------------------------------------------------------------------------------- tailoring
def hem_distance(v, t):
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    e, c = np.unique(e, axis=0, return_counts=True)
    b = np.unique(e[c == 1])
    q = np.concatenate([v[b], (v[e[c == 1][:, 0]] + v[e[c == 1][:, 1]]) / 2])
    d = np.empty(len(v), F)
    for i in range(0, len(v), 1500):
        d[i:i + 1500] = np.sqrt(((v[i:i + 1500, None] - q[None]) ** 2).sum(2)).min(1)
    return d[:, None]


def collar(pl, x, over):
    """soft fold-down collar of his shirt: a stand around the neck, folded over, with two points at the front; verts, tris, normals, distance to the edge"""
    k = pl.k
    a = np.radians(np.linspace(4, 356, 75))
    c = np.cos(a)
    pr = np.array([(.000, -.012), (.0005, .001), (.0012, .010), (.0035, .0145), (.0075, .0130), (.0115, .004), (.0160, -.008), (.0200, -.018)])
    tip = np.clip((c - .55) / .42, 0, 1) ** 2                              # the points reach further down
    V = np.empty((len(a), len(pr), 3))
    for j, (r, y) in enumerate(pr):
        w = max(0, j - 3) / 4
        rr = r + w * .006 * tip
        rr = rr + w * .010 * np.clip(-c * 1.3, 0, 1)
        V[:, j, 0] = np.sin(a) * (.0625 + rr)
        V[:, j, 2] = -.006 + c * (.0610 + rr + .012 * np.clip(c, 0, 1) * (1 - w * .2))
        V[:, j, 1] = .030 - .026 * c - .010 * np.clip(c, 0, 1) ** 2 + y - w * .022 * tip - w * .036 * np.clip(-c * 1.3, 0, 1)        # behind, the fold reaches over the seam of the neck
    V = V.reshape(-1, 3) * k + x[NCK]
    for _ in range(4):                                                     # it lies on the shirt
        m = np.tile(np.array([0, 0, 0, 0, .3, .8, 1, 1]), len(a))
        d = over(V.astype(F))
        V = V + (np.maximum(.0045 - d, 0) * m)[:, None] * grad(over, V.astype(F), .003)
    i, j = np.meshgrid(np.arange(len(a) - 1), np.arange(len(pr) - 1), indexing='ij')
    i, j = i.ravel() * len(pr), j.ravel()
    q = np.stack([i + j, i + j + 1, i + len(pr) + j + 1, i + len(pr) + j], 1)
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    fn = np.cross(V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]])
    n = nz(np.stack([sum(np.bincount(t[:, e], fn[:, d], len(V)) for e in range(3)) for d in range(3)], 1))
    if (n * (V - x[NCK] - [0, .03, 0]) * [1, 0, 1]).sum(1)[7::8].mean() < 0:
        n, t = -n, t[:, ::-1]
    e = np.array([.060, .055, .050, .034, .026, .0165, .0080, 0])                # way to the outer edge; + 1 marks the collar for the shader
    return V.astype(F), t, n.astype(F), 1 + np.tile(e, len(a)).astype(F)[:, None]


def garments(pl, x, P, fem):
    """shirt with sleeves and shorts cut from offset surfaces of the body; returns {name: (v, t, hem distance)}"""
    k = pl.k
    hy, ny = x[HPL][1], x[NCK][1]
    kn = x[KNL][1]
    out = {}
    h = .0115

    arms = [(x[SHL], x[ELL]), (x[SHR], x[ELR])]

    def along(p):                                                     # how far down the upper arm, 0..1
        t = np.full(len(p), -1., F)
        for a, b in arms:
            m = p[:, 0] * a[0] > 0
            t[m] = ((p[m] - a) @ (b - a) / ((b - a) @ (b - a))).astype(F)
        return t

    def sleeve(p):
        return prim_sdf(P, p, (B_UAL, B_UAR))

    def shirt(p):
        d = prim_sdf(P, p, (B_PEL, B_MID, B_CHE))
        if not fem:                                                   # cut straight: from the chest down the cloth keeps the girth of the chest, narrowing a little; the waist is only a place where it falls into folds
            q, yc = p.copy(), hy + .70 * (ny - hy)
            q[:, 1] = np.maximum(p[:, 1], yc)
            d = smin(d, prim_sdf(P, q, (B_CHE,)) + .022 * np.clip((yc - p[:, 1]) / .26, 0, 1), .03)
        d = smin(d, sleeve(p) - (.004 if fem else -.0015 + .0045 * np.clip(along(p) / .5, 0, 1)), .045 * k) if not fem else smin(d, sleeve(p) - .004 * np.clip(along(p) / .5, 0, 1), .045 * k)
        lo = np.clip((ny - .16 - p[:, 1]) / .30, 0, 1)
        hip = np.clip((hy + .17 - p[:, 1]) / .13, 0, 1)
        d = d - (.012 if fem else .006) * hip
        return d - (.0085 + .004 * lo if fem else .0085 + .003 * lo)
    v, t = surface_nets(shirt, (-.46, hy - .16, -.26), (.46, ny + .09, .26), h)
    lat, y, z = np.abs(v[:, 0]) / k, v[:, 1], v[:, 2]
    dep = np.interp(z, (-.05, .04), (.012, .072 if fem else .020)) * k
    neck = (lat / (.076 if fem else .066)) ** 2 + ((y - (ny + .035 * k)) / (dep + .012 * k)) ** 2 < 1
    neck |= (lat < .066) & (y > ny + .035 * k)
    low = hy + (.030 if fem else -.004) * k
    keep = (y > low) & ~neck & ((along(v) < (.42 if fem else .60)) | (sleeve(v) > prim_sdf(P, v, (B_PEL, B_MID, B_CHE))))
    u, tt = cut(v, t, keep)
    out['shirt'] = (v[u], tt)
    legs = (B_PEL, B_THL, B_THR)

    def shorts(p):
        d = prim_sdf(P, p, legs)
        s = np.clip((hy - .02 - p[:, 1]) / .26, 0, 1)
        d = d - ((.0105 + .020 * s) if fem else (.0125 + .021 * s))
        return smax(d, .008 - np.abs(p[:, 0]) - 3. * np.maximum(p[:, 1] - (hy - (.122 if fem else .100)), 0), .02)
    v, t = surface_nets(shorts, (-.32, kn - .02, -.27), (.32, hy + .2, .27), h)
    y = v[:, 1]
    if fem:
        keep = (y > kn + .212 * k + .10 * np.clip(np.abs(v[:, 0]) - .09, 0, .1)) & (y < hy + .095 * k)
    else:
        keep = (y > kn + .128) & (y < hy + .085)
    u, tt = cut(v, t, keep)
    out['shorts'] = (v[u], tt)
    out = {n: (v.astype(F), t, hem_distance(v, t)) for n, (v, t) in out.items()}
    if not fem:
        out['collar'] = collar(pl, x, shirt)
    return out


def phong_sub(v, n, t, topo=None):
    """one level of Phong tessellation: smooth silhouettes from the simulated cloth mesh"""
    if topo is None:
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        a, b, c = (inv.ravel().reshape(3, -1) + len(v))
        q = np.concatenate([np.stack([t[:, 0], a, c], 1), np.stack([t[:, 1], b, a], 1), np.stack([t[:, 2], c, b], 1), np.stack([a, b, c], 1)])
        topo = (u, q)
    u, q = topo
    a, b = v[u[:, 0]], v[u[:, 1]]
    m = (a + b) * .5
    if n is None:
        return np.concatenate([v, m]).astype(F), None, q, topo
    na, nb = n[u[:, 0]], n[u[:, 1]]
    off = -.5 * (((m - a) * na).sum(1, keepdims=True) * na + ((m - b) * nb).sum(1, keepdims=True) * nb)
    return np.concatenate([v, m + .70 * off]).astype(F), np.concatenate([n, nz(na + nb)]).astype(F), q, topo
