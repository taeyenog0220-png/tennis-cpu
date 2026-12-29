"""What makes the two faces good-looking: proportions and complexion. Every number is a change of the mean face of wrap.py, in the frame of the head
(metres, +y up, +z nose, the middle between the eyes at y = .0085). first number: him, second: her"""
import numpy as np

F = np.float32
SHAPE = dict(slim=(.965, .952), jaw=(.900, .895), chin=(.88, .830), chin_up=(.0085, .0090), eye_open=(1.0, .99), eye_long=(1.02, 1.035), eye_tilt=(.0008, .0014), nose=(.91, .86), bridge=(.0006, -.0006), tip_up=(.0004, .0014),
             lips=(1.04, 1.12), lip_out=(.0002, .0008), mouth=(1.02, 1.0), cheekbone=(.0018, .0018), hollow=(.0030, .0006), under_eye=(.0008, .0012), brow_up=(-.0010, .0010), gonion=(.0016, .0004))
SKIN = dict(even=(.35, .50), shave=(.72, .92), circles=(.65, .80), lip=((.93, .97, .98), (1.0, .84, .86)), blush=(.03, .07), line=(.25, .50), brow=(1.25, 1.15))


def st(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bell(p, c, r):
    """1 at c (taken on both sides of the face), falling off with the radii r"""
    q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1) - c
    return np.exp(-.5 * ((q / r) ** 2).sum(1))


def shape(p, fem, eye, mouth):
    """p: points of the head. eye: middle of the opening of the left eye, mouth: middle of the lips"""
    g = {k: v[int(fem)] for k, v in SHAPE.items()}
    p = np.array(p, float)
    front = st(-.055, .015, p[:, 2])                                           # the back of the head and the ears stay
    y0 = eye[1] - .0085
    y = p[:, 1] - y0
    chin = mouth[1] - y0 - .048
    # width: the whole face, the jaw, the chin
    s = 1 + (g['slim'] - 1) * st(.075, .035, y)
    low = st(-.012, mouth[1] - y0 - .012, y)
    s *= 1 + (g['jaw'] - 1) * low * st(chin - .050, chin - .010, y)
    s *= 1 + (g['chin'] / g['jaw'] - 1) * st(mouth[1] - y0 - .010, chin + .004, y) * st(chin - .040, chin - .008, y) * st(.02, .06, p[:, 2])
    p[:, 0] *= 1 + (s - 1) * front
    p[:, 1] += g['chin_up'] * st(mouth[1] - y0 - .008, chin, y) * st(chin - .045, chin - .005, y) * front
    # eyes
    sg = np.sign(p[:, 0]) + (p[:, 0] == 0)
    d = np.stack([np.abs(p[:, 0]) - eye[0], p[:, 1] - eye[1]], 1)
    w = np.exp(-.5 * ((d[:, 0] / .0165) ** 4 + (d[:, 1] / .0105) ** 4)) * (p[:, 2] > .05)
    p[:, 0] += sg * d[:, 0] * (g['eye_long'] - 1) * w
    p[:, 1] += (d[:, 1] * (g['eye_open'] - 1) + g['eye_tilt'] * np.clip(d[:, 0] / .014, -1, 1.3)) * w
    p[:, 1] += g['brow_up'] * bell(p, (.034, eye[1] + .021, .09), (.018, .008, .04))
    p[:, 2] += g['under_eye'] * bell(p, (.030, eye[1] - .017, .085), (.012, .006, .03))
    # nose
    ny = eye[1] - .040
    w = np.exp(-.5 * ((p[:, 1] - ny) / .014) ** 2) * st(.082, .096, p[:, 2]) * st(.034, .020, np.abs(p[:, 0]))
    p[:, 0] *= 1 + (g['nose'] - 1) * w
    w = np.exp(-.5 * ((p[:, 1] - eye[1] + .014) / .012) ** 2) * st(.086, .098, p[:, 2])
    p[:, 0] *= 1 + (g['nose'] - 1) * .6 * w
    p[:, 2] += g['bridge'] * bell(p, (0, eye[1] - .010, .10), (.007, .010, .03))
    p[:, 1] += g['tip_up'] * bell(p, (0, ny + .006, .118), (.011, .009, .014))
    # lips
    d = p - mouth
    w = np.exp(-.5 * ((d[:, 0] / .021) ** 4 + (d[:, 1] / .0125) ** 4)) * st(.080, .098, p[:, 2])
    p[:, 1] += d[:, 1] * (g['lips'] - 1) * w * np.clip(np.abs(d[:, 1]) / .003, 0, 1)
    p[:, 0] += d[:, 0] * (g['mouth'] - 1) * w
    p[:, 2] += g['lip_out'] * w * np.exp(-.5 * (d[:, 0] / .012) ** 2)
    # bones
    out = np.stack([sg * .85, 0 * sg, 0 * sg + .5], 1)
    p += out * (g['cheekbone'] * bell(p, (.054, eye[1] - .020, .065), (.013, .009, .025)) - g['hollow'] * bell(p, (.050, eye[1] - .052, .062), (.014, .014, .025)) + g['gonion'] * bell(p, (.056, eye[1] - .072, .012), (.012, .012, .02)))[:, None]
    return p


def skin(hc, hp, ok, fem, eye, mouth, soft, rim):
    """complexion. hc: linear colours of the head picture, hp: where each element lies in the head, rim: (points of the edge of the lids)"""
    g = {k: v[int(fem)] for k, v in SKIN.items()}
    x, y, z = np.abs(hp[..., 0]), hp[..., 1], hp[..., 2]
    E = lambda c, r: np.exp(-.5 * (((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2)) * (z > .02) * ok
    low, wide = soft(hc, 8), soft(hc, 32)
    fine = hc / np.maximum(low, .02)
    cheek = ok & (np.abs(x - .040) < .010) & (np.abs(y - eye[1] + .030) < .008) & (z > .04)
    ck = np.median(hc[cheek], 0)
    lum = low.mean(-1)
    lip = np.clip((low[..., 0] / np.maximum(low[..., 1], .01) - 2.05) / .5, 0, 1) * (x < .030) * (np.abs(y - mouth[1]) < .016) * (z > .06)
    lip = soft(lip[..., None].astype(F), 4)[..., 0]
    brow = np.clip((.66 * ck.mean() - lum) / (.30 * ck.mean()), 0, 1) * (np.abs(y - eye[1] - .021) < .012) * (x > .008) * (x < .062) * (z > .02)
    lidz = E((eye[0], eye[1]), (.017, .0075))
    hairy = st(.052, .066, y - eye[1]) + (0. if fem else 1.) * st(.055, .035, z) * st(.050, .058, x)
    hole = st(.0, .5, E((.0065, eye[1] - .044), (.0055, .0035)))
    face = np.clip((st(-.03, -.01, z) if fem else st(.0, .03, z)) * (1 - np.clip(hairy, 0, 1)) * ok * (1 - lip) * (1 - brow) * (1 - hole), 0, 1)
    face = soft(face[..., None].astype(F), 4)[..., 0]
    shave = g['shave'] * st(eye[1] - .042, eye[1] - .056, y) * face
    circ = g['circles'] * np.clip(E((eye[0], eye[1] - .012), (.017, .009)) + E((.017, eye[1] + .002), (.007, .012)), 0, 1) * face
    side = face * st(.046, .054, x) * st(eye[1] - .03, eye[1], y) * (.92 if fem else 0.)            # her temples: the hair of the photographs is not hers
    k = np.clip(np.maximum(np.maximum(np.maximum(g['even'] * face, shave), circ), side), 0, .97)[..., None]
    goal = ck * (.55 + .45 * np.clip(wide.mean(-1, keepdims=True) / ck.mean(), .7, 1.15))
    calm = 1 + (fine - 1) * (1 - (.60 if fem else .35) * face[..., None])       # smaller blemishes, the pores stay
    c = (low * (1 - k) + goal * k) * calm
    c *= 1 + lip[..., None] * (np.array(g['lip'], F) - 1)
    c *= 1 - g['blush'] * E((.046, eye[1] - .030), (.013, .010))[..., None] * np.array([-.15, 1., .8], F)
    c *= (1 - brow * .35 * (g['brow'] - 1) / .25)[..., None]
    # the root of the lashes: a fine dark line, stronger outwards
    r = rim[rim[:, 0] > 0]
    near = ok & (np.abs(x - eye[0]) < .022) & (np.abs(y - eye[1]) < .012) & (z > .05)
    q = np.stack([x[near], y[near], z[near]], 1)
    dist = np.sqrt(((q[:, None] - r[None]) ** 2).sum(-1)).min(1) if len(q) < 60000 else np.concatenate([np.sqrt(((q[i:i + 20000, None] - r[None]) ** 2).sum(-1)).min(1) for i in range(0, len(q), 20000)])
    up = np.clip((q[:, 1] - eye[1]) / .002 + .6, .25, 1) * np.clip((q[:, 0] - eye[0]) / .014 * .4 + .8, .3, 1.15)
    c[near] *= (1 - g['line'] * up * np.exp(-(dist / .0013) ** 2))[:, None]
    return c.astype(F)
