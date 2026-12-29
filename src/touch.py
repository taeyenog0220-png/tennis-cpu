"""Does anything pass through anything? Measures how deep the solid parts of a player (body, limbs, head, racket) lie inside each other
in recorded matches, with the measured shapes of the body and not with the simpler ones the solver uses.

    python src/touch.py build/match.npz [more.npz ...] [--rate 60]"""
import argparse
import numpy as np
from body import (avatar, MIR, B_PEL, B_MID, B_CHE, B_HEAD, B_UAL, B_UAR, B_FAL, B_FAR, B_HAL, B_HAR, B_THL, B_THR, B_SHL, B_SHR, B_FOL, B_FOR, RX, RY)
from highlight import Tape
from player import GRP, TIP, SID, HEAD_C, HED, WRL, WRR, HDL, ANL, ANR, TOL, TOR
from still import spec

TRUNK, HEAD, LEGS = (B_PEL, B_MID, B_CHE), (B_HEAD,), (B_THL, B_THR, B_SHL, B_SHR, B_FOL, B_FOR)
# name, what, against what. The arm that holds the racket and the hand that helps it may touch the racket; neighbours in one limb touch by nature
PAIRS = (('racket in trunk', None, TRUNK), ('racket in head', None, HEAD), ('racket in legs', None, LEGS), ('racket in free arm', None, (B_UAL,)),
         ('racket in own arm', None, (B_UAR,)),
         ('free arm in trunk', (B_FAL, B_HAL), TRUNK), ('racket arm in trunk', (B_FAR, B_HAR), TRUNK), ('arms in head', (B_FAL, B_HAL, B_FAR, B_HAR), HEAD),
         ('arms in legs', (B_FAL, B_HAL, B_FAR, B_HAR), LEGS), ('arm in arm', (B_FAL,), (B_FAR, B_UAR)), ('leg in leg', (B_SHL, B_FOL), (B_SHR, B_FOR)))


def racket_points(X):
    """grip, shaft, hoop and strings (n, 3), all solid"""
    a = X[TIP] - X[GRP]
    a = a / np.linalg.norm(a)
    c = X[GRP] + a * HEAD_C
    s = X[SID] - c
    s = s / np.linalg.norm(s)
    w = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rim = c + np.cos(w)[:, None] * RY * a + np.sin(w)[:, None] * RX * s
    return np.concatenate([X[GRP] + a * np.linspace(.10, HEAD_C - RY, 5)[:, None], rim, c + (rim[::2] - c) * .55, c[None]])


def depth(p, r, c):
    """how deep balls p (n,3) of radius r lie in cones c (m,8): largest overlap"""
    a, b = c[None, :, :3], (c[:, 4:7] - c[:, :3])[None]
    d = p[:, None] - a
    h = np.clip((d * b).sum(-1) / ((b * b).sum(-1) + 1e-12), 0, 1)
    return float((np.asarray(r).reshape(-1, 1) + c[None, :, 3] + h * (c[:, 7] - c[:, 3])[None] - np.linalg.norm(d - h[..., None] * b, axis=-1)).max())


# the shapes above end at wrist, ankle and neck: hands, feet and head as measured on the mesh
REST = ((B_HEAD, HED, HED, .088), (B_HAL, WRL, HDL, .026), (B_HAR, WRR, GRP, .026), (B_FOL, ANL, TOL, .036), (B_FOR, ANR, TOR, .036))


def solid(av, X, look):
    A, tr, *_ = av.bones(X, look)
    return np.concatenate([av.proxies(A, tr), [[*X[i], r * av.pl.k, *X[j], r * av.pl.k] for _, i, j, r in REST]])


def balls(c, n=6):
    h = np.linspace(0, 1, n)[None, :, None]
    return (c[:, None, :3] * (1 - h) + c[:, None, 4:7] * h).reshape(-1, 3), (c[:, None, 3] * (1 - h[..., 0]) + c[:, None, 7] * h[..., 0]).ravel()


def audit(paths, rate=60, worst=2):
    av = [avatar(spec(p), bool(p)) for p in (0, 1)]
    bone = [np.array([q[0] for q in a.P] + [q[0] for q in REST]) for a in av]
    R = {n[0]: [] for n in PAIRS}
    for f in paths:
        T = Tape(f)
        for t in np.arange(.1, T.T - .1, 1 / rate):
            for p, a in enumerate(av):
                X, look = T.pose(t, p).astype(float), T.look(t, p)
                if a.left:
                    X, look = X * MIR, look * MIR
                C = solid(a, X, look)
                k = racket_points(X)
                for n, what, on in PAIRS:
                    q = (k, np.full(len(k), .010)) if what is None else balls(C[np.isin(bone[p], what)])
                    R[n].append((depth(*q, C[np.isin(bone[p], on)]), f, round(float(t), 2), p))
    print(f'{"":22s}{"moments":>8s}{"> 5 mm":>9s}{"> 20 mm":>9s}{"deepest":>9s}   where')
    for n, r in R.items():
        d = np.array([q[0] for q in r]) * 1000
        o = np.argsort(-d)[:worst]
        print(f'{n:22s}{len(d):8d}{100 * (d > 5).mean():8.2f}%{100 * (d > 20).mean():8.2f}%{max(d.max(), 0):6.0f} mm   ' + ' '.join(f'{r[i][1][-12:-4]}@{r[i][2]}/{r[i][3]}' for i in o))
    return R


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('match', nargs='*', default=['build/match.npz'])
    ap.add_argument('--rate', type=float, default=60)
    A = ap.parse_args()
    audit(A.match, A.rate)
