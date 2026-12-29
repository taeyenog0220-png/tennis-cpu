"""Folds of the cloth below the resolution of the simulated mesh (tension field theory).

A sheet that is squeezed by a share e of its length cannot get shorter: it buckles out of its plane. A wave of length L whose
steepest slope is a takes up a*a/4 of the length, so a = 2 sqrt(e). The solver tells how strongly and in which direction every
piece is squeezed; the waves run across that direction. Their places are fixed in the fabric, so they do not swim."""
import numpy as np

F = np.float32
_KEEP = {}
WAVE = {'shirt': (.034, .0175), 'shorts': (.040, .020)}                   # stiffer cloth, longer waves


def _noise(p, seed):
    r = np.random.default_rng(seed).random(4096).astype(F)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)
    o = 0
    for c in range(8):
        d = np.array([c & 1, c >> 1 & 1, c >> 2 & 1])
        q = i + d
        o = o + r[(q[:, 0] * 73856093 ^ q[:, 1] * 19349663 ^ q[:, 2] * 83492791) & 4095] * np.prod(np.where(d, f, 1 - f), 1)
    return o * 2 - 1


def _plan(key, v, t, fine):
    if key in _KEEP:
        return _KEEP[key]
    v, t = np.asarray(v, float), np.asarray(t)
    e1, e2 = v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]
    a = e1 / np.maximum(np.linalg.norm(e1, axis=1), 1e-9)[:, None]
    n = np.cross(e1, e2)
    area = np.linalg.norm(n, axis=1)
    b = np.cross(n / np.maximum(area, 1e-12)[:, None], a)
    D = np.stack([np.stack([(e1 * a).sum(1), (e2 * a).sum(1)], 1), np.stack([(e1 * b).sum(1), (e2 * b).sum(1)], 1)], 1)
    inv = np.linalg.pinv(D, rcond=1e-2)
    from cloth import _net
    i, j, k, _ = _net(t, len(v))
    m = 48                                                                # directions of waves on a half sphere
    z = (np.arange(m) + .5) / m
    q = np.pi * (1 + 5 ** .5) * np.arange(m)
    U = np.stack([np.sqrt(1 - z * z) * np.cos(q), z, np.sqrt(1 - z * z) * np.sin(q)], 1)
    x = np.asarray(fine, float)
    warp = _noise(x / .085, 1) * 1.1 + _noise(x / .040, 2) * .35
    swell = np.clip(.62 + .75 * _noise(x / .060, 3), .12, 1.25)            # folds begin and end
    waves = []
    for s, (L, w) in enumerate(zip(WAVE[key[1]], (1., .42))):
        p = (x @ U.T) / L + warp[:, None] * (1 + s) + np.arange(m) * .37
        h = .5 + .5 * np.cos(2 * np.pi * p)
        waves.append(w * L / (2 * np.pi) * h ** 1.25)                      # crests a little narrower than valleys
    H = (sum(waves) * swell[:, None]).astype(F)
    _KEEP[key] = r = (a, b, inv, area, i, j, k, U, H)
    return r


def squeeze(P, t, x):
    """symmetric tensor per vertex: direction and share of the squeeze, seen in the uncut fabric"""
    a, b, inv, area, i, j, k, U, _ = P
    d = np.stack([x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]], 2)
    G = d @ inv
    w, V = np.linalg.eigh(G.transpose(0, 2, 1) @ G)
    e = np.clip(1 - np.sqrt(np.clip(w[:, 0], 0, 4)), 0, .35)
    u = V[:, 0, :1] * a + V[:, 1, :1] * b
    M = (u[:, :, None] * u[:, None, :]).reshape(-1, 9)[:, [0, 1, 2, 4, 5, 8]] * (e * area)[:, None]
    n = len(k)
    A = np.bincount(t.ravel(), np.repeat(area, 3), n)
    M = np.stack([np.bincount(t.ravel(), np.repeat(M[:, c], 3), n) for c in range(6)], 1) / np.maximum(A, 1e-12)[:, None]
    for _ in range(7):
        M = .4 * M + .6 * np.stack([np.bincount(i, M[j, c], n) for c in range(6)], 1) / k[:, None]
    return M


def height(key, rest, t, x, fine_rest, lift, hem, gain=1.):
    """how far every point of the fine mesh stands out; lift carries values from the simulated points to the fine ones"""
    t = np.asarray(t)
    P = _plan(key, rest, t, fine_rest)
    M = squeeze(P, t, np.asarray(x, float))
    U, H = P[7], P[8]
    q = M[:, :1] * U[:, 0] ** 2 + M[:, 3:4] * U[:, 1] ** 2 + M[:, 5:] * U[:, 2] ** 2 + 2 * (M[:, 1:2] * U[:, 0] * U[:, 1] + M[:, 2:3] * U[:, 0] * U[:, 2] + M[:, 4:5] * U[:, 1] * U[:, 2])
    e = M[:, 0] + M[:, 3] + M[:, 5]
    w = np.maximum(q / np.maximum(e, 1e-6)[:, None], 0) ** 14
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    s = np.minimum(2 * np.sqrt(np.maximum(e - .012, 0)), .95) * gain
    W = lift((w * s[:, None]).astype(F))
    return (W * H).sum(1) * np.clip(np.asarray(hem).ravel() / .012, .25, 1)
