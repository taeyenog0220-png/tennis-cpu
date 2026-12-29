"""Brings the photographed skin and the face of a downloaded character onto the scan mesh of human.py, so that several characters can be mixed:
once they all share the same points and the same picture layout, a mixture is just a weighted mean.

    python src/wrap.py rocketbox_a assets/rocketbox 0.5,0      -> assets/wrap_rocketbox.npz (shape of the head, skin of head and body)

The scan is posed like the character (its bones say how), its shape numbers are fitted to the surface, then every element of the picture looks up the
nearest point of the character."""
import ctypes as C
import glob
import os
import struct
import sys
import zlib
import numpy as np
import engine
import human
from body import nz, frames, NB, B_HEAD, B_NECK, B_GR, B_HAL
from player import (PEL, HPL, HPR, NCK, SHL, SHR, HED, ELL, ELR, WRL, WRR, KNL, KNR, ANL, ANR, TOL, TOR, GRP, TIP, SID, HDL)

F = np.float32
HN, BN = 2048, 2048                                                            # picture elements of the head and of the body


# ------------------------------------------------------------------------------------------------- readers
def fbx(path):
    """binary FBX -> nested (name, properties, children)"""
    b = open(path, 'rb').read()
    if b[:20] != b'Kaydara FBX Binary  ':
        raise ValueError('not a binary FBX file')
    big = struct.unpack_from('<I', b, 23)[0] >= 7500
    hd, hs = ('<QQQ', 24) if big else ('<III', 12)

    def props(p, n):
        o = []
        for _ in range(n):
            t = chr(b[p])
            p += 1
            if t in 'CB':
                o.append(b[p])
                p += 1
            elif t in 'YIFDL':
                f = {'Y': '<h', 'I': '<i', 'F': '<f', 'D': '<d', 'L': '<q'}[t]
                o.append(struct.unpack_from(f, b, p)[0])
                p += struct.calcsize(f)
            elif t in 'SR':
                n1 = struct.unpack_from('<I', b, p)[0]
                o.append(b[p + 4:p + 4 + n1])
                p += 4 + n1
            else:
                k, e, c = struct.unpack_from('<III', b, p)
                p += 12
                d = np.dtype({'f': '<f4', 'd': '<f8', 'i': '<i4', 'l': '<i8', 'b': 'u1'}[t])
                r = b[p:p + (c if e else k * d.itemsize)]
                p += len(r)
                o.append(np.frombuffer(zlib.decompress(r) if e else r, d))
        return o

    def nodes(p, end):
        out = []
        while p < end:
            e, n, _ = struct.unpack_from(hd, b, p)
            k = b[p + hs]
            if e == 0:
                break
            q = p + hs + 1
            ln = struct.unpack_from(hd, b, p)[2]
            out.append((b[q:q + k].decode(), props(q + k, n), nodes(q + k + ln, e) if q + k + ln < e else []))
            p = e
        return out
    return nodes(27, len(b) - 160)


def tga(f):
    b = np.fromfile(f, np.uint8)
    h = [int(q) for q in b[:18]]
    w, h_ = h[12] + 256 * h[13], h[14] + 256 * h[15]
    a = b[18 + h[0]:18 + h[0] + w * h_ * 3].reshape(h_, w, 3)[:, :, ::-1]
    return a if h[17] & 32 else a[::-1]


def rocketbox(d):
    """a character of the Microsoft Rocketbox library (MIT)"""
    R = fbx(glob.glob(f'{d}/*_facial.fbx')[0])
    kid = lambda n, k: next(q for q in n[2] if q[0] == k)
    O, K = kid((0, 0, R), 'Objects')[2], kid((0, 0, R), 'Connections')[2]
    up = lambda v: np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1) / 100      # z up, facing -y -> y up, facing +z
    g = next(n for n in O if n[0] == 'Geometry' and any(q[0] == 'PolygonVertexIndex' for q in n[2]))
    V = up(kid(g, 'Vertices')[1][0].reshape(-1, 3))
    t = kid(g, 'PolygonVertexIndex')[1][0].copy()
    t[t < 0] = ~t[t < 0]
    e = kid(g, 'LayerElementUV')
    U = kid(e, 'UV')[1][0].reshape(-1, 2)[kid(e, 'UVIndex')[1][0]].reshape(-1, 3, 2)
    m = kid(kid(g, 'LayerElementMaterial'), 'Materials')[1][0]
    T = t.reshape(-1, 3)
    kinds = sorted(np.unique(m), key=lambda q: V[T[m == q]][:, :, 1].mean())   # the lowest is the body; the head has more triangles than loose strands of hair
    top = max(kinds[1:], key=lambda q: (m == q).sum())
    ok = (m == kinds[0]) | (m == top)
    t, U, m = T[ok], U[ok], (m[ok] == top).astype(int)
    name = {n[1][0]: n[1][1].split(b'\0')[0].decode() for n in O if n[0] == 'Model'}
    J = {}
    for c in K:
        if c[1][0] == b'OO':
            q = next((n for n in O if n[0] == 'Deformer' and n[1][0] == c[1][2] and any(z[0] == 'TransformLink' for z in n[2])), None)
            if q is not None and c[1][1] in name:
                J[name[c[1][1]].replace('Bip01 ', '')] = kid(q, 'TransformLink')[1][0].reshape(4, 4)[3, :3] / 100      # the bones are y up already
    pic = {n: tga(glob.glob(f'{d}/*_{n}_color.tga')[0]) for n in ('head', 'body')}
    b = lambda n: J[n]
    x = np.zeros((21, 3))
    for i, n in ((HPL, 'L Thigh'), (HPR, 'R Thigh'), (KNL, 'L Calf'), (KNR, 'R Calf'), (ANL, 'L Foot'), (ANR, 'R Foot'), (TOL, 'L Toe0'), (TOR, 'R Toe0'), (NCK, 'Neck'), (SHL, 'L UpperArm'), (SHR, 'R UpperArm'),
                 (ELL, 'L Forearm'), (ELR, 'R Forearm'), (WRL, 'L Hand'), (WRR, 'R Hand')):
        x[i] = b(n)
    hand = {f'{s.lower()}_{f}{j}': b(f'{s} Finger{i}{"" if j == 1 else j - 1}') for s in 'LR' for i, f in enumerate(('thumb', 'index', 'middle', 'ring', 'pinky')) for j in (1, 2, 3)}
    mark = dict(l_eye=b('LEye'), r_eye=b('REye'), nose=b('MNose'), l_mouth=b('LMouthCorner'), r_mouth=b('RMouthCorner'), upper=b('MUpperLip'), lower=b('MBottomLip'))
    return dict(v=V, t=t, uv=U, page=m, pics=[pic['body'], pic['head']], x=x, hand=hand, mark=mark)


READ = dict(rocketbox=rocketbox)


# ------------------------------------------------------------------------------------------------- fitting
def closest(p, q):
    """index of the nearest q for every p"""
    out = np.empty(len(p), np.int32)
    a = engine.Args()
    engine.dll().c_nearest(len(q), a(q), len(p), a(p), out.ctypes.data_as(C.c_void_p))
    return out


def dense(v, t, step):
    """points all over the triangles, about `step` apart -> triangle and corner weights"""
    P = v[t]
    e = np.maximum(np.linalg.norm(P[:, 1] - P[:, 0], axis=1), np.maximum(np.linalg.norm(P[:, 2] - P[:, 0], axis=1), np.linalg.norm(P[:, 2] - P[:, 1], axis=1)))
    n = np.clip(np.ceil(e / step).astype(int), 1, 400)
    I, B = [], []
    for k in np.unique(n):
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing='ij')
        m = i + j < k
        w = np.stack([(i[m] + 1 / 3) / k, (j[m] + 1 / 3) / k], 1)
        w = np.concatenate([1 - w.sum(1, keepdims=True), w], 1)
        f = np.where(n == k)[0]
        I.append(np.repeat(f, len(w))), B.append(np.tile(w, (len(f), 1)))
    return np.concatenate(I), np.concatenate(B).astype(F)


def normals(v, t):
    f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    return nz(np.stack([sum(np.bincount(t[:, c], f[:, e], len(v)) for c in range(3)) for e in range(3)], 1))


def rings(t, n):
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    return e[:, 0], e[:, 1], np.bincount(e[:, 0], minlength=n).clip(1)


def even(d, R, n):
    """averages a field over the mesh n times"""
    a, b, c = R
    for _ in range(n):
        d = .4 * d + .6 * np.stack([np.bincount(a, d[b, k], len(d)) for k in range(d.shape[1])], 1) / c[:, None]
    return d


_t0 = [0.]


def tell(*a):
    import time
    print(f'{time.time() - _t0[0]:6.1f} s', *a, flush=True)


def fit(S, say=tell):
    """the scan, posed and shaped like the character S -> its points"""
    M = human.Model()
    table = human.bone_table(M)
    for q in table:                                                            # both hands as plain hands
        table[q] = [(B_HAL + 1 if b == B_GR else b, w) for b, w in table[q]]
    W = human.weights27(M, table)
    xm = human.particles(M)
    x = S['x']
    k = np.linalg.norm(x[NCK] - (x[HPL] + x[HPR]) / 2) / np.linalg.norm(xm[NCK] - (xm[HPL] + xm[HPR]) / 2)
    eye = (S['mark']['l_eye'] + S['mark']['r_eye']) / 2
    kh = np.linalg.norm(S['mark']['l_eye'] - S['mark']['r_eye']) / np.linalg.norm(M.T0[M.j['l_eye']] - M.T0[M.j['r_eye']])
    hc = (x[HPL] + x[HPR]) / 2
    x[PEL] = hc + np.array([0, .0853, -.0284]) * k
    x[HED] = eye - np.array([0, .0085, .0668]) * kh
    for w, h, n in ((WRL, HDL, 'l'), (WRR, GRP, 'r')):
        x[h] = x[w] + nz(S['hand'][f'{n}_middle1'] - x[w]) * .085
    x[TIP], x[SID] = x[GRP] + (0, 0, .615), x[GRP] + (.125, 0, .45)
    pad = lambda q: (np.concatenate([q[0], np.tile(np.eye(3), (NB - len(q[0]), 1, 1))]), np.concatenate([q[1], np.zeros((NB - len(q[1]), 3))]))
    (Rm, Tm), (R, T) = pad(frames(xm, rest=True)), pad(frames(x, rest=True))
    from body import B_UAL, B_UAR, B_FAL, B_FAR, B_THL, B_THR, B_SHL, B_SHR, B_T1L, B_T1R, B_T2L, B_T2R, B_U0L, B_U0R, B_UHL, B_UHR, B_H0L, B_H0R, B_HHL, B_HHR
    A = np.full((NB, 3), k)
    for bones, i, j in (((B_UAL, B_U0L, B_UHL), SHL, ELL), ((B_UAR, B_U0R, B_UHR), SHR, ELR), ((B_FAL, B_T1L, B_T2L), ELL, WRL), ((B_FAR, B_T1R, B_T2R), ELR, WRR), ((B_THL, B_H0L, B_HHL), HPL, KNL),
                        ((B_THR, B_H0R, B_HHR), HPR, KNR), ((B_SHL,), KNL, ANL), ((B_SHR,), KNR, ANR)):
        for b in bones:
            A[b, 1] = np.linalg.norm(x[i] - x[j]) / np.linalg.norm(xm[i] - xm[j])
            for q in (R, T, Rm, Tm):
                q[b] = q[bones[0]] if b >= B_U0L else q[b]
    A[B_HEAD] = kh
    L = np.einsum('bij,bj,bkj->bik', R, A, Rm)
    # fingers: turn every one of them the way the character holds it
    par = {}
    v0 = M.base.copy()
    turn = np.einsum('vb,bij->vij', W, L, optimize=True)
    off = W @ (T - np.einsum('bij,bj->bi', L, Tm))
    place = lambda v: np.einsum('vij,vj->vi', turn, v) + off
    v = place(v0)
    f = S['t']
    I, B = dense(S['v'], f, .0035)
    N = normals(S['v'], f)
    P, PN = np.einsum('nk,nkj->nj', B, S['v'][f[I]]), nz(np.einsum('nk,nkj->nj', B, N[f[I]]))
    vt = M.tri
    H = W[:, B_HEAD]
    hand = W[:, [B_HAL, B_HAL + 1]].sum(1) > .5
    mark = {n: (S['mark'][n], None) for n in S['mark']}
    lo = M.base
    front = np.where((H > .99) & (lo[:, 2] > .09))[0]
    pick = lambda q: front[np.argmin(((lo[front] - q) ** 2).sum(1))]
    nose = front[np.argmax(lo[front, 2] - 5 * np.abs(lo[front, 0]))]
    dj = np.linalg.norm(M.shapes[45 + human.FACS.index('lipCornerPuller_L')], axis=1)
    near = front[(np.abs(lo[front, 1] - (lo[nose, 1] - .033)) < .02)]
    ml = near[np.argmax(dj[near])]
    mr = near[np.argmin(((lo[near] - lo[ml] * [-1, 1, 1]) ** 2).sum(1))]
    say('head scale %.3f body scale %.3f' % (kh, k), 'nose', lo[nose].round(3), 'mouth corner', lo[ml].round(3))
    # Gauss-Newton: shape numbers and a small rigid move of the head
    groups = [(np.where((H < .3) & ~hand)[0][::2], list(range(20)), .05), (np.where(H > .98)[0], list(range(20, 40)) + [45 + human.FACS.index(q) for q in ('jawDrop', 'lipsToward_LT')][:0], .010)]
    z = np.zeros(len(M.shapes))
    Q0, q0 = np.eye(3), np.zeros(3)
    cen = place(v0)[H > .98].mean(0)
    for it in range(14):
        for g, (ids, J, lam) in enumerate(groups):
            v = place(v0 + np.tensordot(z, M.shapes, 1).astype(F))
            if g == 1:
                v = v.copy()
                v[ids] = (v[ids] - cen) @ Q0.T + cen + q0
            n = normals(v, vt)[ids]
            p = v[ids]
            i = closest(p.astype(F), P.astype(F))
            d = ((p - P[i]) * PN[i]).sum(1)
            dist = np.linalg.norm(p - P[i], axis=1)
            w = ((n * PN[i]).sum(1) > .4) / (1 + (dist / (.02 if g == 0 else .006)) ** 2)
            A_ = np.einsum('vij,cvj->cvi', turn[ids], M.shapes[J][:, ids], optimize=True)
            if g == 1:
                A_ = A_ @ Q0.T
                rel = p - cen - q0
                rigid = np.concatenate([np.stack([np.cross(np.tile(e, (len(p), 1)), rel) for e in np.eye(3)]), np.stack([np.tile(e, (len(p), 1)) for e in np.eye(3)])])
                A_ = np.concatenate([A_, rigid])
            Jm = np.einsum('cvi,vi->vc', A_, PN[i])
            reg = np.concatenate([np.full(len(J), lam), np.full(len(A_) - len(J), 1e-3)])
            now = np.concatenate([z[J], np.zeros(len(A_) - len(J))])
            K, r = Jm.T @ (Jm * w[:, None]) + np.diag(reg * .02), Jm.T @ (w * d) + reg * .02 * now
            if g == 1 and it < 10:                                             # nose and corners of the mouth lead, the surface follows
                pos = {int(q): a for a, q in enumerate(ids)}
                for m, vi in (('nose', None), ('l_mouth', ml), ('r_mouth', mr)):
                    if vi is None or vi not in pos:
                        continue
                    a = A_[:, pos[int(vi)]]
                    e = p[pos[int(vi)]] - mark[m][0]
                    e = e * [1, 1, .15]
                    K, r = K + 6. * a @ (a * [1, 1, .15]).T, r + 6. * a @ e
            s = -np.linalg.solve(K, r)
            z[J] = np.clip(z[J] + s[:len(J)], -3.5, 3.5)
            if g == 1:
                o, th = s[len(J):len(J) + 3], np.linalg.norm(s[len(J):len(J) + 3])
                if th > 1e-9:
                    Q0 = human.about(o / th, th) @ Q0
                q0 = q0 + s[len(J) + 3:]
        if it % 4 == 3 or it == 13:
            say('step', it + 1, 'head: mean distance %.2f mm' % (1000 * dist[w > .3].mean()), 'body numbers', z[:6].round(2))
    v = place(v0 + np.tensordot(z, M.shapes, 1).astype(F))
    hh = np.clip((H - .9) * 10, 0, 1)[:, None]
    v = v * (1 - hh) + ((v - cen) @ Q0.T + cen + q0) * hh
    # what is left: a smooth pull onto the surface
    R_ = rings(vt, len(v))
    for a in (30, 16, 8, 4, 2):
        n = normals(v, vt)
        i = closest(v.astype(F), P.astype(F))
        d = P[i] - v
        ok = ((n * PN[i]).sum(1) > .5) & (np.linalg.norm(d, axis=1) < .02) & ~hand
        w = even(ok[:, None].astype(float), R_, a)
        v = v + even(d * ok[:, None], R_, a) / np.maximum(w, .25) * np.clip(w * 2, 0, 1)
    d = np.linalg.norm(P[closest(v.astype(F), P.astype(F))] - v, axis=1)
    say('after the pull: head %.2f mm, body %.2f mm' % (1000 * d[H > .98].mean(), 1000 * d[(H < .3) & ~hand].mean()))
    # the head in the frame of the simulated head, all characters alike
    b = B_HEAD
    G = R[b] * 1.
    face = ((v - cen - q0) @ Q0 + cen - T[b]) @ G / kh
    return M, W, v, face.astype(F), z


# ------------------------------------------------------------------------------------------------- pictures
def layout(M, head, N, box=None):
    """for every element of the picture: which triangle of the scan it shows, and where in it. box: the part of the layout that is shown"""
    keep = f'{human.ROOT}/build/layout_{N}_{"all" if box is None else "head"}.npz'
    if os.path.exists(keep):
        z = np.load(keep)
        return z['t'], z['w']
    lo, hi = (np.zeros(2), np.ones(2)) if box is None else (np.array(box[:2]), np.array(box[2:]))
    tid, wt = np.full((N, N), -1, np.int32), np.zeros((N, N, 3), F)
    U = (M.uv[M.tuv] - lo) / (hi - lo) * N - .5
    m = head[M.tri].all(1) if box is not None else np.ones(len(U), bool)
    for t in np.where(m)[0]:
        q = U[t]
        a, b = np.floor(q.min(0)).astype(int).clip(0, N - 1), np.ceil(q.max(0)).astype(int).clip(0, N - 1)
        X, Y = np.meshgrid(np.arange(a[0], b[0] + 1), np.arange(a[1], b[1] + 1))
        d = (q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[1, 1] - q[0, 1]) * (q[2, 0] - q[0, 0])
        if abs(d) < 1e-9:
            continue
        w1 = ((X - q[0, 0]) * (q[2, 1] - q[0, 1]) - (Y - q[0, 1]) * (q[2, 0] - q[0, 0])) / d
        w2 = ((q[1, 0] - q[0, 0]) * (Y - q[0, 1]) - (q[1, 1] - q[0, 1]) * (X - q[0, 0])) / d
        w = np.stack([1 - w1 - w2, w1, w2], -1)
        k = (w > -.02).all(-1)
        tid[Y[k], X[k]], wt[Y[k], X[k]] = t, w[k]
    os.makedirs(f'{human.ROOT}/build', exist_ok=True)
    np.savez(f'{keep}.{os.getpid()}.npz', t=tid, w=wt)
    os.replace(f'{keep}.{os.getpid()}.npz', keep)
    return tid, wt


def spread(a, ok, n=24):
    """continues a picture beyond the edge of its islands, so that no foreign colour bleeds in: the gaps are filled from smaller and smaller versions"""
    a = np.asarray(a, F) * ok[..., None]
    P = [(a, ok.astype(F))]
    while len(P[-1][0]) > 8 and len(P[-1][0]) % 2 == 0:
        c, w = P[-1]
        m = len(c) // 2
        s = w.reshape(m, 2, m, 2).sum((1, 3))
        P.append((c.reshape(m, 2, m, 2, -1).sum((1, 3)) / np.maximum(s, 1)[..., None], np.minimum(s, 1.)))
        P[-1] = P[-1][0] * (P[-1][1] > 0)[..., None], (P[-1][1] > 0).astype(F)
    up = P[-1][0]
    for c, w in P[-2::-1]:
        up = np.where(w[..., None] > 0, c, up.repeat(2, 0).repeat(2, 1))
    return up, np.ones_like(ok)


def look(pic, uv):
    """bilinear sample, v up"""
    h, w = pic.shape[:2]
    x, y = (uv[:, 0] % 1) * w - .5, (1 - uv[:, 1] % 1) * h - .5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = (x - i)[:, None], (y - j)[:, None]
    g = lambda j, i: pic[np.clip(j, 0, h - 1), np.clip(i, 0, w - 1)].astype(F)
    return (g(j, i) * (1 - a) + g(j, i + 1) * a) * (1 - b) + (g(j + 1, i) * (1 - a) + g(j + 1, i + 1) * a) * b


def paint(S, M, W, v, say=tell):
    """-> pictures of head and body in the layout of the scan, where they are real, and what kind of thing was seen"""
    f = S['t']
    out = {}
    hd = W[:, B_HEAD] > .9995
    for nm, N, box in (('head', HN, HEADBOX), ('body', BN, None)):
        tid, wt = layout(M, hd, N, box)
        ok = tid >= 0
        p = np.einsum('nk,nkj->nj', wt[ok], v[M.tri[tid[ok]]])
        own = np.where(S['v'][f][:, :, 1].max(1) > p[:, 1].min() - .03)[0]
        I, B = dense(S['v'], f[own], .0007 if nm == 'head' else .0016)
        I = own[I]
        P = np.einsum('nk,nkj->nj', B, S['v'][f[I]])
        N_ = normals(S['v'], f)
        PN = nz(np.einsum('nk,nkj->nj', B, N_[f[I]]))
        n = nz(np.einsum('nk,nkj->nj', wt[ok], normals(v, M.tri)[M.tri[tid[ok]]]))
        i = closest((p + n * .0015).astype(F), (P + PN * .0015).astype(F))                 # sides that face each other (lips, fingers) keep apart
        far = np.linalg.norm(P[i] - p, axis=1)
        uv = np.einsum('nk,nkj->nj', B[i], S['uv'][I[i]])
        pg = S['page'][I[i]]
        c = np.zeros((len(p), 3), F)
        for q in np.unique(pg):
            m = pg == q
            c[m] = look(S['pics'][q], uv[m])
        im = np.zeros((N, N, 3), F)
        im[ok] = c
        out[nm], out[nm + '_ok'], out[nm + '_far'] = im, ok, np.zeros((N, N), F)
        out[nm + '_far'][ok] = far
        out[nm + '_tid'], out[nm + '_wt'] = tid, wt
        say(nm, 'covered %.0f %%, distance %.1f mm' % (100 * ok.mean(), 1000 * far.mean()))
    return out


HEADBOX = (0., 0., .5, .5)


if __name__ == '__main__':
    import draw
    import time
    _t0[0] = time.time()
    S = READ[sys.argv[1].split('_')[0]](sys.argv[2])
    M, W, v, face, z = fit(S)
    out = paint(S, M, W, v)
    share = np.array([float(q) for q in sys.argv[3].split(',')])                # of him, of her
    np.savez_compressed(f'assets/wrap_{sys.argv[1]}.npz', share=share, v=v.astype(F), face=face, z=z.astype(F), head=out['head'].astype(np.uint8), body=out['body'].astype(np.uint8), head_ok=out['head_ok'], body_ok=out['body_ok'])
    if len(sys.argv) > 4:
        q = lambda a: a[::2, ::2]
        draw.png(sys.argv[4], np.concatenate([q(out['head']), q(out['body'])], 1).astype(np.uint8)[::-1].copy())
