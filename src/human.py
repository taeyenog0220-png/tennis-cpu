"""The bodies of the players: the Momentum Human Rig (Meta, Apache-2.0, assets/mhr), a surface learnt from scans of real people, hung on the
simulated skeleton of player.py.

Three things come from the scans: the shape (45 numbers per person), what the flesh does when a joint bends (pose correctives: 3000 shapes, here
compressed to the 64 that matter for tennis) and 72 movements of the face. Where the bones are is decided by the simulation alone."""
import os
import numpy as np
import body as Bd
from body import (nz, rot, frames, racket_frame, B_PEL, B_MID, B_CHE, B_HEAD, B_UAL, B_UAR, B_FAL, B_FAR, B_HAL, B_HAR, B_THL, B_THR, B_SHL, B_SHR, B_FOL, B_FOR, B_NECK,
                  B_T1L, B_T1R, B_T2L, B_T2R, B_BL, B_BR, B_U0L, B_U0R, B_UHL, B_UHR, B_H0L, B_H0R, B_HHL, B_HHR, B_GR, NB)
from player import (PEL, HPL, HPR, NCK, SHL, SHR, HED, ELL, ELR, WRL, WRR, KNL, KNR, ANL, ANR, TOL, TOR, GRP, TIP, SID, HDL)

F = np.float32
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANK = 64
FACS = ('browLowerer_L browLowerer_R cheekPuff_L cheekPuff_R cheekRaiser_L cheekRaiser_R cheekSuck_L cheekSuck_R chinRaiser_B chinRaiser_T dimpler_L dimpler_R eyesClosed_L eyesClosed_R '
        'eyesLookDown_L eyesLookDown_R eyesLookLeft_L eyesLookLeft_R eyesLookRight_L eyesLookRight_R eyesLookUp_L eyesLookUp_R innerBrowRaiser_L innerBrowRaiser_R jawDrop jawSidewaysLeft '
        'jawSidewaysRight jawThrust lidTightener_L lidTightener_R lipCornerDepressor_L lipCornerDepressor_R lipCornerPuller_L lipCornerPuller_R lipFunneler_LB lipFunneler_LT lipFunneler_RB '
        'lipFunneler_RT lipPressor_L lipPressor_R lipPucker_L lipPucker_R lipStretcher_L lipStretcher_R lipSuck_LB lipSuck_LT lipSuck_RB lipSuck_RT lipTightener_L lipTightener_R lipsToward_LB '
        'lipsToward_LT lipsToward_RB lipsToward_RT lowerLipDepressor_L lowerLipDepressor_R mouthLeft mouthRight nasolabialFurrow_L nasolabialFurrow_R noseWrinkler_L noseWrinkler_R '
        'nostrilCompressor_L nostrilCompressor_R nostrilDilator_L nostrilDilator_R outerBrowRaiser_L outerBrowRaiser_R upperLidRaiser_L upperLidRaiser_R upperLipRaiser_L upperLipRaiser_R').split()


def qmat(q):
    """rotation matrices of quaternions x, y, z, w"""
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*x.shape, 3, 3)


def euler(e):
    """Rz Ry Rx"""
    c, s = np.cos(e), np.sin(e)
    cx, cy, cz = np.moveaxis(c, -1, 0)
    sx, sy, sz = np.moveaxis(s, -1, 0)
    return np.stack([cy * cz, -cx * sz + sx * sy * cz, sx * sz + cx * sy * cz, cy * sz, cx * cz + sx * sy * sz, -sx * cz + cx * sy * sz, -sy, sx * cy, cx * cy], -1).reshape(*cx.shape, 3, 3)


def arc(u, v):
    """shortest turn that takes the unit vector u to v"""
    c = np.cross(u, v)
    K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    return np.eye(3) + K + K @ K / max(1 + u @ v, 1e-6)


def about(a, t):
    """turn by t about the unit axis a"""
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def twist(Q, a):
    """how far the rotation Q turns about its axis a (swing-twist split)"""
    v = np.array([Q[2, 1] - Q[1, 2], Q[0, 2] - Q[2, 0], Q[1, 0] - Q[0, 1]])
    return 2 * np.arctan2((v @ a), 1 + np.trace(Q)) if 1 + np.trace(Q) > 1e-6 else np.pi


class Model:
    """the scanned human being, metres"""
    def __init__(s):
        r, l = np.load(f'{ROOT}/assets/mhr/rig.npz'), np.load(f'{ROOT}/assets/mhr/lite.npz')
        s.base, s.shapes = l['base_shape'].astype(F) / 100, l['shape_vectors'].astype(F) / 100
        s.tri, s.uv, s.tuv = l['faces'].astype(np.int64), l['texcoords'].astype(F), l['texcoord_faces'].astype(np.int64)
        s.names, s.parent = [str(q) for q in r['joint_names']], r['joint_parents']
        s.j = {n: i for i, n in enumerate(s.names)}
        s.par = {str(n): i for i, n in enumerate(r['parameter_names'])}
        s.off, s.pre, s.PT = r['joint_offsets'] / 100., qmat(r['joint_prerotations']), r['parameter_transform'].astype(float)
        s.wi, s.ww = l['skin_indices'], l['skin_weights'].astype(F)
        s.W = np.zeros((3000, 750), F)
        i = r['0.sparse_indices']
        s.W[i[0], i[1]] = r['0.sparse_weight']
        s.G0, s.T0 = s.fk({})

    def fk(s, par):
        """joint frames for named parameters (all others zero)"""
        p = np.zeros(s.PT.shape[1])
        for n, v in par.items():
            p[s.par[n]] = v
        q = (s.PT @ p).reshape(-1, 7)
        L = s.pre @ euler(q[:, 3:6])
        R, T = np.zeros((127, 3, 3)), np.zeros((127, 3))
        for i, a in enumerate(s.parent):
            o = s.off[i] + q[i, :3] / 100
            R[i], T[i] = (L[i], o) if a < 0 else (R[a] @ L[i], T[a] + R[a] @ o)
        return R, T

    def features(s, G):
        """what the correctives look at: how every joint is turned against its parent"""
        a = s.parent[2:]
        M = s.pre[2:].transpose(0, 2, 1) @ G[a].transpose(0, 2, 1) @ G[2:]
        f = np.concatenate([M[:, :, 0], M[:, :, 1]], 1)
        f[:, 0] -= 1
        f[:, 4] -= 1
        return f

    def act(s, f):
        return np.maximum(s.W @ f.astype(F).ravel(), 0)

    def correctives(s):
        """the full 3000 shapes: only for making the avatar"""
        import zipfile
        keep = f'{ROOT}/build/correctives.npy'                                 # unpacking takes half a minute
        if os.path.exists(keep):
            return np.load(keep).astype(F)
        z = zipfile.ZipFile(f'{ROOT}/assets/mhr/mhr-assets-v1-lod1.zip')
        n = next(q for q in z.namelist() if q.endswith('.npz'))
        with zipfile.ZipFile(z.open(n)) as y, y.open('corrective_blendshapes.npy') as g:
            np.lib.format.read_magic(g)
            sh, fo, dt = np.lib.format.read_array_header_1_0(g)
            out, k = np.empty(sh, F), 100
            for i in range(0, sh[0], k):                                       # in pieces: 660 MB as a whole
                m = min(k, sh[0] - i)
                out[i:i + m] = np.frombuffer(g.read(m * sh[1] * 12), dt).reshape(m, sh[1], 3)
        out /= 100
        os.makedirs(f'{ROOT}/build', exist_ok=True)
        np.save(f'{keep}.{os.getpid()}.npy', out.astype(np.float16))
        os.replace(f'{keep}.{os.getpid()}.npy', keep)
        return out

    def pose(s, v, par):
        """plain skinning in the rig's own joints"""
        R, T = s.fk(par)
        D = R @ s.G0.transpose(0, 2, 1)
        t = T - np.einsum('nij,nj->ni', D, s.T0)
        return np.einsum('vk,vkij,vj->vi', s.ww, D[s.wi], v, optimize=True) + np.einsum('vk,vki->vi', s.ww, t[s.wi]), R, T


def particles(M):
    """the 21 mass points of player.py in the pose of the scan"""
    T, x = M.T0, np.zeros((21, 3))
    for a, n in ((HPL, 'l_upleg'), (HPR, 'r_upleg'), (KNL, 'l_lowleg'), (KNR, 'r_lowleg'), (ANL, 'l_foot'), (ANR, 'r_foot'), (TOL, 'l_ball'), (TOR, 'r_ball'), (NCK, 'c_neck'),
                 (SHL, 'l_uparm'), (SHR, 'r_uparm'), (ELL, 'l_lowarm'), (ELR, 'r_lowarm'), (WRL, 'l_wrist'), (WRR, 'r_wrist')):
        x[a] = T[M.j[n]]
    x[PEL] = (x[HPL] + x[HPR]) / 2 + (0, .0853, -.0284)
    e = (T[M.j['l_eye']] + T[M.j['r_eye']]) / 2
    x[HED] = e - (0, .0085, .0668)
    x[HDL] = x[WRL] + nz(T[M.j['l_middle1']] - x[WRL]) * .085
    x[GRP] = x[WRR] + nz(T[M.j['r_middle1']] - x[WRR]) * .085
    x[TIP], x[SID] = x[GRP] + (0, 0, .615), x[GRP] + (.125, 0, .45)
    return x


def bone_table(M):
    """rig joint -> [(bone of the simulation, share)]"""
    t = {}
    for n in M.names:
        L = n[0] == 'l'
        b = lambda l, r: l if L else r
        if n in ('body_world', 'root', 'c_spine0'):
            q = [(B_PEL, 1)]
        elif n == 'c_spine1':
            q = [(B_PEL, .35), (B_MID, .65)]
        elif n == 'c_spine2':
            q = [(B_MID, .65), (B_CHE, .35)]
        elif n == 'c_spine3' or 'clavicle' in n:
            q = [(B_CHE, 1)]
        elif n == 'c_neck_twist0_proc':
            q = [(B_CHE, .45), (B_NECK, .55)]
        elif n in ('c_neck', 'c_neck_twist1_proc'):
            q = [(B_NECK, .7), (B_HEAD, .3)]
        elif n[0] == 'c' or 'eye' in n:
            q = [(B_HEAD, 1)]
        elif 'uparm' in n or 'upleg' in n:
            U = [b(B_U0L, B_U0R), b(B_UHL, B_UHR), b(B_UAL, B_UAR)] if 'uparm' in n else [b(B_H0L, B_H0R), b(B_HHL, B_HHR), b(B_THL, B_THR)]
            k = int(n[n.index('twist') + 5]) / 2 if 'twist' in n else 2.
            i = min(int(k), 1)
            q = [(U[i], 1 - (k - i)), (U[i + 1], k - i)]
        elif 'lowarm' in n:
            U = [b(B_FAL, B_FAR), b(B_T1L, B_T1R), b(B_T2L, B_T2R)]
            k = int(n[n.index('twist') + 5]) / 2.5 if 'twist' in n else 0.
            i = min(int(k), 1)
            q = [(U[i], 1 - (k - i)), (U[i + 1], k - i)]
        elif n.endswith('wrist_twist'):
            q = [(b(B_T2L, B_T2R), 1)]
        elif 'lowleg' in n:
            q = [(b(B_SHL, B_SHR), 1)]
        elif 'ball' in n:
            q = [(b(B_BL, B_BR), 1)]
        elif any(k in n for k in ('foot', 'talocrural', 'subtalar', 'transversetarsal')):
            q = [(b(B_FOL, B_FOR), 1)]
        else:                                                                  # wrist and fingers
            q = [(b(B_HAL, B_GR), 1)]
        t[n] = [a for a in q if a[1] > 1e-6]
    return t


# ------------------------------------------------------------------------------------------------- hands
RG = .0162                                                                     # the handle under the fingers


def hand_pose(M, v0, C=None):
    """right hand closed around the handle, left hand at ease. -> vertices in the scan's pose, handle frame (R, p) in the hand, parameters"""
    side = 'r'
    J = lambda n, T: T[M.j[f'{side}_{n}']]
    T = M.T0
    w, m1, i1, p1 = J('wrist', T), J('middle1', T), J('index1', T), J('pinky1', T)
    h = nz(m1 - w)
    palm = nz(np.cross(i1 - w, p1 - w))                                        # towards the palm
    hand = np.array([f'{side}_' in n and any(k in n for k in ('wrist', 'pinky', 'ring', 'middle', 'index', 'thumb')) and 'twist' not in n for n in M.names])
    ow = (M.ww * hand[M.wi]).sum(1) > .5
    q = v0[ow] - w
    if (q @ palm).max() < -(q @ palm).min():                                   # the fingers bend towards the palm
        pass
    b = M.pose(v0, {f'{side}_middle1_rz': .8})[0][ow] - w
    palm = palm * np.sign(((b - q) @ palm).sum())
    a = nz((i1 + h * .006) - (w + h * .030 + (p1 - m1) * .62))                 # diagonal: from the heel of the hand to the root of the index finger
    c = (i1 + p1) / 2 * .55 + (w + h * .030) * .45
    c = c + a * ((w + h * .055 - c) @ a) * .4
    part = {n: (M.ww * np.array([f'{side}_{n}' in k for k in M.names])[M.wi]).sum(1) > .6 for n in ('index', 'middle', 'ring', 'pinky', 'thumb')}
    still = ow & ~np.any(list(part.values()), 0)

    def gap(v, c):                                                             # distance to the axis of the handle, where it runs
        d = v - c
        u = d @ a
        return np.where(np.abs(u) < .062, np.linalg.norm(d - u[:, None] * a, axis=1), 9.)
    for _ in range(40):                                                        # the handle is pressed into the palm: 2 mm of flesh give way
        c = c + palm * np.clip(RG - .0022 - gap(v0[still], c).min(), -.004, .004)
    par = {}
    for f in ('index', 'middle', 'ring', 'pinky'):
        for j in (1, 2, 3):
            n = f'{side}_{f}{j}_rz'
            seg = part[f] & ((M.ww * np.array([k == f'{side}_{f}{j}' for k in M.names])[M.wi]).sum(1) > .55)
            best = 0.
            for x in np.arange(0., (1.45, 1.55, 1.25)[j - 1], .05):
                g = gap(M.pose(v0, {**par, n: x})[0][seg], c).min()
                if g < RG - .0014:
                    break
                best = x
            par[n] = best
    rng = np.random.default_rng(2)                                             # the thumb lies across, over the middle finger
    keys = [f'{side}_thumb{k}' for k in ('0_ry', '0_rz', '1_rx', '1_ry', '1_rz', '2_rz', '3_rz')]
    lo, hi = np.array([-1, -1, -.5, -.5, -.2, 0, 0]), np.array([1, 1, .5, .5, 1, 1.3, 1.2])
    tv = np.where(part['thumb'])[0]
    tip = tv[(M.ww[tv] * np.array([k == f'{side}_thumb3' for k in M.names])[M.wi[tv]]).sum(1) > .55]
    seen = np.where(part['middle'] | part['index'])[0]
    cur = M.pose(v0, par)[0]
    ref = cur[seen]
    i2 = M.pose(v0, par)[2][M.j[f'{side}_middle2']]

    def cost(x):
        R, T_ = M.fk({**par, **dict(zip(keys, x))})
        D = R @ M.G0.transpose(0, 2, 1)
        t = T_ - np.einsum('nij,nj->ni', D, M.T0)
        v = np.einsum('vk,vkij,vj->vi', M.ww[tv], D[M.wi[tv]], v0[tv], optimize=True) + np.einsum('vk,vki->vi', M.ww[tv], t[M.wi[tv]])
        g = gap(v, c)
        e = v[np.isin(tv, tip)]
        near = np.sqrt(((e[::6, None] - ref[None, ::5]) ** 2).sum(-1)).min()
        return 60 * np.maximum(RG - .0014 - g, 0).max() + 3 * np.abs(gap(e, c).min() - RG) + 1.2 * np.linalg.norm(e.mean(0) - (i2 + (c + a * ((i2 - c) @ a) - i2) * .0)) + 8 * max(0., .0035 - near) + .004 * (x ** 2).sum()
    x = np.array([0, 0, 0, 0, .2, .3, .2])
    fx, sd = cost(x), .35
    for k in range(900):
        y = np.clip(x + rng.normal(0, sd, 7) * (rng.random(7) < .5), lo, hi)
        fy = cost(y)
        if fy < fx:
            x, fx = y, fy
        sd = max(.03, sd * .996)
    par.update(zip(keys, x))
    for f, k in (('index', .11), ('middle', .15), ('ring', .19), ('pinky', .22)):      # the free hand: the tendons pull the fingers a little closed
        for j in (1, 2, 3):
            par[f'l_{f}{j}_rz'] = k * (1, 1.15, .8)[j - 1]
    par['l_thumb1_rz'], par['l_thumb2_rz'] = .12, .22
    lat = nz(np.cross(a, palm))
    H = np.stack([lat, a, np.cross(lat, a)], 1)                                # handle frame: y along the racket
    v = M.pose(v0, par)[0]
    if C is not None:
        G, _ = M.fk(par)
        f = M.features(G)
        v = M.pose(v0 + np.tensordot(M.act(f), C, 1), par)[0]
    return v.astype(F), H, c, par


def nails(M, w):
    """1 on the nails: the back of the last joint of every finger"""
    o = np.zeros(len(M.base), F)
    n = smooth(M.base, M.tri, np.arange(len(M.base)))
    for sd in 'lr':
        for f in ('index', 'middle', 'ring', 'pinky', 'thumb'):
            i = np.where((M.ww * np.array([q == f'{sd}_{f}3' for q in M.names])[M.wi]).sum(1) > .5)[0]
            d = M.pose(M.base, {f'{sd}_{f}3_rz': .3})[0][i] - M.base[i]
            a = nz(M.base[i].mean(0) - M.T0[M.j[f'{sd}_{f}3']])
            u = (M.base[i] - M.T0[M.j[f'{sd}_{f}3']]) @ a
            palm = d[np.argmax(u)]
            palm = nz(palm - a * (palm @ a))
            o[i] = ((n[i] @ palm < -.62) & (u > .42 * u.max())).astype(F)
    return o


def rings_blur(t, v, w, rounds=400):
    """values v (already times weight w) continued over the mesh to the points that have none"""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    a, b = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    c = v / np.maximum(w, 1e-6)[:, None]
    has = w > 0
    s = np.where(has[:, None], c, 0.)
    k = has.astype(float)
    for _ in range(rounds):
        q = np.bincount(a, k[b], len(w))
        z = np.stack([np.bincount(a, (s * k[:, None])[b, j], len(w)) for j in range(v.shape[1])], 1) / np.maximum(q, 1e-9)[:, None]
        m = ~has & (q > 0)
        s[m], k[m] = z[m], 1.
    return s


# ------------------------------------------------------------------------------------------------- hanging it on the simulation
class Hang:
    """bone frames of the simulation, those between them, and where the scan has the same bones"""
    def __init__(s, M, H, c, L):
        x = s.xm = particles(M)
        R, T = frames(x, rest=True)
        s.Rm, s.Tm = np.zeros((NB, 3, 3)), np.zeros((NB, 3))
        s.Rm[:len(R)], s.Tm[:len(T)] = R, T
        for a, b in ((B_U0L, B_UAL), (B_UHL, B_UAL), (B_U0R, B_UAR), (B_UHR, B_UAR), (B_H0L, B_THL), (B_HHL, B_THL), (B_H0R, B_THR), (B_HHR, B_THR)):
            s.Rm[a], s.Tm[a] = R[b], T[b]
        s.Tm[B_GR] = c + H[:, 1] * s.reach(c, H[:, 1], x[WRR], L)
        s.Rm[B_GR] = H
        s.Tm[B_HAL], s.Tm[B_T1L], s.Tm[B_T2L], s.Tm[B_T1R], s.Tm[B_T2R] = x[WRL], x[ELL], x[ELL], x[ELR], x[ELR]
        s.d0 = nz(H.T @ (x[WRR] - s.Tm[B_GR]))                                 # where the wrist is, seen from the handle

    @staticmethod
    def reach(c, a, w, L):
        """the point of the handle whose distance from the wrist is that of the simulation"""
        d = c - w
        b, q = d @ a, d @ d - L * L
        k = b * b - q
        return -b + np.sqrt(k) if k > 0 else -b

    def full(s, x, R, T):
        """fills the frames 27.. : upper arm and thigh without and with half of their own twist, the hand on the handle, and the twist of the forearm that follows from it"""
        for par, bones, zero, half in ((B_CHE, (B_UAL, B_UAR), (B_U0L, B_U0R), (B_UHL, B_UHR)), (B_PEL, (B_THL, B_THR), (B_H0L, B_H0R), (B_HHL, B_HHR))):
            C = R[par] @ s.Rm[par].T
            for b, z, h in zip(bones, zero, half):
                y = R[b][:, 1]
                Q = arc(nz(C @ s.Rm[b][:, 1]), y) @ C @ s.Rm[b]
                t = twist(R[b] @ Q.T, y)
                R[z], T[z] = Q, T[b]
                R[h], T[h] = about(y, t * .5) @ Q, T[b]
        r, g = racket_frame(x)
        d = nz(r.T @ (x[WRR] - g))
        a0, a1 = s.d0, d
        r0, r1 = np.hypot(a0[0], a0[2]), np.hypot(a1[0], a1[2])
        w = np.clip((r1 - .08) / .22, 0, 1)
        t = np.arctan2(a1[0], a1[2]) - np.arctan2(a0[0], a0[2])
        t = ((t + np.pi) % (2 * np.pi) - np.pi) * w * w * (3 - 2 * w)          # the hand goes round the handle first, then it tilts
        Q = about(np.array([0., 1, 0]), t)
        R[B_GR], T[B_GR] = r @ arc(nz(Q @ a0), d) @ Q, g
        D = R[B_FAR] @ s.Rm[B_FAR].T
        y = -R[B_FAR][:, 1]
        t = np.clip(twist(R[B_GR] @ s.Rm[B_GR].T @ D.T, y), -2.3, 2.3)
        for b, k in ((B_T1R, .5), (B_T2R, 1.)):
            R[b], T[b] = about(y, t * k) @ R[B_FAR], x[ELR]
        return R, T


class Flesh:
    """pose correctives for the bones of the simulation: x -> 64 numbers -> displacement in the rest pose"""
    def __init__(s, M, hang, table):
        s.J = np.array([max(table[n], key=lambda q: q[1])[0] for n in M.names])
        hand = np.array([any(k in n for k in ('pinky', 'ring', 'middle', 'index', 'thumb')) for n in M.names])
        s.off = np.where(hand[2:])[0]                                          # fingers keep their shape: it is part of the mesh
        s.pre, s.parent, s.G0, s.W, s.Rm = M.pre, M.parent, M.G0, M.W, hang.Rm
        s.zero = M.features(M.G0)

    def act(s, R):
        D = R[s.J] @ s.Rm[s.J].transpose(0, 2, 1)
        G = D @ s.G0
        f = Model.features(s, G)
        f[s.off] = 0
        return np.maximum(s.W @ f.astype(F).ravel(), 0)


def weights27(M, table):
    B = np.zeros((127, NB), F)
    for n, q in table.items():
        for b, w in q:
            B[M.j[n], b] += w
    w = np.zeros((len(M.base), NB), F)
    for k in range(8):
        w += M.ww[:, k:k + 1] * B[M.wi[:, k]]
    return w / w.sum(1, keepdims=True)

class _Facs(dict):
    def __missing__(s, n):
        s[n] = i = [i for i, k in enumerate(FACS) if k == n or k.rsplit('_', 1)[0] == n]
        return i


_facs = _Facs()


class Mimic:
    """the moving face: 72 movements of the scan, driven by what goes on inside the player (life.py). Lids, lips, cheeks, brows and wings of the nose
    move as they do in people; points that are not part of the mesh (lashes) go with the skin next to them"""
    def __init__(s, v, t, D, same):
        s.v, s.same = np.asarray(v, F), same
        s.i = np.where(np.abs(D).max((0, 2)) > 2e-5)[0]
        s.D = np.ascontiguousarray(D[:, s.i].reshape(len(D), -1), F)
        m = np.zeros(len(v), bool)
        m[s.i] = True
        s.t = t[m[t].any(1)]
        s.root = {}

    @staticmethod
    def pull(q, gaze=(0., 0.)):
        """numbers of life.py -> how hard every muscle group of the face works"""
        c = np.zeros(len(FACS), F)

        def a(n, w):
            c[_facs[n]] += w
        breath, tired, effort, blink, squint, brow, jaw, smile, stretch, heart, glare, air = (float(z) for z in q)
        squint = min(1., squint + .30 * effort)                              # who strikes hard narrows the eyes and sets the jaw: he is not startled
        jaw, stretch = jaw * (1 - .55 * effort), stretch * (1 - .45 * effort)
        up, down, yes, no = max(0., brow), max(0., -brow), max(0., smile), max(0., -smile)
        low = min(1., max(0., -float(gaze[1])) * 2.2) * (1 - .55 * effort)                        # the lid already follows a look down: a half closed eye would shut
        a('eyesClosed', min(1., .33 * (1 - .62 * low) + (.67 + .30 * low) * blink)), a('lidTightener', (.22 + .70 * squint) * (1 - blink) * (1 - .6 * low)), a('cheekRaiser', min(1., .55 * squint + .60 * yes + .45 * stretch))
        a('browLowerer', min(1.1, .95 * down + .25 * squint)), a('innerBrowRaiser', .75 * up + .35 * no), a('outerBrowRaiser', .70 * up)
        a('jawDrop', min(1., .52 * jaw)), a('lipCornerPuller', .85 * yes + .11 * (1 - no)), a('lipCornerDepressor', .7 * no), a('chinRaiser_B', .45 * no)
        a('lipStretcher', .60 * stretch), a('upperLipRaiser', .45 * stretch + .15 * yes), a('lowerLipDepressor', .55 * stretch + .1 * jaw), a('noseWrinkler', .45 * stretch), a('nasolabialFurrow', min(1., .5 * stretch + .5 * yes))
        a('nostrilDilator', min(1., .5 * stretch + max(0., air) * .5 + .3 * jaw)), a('lipTightener', .35 * effort * (1 - jaw))
        x, y = float(gaze[0]), float(gaze[1])
        a('eyesLookLeft', min(1., max(0., x) * 2.)), a('eyesLookRight', min(1., max(0., -x) * 2.)), a('eyesLookUp', min(1., max(0., y) * 2.2)), a('eyesLookDown', min(1., max(0., -y) * 2.2) * .80)
        return c

    def move(s, p, q, gaze=(0., 0.), root=None):
        d = (s.pull(q, gaze) @ s.D).reshape(-1, 3)
        if root is None and len(p) == len(s.i):
            return p + d
        r = np.asarray(p if root is None else root, F)
        k = len(r), float(r[0, 0]), float(r[-1, 1])
        if k not in s.root:
            from sweat import nearest
            s.root[k] = nearest(r, s.v[s.i])[:2]
        I, w = s.root[k]
        return p + (d[I] * w[..., None]).sum(1)

    def mesh(s, v, n, q, gaze):
        o, nn = np.array(v, F), np.array(n, F)
        o[s.i] += (s.pull(q, gaze) @ s.D).reshape(-1, 3)
        nn = nz(nn + smooth(o, s.t, s.same) - smooth(np.asarray(v, F), s.t, s.same)).astype(F)
        return o, nn, np.full(len(v), min(1., float(q[6]) * 1.6 + .25 * float(q[8]) + .3 * max(0., float(q[7]))), F)


def smooth(v, t, same):
    """normals of a mesh whose points are doubled along the seams of its picture (same: point -> first of its doubles)"""
    f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    n = np.stack([sum(np.bincount(same[t[:, c]], f[:, e], len(v)) for c in range(3)) for e in range(3)], 1)
    return nz(n)[same]


def thin(v, t, uv, h, same, isle):
    """fewer triangles for players far away: a group of points is replaced by the one in its middle, which keeps its place in the picture. -> index of the points (place), of their picture coordinates, triangles"""
    q = np.round(v / h).astype(np.int64)
    _, g = np.unique(q, axis=0, return_inverse=True)
    g = g.ravel()
    c = np.stack([np.bincount(g, v[:, i]) for i in range(3)], 1) / np.bincount(g)[:, None]
    d = ((v - c[g]) ** 2).sum(1)
    o = np.lexsort((d, g))
    rep = o[np.searchsorted(g[o], np.arange(len(c)))]
    key = g * (isle.max() + 1) + isle                                          # a group that crosses a seam has a point on either side
    o = np.lexsort((d, key))
    ku, first = np.unique(key[o], return_index=True)
    pic = o[first]
    pos = rep[g[pic]]
    tt = np.searchsorted(ku, key[t])
    w = np.searchsorted(ku, ku)
    gg = g[pic][tt]
    ok = (gg[:, 0] != gg[:, 1]) & (gg[:, 1] != gg[:, 2]) & (gg[:, 0] != gg[:, 2])
    tt = tt[ok]
    _, i = np.unique(np.sort(g[pic][tt], 1), axis=0, return_index=True)
    return pos, pic, tt[np.sort(i)]


def islands(t, n):
    p = np.arange(n)
    while True:
        m = p[t].min(1)
        q = p.copy()
        for c in range(3):
            np.minimum.at(q, t[:, c], m)
        q = q[q]
        if (q == p).all():
            return np.unique(p, return_inverse=True)[1].ravel()
        p = q


LOOKS = {False: {}, True: {}}                                                  # face: identity numbers 20..39 of the two players


def dress(s, f):
    """makes skin, face and hands of an avatar s. f: distance to the athletic figure the clothes are cut for; the scan is fitted to it"""
    from anatomy import EYE
    pl, fem, k = s.pl, s.fem, s.pl.k
    M = Model()
    sc, sh = 1.045 * k, .99 * k
    table = bone_table(M)
    C = M.correctives()
    v0 = M.base.copy()
    for i, c in LOOKS[fem].items():
        v0 += c * M.shapes[i]
    vh, H, c, par = hand_pose(M, v0, C)
    hang = s.hang = Hang(M, H, c, pl.hand / sc)
    x = s.x0
    R, T = np.zeros((NB, 3, 3)), np.zeros((NB, 3))
    a, b = frames(x, rest=True)
    R[:len(a)], T[:len(a)] = a, b
    s.R0, s.T0 = hang.full(x, R, T)
    w = weights27(M, table)
    # the bones of the simulation are a little longer or shorter than those of the scan
    xm = hang.xm
    S = np.tile(np.array([sc, sc, sc]), (NB, 1))
    ln = lambda q, i, j: np.linalg.norm(q[i] - q[j])
    for bones, i, j in (((B_UAL, B_U0L, B_UHL), SHL, ELL), ((B_UAR, B_U0R, B_UHR), SHR, ELR), ((B_FAL, B_T1L, B_T2L), ELL, WRL), ((B_FAR, B_T1R, B_T2R), ELR, WRR), ((B_THL, B_H0L, B_HHL), HPL, KNL),
                        ((B_THR, B_H0R, B_HHR), HPR, KNR), ((B_SHL,), KNL, ANL), ((B_SHR,), KNR, ANR)):
        for q in bones:
            S[q, 1] = ln(x, i, j) / ln(xm, i, j)
    S[B_HEAD] = sh
    L = np.einsum('bij,bj,bkj->bik', s.R0, S, hang.Rm)                          # scan -> rest pose of the player
    place = lambda v: np.einsum('vb,bij,vj->vi', w, L, v, optimize=True) + w @ (s.T0 - np.einsum('bij,bj->bi', L, hang.Tm))
    turn = np.einsum('vb,bij->vij', w, L, optimize=True)
    # figure: the 20 body numbers of the scan that come closest to the athlete (Gauss-Newton)
    from body import grad
    J = [i for i in range(20)]
    limb = w[:, [B_HAL, B_GR, B_FOL, B_FOR, B_BL, B_BR, B_HEAD]].sum(1)
    use = np.where((limb < .02) & (w[:, B_NECK] < .3))[0][::3]
    z = np.zeros(len(J))
    A = np.einsum('vij,cvj->cvi', turn[use], M.shapes[J][:, use], optimize=True)
    base = place(vh)
    for _ in range(8):
        p = base[use] + np.tensordot(z, A, 1)
        d, g = f(p.astype(F)), grad(f, p.astype(F))
        d = d - .0010
        Jm = np.einsum('cvi,vi->vc', A, g)
        hw = 1 / (1 + (d / .012) ** 2)
        z = z - np.linalg.solve(Jm.T @ (Jm * hw[:, None]) + np.eye(len(J)) * .0040, Jm.T @ (hw * d) + .0040 * z)
        z = np.clip(z, -3.5, 3.5)
    p = base[use] + np.tensordot(z, A, 1)
    s.fit = float(np.abs(f(p.astype(F))).mean()), z
    v = base + np.einsum('vij,vj->vi', turn, np.tensordot(z, M.shapes[J], 1))
    import skin as K
    from wrap import even, rings as K_rings
    # what clothes cover lies exactly on the figure they are cut for, and runs out evenly towards elbows and knees
    along = lambda a, b: np.clip(((v - x[a]) @ (x[b] - x[a])) / ((x[b] - x[a]) ** 2).sum(), 0, 1)
    fade = lambda t_: 1 - np.clip((t_ - .68) / .30, 0, 1) ** 2 * (3 - 2 * np.clip((t_ - .68) / .30, 0, 1))
    cov = w[:, [B_PEL, B_MID, B_CHE]].sum(1)
    for bones, a, b in (((B_UAL, B_U0L, B_UHL), SHL, ELL), ((B_UAR, B_U0R, B_UHR), SHR, ELR), ((B_THL, B_H0L, B_HHL), HPL, KNL), ((B_THR, B_H0R, B_HHR), HPR, KNR)):
        cov = cov + w[:, list(bones)].sum(1) * fade(along(a, b))
    R_ = K_rings(M.tri, len(v))
    for _ in range(3):
        i = np.where(cov > .02)[0]
        q = np.zeros_like(v)
        d_ = f(v[i].astype(F)) + .0015
        q[i] = -grad(f, v[i].astype(F)) * (np.clip(d_, -.012, .030) * cov[i])[:, None]
        v = v + even(q, R_, 4)
    src = K.sources(fem)
    if src:                                                                    # the head: mean of the faces of all characters, a person who does not exist
        G_ = s.R0[B_HEAD]
        own = (v - s.T0[B_HEAD]) @ G_ / k
        lid_ = lambda q: np.abs(q[np.unique(M.tri[K.hole(M, K.EYES[0]) | K.hole(M, K.EYES[1])])]).mean(0)
        want = sum(q * (z_['face'] - lid_(z_['face'])[None] * [0, 1, 1]) for q, z_ in src) + lid_(own) * [0, 1, 1]
        st = lambda a, b, x_: (lambda t_: t_ * t_ * (3 - 2 * t_))(np.clip((x_ - a) / (b - a), 0, 1))
        import beauty
        li, mo = np.unique(M.tri[K.hole(M, K.EYES[0]) | K.hole(M, K.EYES[1])]), np.unique(M.tri[K.hole(M, K.MOUTH)])
        ctr = lambda q_: (np.abs(q_[li]).mean(0), q_[mo].mean(0) * [0, 1, 1])
        want = beauty.shape(want, fem, *ctr(want))
        want = want + ctr(own)[0] * [0, 1, 1] - ctr(want)[0] * [0, 1, 1]
        R_ = K_rings(M.tri, len(v))
        # where they had hair, their shape is that of the hair: the scalp stays that of the scan, and so do ears and neck. Between the face and these the change dies out evenly
        eye_, mo_ = ctr(own)
        mask = (w[:, B_HEAD] > .97) & (own[:, 2] > .036) & (own[:, 1] < eye_[1] + .046) & (own[:, 1] > mo_[1] - .030)
        still = (w[:, B_HEAD] < .04) | (own[:, 2] < -.045) | (own[:, 1] > eye_[1] + .080) | ((np.abs(own[:, 0]) > .071) & (own[:, 1] > eye_[1] - .06) & (own[:, 2] < .03))
        d0 = np.where(mask[:, None], want - own, 0.)
        d_ = d0.copy()
        for _ in range(500):
            d_ = even(d_, R_, 1)
            d_[mask], d_[still] = d0[mask], 0.
        own = own + d_
        own = own + [0, EYE[1] + .0010 - lid_(own)[1], 0] * st(.0, .9, w[:, B_HEAD])[:, None]        # the eyes where the simulation has them
        own = skull(own, w[:, B_HEAD], eye_[1] - EYE[1] * 0)
        v = own * k @ G_.T + s.T0[B_HEAD]
    # what the flesh does when joints bend: 64 shapes, found from poses all over the range of the joints
    fl = s.flesh = Flesh(M, hang, table)
    rng = np.random.default_rng(4)
    act = []
    for i in range(420):
        q = pose_sample(pl, rng)
        a, b = frames(q)
        R, T = np.zeros((NB, 3, 3)), np.zeros((NB, 3))
        R[:len(a)], T[:len(a)] = a, b
        act.append(fl.act(hang.full(q, R, T)[0]))
    act = np.array(act)
    zero = fl.act(s.R0)
    free = 1 - np.clip(w[:, B_HEAD] * 1.6 - .5, 0, 1)                          # the head is bone: nothing bulges there
    live = np.where(act.max(0) > 1e-4)[0]
    Q = (act - zero)[:, live] @ C[live].reshape(len(live), -1)
    U, e, Vt = np.linalg.svd(Q @ Q.T)
    r = min(RANK, (e > e[0] * 1e-7).sum())
    B = (U[:, :r] / np.sqrt(e[:r])).T @ Q                                      # orthonormal shapes
    s.flow = np.zeros((3000, r), F)
    s.flow[live] = C[live].reshape(len(live), -1) @ B.T
    s.calm = zero @ s.flow
    s.lost = float(1 - e[:r].sum() / e.sum())
    B = B.reshape(r, -1, 3) * free[None, :, None]
    v = v + np.einsum('vij,vj->vi', turn, np.tensordot(zero, C, 1) * free[:, None])
    del C
    B = np.einsum('vij,cvj->vic', turn, B, optimize=True).astype(F)
    # points are doubled along the seams of the picture
    vm = np.zeros(len(M.uv), np.int64)
    vm[M.tuv] = M.tri
    first = np.full(len(M.base), -1)
    first[vm[::-1]] = np.arange(len(vm))[::-1]
    same, isle = first[vm], islands(M.tuv, len(vm))
    n = smooth(v[vm].astype(F), M.tuv, same)
    lips, lid = K.hole(M, K.MOUTH), K.hole(M, K.EYES[0]) | K.hole(M, K.EYES[1])
    hd = w[:, B_HEAD] > .9995
    t = M.tuv[~(lips | lid)]
    th = hd[vm[t]].all(1)

    def part(t):
        u, i = np.unique(t, return_inverse=True)
        q = np.full(len(vm), -1)
        q[u] = np.arange(len(u))
        sm = same[u]
        _, fi, inv = np.unique(sm, return_index=True, return_inverse=True)
        return u, i.reshape(-1, 3), fi[inv.ravel()], isle[u]
    u, s.bt, s.bsame, s.bisle = part(t[~th])
    q = M.uv[M.tuv]
    q = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])
    q = np.bincount(isle[M.tuv[:, 0]], q)
    right = (q > 0)[isle].astype(F)                                            # is the picture seen from outside or mirrored? (the renderer needs it for the relief)
    s.bv, s.bn, s.bw = v[vm[u]].astype(F), n[u].astype(F), w[vm[u]]
    s.buv = np.concatenate([M.uv[u], int(fem) + .25 * right[u][:, None]], 1).astype(F)
    s.bB = B[vm[u]]
    s.src = vm[u]
    E = np.einsum('vij,cvj->vic', turn, M.shapes[45:], optimize=True).astype(F)[s.src]
    s.bi = np.where(np.abs(E).max((1, 2)) > 5e-5)[0]                           # skin of the body that moves with the face: below the jaw, the throat
    s.bE = E[s.bi]
    foot = s.bw[:, [B_FOL, B_FOR, B_BL, B_BR]].sum(1) > .5
    s.shod = foot & (s.bv[:, 1] < .062 * k)
    s.bt = s.bt[~s.shod[s.bt].any(1)]
    r = np.clip((.105 * k - s.bv[:, 1]) / (.03 * k), 0, 1) * foot              # the sock is pressed together by the shoe
    ank = np.where(s.bv[:, :1] > 0, x[ANL], x[ANR])
    s.bv = (s.bv + (ank - s.bv) * [1, 0, 1] * (.16 * r)[:, None]).astype(F)
    u, ht, s.hsame, s.hisle = part(t[th])
    G = s.R0[B_HEAD]
    loc = lambda q: ((q - s.T0[B_HEAD]) @ G / k).astype(F)
    D = np.einsum('ij,cvj->cvi', G.T @ L[B_HEAD] / k, M.shapes[45:][:, vm[u]], optimize=True)
    hv, hn, huv = loc(v[vm[u]]), (n[u] @ G).astype(F), M.uv[u]
    rim = loc(v[np.unique(M.tri[lips])])
    mv, mt, mn, muv, mj = K.mouth(s, M, rim)
    jd = D[FACS.index('jawDrop')]                                              # teeth of the lower jaw and tongue go where the chin goes, as one piece
    q = np.linalg.norm(jd, axis=1)
    q = q > .75 * q.max()
    a, b = hv[q], hv[q] + jd[q]
    U_, _, Vt_ = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    Q = Vt_.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt_.T @ U_.T))]) @ U_.T
    E = np.zeros((len(D), len(mv), 3), F)
    E[FACS.index('jawDrop')] = ((mv - a.mean(0)) @ Q.T + b.mean(0) - mv) * mj[:, None]
    D = np.concatenate([D, E], 1)
    ht = np.concatenate([ht, mt + len(hv)])
    s.hsame = np.concatenate([s.hsame, np.arange(len(mv)) + len(hv)])
    s.hisle = np.concatenate([s.hisle, s.hisle.max() + 1 + (muv[:, 0] * 100).astype(int)])
    s.skinned = len(hv)
    huv = np.concatenate([huv, muv])
    s.head = np.concatenate([hv, mv]), ht, np.concatenate([hn, mn]), np.concatenate([huv, 2 + int(fem) + .25 * right[np.concatenate([u, np.zeros(len(mv), int)])][:, None]], 1).astype(F)
    s.face = Mimic(s.head[0], ht, D, s.hsame)
    s.hsrc = vm[u]
    lv = loc(v)
    li, mo = np.unique(M.tri[lid]), np.unique(M.tri[lips])
    s.pics, s.maps = K.paint(M, w, fem, v.astype(F), lv, np.abs(lv[li]).mean(0), lv[mo].mean(0), lv[li])
    # the ball of the eye touches the rim of the lids, where the lashes grow
    q = loc(v)[np.unique(M.tri[lid])]
    s.lidrim = q
    q = q * [1, 1, 1] * np.where(q[:, :1] > 0, [[1, 1, 1]], [[-1, 1, 1]])
    e = EYE.astype(float).copy()
    for _ in range(30):
        d = q - e
        r = np.linalg.norm(d, axis=1)
        e = e + np.linalg.lstsq(d / r[:, None], r - .0123, rcond=None)[0]
    s.eyec = e
    s.nail = nails(M, w)[s.src]
    return M


_poses = {}


def skull(p, w, eye):
    """what the fit to a scan with a shaved, flattened head leaves wrong: the vault lies 112 mm above the eyes, not 94, lips and chin stand 11 and 4 mm
    before the brow, not 22, and below the jaw the skin goes back to the throat instead of hanging down"""
    st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    p = np.array(p, float)
    y, z, x = p[:, 1].copy(), p[:, 2].copy(), np.abs(p[:, 0])
    p[:, 1] += .0105 * st(.030, .100, y) * w
    front = st(.010, .090, z)
    p[:, 2] -= (.0045 * st(.010, -.045, y) + .0065 * st(-.045, -.100, y)) * front * w ** .5
    p[:, 2] += .0040 * np.exp(-.5 * (((y + .022) / .012) ** 2 + (x / .010) ** 2)) * st(.095, .112, z)
    under = st(-.096, -.116, y) * st(-.160, -.128, y) * st(.010, .035, z) * st(.050, .034, x)
    p[:, 1] += .0150 * under * st(.112, .080, z)
    p[:, 2] -= .0120 * st(-.106, -.122, y) * st(-.165, -.135, y) * st(.020, .050, z) * st(.050, .030, x)
    # no soft flesh under the edge of the jaw: from the corner to the chin the skin turns in at once
    jowl = np.exp(-.5 * (((y + .100) / .011) ** 2 + ((x - .036) / .016) ** 2)) * st(.010, .040, z) * st(.100, .070, z)
    p[:, 1] += .0045 * jowl
    return p


def pose_sample(pl, rng):
    """a posture as it occurs in play: taken from a recorded match when there is one, else the rest pose with every joint turned at random"""
    fn = f'{ROOT}/assets/poses.npz'
    if fn not in _poses:
        _poses[fn] = np.load(fn)['x'].astype(float)
    P = _poses[fn]
    return P[int(rng.integers(len(P)))] * pl.k


def hair(s, H, N):
    """hair on the skull of the scan, then brows and lashes"""
    import groom
    b = ((s.bv - s.T0[B_HEAD]) @ s.R0[B_HEAD] / s.pl.k)[s.bw[:, [B_HEAD, B_NECK]].sum(1) > .5]
    groom.grow(s, np.concatenate([s.head[0][:s.skinned], b]).astype(float))
    s.strands += lashes(s)
    s.cap = ((s.cap[0] * .3 + groom.MID * .7).astype(F), *s.cap[1:])           # neither of the two wears a band

def lashes(s):
    """brows are in the picture of the skin; lashes grow from the rim of the lids"""
    rng = np.random.default_rng(31 + s.fem)
    out = [(np.zeros((1, 3, 3), F), 1e-6)]
    EYE = s.eyec
    v = s.lidrim
    for up in (1, 0):
        Q = []
        for sg in (1, -1):
            q = v[v[:, 0] * sg > 0] - EYE * [sg, 1, 1]
            o = np.argsort(q[:, 0])
            q = q[o]
            lo, hi = q[0], q[-1]
            line = lo[1] + (q[:, 0] - lo[0]) / (hi[0] - lo[0]) * (hi[1] - lo[1])
            q = q[(q[:, 1] > line) if up else (q[:, 1] < line)]
            n = 110 if up else 70
            X = np.linspace(q[0, 0], q[-1, 0], n) * .96
            p = np.stack([X, np.interp(X, q[:, 0], q[:, 1]), np.interp(X, q[:, 0], q[:, 2])], 1)
            u = X * sg / .013
            L = ((.0072 if s.fem else .0046) if up else .0026) * (.72 + .28 * np.clip(u, -1, 1)) * rng.uniform(.8, 1.1, n)
            e = nz(np.stack([X * 30, np.full(n, .05 if up else -.55), np.full(n, .95)], 1) + rng.normal(0, .13, (n, 3)))
            z = p + e * L[:, None] + np.stack([0 * X, (.50 if up else -.1) * L, 0 * X], 1)
            Q.append(np.stack([p, p + e * L[:, None] * .55, z], 1) + EYE * [sg, 1, 1])
        out.append((np.concatenate(Q).astype(F), .00006 if up else .00004))
    return out
