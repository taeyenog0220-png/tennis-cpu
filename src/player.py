"""Physically simulated tennis player.

A player is 21 point masses joined by 23 rigid distance constraints (bones + racket).  Constraints
are projected with an exact mass-weighted Newton solve every substep.  Nothing is key-framed: a
controller only outputs *forces* (muscle PD forces, optimal-feedback swing forces, ground reaction
limited by the friction cone) and the pose is whatever the integration gives.  This class holds the state and the
commands; the solver itself is native/body.h.
"""
import ctypes as C
import math
import numpy as np
import engine

(PEL, HPL, HPR, NCK, SHL, SHR, HED, ELL, ELR, WRL, WRR, KNL, KNR, ANL, ANR, TOL, TOR,
 GRP, TIP, SID, HDL) = range(21)
NP = 21
UP = np.array([0., 1., 0.])
G = 9.81
HEAD_C = 0.45           # grip -> centre of string bed
MU = 0.95               # shoe friction


def nrm(a):
    return a / (math.sqrt(a @ a) + 1e-12)


def cross(a, b):
    return np.array((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))


def yawdir(p):
    return np.array((math.sin(p), 0., math.cos(p)))


def rightof(f):
    return np.array((-f[2], 0., f[0]))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def ik(a, c, l1, l2, pole):
    """middle joint of a two-bone limb a-?-c bending towards `pole`."""
    d = c - a
    L = math.sqrt(d @ d) + 1e-9
    e = d / L
    L = min(L, (l1 + l2) * .999)
    x = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    h = math.sqrt(max(l1 * l1 - x * x, 0.))
    p = pole - e * (pole @ e)
    return a + e * x + nrm(p) * h


def fb(x, v, xT, vT, T):
    """Minimum-acceleration optimal feedback: accel that brings (x,v) to (xT,vT) in time T."""
    return (6 * (xT - x) - 2 * (vT + 2 * v) * T) / (T * T)


class Player:
    def __init__(s, side, scale=1.0, two_handed=False, half_sh=.178, half_hp=.10, speed=6.3, lefty=False, legs=0.):
        s.buf = np.zeros(SIZE)
        s.side = side                    # -1: z<0 half, +1: z>0 half
        s.fz = -side                     # net-facing z direction
        s.net_yaw = 0. if s.fz > 0 else math.pi
        s.k = k = scale
        s.two = two_handed
        s.vmax = speed
        s.lefty = lefty
        s.turn = -1. if lefty else 1.
        # legs: metres that the legs are longer and the trunk is shorter than those of the average person (Drillis & Contini)
        s.leg, s.back = (.86 + legs) * k, (.47 - legs) * k
        s.thigh, s.shank, s.uarm, s.farm, s.hand = (.435 + .5 * legs) * k, (.425 + .5 * legs) * k, .29 * k, .255 * k, .085 * k
        s.hs, s.hh = half_sh * k, half_hp * k
        s.ankh, s.foot = .085 * k, .15 * k
        s.m = np.array([12, 5.5, 5.5, 13, 5, 5, 5.5, 2.0, 2.0, 1.1, 1.1, 5, 5, 2.4, 2.4, .6, .6,
                        .34, .10, .10, .45])
        s.floor = .04
        s.floor[[PEL, HPL, HPR, NCK, SHL, SHR, HED]] = .13
        s.floor[[TOL, TOR]] = .026 * scale
        s.mt = s.m.sum()
        s.psi = s.net_yaw                # hip-yaw reference (2nd order filter)
        s.psid = 0.
        s.chi = 0.                       # chest twist relative to hips, reference
        s.chid = 0.
        s.phase = 0.
        s.moving = False
        s.stance = 1
        s.goal = np.array([0., 0., side * 12.4])
        s.goal_t = 0.
        s.face = s.net_yaw
        s.mode = 'ready'
        s.swing = None
        s.crouch = .0
        s.jump = 0.
        s.t_mode = 0.
        s.hold_ball = False
        s.toss = None
        s.air = 0.
        s._pose0()
        a = [(PEL, HPL), (PEL, HPR), (HPL, HPR), (NCK, SHL), (NCK, SHR), (SHL, SHR), (PEL, NCK),
             (HPL, KNL), (HPR, KNR), (KNL, ANL), (KNR, ANR), (ANL, TOL), (ANR, TOR), (NCK, HED),
             (SHL, ELL), (SHR, ELR), (ELL, WRL), (ELR, WRR), (WRR, GRP), (WRL, HDL),
             (GRP, TIP), (GRP, SID), (TIP, SID)]
        i, j = np.array(a).T
        s.L = np.linalg.norm(s.x[i] - s.x[j], axis=1)

    # ---- frames ------------------------------------------------------------------------------
    def _pose0(s):
        k, x = s.k, s.x
        f, r = yawdir(s.psi), rightof(yawdir(s.psi)) * s.turn
        o = np.array([s.goal[0], 0, s.goal[2]])
        h = s.leg + s.ankh - .06
        x[PEL] = o + UP * (h + .09 * k) - f * .03
        x[HPL], x[HPR] = o + UP * h - r * s.hh, o + UP * h + r * s.hh
        x[NCK] = x[PEL] + UP * s.back
        x[SHL], x[SHR] = x[NCK] - r * s.hs - UP * .035 * k, x[NCK] + r * s.hs - UP * .035 * k
        x[HED] = x[NCK] + UP * .185 * k + f * .035 * k
        for sg, SH, EL, WR, HP, KN, AN, TO in ((-1, SHL, ELL, WRL, HPL, KNL, ANL, TOL), (1, SHR, ELR, WRR, HPR, KNR, ANR, TOR)):
            x[EL] = x[SH] - UP * s.uarm
            x[WR] = x[EL] + f * s.farm
            x[AN] = np.array([x[HP][0], s.ankh, x[HP][2]])
            x[KN] = ik(x[HP], x[AN], s.thigh, s.shank, f)
            x[TO] = x[AN] + f * s.foot - UP * (s.ankh - .03)
        x[GRP] = x[WRR] + f * s.hand
        x[TIP] = x[GRP] + (UP * .8 + f * .6) * .615
        ax = nrm(x[TIP] - x[GRP])
        x[SID] = x[GRP] + ax * HEAD_C + r * .125
        x[HDL] = x[WRL] + f * s.hand

    def racket(s, x=None, v=None):
        """centre, axis, lateral, normal, centre velocity of the string bed"""
        x = s.x if x is None else x
        a = nrm(x[TIP] - x[GRP])
        c = x[GRP] + a * HEAD_C
        l = nrm(x[SID] - c - a * ((x[SID] - c) @ a))
        n = cross(a, l)
        v = s.v if v is None else v
        b = HEAD_C / .615
        return c, a, l, n, v[GRP] * (1 - b) + v[TIP] * b

    # ---- commands ----------------------------------------------------------------------------
    def go(s, x, z, by=0.):
        s.goal = np.array([x, 0., z])
        s.goal_t = by

    def set_mode(s, m):
        if m != s.mode:
            s.mode, s.t_mode = m, 0.
            s.has_req, s.dob[:] = 0, 0

    def plan_swing(s, T, c, n, u, side, serve=False):
        """arrive with string-bed centre at c, normal +-n, velocity u after T seconds"""
        f = np.array([0., 0., s.fz])
        r = rightof(f) * s.turn                 # the side of the racket
        sh = s.x[SHR] if side > 0 else s.x[NCK]
        if serve:
            a = nrm(UP * 1.0 + r * .22 + f * .25)
        else:
            dy = np.clip((c[1] - (1.12 if side > 0 else .95) * s.k) * 1.1, -.62, .9)
            a = nrm(r * side + UP * dy + f * (.12 if side > 0 else .2))
        a = nrm(a - n * (a @ n))
        l = cross(n, a)                      # so that a x l = n
        cl, al, ll, nl, _ = s.racket()
        old = s.swing['trial'] if s.swing and s.mode == 'prep' and s.swing['side'] == side and 'trial' in s.swing else None                 # the ball comes otherwise than thought: the stroke in mind is the first guess
        s.via[:], s.hipgo = 0, 0
        s.swing = dict(T=T, T0=T, c=np.array(c), a=a, l=l, n=n, u=np.array(u), side=side, serve=serve, flip=None)
        if old is not None and not serve:
            old[NQ], old[-3:] = 1e9, s.goal
            s.swing['trial'] = old

    def rehearse(s, tries, dt):
        """tries the coming stroke in the mind with the same physics (native/body.h Trial) and stands where the best attempt wants it"""
        w = s.swing
        want = np.concatenate([w[q] for q in 'calnu'])
        t = w.get('trial')
        if t is None:
            t = w['trial'] = np.zeros(TRIAL)
            t[NQ], t[NQ + 10], t[NQ + 11] = 1e9, 1., 1234567. + 1e4 * abs(w['c'][0])
            t[-3:] = s.goal
        s.sw, s.sT, s.sside, s.sserve = 1, w['T'], w['side'], 0
        engine.quick().b_rehearse(C.c_void_p(s.buf.ctypes.data), C.c_void_p(want.ctypes.data), C.c_void_p(t.ctypes.data), C.c_double(dt), tries)
        s.hipgo = t[6]
        s.goal = t[-3:] + [t[8], 0., t[9]]

    def begin(s):
        """the forward swing starts, the way it was rehearsed"""
        w = s.swing
        want = np.concatenate([w[q] for q in 'calnu'])
        s.sT = w['T']
        engine.quick().b_begin(C.c_void_p(s.buf.ctypes.data), C.c_void_p(want.ctypes.data), C.c_void_p(w['trial'].ctypes.data))
        for i, q in enumerate('calnu'):
            w[q] = s.scal[3 * i:3 * i + 3].copy()

    # ---- one substep -------------------------------------------------------------------------
    def step(s, dt):
        """forces, integration and rigid bones for one time step: native/body.h"""
        w, t = s.swing, s.toss
        s.sw = w is not None
        if w:
            s.sT, s.sside, s.sserve = w['T'], w['side'], bool(w.get('serve'))
            if 'c' in w:
                s.scal[:] = np.concatenate([w[q] for q in 'calnu'])
        if t is not s._toss:
            s._toss, s.has_treq = t, 0
        s.has_toss = t is not None
        if t is not None:
            s.tT, s.tcu[:3], s.tcu[3:] = t['T'], t['c'], t['u']
        s.has_look = s.look is not None
        if s.look is not None:
            s.lookv[:] = s.look
        engine.dll().b_step(C.c_void_p(s.buf.ctypes.data), C.c_double(dt))
        if w:
            w['T'] = s.sT
        if t is not None:
            t['T'] = s.tT

    steady = 1.
    look = None
    _toss = None
    swing = None
    toss = None


MODES = ('ready', 'prep', 'swing', 'follow', 'win', 'idle', 'serve_wait')
# one array of doubles shared with struct Body in native/body.h: same names, same order
LAYOUT = [(n, 1) for n in 'fz net_yaw k two vmax leg thigh shank uarm farm hand hs hh ankh foot mt'.split()] + [('m', NP), ('floor', NP), ('L', 23), ('x', (NP, 3)), ('v', (NP, 3)),
          ('lean', 3), ('goal', 3), ('pinv', 6), ('has_pin', 2), ('stance', 2), ('swT', 2)] + [(n, 1) for n in 'psi psid chi chid phase moving goal_t face crouch jump t_mode air modei'.split()] + [
          ('lookv', 3), ('has_look', 1), ('req', 9), ('has_req', 1), ('dob', 9), ('got', 9), ('goth', 3), ('sw', 1), ('sT', 1), ('sside', 1), ('sserve', 1), ('scal', 15),
          ('has_toss', 1), ('tT', 1), ('tcu', 6), ('has_treq', 1), ('tdob', 3), ('treq', 3), ('mu', 2), ('wind', 3), ('rho', 1), ('turn', 1), ('tire', 1), ('habit', 1), ('has_reach', 1), ('reach', 3), ('hipgo', 1), ('via', 5), ('pivot', 3), ('brace', (5, 3)), ('push', 3)]
_o = 0
for _n, _k in LAYOUT:
    if _k == 1:
        setattr(Player, _n, property(lambda s, i=_o: s.buf.item(i), lambda s, q, i=_o: s.buf.__setitem__(i, q)))
        _o += 1
    else:
        _m = int(np.prod(_k))
        setattr(Player, _n, property(lambda s, i=_o, j=_o + _m, k=_k: s.buf[i:j].reshape(k), lambda s, q, i=_o, j=_o + _m, k=_k: s.buf[i:j].reshape(k).__setitem__(slice(None), q)))
        _o += _m
SIZE = _o
NQ, TRIAL = 19, 19 + 1 + 9 + 6 + 3                       # struct Trial
Player.mode = property(lambda s: MODES[int(s.modei)], lambda s, q: setattr(s, 'modei', MODES.index(q)))
