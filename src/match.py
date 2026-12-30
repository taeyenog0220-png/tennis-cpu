"""1-vs-1 tennis match: rules, players' decisions, ball/net/racket contact, event log, recording."""
import ctypes as C
import math
import random
import sys
import time
import numpy as np
import ball as B
from world import W
from life import Life
from player import (Player, UP, rightof, nrm, HPL, HPR, HDL, WRL, PEL, NCK, SHR, SHL, TOL, TOR, HEAD_C)

DT = 1 / 600.


class Net:
    """Mass-spring net (97 x 9 nodes) hanging from a tensioned cord; two-way coupled to the ball."""
    NX, NY = 97, 9

    def __init__(s):
        nx, ny = s.NX, s.NY
        X = np.linspace(-B.POST_X, B.POST_X, nx)
        s.X = X
        h = np.array([B.net_height(a) for a in X])
        x = np.zeros((nx, ny, 3))
        for j in range(ny):
            x[:, j, 0] = X
            x[:, j, 1] = .03 + (h - .03) * j / (ny - 1)
        s.x, s.rest = x, x.copy()
        s.v = np.zeros_like(x)
        m = np.full((nx, ny), .0042)
        m[:, -1] = .035
        m[:, 0] = .008
        s.m = m
        s.w = 1 / m
        s.w[0], s.w[-1] = 0, 0
        s.w[nx // 2, 0] = 0             # centre strap
        s.lh = np.linalg.norm(x[1:] - x[:-1], axis=2) * .985
        s.lv = np.linalg.norm(x[:, 1:] - x[:, :-1], axis=2) * .99
        s.kh = np.full((nx - 1, ny), 900.)
        s.kh[:, -1] = 16000.
        s.active = False
        s.quiet = 0
        # pre-load so the drawn rest shape is an equilibrium
        s.f0 = np.zeros_like(x)
        s.f0 = -s._f(x)
        s.air = np.zeros(3)
        s.w = s.w.copy()
        s.at = [q.ctypes.data_as(C.c_void_p) for q in (s.x, s.v, s.f0, s.m, s.w, s.lh, s.lv, s.kh, s.X, s.air)]
        import engine
        s.go = engine.quick().n_step
        s.go.restype = C.c_double

    def _f(s, x):
        f = np.zeros_like(x)
        d = x[1:] - x[:-1]
        l = np.sqrt((d * d).sum(2))
        t = np.maximum(l - s.lh, 0) * s.kh / l
        t[:, -1] += 420. / l[:, -1]                    # steel cable: 420 N of standing tension
        t = t[..., None] * d
        f[:-1] += t
        f[1:] -= t
        d = x[:, 1:] - x[:, :-1]
        l = np.sqrt((d * d).sum(2))
        t = (np.maximum(l - s.lv, 0) * 900. / l)[..., None] * d
        f[:, :-1] += t
        f[:, 1:] -= t
        return f

    def step(s, dt, p, v):
        """advance with ball (p,v); returns the new velocity of the ball and the impulse of the touch (n_step in native/engine.cpp)"""
        n = 3
        p, v = np.array(p, float), np.array(v, float)
        side = np.array([s.side], float)
        a = lambda q: q.ctypes.data_as(C.c_void_p)
        d = C.c_double
        s.air[:] = s.wind
        hit = s.go(*s.at, d(dt / n), n, a(p), a(v), a(side), d(B.R), d(B.M), d(B.POST_X))
        s.side = float(side[0])
        return v, hit

    side = 0
    wind = np.zeros(3)


class Match:
    def __init__(s, seed=1, target=5, humans=(None, None), record=True, dt=DT, games=0):
        """target: points to win, or with games > 0 that many games counted 15, 30, 40, deuce"""
        s.rng = random.Random(seed)
        s.dt = dt
        s.P = [Player(-1, 1.0, False, lefty=True, half_sh=.190, legs=.022), Player(1, .945, True, half_sh=.172, half_hp=.098, speed=6.2)]
        s.life = [Life(p, seed * 2 + i) for i, p in enumerate(s.P)]
        s.recl, s.recg = [], []
        s.whim = random.Random(seed + 77)                    # small habits, apart from the dice of the play
        s.eye = [[None, np.zeros(3), np.zeros(3)] for _ in s.P]      # what each one looks at, the rest of the last turn of the head, the point itself
        s.drib, s.grip = None, 1.
        s.rush = [False, False]                              # on the way to the net
        s.heard = []                                         # what makes a noise, for sound.py
        s.feet = [[1., 1.], [1., 1.]]
        s.net = Net()
        s.weather = []                                       # state of the world, once a second
        s.humans = humans
        s.target = target
        s.score, s.pts, s.games = [0, 0], [0, 0], games
        if games:
            s.target = games
        s.t = 0.
        s.bp, s.bv, s.bw = np.array([0., 1., -12.]), np.zeros(3), np.zeros(3)
        B.soaked = 0.                                        # a dry ball for every match
        s.bq = np.array([1., 0, 0, 0])
        s.held = None
        s.events = []
        s.rec = [] if record else None
        s.recb, s.recn, s.recni, s.still = [], [], [], np.zeros((Net.NX, Net.NY, 3), np.float16)
        s.plans = [None, None]
        s.server = 0
        s.npts = 0
        s.done = False
        s.fault = 0
        s.new_point(first=True)

    # ------------------------------------------------------------------ point flow
    def ev(s, kind, **kw):
        kw.update(t=s.t, k=len(s.recb), kind=kind, point=s.npts)
        s.events.append(kw)

    def noise(s, kind, pos, **kw):
        if len(s.heard) < 400:
            s.heard.append((kind, tuple(map(float, pos)), kw))

    def steps(s, i, me):
        """soles that meet the ground, and soles that slide"""
        for j in (0, 1):
            y, v = me.x[15 + j][1], me.v[15 + j]
            slip = math.hypot(v[0], v[2])
            if y < .052 <= s.feet[i][j]:
                s.noise('step', me.x[15 + j], v=max(.15, -float(v[1])), slip=slip, run=float(np.hypot(me.v[PEL][0], me.v[PEL][2])), mu=float(me.mu[j]), film=B.film(me.x[15 + j][0], me.x[15 + j][2]))
            s.feet[i][j] = y
        sw = me.swing
        if sw and me.mode == 'swing' and .05 < sw['T'] <= .05 + 3 * s.dt:
            s.noise('swish', me.x[18], v=float(np.linalg.norm(me.v[18])))
        f = s.life[i]
        if f.said:
            s.noise(f.said, me.x[6], drive=f.drive, effort=f.effort, fem=i)
            f.said = None

    def gaze(s, i, me):
        """where a player looks, and why: the ball while it is in play, the strings while straightening them, the ground ahead when walking, the other one before a serve"""
        op = s.P[1 - i]
        if s.phase in ('rally', 'refault') or s.phase == 'over' and s.t_phase < .9 and me.mode != 'idle':
            k = 'ball'
        elif me.mode == 'idle' and me.habit == 1:
            k = 'strings'
        elif s.phase == 'serve':
            mine = i == s.server
            k = ('ball' if me.habit == 6 and me.mode == 'idle' or s.stage >= 2 else 'other') if mine else 'ball' if s.stage >= 1 else 'other'
        elif me.mode == 'win':
            k = 'sky'
        else:
            k = 'other' if (s.t * .37 + i * .5) % 1 > .72 else 'ground'
        if k == 'ball':
            q = s.bp
        elif k == 'strings':
            q = me.racket()[0]
        elif k == 'other':
            q = op.x[6]
        elif k == 'sky':
            q = me.x[6] + np.array([0., 1.6, me.fz * 6.])
        else:
            f = nrm(me.v[PEL] * [1, 0, 1] + np.array([0, 0, me.fz]) * .4)
            q = me.x[6] + f * 4. - UP * 1.5
        d = q - me.x[6]
        r = math.sqrt(d @ d)
        if r < .35:
            d = d * .35 / max(r, .05)
        e = s.eye[i]
        n = d / max(r, .35)
        if e[0] != k:                                            # head and eyes need a moment to turn to something else
            e[1] = e[2] - n if e[0] else e[1] * 0
            e[0] = k
        e[1] = e[1] * (1 - s.dt / .13)
        e[2] = nrm(n + e[1])
        return me.x[6] + e[2] * max(r, .35)

    def new_point(s, first=False):
        s.phase = 'walk'
        s.t_phase = 0.
        sv, rc = s.P[s.server], s.P[1 - s.server]
        s.box = 1 if (sum(s.pts) if s.games else s.npts) % 2 == 0 else -1       # deuce / ad (server's right / left)
        rs = rightof(np.array([0., 0, sv.fz]))[0]
        sv.go(rs * s.box * .9, sv.side * (B.HALF_L + .32), -1)
        rr = -rs * s.box
        # Leave space to turn a flexed arm behind the rising ball.
        rc.go(rr * 2.85, rc.side * (B.HALF_L + 1.4), -1)
        for p in s.P:
            p.set_mode('idle')
            p.habit, p.has_reach = 0, 0
            p.swing = None
            p.toss = None
            p.face = p.net_yaw
            p.crouch = p.jump = 0.
            if first:
                p.__init__(p.side, p.k, p.two, p.hs / p.k, p.hh / p.k, p.vmax, p.lefty)
                p.goal = np.array(p.goal)
        if first:
            for p, q in ((sv, rs * s.box * .9), (rc, rr * 2.85)):
                gz = p.side * (B.HALF_L + (.32 if p is sv else 1.4))
                p.x += np.array([q, 0, gz]) - (p.x[HPL] + p.x[HPR]) * [.5, 0, .5]
                p.has_pin = 0
                p.go(q, gz, -1)
        s.rally = 0
        s.bounces = 0
        s.last = None
        s.plans = [None, None]
        s.touched_net = False
        s.rush = [False, False]

    def end_point(s, winner, why):
        if s.phase == 'over':
            return
        s.phase, s.t_phase = 'over', 0.
        s.pts[winner] += 1
        s.game = not s.games or s.pts[winner] >= 4 and s.pts[winner] - s.pts[1 - winner] >= 2
        if s.game:
            s.score[winner] += 1
            s.pts = [0, 0]
        s.ev('point', winner=winner, why=why, rally=s.rally, score=tuple(s.score))
        s.npts += 1
        s.winner = winner
        w, l = s.P[winner], s.P[1 - winner]
        s.plans = [None, None]
        q = s.whim.random()                                  # what they do now: pros walk, straighten the strings, wipe the brow; a fist after a long point
        s.after = {winner: 3 if s.rally >= 5 or s.game and s.games else 1 if q < .35 else 0, 1 - winner: 1 if q < .55 else 2 if q < .8 else 0}
        for p in (w, l):
            c = (p.x[HPL] + p.x[HPR]) / 2
            p.go(c[0] + p.v[PEL][0] * .5, c[2] + p.v[PEL][2] * .5, -1)
        if max(s.score) >= s.target:
            s.done_at = s.t + 5.0
            s.ev('match', winner=winner)

    # ------------------------------------------------------------------ decisions
    def aim(s, i, contact, kind=None, dirx=None, sd=1):
        """choose landing target, pace and spin"""
        r = s.rng
        me, op = s.P[i], s.P[1 - i]
        oz = op.side
        ox = (op.x[HPL][0] + op.x[HPR][0]) / 2
        if dirx is not None:
            tx, depth = dirx * 3.1, 9.3
        else:
            attack = min(.70, .06 + .06 * s.rally)                  # a rally is built up: the first balls go deep and safe
            if r.random() < attack:
                tx = -math.copysign(r.uniform(2.0, 3.5), ox if abs(ox) > .5 else r.uniform(-1, 1))
            else:
                tx = r.uniform(-2.4, 2.4)
            depth = r.uniform(7.8, 10.7)
        # averages of the ATP tour in 2024: forehand 73 mph with 2708 turns a minute, backhand 66 mph with 1977; a woman's ball is some 7 % slower
        pace = r.gauss(32.0, 2.2) if sd > 0 else r.gauss(29.2, 2.0)
        if i == 1:
            pace *= .93
        if s.humans[0] is not None or s.humans[1] is not None:         # people need a ball they can get to
            pace *= .86
        back = abs(contact[2]) - B.HALF_L
        if back > 1.:
            pace -= .8 * back
        if contact[1] > 1.2:
            pace += 2.
        if contact[1] < .55:
            pace -= 4.
        spin = max(120., r.gauss(284, 35) if sd > 0 else r.gauss(207, 30)) * (1. if contact[1] < 1.5 else .5)
        if kind == 'slice':
            pace, spin = 19., -120.
        if kind == 'flat':
            pace, spin = pace + 5, 90.
        if kind == 'lob':
            pace, spin = 13., 120.
        if kind == 'volley':                                 # short and firm, a little underspin
            pace, spin = 15. + 3. * r.random(), -60.
        return (tx, oz * depth), pace, spin

    STYLE = (dict(rush=.38, slice=.55, approach=.6), dict(rush=.06, slice=.14, approach=.2))      # serve and volley, sliced backhand / baseline drives

    STRIDE = 3.5                                              # how far ahead a held move key puts the goal: nearer and the legs already brake for it

    def choose(s, i, p, sd, late, volley):
        """which stroke: habits of the player and what the ball allows"""
        r, st = s.rng, s.STYLE[i]
        if volley:
            return None
        op = s.P[1 - i]
        if abs(op.x[HPL][2]) < 6. and r.random() < .35:
            return 'lob'
        if abs(p[2]) < 9.2 and s.rally > 1 and r.random() < st['approach']:             # short ball: slice or drive it deep and follow it in
            s.rush[i] = True
            return 'slice' if sd < 0 or p[1] < .7 else 'flat'
        if sd < 0 and (r.random() < st['slice'] or late > .05 or p[1] < .45):
            return 'slice'
        return None

    def plan_receive(s, i, human=False, kind=None, dirx=None):
        me = s.P[i]
        com = (me.x[HPL] + me.x[HPR]) / 2
        path = B.predict(s.bp, s.bv, s.bw)
        f = np.array([0., 0., me.fz])
        r = rightof(f) * me.turn
        best = None
        nb0 = s.bounces
        for t, p, v, nb in path[::2]:
            if t < .16 or nb + nb0 >= 2 or p[2] * me.side < .9 or p[1] < .28:
                continue
            if nb + nb0 == 0 and (p[1] > 2.0 or abs(p[2]) > (8.5 if s.rush[i] else 6.5) or s.rally == 1):
                continue
            if p[1] > 1.75 * me.k:
                continue
            for sd in (1, -1):
                reach = .85 if sd > 0 else (.62 if me.two else .72)
                drop = max(0, p[1] - 1.25) * .25
                P = np.array([p[0], 0, p[2]]) - r * sd * (reach - drop) * me.k - f * (.30 if sd > 0 else .42) * me.k
                e = P - com
                e[1] = 0
                d = math.sqrt(e @ e)
                need = max(.25, .04 + min(.55 * d, .42 + .33 * d))                    # measured: how long they really take to get there
                if human and d > 4.2:
                    continue
                c = abs(p[1] - 1.0) * .9 + max(0, need - t) * 14 + (.10 if sd < 0 else 0) + max(0, abs(p[2]) - 13.4) * .35 + d * .10
                away = -float(e @ r) * sd                                       # a ball at the body: is there time to step aside for this stroke?
                c += 5 * max(0, away * (1 - min(1., t / (2 * math.sqrt(d / 7) + .22))) - (.10 if sd > 0 else .30)) if away > 0 else 0
                if nb + nb0 == 0:
                    c += .7 if not s.rush[i] else -.6
                if best is None or c < best[0]:
                    best = (c, t, np.array(p), np.array(v), sd, P, max(0, need - t), nb + nb0 == 0)
        if best is None:
            return False
        c, t, p, v, sd, P, late, volley = best
        # spin on arrival ~ re-simulate cheaply: decay ignored, bounce handled by predict
        w = s._spin_at(t)
        if not human:
            kind = s.choose(i, p, sd, late, volley)
        tgt, pace, spin = s.aim(i, p, 'volley' if volley and p[1] < 1.6 and kind is None else kind, dirx, sd)
        if late > .1:
            pace, spin = pace * .8, spin * .7
        vo, wo, pace = B.solve_shot(p, tgt, pace, spin)
        g = s.rng.gauss                              # human error, worse when stretched
        q = 1 + 2.5 * late
        vo = vo * (1 + g(0, .018) * q) + np.array([g(0, .35), g(0, .42), 0]) * q
        n, u = B.racket_for(v, w, vo, wo)
        s.plans[i] = dict(t=s.t + t, p=p, v=v, side=sd, n=n, u=u, P=P, vo=vo, wo=wo, tgt=tgt, kind=kind)
        me.go(P[0], P[2])
        return True

    def _spin_at(s, t):
        """spin after the predicted bounces up to time t"""
        x, v, w = tuple(s.bp), tuple(s.bv), tuple(s.bw)
        dt, T = .01, 0.
        x, y, z = x
        vx, vy, vz = v
        while T < t - 1e-6:
            a = B.accel(vx, vy, vz, *w)
            x, y, z = x + vx * dt, y + vy * dt + .5 * a[1] * dt * dt, z + vz * dt
            vx, vy, vz = vx + a[0] * dt, vy + a[1] * dt, vz + a[2] * dt
            T += dt
            if y < B.R and vy < 0:
                (vx, vy, vz), w = B.ground_bounce((vx, vy, vz), w, x, z)
                y = B.R + (B.R - y) * .74
        return np.array(w)

    def drive(s, i):
        """turn a plan into goals / modes for the body (runs every step, cheap)"""
        me = s.P[i]
        pl = s.plans[i]
        if pl is None:
            if me.mode == 'follow' and me.t_mode > .62:
                if me.swing and me.swing.get('serve') and not s.rush[i]:
                    s.recover(i)
                me.set_mode('ready')
                me.swing = None
            return
        T = pl['t'] - s.t
        if me.swing is None or me.mode in ('follow', 'ready', 'idle'):
            if T < .95 and (me.mode != 'follow' or me.t_mode > .35 or T < .4):
                me.plan_swing(T, pl['p'] - pl['n'] * B.R, None, pl['n'], pl['u'], pl['side']) if False else \
                    me.plan_swing(T, pl['p'] - pl['n'] * B.R, pl['n'], pl['u'], pl['side'])
                me.set_mode('prep')
        if me.mode == 'prep':
            c, *_ = me.racket()
            sp = np.linalg.norm(pl['u'])
            Tsw = min(.34, max(.19, 2.3 * np.linalg.norm(pl['p'] - c) / (sp + 1)))
            w = me.swing
            if T < .8 and s.k % 3 == 0:
                me.rehearse(1, s.dt)
            if w.get('trial') is not None and w['trial'][19] < 1e8:
                Tsw = w['trial'][0]
            far = np.linalg.norm(pl['p'] - me.x[NCK]) > 1.9
            if w.get('trial') is not None and w['trial'][19] < 1e8:
                far = np.linalg.norm(w['trial'][20:23]) > .9           # he knows from his attempts whether he will get there; a ball just out of reach is still tried
            if T < Tsw:
                if far:                                                # cannot reach it
                    s.plans[i] = None
                    me.set_mode('ready')
                    me.swing = None
                    return
                s.start_swing(me)
        if me.mode == 'swing' and T < -.035:
            me.set_mode('follow')
            s.plans[i] = None
            s.recover(i)

    def start_swing(s, me):
        sw = me.swing
        if sw.get('trial') is not None and sw['trial'][19] < 1e8:
            me.begin()
            return
        if not sw.get('serve') and sw['c'][1] < 1.2*me.k:
            # Turning the shaft in the requested string plane preserves the shot.
            # Use that freedom when the planned grip would lock the elbow.
            center = (me.x[HPL]+me.x[HPR])*.5
            drift = .6*(me.goal-center) + .4*me.v[PEL]*sw['T']
            sh = me.x[SHR] + drift*[1, 0, 1]
            d = sw['c'] - sh
            reach = np.linalg.norm(d - sw['a']*HEAD_C)
            slack = (me.uarm + me.farm + me.hand)*.84
            if reach > slack:
                radial = nrm(d - sw['n']*(sw['n'] @ d))
                amount = min(.45, 2.5*(reach-slack))
                sw['a'] = nrm((1-amount)*sw['a'] + amount*radial)
                sw['l'] = np.cross(sw['n'], sw['a'])
        cl = me.racket()[2]
        # the two faces are equivalent: take whichever needs less roll
        if cl @ sw['l'] < 0:
            sw['l'] = -sw['l']
        me.set_mode('swing')

    def recover(s, i):
        me = s.P[i]
        if s.phase == 'over':
            return
        c = (me.x[HPL] + me.x[HPR]) / 2
        bx = s.bp[0] + s.bv[0] * .5
        if s.rush[i] and s.humans[i] is None:
            me.go(max(-1.6, min(1.6, bx * .35)), me.side * 3.4)
            return
        me.go(max(-1.2, min(1.2, bx * .22)), me.side * (B.HALF_L + 1.7))      # a ball of tour speed is awaited well behind the line

    # ------------------------------------------------------------------ serve
    def serve_logic(s):
        sv, rc = s.P[s.server], s.P[1 - s.server]
        t = s.t_phase
        nf = np.array([0., 0., sv.fz])
        r = rightof(nf)
        i = s.server
        if s.stage == 0:
            sv.face = sv.net_yaw - 1.2 * sv.turn                     # sideways, the feet in line with the shot
            rc.habit = 0
            rc.set_mode('ready')
            asked = s.humans[i] is not None and s.humans[i].get('hit')
            if s.dribble(sv, t, i, asked):
                return
            sv.set_mode('serve_wait')
            if sv.t_mode > (.25 if asked else 1.1) and sv.stance.all() and (s.humans[i] is None or asked):      # the ball rests on the throat of the racket, one look across the net
                s.stage, s.t_phase = 1, 0.
                sv.swing = dict(T=9., side=1, serve=True)
                sv.set_mode('prep')
                sv.crouch = .02
        elif s.stage == 1 and t > .30:
            c = (sv.x[HPL] + sv.x[HPR]) / 2
            hc = 2.48 * sv.k
            q = r * sv.turn
            rel = np.array([c[0], 1.72 * sv.k, c[2]]) + nf * .42 - q * .02
            top = 3.32 * sv.k
            uy = math.sqrt(2 * 9.81 * (top - rel[1]))
            tf = uy / 9.81 + math.sqrt(2 * (top - hc) / 9.81)
            uh = (nf * .24 + q * .10) / tf
            sv.toss = dict(T=.40, c=rel, u=uh + UP * uy)
            s.tc = s.t + .40 + tf
            s.stage = 2
        elif s.stage == 2 and sv.toss['T'] <= 0:
            s.held = None
            s.bp = s.ball_in_hand(sv)
            s.bv = sv.v[HDL].copy()
            s.bw = np.array([1., 0, 2.])
            s.ev('toss', player=i, pos=s.bp.copy(), want=sv.toss['u'], vel=s.bv.copy())
            hc = 2.48 * sv.k
            for tt, p, v, nb in B.predict(s.bp, s.bv, s.bw, dt=.004):
                if v[1] < 0 and p[1] < hc:
                    break
            T = tt
            box = -r[0] * s.box                       # diagonal box
            first = s.fault == 0
            hu = s.humans[i]
            q = s.rng.random() if hu is None else .5 + .5 * hu.get('dirx', 0) * box
            tgt = (box * (.45 + 3.15 * q), -sv.side * s.rng.uniform(5.3, 5.95))
            fast = s.rng.uniform(42, 49) if s.humans[1 - i] is None else s.rng.uniform(33, 39)      # people get a returnable serve
            vo, wo, pace = B.solve_shot(p, tgt, fast if first else 32. if s.humans[1 - i] is not None else 38., 90. if first else 240., 25., clear=.16)
            n, u = B.racket_for(np.array(v), s.bw, vo, wo)
            s.plans[i] = dict(t=s.t + T, p=np.array(p), v=v, side=1, n=n, u=u, P=None, vo=vo, wo=wo, tgt=tgt, serve=True)
            m = sv.t_mode
            sv.plan_swing(T, s.plans[i]['p'] - n * B.R, n, u, 1, serve=True)
            s.stage = 3
            s.rush[i] = s.rng.random() < s.STYLE[i]['rush'] * (1 if first else .4)
        elif s.stage == 3:
            T = s.plans[i]['t'] - s.t
            sv.crouch = .13 if .22 < T < .60 else 0.
            sv.jump = 1. if .06 < T < .22 else 0.
            if T < .27 and sv.mode == 'prep':
                s.start_swing(sv)
            if T < -.04:
                sv.set_mode('follow')
                sv.jump = 0.
                sv.face = sv.net_yaw                     # the serve is over: from now on he faces the net again
                s.plans[i] = None
                if s.rush[i]:
                    s.recover(i)
                else:                                    # the drive of the legs carries the server into the court
                    c = (sv.x[HPL] + sv.x[HPR]) / 2
                    sv.go(c[0], c[2] + sv.fz * .55)
                if s.last is None:       # missed the toss
                    s.phase, s.t_phase, s.stage = 'serve', 0., 0
                    s.held = i
                    sv.swing = None
                    sv.toss = None
                    sv.go(sv.goal[0], sv.side * (B.HALF_L + .32), -1)
                else:
                    s.phase = 'rally' if s.phase == 'serve' else s.phase
        if t > .3 and s.stage < 3:
            rc.crouch = 0.

    def dribble(s, sv, t, i, asked):
        """the server bounces the ball before the serve: thrown down by the hand, brought back by the court, caught again. True while it goes on"""
        d = s.drib
        if d is None:
            s.drib = d = dict(n=4 - i if s.fault == 0 else 2, on='hold', t=0.)
            s.whim.random() < .4 and d.update(n=d['n'] + 1)
        if d['n'] <= 0:
            sv.habit = 0
            return False
        d['t'] += s.dt
        sv.set_mode('idle')
        sv.habit = 6
        nf = np.array([0., 0., sv.fz])
        spot = (sv.x[HPL] + sv.x[HPR]) / 2 + nf * .42 * sv.k + rightof(nf) * sv.turn * .10
        spot[1] = .86 * sv.k
        s.grip = max(-1., s.grip - s.dt * 6)                     # the palm turns down over the ball
        if d['on'] == 'hold':
            sv.has_reach, sv.reach = 1, spot
            if d['t'] > (.45 if d.get('first', True) else .10) and np.linalg.norm(sv.v[HDL]) < 1.:
                if asked and not d.get('first', True):
                    d['n'] = 0
                    sv.has_reach = 0
                    return False
                sv.toss = dict(T=.15, c=spot - UP * .15, u=np.array([0., -2.9, 0.]))
                d.update(on='push', t=0., first=False)
        elif d['on'] == 'push' and sv.toss['T'] <= 0:
            s.held, sv.toss = None, None
            s.bp, s.bv, s.bw = s.ball_in_hand(sv), sv.v[HDL].copy(), np.zeros(3)
            d.update(on='fly', t=0.)
        elif d['on'] == 'fly':
            up = s.bv[1] > 0
            g = np.array([s.bp[0], np.clip(s.bp[1] + .06, .74 * sv.k, .90 * sv.k), s.bp[2]])
            sv.has_reach, sv.reach = 1, g
            far = np.linalg.norm(s.bp - s.ball_in_hand(sv))
            if d['t'] > .2 and (far < .05 or not up and s.bp[1] > .3 and far < .10) or d['t'] > 1.6:
                s.held = i
                d.update(on='hold', t=0., n=d['n'] - 1)
                if d['n'] <= 0:
                    sv.has_reach = 0
        return True

    def ball_in_hand(s, p):
        d = nrm(p.x[HDL] - p.x[WRL])
        a = .5 * math.pi * s.grip                                 # +1 palm up under the ball, -1 palm down on top of it
        return p.x[HDL] + d * (.01 + .040 * math.cos(a)) + UP * .042 * math.sin(a)

    # ------------------------------------------------------------------ ball
    def step_ball(s):
        dt = s.dt
        if s.held is not None:
            p = s.P[s.held]
            if s.phase != 'serve' or s.stage > 0 or s.drib and s.drib['n'] <= 0:
                s.grip = min(1., s.grip + dt * 5)
            s.bp, s.bv = s.ball_in_hand(p), p.v[HDL].copy()
            return
        # racket contact (continuous test in the racket frame)
        for i in (0, 1):
            me = s.P[i]
            if me.mode == 'swing' and me.swing and abs(me.swing['T']) < .06 and s.last != i:
                c, a, l, n, u = me.racket()
                if n @ me.swing['n'] < 0:
                    n = -n
                d1 = (s.bp + s.bv * dt - c - u * dt) @ n
                q = s.bp + s.bv * dt - c
                d0 = (s.bp - c) @ n
                cl = me.swing.get('min', 9)
                me.swing['min'] = min(cl, np.linalg.norm(q))
                if (s.bv - u) @ n < 0 and d1 < B.R and d0 > -.03 and (q @ a / .185) ** 2 + (q @ l / .145) ** 2 < 1:
                    off = q @ a
                    om = (me.v[2 + 16] - me.v[17]) / .615           # head speed varies along the axis
                    uh = u + om * off * .5
                    vin, win = s.bv.copy(), s.bw.copy()
                    pl = s.plans[i] or dict(n=me.swing['n'], u=me.swing['u'])
                    # the wrist's last-instant correction is limited: 80 % of the residual face error is removed
                    nn = nrm(n + (pl['n'] - n) * s.touch * me.steady)
                    uu = uh + (pl['u'] - uh) * s.touch * me.steady
                    s.bv, s.bw, J = B.racket_hit(s.bv, s.bw, nn, uu, (float(q @ a), float(q @ l)), a)
                    B.soaked *= .5                                       # the blow knocks water out of the felt
                    me.v[17] -= J * .4 / .34
                    me.v[18] -= J * .6 / .2 * .5
                    me.v[19] -= J * .6 / .2 * .5
                    s.last = i
                    s.rally += 1
                    s.bounces = 0
                    err = math.degrees(math.acos(max(-1, min(1, n @ pl['n']))))
                    s.ev('hit', player=i, pos=s.bp.copy(), vin=vin, win=win, vout=s.bv.copy(), wout=s.bw.copy(), n=nn, u=uu, side=me.swing['side'], T=me.swing['T'],
                         serve=bool(pl.get('serve')), speed=float(np.linalg.norm(s.bv)), err=err, off=(float(q @ a), float(q @ l)),
                         uerr=float(np.linalg.norm(uh - pl['u'])), run=float(np.linalg.norm(me.v[PEL])))
                    s.noise('hit', s.bp, J=float(np.linalg.norm(J)), a=float(q @ a), l=float(q @ l), spin=float(np.linalg.norm(s.bw - win)) * B.R, wet=B.soaked)
                    s.on_hit(i)
        p, v, w = s.bp, s.bv, s.bw
        u = W.blow(p[0], p[1], p[2], s.t) if W.d['wind'] > 0 else (0., 0., 0.)
        a = B.accel(*v, *w, u)
        near = abs(p[2]) < .8 and p[1] < 1.4 or W.d['wind'] > 3
        if s.k % 20 == 0:
            s.net.wind = np.array(W.blow(0., .6, 0., s.t))
        if near or s.net.active:
            if near and not s.net.active:
                s.net.active = True
                s.net.side = math.copysign(1, p[2] - 0)
                s.net.quiet = 0
            v2, hit = s.net.step(dt, p, v)
            if hit > 0:
                if s.k - s.netk > 40:
                    s.noise('net', p, v=float(np.linalg.norm(v)), cord=p[1] > .86)
                s.netk = s.k
                if not s.touched_net:
                    s.ev('net', pos=p.copy(), vel=v.copy(), player=s.last)
                    s.touched_net = True
                w = w * (1 - 4 * dt)
            v = v2
            e = np.abs(s.net.v).max()
            s.net.quiet = s.net.quiet + 1 if e < .02 and not near else 0
            if s.net.quiet > 60:
                s.net.active = False
        v = v + np.array(a) * dt
        p = p + v * dt
        if p[1] < B.R and v[1] < 0:
            if v[1] < -.35:
                if v[1] < -.12:                                  # a ball that comes to rest trembles without a sound
                    s.noise('bounce', p, J=-float(v[1]) * 1.7 * B.M, slip=float(np.hypot(v[0], v[2])), film=B.film(p[0], p[2]), wet=B.soaked)
                s.on_bounce(p, v)
            B.soaked = min(.004, B.soaked + (9e-4 * B.film(p[0], p[2]) + 2e-4 * min(1., W.snow_mm / 5)) * min(1., -v[1] / 4))      # wet felt weighs up to 4 g more
            v, w = map(np.array, B.ground_bounce(tuple(v), tuple(w), p[0], p[2]))
            p[1] = B.R + (B.R - p[1]) * .7
        if p[1] < B.R + .003 and abs(v[1]) < .3:             # rolling
            p[1], v[1] = B.R, 0.
            v = v * (1 - .5 * dt)
            w = np.array([v[2] / B.R, 0., -v[0] / B.R])
            v = v + np.array([u[0], 0., u[2]]) * .05 * dt          # a gust can roll the ball
        for ax, lim in ((0, 8.9), (2, 17.6)):                 # back fence
            if abs(p[ax]) > lim and p[ax] * v[ax] > 0:
                if abs(v[ax]) > .12:
                    s.noise('wall', p, J=abs(float(v[ax])) * 1.35 * B.M, wet=B.soaked)
                v[ax] *= -.35
                p[ax] = math.copysign(lim, p[ax])
        s.bp, s.bv, s.bw = p, v, w * (1 - .05 * dt)
        B.soaked = min(.004, B.soaked + W.rain * 1.2e-9 * dt * 600)       # drops that hit it in flight
        B.soaked *= 1 - dt * .02 * float(w @ w) ** .5 * B.R           # flung off by the spin
        o = s.bq
        wx, wy, wz = s.bw * dt * .5
        q = o + np.array([-wx * o[1] - wy * o[2] - wz * o[3], wx * o[0] + wy * o[3] - wz * o[2],
                          wy * o[0] + wz * o[1] - wx * o[3], wz * o[0] + wx * o[2] - wy * o[1]])
        s.bq = q / math.sqrt(q @ q)

    touch = .9
    ask = [0., 0.]

    def on_hit(s, i):
        o = 1 - i
        s.touched_net = False
        if s.phase == 'over':
            return
        s.react = (s.t + s.rng.uniform(.10, .17), o)
        s.P[o].crouch = .05

    def on_bounce(s, p, v):
        if s.phase == 'serve' and s.stage == 0:              # the server plays with the ball
            return
        s.ev('bounce', pos=p.copy(), vel=v.copy(), w=s.bw.copy(), player=s.last)
        if s.phase in ('over', 'refault') or s.last is None:      # after a fault the ball is dead: its next bounce is no ace
            return
        i = s.last
        s.bounces += 1
        if s.bounces >= 2:
            if abs(p[2]) > .1:
                s.end_point(i, 'ace' if s.rally == 1 else 'winner')
            return
        own = p[2] * s.P[i].side > 0
        inn = abs(p[0]) < B.HALF_W + B.R and abs(p[2]) < B.HALF_L + B.R and not own
        if s.rally == 1:
            sv = s.P[i]
            r = rightof(np.array([0., 0, sv.fz]))[0]
            inn = inn and abs(p[2]) < B.SERVICE + B.R and p[0] * (-r * s.box) > -B.R
            if not inn:
                s.fault += 1
                s.ev('fault', player=i, pos=p.copy())
                if s.fault >= 2:
                    s.end_point(1 - i, 'double fault')
                else:
                    s.phase, s.t_phase = 'refault', 0.
                    s.plans = [None, None]
                    s.react = None
                return
        if not inn:
            s.end_point(1 - i, 'net' if s.touched_net or own else 'out')
        else:
            s.replan = 1 - i

    k = netk = 0
    react = None
    replan = None
    stage = 0

    # ------------------------------------------------------------------ main step
    def step(s):
        dt = s.dt
        s.t += dt
        s.t_phase += dt
        s.k += 1
        if s.k % 60 == 0:
            W.step(60 * dt)
            W.derive()
        if s.k % 600 == 1:
            s.weather.append(W.vector())
        ph = s.phase
        if ph == 'walk':
            ok = all(np.hypot(*((p.x[HPL] + p.x[HPR]) / 2 - p.goal)[[0, 2]]) < .22 for p in s.P)
            if s.t_phase > .15:
                s.held = s.server
            if (ok and s.t_phase > .5) or s.t_phase > 9:
                s.phase, s.t_phase, s.stage = 'serve', 0., 0
                s.held, s.drib = s.server, None
                s.P[s.server].habit = 0
        elif ph == 'refault':
            sv = s.P[s.server]
            if s.t_phase > .9:
                sv.set_mode('idle')
                sv.swing = None
                sv.toss = None
                sv.go(sv.goal[0] if abs(sv.goal[2]) > 12.1 and False else rightof(np.array([0., 0, sv.fz]))[0] * s.box * .9,
                      sv.side * (B.HALF_L + .32), -1)
                rc = s.P[1 - s.server]
                rc.set_mode('ready')
                rc.swing = None
                rc.go(-rightof(np.array([0., 0, sv.fz]))[0] * s.box * 3.3, rc.side * (B.HALF_L + 1.), -1)
                s.rally = 0
                s.bounces = 0
                s.last = None
                s.touched_net = False
                s.phase, s.t_phase = 'walk', 0.
        elif ph == 'serve':
            s.serve_logic()
        elif ph == 'over':
            w, l = s.P[s.winner], s.P[1 - s.winner]
            last = max(s.score) >= s.target
            for p, q, wait in ((w, s.after[s.winner], .55), (l, s.after[1 - s.winner], .9)):
                if s.t_phase > wait and p.mode not in ('win', 'idle'):
                    p.set_mode('win' if last and p is w else 'idle')          # both arms go up only when the match is won
                    p.swing = None
                    p.habit = q
                if p.mode == 'idle' and p.habit == 3 and p.t_mode > 1.3:
                    p.habit = 0
            if s.t_phase > (3.2 if not last else 99):
                s.fault = 0
                if s.npts % 2 == 0 if not s.games else s.game:
                    s.server = 1 - s.server
                s.new_point()
            if max(s.score) >= s.target and s.t > s.done_at:
                s.done = True
        if s.react and s.t >= s.react[0] and s.phase in ('rally', 'serve'):
            i = s.react[1]
            s.react = None
            s.P[i].crouch = 0.
            if s.humans[i] is None:
                s.plan_receive(i)
        if s.replan is not None and s.phase == 'rally':
            i, s.replan = s.replan, None
            pl = s.plans[i]
            if s.humans[i] is None and (pl is None or s.P[i].mode != 'swing'):
                sw = s.P[i].swing
                old = pl
                if s.plan_receive(i) and old and sw and s.P[i].mode == 'prep':
                    pl = s.plans[i]
                    s.P[i].plan_swing(pl['t'] - s.t, pl['p'] - pl['n'] * B.R, pl['n'], pl['u'], pl['side'])
        for i in (0, 1):
            h = s.humans[i]
            me = s.P[i]
            if h is not None and s.phase in ('rally', 'serve') and not (s.phase == 'serve' and i == s.server):
                mv = h.get('move', (0, 0))
                if s.plans[i] is None:
                    c = (me.x[HPL] + me.x[HPR]) / 2
                    me.go(c[0] + mv[0] * s.STRIDE, me.side * max(1.2, (c[2] + mv[1] * s.STRIDE) * me.side))
                    if h.get('hit') and s.last == 1 - i and s.react is None and s.t >= s.ask[i]:
                        s.ask[i] = s.t + .025
                        s.plan_receive(i, True, h.get('kind'), h.get('dirx', 0.))
            if h is not None and s.plans[i] is None and me.mode == 'follow' and me.t_mode > .3:
                me.set_mode('ready')
                me.swing = None
            if not (s.phase == 'serve' and i == s.server):
                s.drive(i)
            me.look = s.gaze(i, me)
            for j in (0, 1):                                      # rubber soles grip less where water stands
                me.mu[j] = W.shoe_mu(B.film(me.x[15 + j][0], me.x[15 + j][2]))
            if s.k % 6 == 0:
                me.wind[:] = W.blow(me.x[NCK][0], 1.2, me.x[NCK][2], s.t)
                me.rho = W.rho
            op = s.P[1 - i]                                      # split step: a small hop as the other one hits, landing ready to push off either way
            if op.swing and op.mode == 'swing' and .08 < op.swing['T'] < .20 and me.mode == 'ready':
                me.jump = .55
            elif me.jump == .55:
                me.jump = 0.
            if s.k % 10 == 0:
                s.life[i].step(10 * dt, s, i)
            me.step(dt)
            if s.k % 3 == 0:
                s.steps(i, me)
        s.step_ball()
        if s.rec is not None:
            if s.k % 10 == 0:
                s.recl.append(np.stack([q.out for q in s.life]).copy())
                s.recg.append(np.stack([p.look for p in s.P]).astype(np.float32))
            s.rec.append(np.stack([p.x for p in s.P]).astype(np.float32))
            s.recb.append(np.concatenate([s.bp, s.bq]).astype(np.float32))
            if s.k % (2 if s.k - s.netk < 900 else 15 if s.net.active else 60) == 0:      # the net: densely after a touch, seldom while only the wind moves it
                s.recni.append(len(s.rec) - 1)
                s.recn.append((s.net.x - s.net.rest).astype(np.float16) if s.net.active else s.still)

    def save(s, path):
        import pickle
        np.savez(path, x=np.array(s.rec), b=np.array(s.recb), ni=np.array(s.recni or [0], np.int32),
                 n=np.array(s.recn) if s.recn else s.still[None], rest=s.net.rest, dt=s.dt, weather=np.array(s.weather), life=np.array(s.recl), gaze=np.array(s.recg),
                 ev=np.frombuffer(pickle.dumps(s.events), np.uint8))


# the match of the film is played under many skies: the dials are turned between the points, and everything else follows from the laws
JOURNEY = (('SUNRISE', dict(water=.55)), ('CLEAR NOON', {}), ('RAIN', {}), ('SUNSET', {}), ('NIGHT', dict(precip=5, cloud=100, temp=16, water=.5)), ('SNOW', dict(snow=1.4)), ('DESERT', {}), ('STORM', {}))


def sky(k):
    """turns the dials for point k"""
    from world import PRESETS
    n, q = JOURNEY[k % len(JOURNEY)]
    W.water = W.snow = W.ice = 0.
    W.set(**dict(dict(gust=35, lamps=0), **PRESETS[n], **{})).set(**{a: v for a, v in q.items() if a not in ('water', 'snow')}).balance(.4)
    W.water, W.snow = max(W.water, q.get('water', 0.)), max(W.snow, q.get('snow', 0.))
    W.derive()


def run(seed, target=5, tmax=400, record=True, verbose=True, journey=False):
    if journey:
        sky(0)
    m = Match(seed, target, record=record)
    k = 0
    t0 = time.time()
    while not m.done and m.t < tmax:
        if journey and m.phase == 'walk' and m.npts != k:
            k = m.npts
            sky(k)
            m.weather[-1] = W.vector()
        m.step()
        if not np.isfinite(m.P[0].x).all() or not np.isfinite(m.P[1].x).all():
            print('NaN at', m.t)
            break
    if verbose:
        for e in m.events:
            d = {k: (np.round(v, 2).tolist() if isinstance(v, np.ndarray) else (round(v, 3) if isinstance(v, float) else v)) for k, v in e.items()}
            d.pop('win', None), d.pop('vin', None), d.pop('wout', None), d.pop('w', None), d.pop('n', None), d.pop('k'), [d.pop(q, None) for q in ('u', 'vout')]
            print(d)
        print('score', m.score, 'sim', round(m.t, 1), 's  wall', round(time.time() - t0, 1), 's')
    return m


if __name__ == '__main__':
    m = run(int(sys.argv[1]) if len(sys.argv) > 1 else 1, int(sys.argv[2]) if len(sys.argv) > 2 else 5, float(sys.argv[3]) if len(sys.argv) > 3 else 400, journey=True)
    m.save('build/match.npz')
