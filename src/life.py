"""What goes on inside a player: work, breath, heart, tiredness, attention - and what of it shows in the face.
Nothing is a prepared expression: muscles that strain pull the brow down and the lips apart, a body short of oxygen opens the mouth, eyes that look
towards the sun narrow, eyes that follow a ball do not blink (they catch up right after the stroke), sand and drops in the wind make them blink more."""
import math
import numpy as np
from world import W

NAMES = ('breath', 'tired', 'effort', 'blink', 'squint', 'brow', 'jaw', 'smile', 'stretch', 'heart', 'glare', 'air')
N = len(NAMES)
RESERVE = 15e3                                              # J of heat-equivalent work a player can do on top of what the lungs supply


class Life:
    def __init__(s, me, seed):
        s.me, s.rng = me, np.random.default_rng(seed)
        s.v0 = me.vmax
        s.left, s.drive, s.heart, s.phase = 1., .15, 95., s.rng.random()
        s.effort = s.squint = s.brow = s.jaw = s.smile = s.stretch = s.glare = s.air = 0.
        s.lid, s.p = -1., 200.
        s.hits, s.rest = 0, 0.
        s.said = None                                       # breath or voice for sound.py
        s.out = np.zeros(N, np.float32)

    def step(s, dt, m, i):
        me, r = s.me, s.rng
        lag = lambda a, b, tau: a + (b - a) * (1 - math.exp(-dt / tau))
        # work of the muscles: kinetic energy is built and lost about twice a second, at 22 % efficiency
        e = .5 * float((me.m[:, None] * me.v ** 2).sum())
        s.p = lag(s.p, 180 + 4.5 * e, .8)
        heat = max(0., W.d['temp'] - 24) * .010 + max(0., W.d['temp'] - 24) * W.d['humidity'] * 6e-5
        lungs = 1050. * me.k ** 2 * max(.55, 1 - heat) * W.air ** .7                 # thin and hot air: less oxygen for the legs
        if s.p > lungs:
            s.left = max(0., s.left - (s.p - lungs) * dt / RESERVE)
        else:
            s.left += (1 - s.left) * (1 - math.exp(-dt * (1 - s.p / lungs) / 38.))
        tired = 1 - s.left
        need = min(1.3, s.p / lungs * .75 + .55 * tired)
        s.drive = lag(s.drive, need, 9.)
        s.heart = lag(s.heart, 72 + 118 * min(1., need), 20.)
        # breath: held while the arm strikes, pressed out at the hit
        sp = float(np.linalg.norm(me.v[18]))
        s.effort = max(lag(s.effort, 0., .22), min(1., max(0., sp - 9) / 24))
        hit = m.last == i and m.rally != s.hits
        if hit:
            s.hits, s.phase = m.rally, .5
            if s.effort > .45 and r.random() < s.effort * (.55 + .45 * tired):
                s.said = 'grunt'
        old = s.phase
        s.phase = (s.phase + dt * (.22 + .62 * s.drive) * (.15 if me.mode == 'swing' else 1)) % 1
        if s.drive > .35 and (old < .5 <= s.phase or s.phase < old) and s.said is None:
            s.said = 'out' if s.phase >= .5 else 'in'
        breath = .5 - .5 * math.cos(2 * math.pi * s.phase)
        s.air = lag(s.air, math.sin(2 * math.pi * s.phase) * (.25 + s.drive), .05)     # > 0 in, < 0 out: what one hears
        # eyes
        look = me.look if me.look is not None else me.x[6] + np.array([0, 0, me.fz])
        g = np.asarray(look) - me.x[6]
        g = g / (math.sqrt(g @ g) + 1e-9)
        sun = float(W.beam[1]) * W.gap * (W.elev > 0)
        c = float(g @ W.sun)
        s.glare = lag(s.glare, sun * min(1., max(0., (c - .55) / .42)) ** 2, .15)
        grit = min(1., W.d['dust'] / 60 * W.d['wind'] / 8 + W.rain / 30 + W.snowfall / 6 + max(0., W.d['wind'] - 8) / 20)
        follow = m.phase in ('rally', 'serve') and m.last == 1 - i
        s.squint = lag(s.squint, min(1., .85 * s.glare + .22 * sun * max(0., float(W.sun[1])) + .35 * grit + .06 * s.effort), .12)
        # nobody blinks while the ball is being struck: the eyes stay wide open on it and catch up a fifth of a second later
        busy = me.mode in ('prep', 'swing') or me.mode == 'follow' and me.t_mode < .16
        if hit and r.random() < .7:
            s.rest = .22
        due = 0. < s.rest <= dt
        s.rest -= dt
        if busy:
            s.lid = -1.
        elif s.lid < 0 and (due or r.random() < dt * (.04 if follow else .32) * (1 + 3 * grit)):
            s.lid = 0.
        blink = 0.
        if s.lid >= 0:
            s.lid += dt / .17
            blink = min(1., 1.7 * math.sin(math.pi * min(1., s.lid) ** .75))
            if s.lid >= 1:
                s.lid = -1.
        # face
        over = m.phase == 'over' and m.t_phase > .5
        won = over and m.winner == i
        lost = over and m.winner != i
        s.brow = lag(s.brow, .70 if won else -.45 if lost else -.38 * follow - .85 * s.effort - .45 * s.squint + .45 * tired * (1 - s.effort) * (not follow), .14)
        s.smile = lag(s.smile, 1. if won else -.65 if lost else -.18 * follow, .35)
        s.stretch = lag(s.stretch, max(s.effort ** .8, .30 * tired * max(0., -s.air)), .07)
        pant = max(0., s.drive - .35) * (.45 + .45 * max(0., -s.air))
        s.jaw = lag(s.jaw, max(pant, .34 * s.effort if s.effort > .3 else 0., .45 if won else 0.), .06)
        # what tiredness and light do to the play
        me.tire = tired
        me.vmax = s.v0 * (1 - .20 * tired)
        me.steady = 1 - .10 * tired - .16 * s.glare - .06 * grit
        s.out[:] = breath, tired, s.effort, blink, s.squint, s.brow, s.jaw, s.smile, s.stretch, s.heart / 200, s.glare, s.air
