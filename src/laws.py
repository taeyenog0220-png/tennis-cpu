"""Checks the laws of the world against numbers one can look up, and shows what one dial does to the rest.   python src/laws.py"""
import math
import sys
import numpy as np
import ball as B
from sound import SR, Air
from world import PRESETS, W, World

bad = 0


def check(name, value, lo, hi, unit=''):
    global bad
    ok = lo <= value <= hi
    bad += not ok
    print(f'{"ok   " if ok else "WRONG"} {name:62s} {value:9.3f}  ({lo:g} .. {hi:g}) {unit}')


def drop(h=2.54):
    """rebound height of a ball dropped from h, in still air"""
    y, v = h + B.R, 0.                                      # heights count from the underside of the ball
    while True:
        a = B.accel(0., v, 0., 0., 0., 0.)[1]
        y, v = y + v * 1e-4, v + a * 1e-4
        if y < B.R:
            break
    v = B.ground_bounce((0., v, 0.), (0., 0., 0.))[0][1]
    top = y
    while v > 0:
        a = B.accel(0., v, 0., 0., 0., 0.)[1]
        y, v = y + v * 1e-4, v + a * 1e-4
        top = max(top, y)
    return top - B.R


def world(**k):
    W.__init__(**{**dict(cloud=0, precip=0, wind=0, dust=0, temp=20, humidity=50, altitude=0), **k})
    return W


def flight(v=(0, 5.5, 28.), w=(230., 0, 0)):
    P = B.predict((0, 1., -11.9), v, w, tmax=4, bounces=2)
    k = [q for q in P if q[3] == 1]
    return k[0][1][2], k[0][1][0], max(q[1][1] for q in k)


# air
w = world(temp=15, humidity=0)
check('density of dry air at 15 C, sea level', w.rho, 1.224, 1.226, 'kg/m3')
check('pressure at 3000 m', world(altitude=3000).p / 100, 700, 702.5, 'hPa')
check('speed of sound at 20 C', world(humidity=0).c, 342.8, 343.7, 'm/s')
w = world(temp=20, humidity=50)
check('sound swallowed at 1 kHz, 20 C, 50 % humidity', w.absorb(1000.) * 1000, 4.0, 5.5, 'dB/km')
# sun
for lat, day, want in ((40, 172, 73.4), (40, 355, 26.6), (0, 80.5, 90.), (-34, 355, 79.4)):
    check(f'height of the sun at noon, latitude {lat}, day {day:g}', world(latitude=lat, day=day, hour=12).elev, want - .6, want + .6, 'deg')
q = [h for h in np.arange(0, 24, .05) if world(latitude=40, day=172, hour=h).elev > -.83]
check('longest day at latitude 40', len(q) * .05, 14.7, 15.2, 'h')
# ball
world()
check('ball dropped from 2.54 m comes back (rules: 1.35 .. 1.47)', drop(), 1.35, 1.47, 'm')
r = np.random.default_rng(1)
gain = -9.
for k in ({}, dict(precip=20, humidity=95), dict(temp=45, humidity=5, dust=50), dict(precip=2, temp=-6, humidity=95)):
    world(**k).balance()
    for _ in range(3000):
        v, o = (r.uniform(-30, 30), -r.uniform(.7, 25), r.uniform(-45, 45)), tuple(r.uniform(-400, 400, 3))
        E = lambda v, o: .5 * B.M * sum(a * a for a in v) + .5 * B.I * sum(a * a for a in o)
        gain = max(gain, E(*B.ground_bounce(v, o, r.uniform(-4, 4), r.uniform(-11, 11))) / E(v, o) - 1)
check('largest gain of energy in 12000 random bounces', gain, -1, 1e-9)
# water: what freezes must melt again, nothing gets lost
w = world(temp=-8, humidity=100, hour=0)
w.water, w.ground, w.d['speed'], w.d['clock'] = .2, -8., 600., 0.
[w.step(1.) for _ in range(120)]
check('ice from 0.2 mm of water after 20 h at -8 C', w.ice, .19, .2005, 'mm')
check('  and what is left in all', w.ice + w.water + w.snow, .19, .2005, 'mm')
# wind
w = world(wind=10, winddir=90, gust=50)
u = np.array([w.blow(0., 10., 0., t) for t in np.arange(0, 2000, .37)])
check('mean of the wind over half an hour against its law', u[:, 0].mean() / w.mean(10.)[0], .97, 1.03)
check('strength of the gusts / wind', u[:, 0].std() / 10, .05, .30)
# sound arrives later from farther away
w = world()
x = np.zeros(4800)
x[0] = 1
a = [min(d for d, _, _ in Air(w).carry(x, np.array([0., 5.5, z]))) for z in (-11.4, 12.6)]
check('24 m farther: the sound comes later by', (a[1] - a[0]) / SR * 1000, 68, 72, 'ms')
# a small turn of a dial changes little: no jumps
worst = 0.
for n, lo, hi, st in (('temp', -15, 48, .5), ('precip', 0, 60, .5), ('wind', 0, 25, .25), ('altitude', 0, 3600, 50), ('humidity', 3, 100, 1)):
    z = []
    for v in np.arange(lo, hi + st / 2, st):
        world(**{n: v}).balance(.3)
        z.append(flight()[0])
    z = np.array(z)
    worst = max(worst, abs(np.diff(z)).max())
check('largest jump of the landing point for one notch of any dial', worst, 0, .35, 'm')

print('\nthe same stroke in every weather:   lands at     drift   rises to   | air     court wet  snow   friction  sound')
for n, p in PRESETS.items():
    W.__init__(**p)
    W.balance()
    z, x, top = flight()
    print(f'  {n:12s} {" " * 20} {z:6.2f} m  {x:+6.2f} m  {top:5.2f} m  | {W.rho:.3f}   {W.wet[0]:.2f}   {W.snow_mm:5.1f} mm  {W.ground_mu():.2f}   {W.c:.0f} m/s')
print('\nall laws hold' if not bad else f'\n{bad} WRONG')
sys.exit(bad > 0)
