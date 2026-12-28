"""Everything one hears, computed: no recordings.
A sound starts as a force on something that can vibrate (string bed, frame, ball shell, court, screen, sole). The force pulse decides which vibrations are
excited, the material how fast they die away. Then it travels: direct path, court, screens and stands, each later, weaker and duller with distance as the
air of the day demands (ISO 9613), and reaches two ears a head's width apart. Rain, wind, leaves, lamps, birds and crickets follow the same world."""
import ctypes as C
import math
import time
import numpy as np
from world import LAMPS, PRESETS, World

SR = 48000
N = 24576                                                    # half a second for one event
FFT = 32768
FQ = np.fft.rfftfreq(FFT, 1 / SR)
EAR = np.array([0, 5.5, -21.4])                              # the listener sits where the TV camera stands and looks along +z: his right hand is -x
HEAD = .0875
KB = FQ / 1000
T = np.arange(N) / SR
PA = 1 / 2.4                                                 # pascal to full scale


class Air:
    """the way from a place on the court to both ears"""
    def __init__(s, w):
        s.w = w
        s.key = None

    def refresh(s):
        w = s.w
        k = (round(w.d['temp']), round(w.d['humidity'] / 4), round(w.d['altitude'] / 200), round(w.snow_mm), round(w.wet[1] * 20))
        if k == s.key:
            return
        s.key = k
        s.a = np.minimum(w.absorb(np.maximum(FQ, 20)), 60.) / 20 * math.log(10)          # neper per metre
        soft = 1 - math.exp(-w.snow_mm / 12)                                   # snow swallows what would come back from the ground
        s.ground = .93 * (1 - soft * np.minimum(.97, .35 + .5 * KB ** .5))
        s.screen = .42 / (1 + (KB / 1.6) ** 2) + .10
        s.stand = (.34 + .10 * np.exp(-((KB - 1.1) / .8) ** 2)) * (1 - .75 * soft)            # rows of plastic shells on concrete
        r = np.random.default_rng(8)
        n = r.normal(size=(2, FFT))                                          # seats and trees throw the sound back a thousand times: a short dense tail
        t = np.arange(FFT) / SR
        n *= np.exp(-t * (7.5 + 9 * soft)) * np.clip((t - .012) / .03, 0, 1) * (1 - .7 * soft)
        s.tail = np.fft.rfft(n) * (1 / (1 + (KB / 3.) ** 2)) * .0042

    def carry(s, x, p, near=False):
        """mono sound x (pressure at 1 m) made at p -> list of (delay in samples, stereo)"""
        s.refresh()
        w, p = s.w, np.asarray(p, float)
        X = np.fft.rfft(x, FFT)
        ways = [(p, 1.), (p * [1, -1, 1], s.ground)]
        if not near:                                                          # faint sounds: their echoes drown
            ways.append(((p[0], p[1], 36.8 - p[2]), s.screen))                  # only the far screen can answer: the listener sits behind the near one
            for q in (-11.5, 11.5):
                if abs(p[0]) < 11:
                    ways.append(((2 * q - p[0], p[1], p[2]), s.stand))
        out = []
        first = None
        for q, f in ways:
            d = np.asarray(q) - EAR
            r = max(.5, math.sqrt(d @ d))
            u = w.mean(3.)
            c = w.c - (u[0] * d[0] + u[2] * d[2]) / r                          # the wind carries it along
            side = -d[0] / r                                                  # +1: from the right
            up = max(0., (u[0] * d[0] + u[2] * d[2]) / r)                        # against the wind it is bent upwards and gets lost
            H = X * f * np.exp(-s.a * r) / r / (1 + up * r / 260.)
            for e, sg in ((0, -1), (1, 1)):
                shade = 1 / (1 + .62 * max(0., -side * sg) * np.minimum(KB, 9.))       # the head is in the way of short waves
                n = (r - HEAD * side * sg * (1 + .3 * abs(side))) / c * SR
                first = n if first is None else first
                out.append((int(n), e, np.fft.irfft(H * shade, FFT)[:N + 6000]))
            if q is p and not near:
                L = np.fft.irfft(X * s.tail)
                for e in (0, 1):
                    out.append((int(n), e, L[e]))
        return out


def pulse(f, J, tc):
    """how strongly a half-sine push of impulse J lasting tc seconds excites a vibration of f hertz"""
    q = 2 * f * tc
    return J * abs(math.cos(math.pi * f * tc)) / max(abs(1 - q * q), .12)


def ring(f, tau, amp, ph=0., glide=0.):
    return amp * np.exp(-T / tau) * np.sin(2 * np.pi * (f * T + glide * np.exp(-T / .004) * .004) + ph)


def band(rng, lo, hi, n=N):
    """noise between two frequencies"""
    X = np.fft.rfft(rng.normal(size=FFT))
    X *= 1 / (1 + (lo / np.maximum(FQ, 1)) ** 4) / (1 + (FQ / hi) ** 4)
    x = np.fft.irfft(X)[:n]
    return x / (x.std() + 1e-12)


def swell(a, d, n=N):
    t = np.arange(n) / SR
    return np.minimum(t / a, 1) * np.exp(-t / d)


class Foley:
    """the sources: pressure at one metre, in pascal"""
    def __init__(s, w, seed=5):
        s.w, s.r = w, np.random.default_rng(seed)

    def shell(s, J, tc, wet):
        """the hollow rubber ball: its breathing and flattening modes, a little push of air as it deforms"""
        w, r = s.w, s.r
        k = math.sqrt(w.shell * (1 + .25 * w.gauge / 82.)) / math.sqrt(1 + wet / .058)
        warm = 1 + .006 * (20 - w.d['temp'])                                   # cold rubber is stiffer
        x = 0
        for f, a in ((960., 1.), (1620., .55), (2480., .28), (3500., .12)):
            f = f * k * warm * r.uniform(.985, 1.015)
            x = x + ring(f, .0042 * (1 - .45 * min(1, wet / .004)), 6.5 * a * pulse(f * .33, J, tc), r.uniform(0, 1))
        return x

    def thump(s, J, tc, f, amp):
        t = T[:2400]
        x = np.zeros(N)
        x[:2400] = amp * J * np.sin(np.pi * np.minimum(t / tc, 1)) * np.cos(2 * np.pi * f * t) * np.exp(-t / (1.8 / f))
        return x

    def hit(s, J, a, l, spin, wet, **_):
        w, r = s.w, s.r
        off = math.hypot(a / .185, l / .145)
        tc = .0048 * math.sqrt(24 / w.d['tension']) * (1 + .5 * wet / .058)       # tight strings: shorter contact, brighter sound
        x = s.shell(J, tc, wet) * .8
        # string bed: a membrane. A blow in the middle wakes the round modes, one near the rim also those with node lines
        eta = .010 + .004 * (w.loss / .006 - 1) * .3
        for f, m in ((1., 1 - .55 * off ** 2), (1.59, 1.0 * off), (2.14, .55 * off ** 2), (2.30, .40 * (1 - off)), (2.92, .22)):
            f = f * w.f_bed * r.uniform(.995, 1.005)
            x = x + ring(f, 1 / (math.pi * f * eta), 9. * max(m, .03) * pulse(f * .55, J, tc), 0., f * .05)
        # frame: bends like a free beam; its still points lie in the middle of the strings and in the grip, so a clean hit leaves it silent
        d = (a + .01) / .16
        hand = .010
        for f, m, rad in ((1., abs(d), 1.), (2.75, abs(1 - 2.2 * d * d) * .8, 1.5), (5.4, .5, 1.8)):
            f = f * w.f_frame
            x = x + ring(f, 1 / (math.pi * f * (w.loss + hand)), .42 * rad * m * pulse(f, J, tc))
        x = x + ring(w.f_frame * .33, .03, .22 * abs(l) / .1 * J)                    # it also twists in the hand
        x[:1200] += band(r, 1500, 7000, 1200) * swell(.0008, .0030, 1200) * (.35 * J + .02 * spin) * (1 - .5 * min(1, wet / .004))      # felt on strings
        return x + s.thump(J, tc, 170, .25)

    def splash(s, power, film):
        """thrown water and the bubbles it traps: a bubble of radius r sings at 3.26/r hertz (Minnaert)"""
        r = s.r
        x = band(r, 1400, 9000) * swell(.003, .045) * power * film * .5
        for _ in range(int(3 + 16 * min(1, power) * film)):
            f, t0 = 3.26 / r.uniform(.0007, .0032), int(r.exponential(.045) * SR) % (N - 3000)
            t = T[:2600]
            x[t0:t0 + 2600] += .22 * power * film * r.uniform(.3, 1) * np.exp(-t * f * .055) * np.sin(2 * np.pi * f * t * (1 + 6 * t))
        return x

    def crunch(s, power):
        """grains of snow that break one after the other; colder snow creaks higher"""
        r = s.r
        cold = max(0., -s.w.d['temp'])
        g = np.zeros(N)
        i = (r.exponential(.03, 90) * SR).astype(int) % (N - 10)
        g[i] = r.exponential(1, 90)
        x = np.fft.irfft(np.fft.rfft(g, FFT) * np.fft.rfft(band(r, 350, 1800 + 160 * cold, 500) * swell(.0004, .0025, 500), FFT))[:N]
        return x * .018 * power

    def bounce(s, J, slip, film, wet, **_):
        w = s.w
        snow = math.exp(-w.snow_mm / 7.)
        tc = .0046 * (1 + .6 * wet / .058)
        x = (s.shell(J, tc, wet) + s.thump(J, tc, 145, .9)) * snow
        x[:2000] += band(s.r, 1200, 6500, 2000) * swell(.001, .004, 2000) * (.10 * J + .0035 * slip) * snow      # felt rubs over sand in the paint
        if film * w.wet[0] > .05:
            x = x + s.splash(J * .75, film * w.wet[0])
        if w.snow_mm > 1:
            x = x + s.crunch(J * 1.6 * (1 - snow))
        return x

    def wall(s, J, wet, **_):
        """windbreak on a wire fence: a slack drum, and the mesh rattles"""
        x = s.thump(J, .012, 62, 2.4) + s.shell(J, .008, wet) * .35
        for f in s.r.uniform(420, 2600, 14):
            x = x + ring(f, .07, .05 * J * s.r.uniform(.3, 1), s.r.uniform(0, 6)) * (1 + .8 * np.sign(np.sin(2 * np.pi * 27 * T)))
        return x

    def net(s, v, cord, **_):
        x = s.thump(v * .058, .010, 78 if cord else 55, 2.2)
        x += band(s.r, 500, 4200) * swell(.004, .05) * .004 * v
        if cord:                                                             # steel cable under tension
            for k in (1, 2, 3, 4, 5):
                x = x + ring(21.5 * k * 3, .16 / k, .010 * v / k)
        return x

    def step(s, v, slip, run, mu, film, **_):
        w, r = s.w, s.r
        snow = 1 - math.exp(-w.snow_mm / 5)
        J = min(3., .5 * v + .25 * run)
        x = s.thump(J, .018, 88, .055) * (1 - .7 * snow)
        x[:2600] += band(r, 700, 5200, 2600) * swell(.002, .011, 2600) * .006 * J * (1 - snow)
        if slip > .45 and snow < .3:                                         # grip and slip many hundred times a second: the sole sings, best on a clean dry court
            f = (1250 + 520 * mu + 90 * min(slip, 4)) * r.uniform(.85, 1.2)
            t = T[:9000]
            p = 2 * np.pi * np.cumsum(f * (1 + .10 * np.sin(t * 60) - .22 * t / t[-1])) / SR
            e = np.minimum(t / .006, 1) * np.exp(-t / (.035 + .02 * slip))
            dry = 1 - .75 * film * w.wet[0]
            x[:9000] += (np.sin(p) + .45 * np.sin(2 * p) + .2 * np.sin(3 * p)) * e * .012 * min(slip, 3.) * mu * dry * (r.random() < .75)
            x += band(r, 900, 4500) * swell(.01, .06) * .004 * min(slip, 4)
        if film * w.wet[0] > .05:
            x = x + s.splash(.16 * J, film * w.wet[0])
        return x + s.crunch(.75 * J * snow) if snow > .05 else x

    def swish(s, v, **_):
        """strings and frame shed vortices: 0.2 v / d hertz, loudness with the third power of the speed"""
        f = .2 * v / .011
        n = 9600
        t = np.arange(n) / SR
        x = np.zeros(N)
        x[:n] = band(s.r, .55 * f, 2.2 * f, n) * np.exp(-((t - .06) / .032) ** 2) * .035 * (v / 30) ** 3
        return x

    def voice(s, f0, f1, dur, tract, amp, rough=.02):
        """vocal folds and the tube above them"""
        r = s.r
        n = int(dur * SR)
        t = np.arange(n) / SR
        u = t / dur
        f = f0 + (f1 - f0) * np.sin(np.pi * np.minimum(u * 1.2, 1)) ** .7
        ph = np.cumsum(f * (1 + rough * np.interp(t, np.arange(0, dur + .02, .01), r.normal(size=len(np.arange(0, dur + .02, .01)))))) / SR
        g = ph % 1
        x = np.where(g < .6, g * g * (.6 - g), 0) * 28 - .6 + .10 * r.normal(size=n) * (1 + (g < .6))
        env = np.minimum(t / .025, 1) * np.minimum((dur - t) / .09, 1)
        X = np.fft.rfft(x * env, FFT) * (1j * FQ) / (1 + FQ / 1800.) / 300
        H = 0
        for fm, bw, a in ((700, 110, 1.), (1180, 130, .6), (2600, 190, .25), (3500, 260, .14)):
            fm *= tract
            H = H + a * fm * bw / (fm * fm - FQ ** 2 + 1j * bw * FQ)
        y = np.fft.irfft(X * H)[:N]
        return y / (np.abs(y).max() + 1e-9) * amp

    def grunt(s, effort, fem, **_):
        r = s.r
        return s.voice(*((255, 345) if fem else (118, 165)), r.uniform(.20, .30) + .10 * effort, 1.17 if fem else 1., .10 * effort ** 1.5)

    def breath(s, drive, out):
        n = int(.42 / (.6 + drive) * SR)
        x = np.zeros(N)
        u = np.arange(n) / n
        x[:n] = (band(s.r, 500, 1900, n) if out else band(s.r, 1300, 4800, n) * .7) * np.sin(np.pi * u) ** 1.3 * .007 * drive ** 2
        return x

    def out(s, drive, **_):
        return s.breath(drive, True)

    def bird(s, kind, **_):
        """whistled syllables of small birds; every bird keeps to its own tune"""
        x, t0, q = np.zeros(N), 0., np.random.default_rng(kind)
        for _ in range(q.integers(2, 6)):
            d, a, b = q.uniform(.03, .10), q.uniform(2600, 5200), q.uniform(-1600, 1600)
            n = int(d * SR)
            u = np.arange(n) / n
            i = int(t0 * SR)
            if i + n > N:
                break
            x[i:i + n] += np.sin(2 * np.pi * np.cumsum(a + b * u + 260 * np.sin(u * q.integers(2, 30))) / SR) * np.sin(np.pi * u) ** 1.2
            t0 += d + q.uniform(.015, .07)
        return x * .055

    def cricket(s, f, **_):
        """three strokes of the wings"""
        x = np.zeros(N)
        n = int(.014 * SR)
        for k in range(3):
            i = int(k * .021 * SR)
            x[i:i + n] += np.sin(2 * np.pi * f * T[:n]) * np.sin(np.pi * np.arange(n) / n)
        return x * .035


setattr(Foley, 'in', lambda s, drive, **_: s.breath(drive, False))


QUIET = 'step', 'in', 'out', 'swish', 'cricket', 'bird'


class Mixer:
    """adds all events and the steady sounds of the weather to one stream"""
    def __init__(s, w):
        s.w, s.air, s.f = w, Air(w), Foley(w)
        s.L = 1 << 17
        s.buf = np.zeros((s.L, 2))
        s.pos, s.t = 0, 0.
        s.g = {}
        s.volume = 1.
        r = s.r = np.random.default_rng(11)
        s.next = 0.
        s.ear = 1.

        def loop(lo, hi, sec, slope=0.):
            n = int(sec * SR)
            f = np.fft.rfftfreq(n, 1 / SR)
            X = np.fft.rfft(r.normal(size=(2, n))) / (1 + (lo / np.maximum(f, 1)) ** 4) / (1 + (f / hi) ** 4) * np.maximum(f, 20) ** slope
            x = np.fft.irfft(X, n)
            return (x / x.std()).T.astype(np.float32)
        s.loops = dict(wind=loop(25, 260, 7.3, -.8), leaves=loop(1800, 7500, 5.9), fence=loop(300, 900, 6.7), rain=loop(1500, 11000, 6.1, -.35), town=loop(30, 180, 8.3, -.7))
        # drops one can tell apart: on the shells of the seats and in puddles
        for nm, rate in (('seats', 260), ('puddle', 150)):
            n = int(5.3 * SR)
            x = np.zeros((n + 4000, 2))
            for _ in range(int(rate * 5.3)):
                i, pan, a = r.integers(n), r.random(), r.exponential(1) * .5
                t = T[:3000]
                if nm == 'seats':
                    f = r.uniform(900, 2300)
                    y = np.exp(-t / .006) * (np.sin(2 * np.pi * f * t) + .5 * np.sin(2 * np.pi * f * 2.31 * t))
                else:
                    f = 3.26 / r.uniform(.0008, .0024)
                    y = np.exp(-t * f * .05) * np.sin(2 * np.pi * f * t * (1 + 5 * t))
                x[i:i + 3000] += y[:, None] * a * [pan ** .5, (1 - pan) ** .5]
            x[:4000] += x[n:]
            s.loops[nm] = x[:n].astype(np.float32)

    def play(s, kind, p, kw):
        fn = getattr(s.f, kind, None)
        if fn is None:
            return
        for d, e, x in s.air.carry(fn(**kw), p, kind in QUIET):
            i = (s.pos + d) % s.L
            n = min(len(x), s.L - i)
            s.buf[i:i + n, e] += x[:n]
            if n < len(x):
                s.buf[:len(x) - n, e] += x[n:]

    def life(s):
        """birds by day, crickets on warm nights: their chirps count the degrees (Dolbear)"""
        w, r = s.w, s.r
        s.next = s.t + r.exponential(1.3)
        T_, U = w.d['temp'], w.d['wind']
        tree = lambda: np.array([r.choice([-1, 1]) * r.uniform(17, 30), r.uniform(3, 7), r.uniform(-15, 32)])
        if w.elev > -3 and T_ > 4 and w.d['precip'] < 1 and U < 10 and r.random() < (.8 if w.elev < 25 else .35) * (1 - .5 * min(1, max(0, T_ - 30) / 10)):
            s.play('bird', tree(), dict(kind=int(r.integers(9))))
        elif w.elev < -3 and T_ > 11 and w.d['precip'] < 1 and U < 8:
            rate = max(.4, (T_ - 4.) / 8.6)
            s.next = s.t + 1 / rate
            if not hasattr(s, 'cr') or r.random() < .03:
                s.cr = tree() * [1, .1, 1]
            s.play('cricket', s.cr, dict(f=2900 + 75 * T_))

    def block(s, n):
        w = s.w
        s.t += n / SR
        if s.t > s.next:
            s.life()
        i = np.arange(s.pos, s.pos + n) % s.L
        out = s.buf[i]
        s.buf[i] = 0
        u = w.blow(EAR[0], EAR[1], EAR[2], w.t)
        U = math.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
        green = {0: .5, 1: 1., 2: .8, 3: .06}[int(w.year) % 4]
        hush = math.exp(-w.snow_mm / 25)
        want = dict(wind=.00012 * U * U, leaves=.00006 * U ** 2.2 * green, fence=.000008 * U ** 2.6, rain=.0034 * w.rain ** .62 * (.5 + .5 * w.wet[0]), seats=.0036 * w.rain ** .5, puddle=.0036 * w.rain ** .5 * w.wet[1],
                    town=.0009 * hush, hum=.0005 * w.on)
        for k, x in s.loops.items():
            a, b = s.g.get(k, want[k]), want[k]
            s.g[k] = b = a + (b - a) * min(1., n / SR / .15)
            if a > 1e-6 or b > 1e-6:
                j = (np.arange(s.pos, s.pos + n)) % len(x)
                out += x[j] * np.linspace(a, b, n)[:, None]
        if w.on:                                                            # ballast of the lamps: twice the frequency of the mains
            t = (s.pos + np.arange(n)) / SR
            out += (want['hum'] * (np.sin(2 * np.pi * 120 * t) + .5 * np.sin(2 * np.pi * 240 * t) + .25 * np.sin(2 * np.pi * 360 * t)))[:, None]
        s.pos += n
        y = out * PA * 14. * s.volume                                         # the ear of the player sits a few rows closer than the camera
        return y / (1 + np.abs(y) ** 3) ** (1 / 3)                            # loud sounds are rounded off, never cut


def render(w, events, seconds):
    """for tests: events = [(time, kind, pos, kw)] -> (n,2)"""
    m, out, n = Mixer(w), [], 480
    q = sorted(events, key=lambda e: e[0])
    for k in range(int(seconds * SR / n)):
        while q and q[0][0] <= k * n / SR:
            m.play(*q.pop(0)[1:])
        w.t += n / SR
        out.append(m.block(n))
    return np.concatenate(out)


# ------------------------------------------------------------------------------------------------- to the loudspeaker (Windows waveOut)
class FMT(C.Structure):
    _pack_ = 1
    _fields_ = [('tag', C.c_uint16), ('ch', C.c_uint16), ('sr', C.c_uint32), ('bps', C.c_uint32), ('al', C.c_uint16), ('bits', C.c_uint16), ('cb', C.c_uint16)]


class HDR(C.Structure):
    _fields_ = [('data', C.c_void_p), ('len', C.c_uint32), ('rec', C.c_uint32), ('user', C.c_void_p), ('flags', C.c_uint32), ('loops', C.c_uint32), ('next', C.c_void_p), ('res', C.c_void_p)]


class Speaker:
    def __init__(s, block=480, count=6):
        s.d, s.h, s.n = C.windll.winmm, C.c_void_p(), block
        f = FMT(1, 2, SR, SR * 4, 4, 16, 0)
        if s.d.waveOutOpen(C.byref(s.h), C.c_uint32(0xFFFFFFFF), C.byref(f), C.c_void_p(0), C.c_void_p(0), 0):
            raise OSError('no sound device')
        s.b = [np.zeros((block, 2), np.int16) for _ in range(count)]
        s.q = [HDR(b.ctypes.data, block * 4, 0, None, 0, 0, None, None) for b in s.b]
        for q in s.q:
            s.d.waveOutPrepareHeader(s.h, C.byref(q), C.sizeof(q))
            q.flags |= 1
        s.i = 0

    def ready(s):
        return bool(s.q[s.i].flags & 1)

    def write(s, x):
        s.b[s.i][:] = (np.clip(x, -1, 1) * 32000).astype(np.int16)
        q = s.q[s.i]
        q.flags &= ~1
        s.d.waveOutWrite(s.h, C.byref(q), C.sizeof(q))
        s.i = (s.i + 1) % len(s.q)

    def close(s):
        s.d.waveOutReset(s.h)
        for q in s.q:
            s.d.waveOutUnprepareHeader(s.h, C.byref(q), C.sizeof(q))
        s.d.waveOutClose(s.h)


def serve(queue, vec, volume, quit_, heard):
    """process of its own: the sound never waits for the picture. vec: shared World.vector()"""
    import engine
    engine.awake()
    k = C.windll.kernel32
    k.GetCurrentProcess.restype = C.c_void_p
    k.SetPriorityClass(C.c_void_p(k.GetCurrentProcess()), 0x80)
    C.windll.winmm.timeBeginPeriod(1)
    w = World()
    w.load(vec[:])
    m = Mixer(w)
    m.play('step', (0, 0, 0), dict(v=0., slip=0, run=0, mu=1, film=0))              # warm up
    try:
        sp = Speaker()
    except OSError:
        print('no sound device: the game stays silent', flush=True)
        while not quit_.value:
            while not queue.empty():
                queue.get()
                heard.value += 1
            time.sleep(.05)
        return
    n = 0
    while not quit_.value:
        if not sp.ready():
            time.sleep(.002)
            continue
        if not queue.empty():                                               # one new sound per block of ten milliseconds
            m.play(*queue.get())
            heard.value += 1
        if n % 10 == 0:
            w.load(vec[:])
        m.volume = volume.value
        w.t += sp.n / SR
        sp.write(m.block(sp.n))
        n += 1
    sp.close()
