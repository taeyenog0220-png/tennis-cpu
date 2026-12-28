"""The laws of the world. A few dials go in; everything the ball, the players, their clothes, the court, the light and the sound need comes out.
Nothing here knows about "a rainy scene" or "a sunset": precipitation is one number, and air temperature and humidity decide whether it falls as
rain or snow; the clock, the date and the latitude decide where the sun stands; water and snow on the court are balances of what falls,
evaporates, melts, freezes and drains."""
import math
import numpy as np

# name, unit, lowest, highest, step, start value
DIALS = [
    ('hour', 'h', 0., 24., .25, 10.5), ('day', '', 1., 365., 5., 150.), ('latitude', 'deg', -66., 66., 2., 40.), ('heading', 'deg', 0., 350., 10., 0.),
    ('cloud', '%', 0., 100., 5., 25.), ('precip', 'mm/h', 0., 60., 1., 0.), ('temp', 'C', -15., 48., 1., 22.), ('humidity', '%', 3., 100., 3., 50.),
    ('altitude', 'm', 0., 3600., 100., 50.), ('wind', 'm/s', 0., 25., .5, 2.), ('winddir', 'deg', 0., 350., 10., 60.), ('gust', '%', 0., 100., 5., 35.),
    ('dust', '%', 0., 100., 5., 0.), ('lamps', '', 0., 2., 1., 0.), ('ball', '', 0., 3., 1., 0.), ('racket', '', 0., 3., 1., 0.), ('tension', 'kg', 14., 32., 1., 24.),
    ('speed', 'x', 1., 600., 1., 20.), ('clock', 'x', 0., 600., 1., 1.),
]
NAMES = [d[0] for d in DIALS]
ND = len(DIALS)
LAMPS = ('AUTO', 'ON', 'OFF')
PRESETS = {
    'CLEAR NOON': dict(hour=12.5, day=172, cloud=25, precip=0, temp=25, humidity=45, wind=2, dust=0, latitude=40, altitude=50),
    'SUNRISE': dict(hour=6.4, day=100, cloud=35, precip=0, temp=12, humidity=92, wind=1, dust=0, latitude=40, altitude=50),
    'SUNSET': dict(hour=17.1, day=275, cloud=30, precip=0, temp=18, humidity=80, wind=2, dust=5, latitude=40, altitude=50),
    'NIGHT': dict(hour=21.5, day=200, cloud=20, precip=0, temp=20, humidity=60, wind=1.5, dust=0, latitude=40, altitude=50),
    'RAIN': dict(hour=14., day=120, cloud=100, precip=12, temp=13, humidity=96, wind=5, dust=0, latitude=40, altitude=50),
    'STORM': dict(hour=16., day=230, cloud=100, precip=45, temp=19, humidity=98, wind=14, gust=80, dust=0, latitude=40, altitude=50),
    'SNOW': dict(hour=11., day=20, cloud=100, precip=2.5, temp=-4, humidity=92, wind=3, dust=0, latitude=46, altitude=300),
    'DESERT': dict(hour=14., day=190, cloud=0, precip=0, temp=43, humidity=8, wind=7, dust=35, latitude=26, altitude=600),
}

# ball: internal overpressure when made (kPa at 20 C), mass, felt fuzz (drag), share of the rebound carried by the gas, shell stiffness for the sound
BALLS = [('PRESSURISED', 82., .0580, 1.00, .28, 1.00), ('PRESSURELESS', 0., .0585, 1.02, .0, 1.25), ('WORN', 45., .0565, .93, .28, .95), ('RUBBER', 0., .0600, .88, .0, 1.50)]
# racket: flexural stiffness relative to graphite, density relative, internal loss factor, share of the ball's energy the frame keeps
RACKETS = [('GRAPHITE', 1.00, 1.00, .0060, .00), ('ALUMINIUM', .62, 1.22, .0022, .03), ('WOOD', .30, 1.30, .0160, .08), ('STEEL', .85, 1.38, .0012, .02)]

SOLAR = np.array([1.05, 1.00, .92])                       # colour of sunlight above the air (relative), and optical depths of the air column at sea level
T_RAY = np.array([.064, .099, .215])                      # Rayleigh scattering at 620, 555, 460 nm
T_O3 = np.array([.024, .029, .004])                       # ozone
T0 = 273.15


def svp(t):
    """saturation vapour pressure over water, Pa"""
    return 610.94 * math.exp(17.625 * t / (t + 243.04))


class World:
    def __init__(s, **k):
        s.d = {n: v for n, _, _, _, _, v in DIALS}
        s.t = 0.
        s.water, s.snow, s.ice, s.ground = 0., 0., 0., None       # mm of water, mm water equivalent of snow, mm of ice, court temperature
        s.on = False
        r = np.random.default_rng(3)
        n = 14
        s.f = .035 * 1.55 ** np.arange(n)                          # Hz: eddies from half a minute down to a twentieth of a second
        s.ph = r.uniform(0, 2 * np.pi, (3, n))
        a = s.f ** .5 / (1 + 6 * s.f) ** (5 / 6)                   # von Karman: energy falls with f^-5/3 in the small eddies
        s.a = (a / math.sqrt((a * a).sum() / 2)).tolist()
        s.w = (2 * np.pi * s.f).tolist()
        s.ph = s.ph.tolist()
        s.set(**k)

    # ---------------------------------------------------------------- dials
    def set(s, **k):
        for n, v in k.items():
            s.d[n] = float(v)
        s.derive()
        if s.ground is None:
            s.ground = s.t_eq
        return s

    def vector(s):
        return [s.d[n] for n in NAMES] + [s.t, s.water, s.snow, s.ice, s.ground, float(s.on)]

    def load(s, v):
        s.d.update(zip(NAMES, map(float, v[:ND])))
        s.t, s.water, s.snow, s.ice, s.ground = map(float, v[ND:ND + 5])
        s.on = v[ND + 5] > .5
        s.derive()
        return s

    # ---------------------------------------------------------------- what follows from the dials
    def derive(s):
        d = s.d
        T, rh = d['temp'], d['humidity'] / 100
        s.T = T + T0
        s.p = 101325. * (1 - 2.25577e-5 * d['altitude']) ** 5.25588
        s.e = min(rh * svp(T), .9 * s.p)
        s.rho = (s.p - s.e) / (287.05 * s.T) + s.e / (461.5 * s.T)          # damp air is lighter than dry air, warm and high air is thinner
        s.c = 331.3 * math.sqrt(s.T / T0) * (1 + .16 * s.e / s.p)           # speed of sound
        s.twet = T * math.atan(.151977 * (rh * 100 + 8.313659) ** .5) + math.atan(T + rh * 100) - math.atan(rh * 100 - 1.676331) + .00391838 * (rh * 100) ** 1.5 * math.atan(.023101 * rh * 100) - 4.686035
        # below about 1.2 degrees of wet-bulb temperature flakes reach the ground before they melt
        s.solid = 1 / (1 + math.exp(min(50, (s.twet - 1.2) * 3.2)))
        s.cover = max(d['cloud'] / 100, min(1., d['precip'] / 2. + (.75 if d['precip'] > 0 else 0)))           # what falls needs a cloud
        s.rain, s.snowfall = d['precip'] * (1 - s.solid), d['precip'] * s.solid
        s.cloud_tau = 3. + 14. * s.cover + 1.1 * d['precip'] ** .8
        # sun
        lat, dec = math.radians(d['latitude']), math.radians(23.44) * math.sin(2 * math.pi * (d['day'] - 80.5) / 365.24)
        ha = math.radians(15 * (d['hour'] - 12))
        up = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha)
        east, north = -math.cos(dec) * math.sin(ha), math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(ha)
        h = math.radians(d['heading'])                                       # compass direction in which the TV camera looks (+z); its right hand is -x
        s.sun = np.array([-(east * math.cos(h) - north * math.sin(h)), up, north * math.cos(h) + east * math.sin(h)])
        s.elev = math.degrees(math.asin(max(-1, min(1, up))))
        # haze: damp air swells the particles, wind lifts dust from dry ground
        lift = max(0., d['wind'] - 4) * .012 * (1 - rh) ** 2 * (1 if d['precip'] == 0 else 0)
        s.aer = .075 + .12 * rh ** 4 + .9 * d['dust'] / 100 * (1 + 4 * lift) + (.6 * lift if d['dust'] > 0 else 0)
        dusty = min(1., (d['dust'] / 100) * 1.5)
        s.aer_col = np.array([.86, 1.0, 1.27]) * (1 - dusty) + np.array([.95, 1.0, 1.05]) * dusty
        s.aer_alb = np.array([.96, .95, .94]) * (1 - dusty) + np.array([.97, .88, .72]) * dusty
        s.air = s.p / 101325
        am = 1 / (max(up, 0) + .50572 * (6.07995 + max(s.elev, -1.)) ** -1.6364) if s.elev > -1 else 40.
        s.beam = SOLAR * np.exp(-am * (T_RAY * s.air + T_O3 + s.aer * s.aer_col)) * max(0., min(1., (s.elev + .8) / 1.1))
        s.gap = (1 - s.cover) ** .8 if s.cover < 1 else 0.                    # share of the time the sun shines through the gaps
        # visibility: molecules, haze, rain and flakes in the way (per metre)
        # the sun stirs the haze up to a kilometre and more; in the cool of morning and evening it stays in the lowest few hundred metres
        s.mixing = 220. + 1200. * min(1., max(0., (s.elev - 4) / 40.)) + 60. * d['wind']
        calm = math.exp(-d['wind'] / 5.) * (d['precip'] == 0)
        s.mist = 4.5e-3 * max(0., (rh - .70) / .30) ** 2 * calm * max(.08, min(1., (30 - s.elev) / 24.))      # damp, calm, cool air close to the ground: droplets
        s.fog = 1.2e-5 + s.aer / s.mixing + s.mist + 2.2e-4 * s.rain ** .63 + 3.2e-3 * s.snowfall ** .75
        s.lux = 110000 * max(0., float(s.beam[1]) * s.gap * max(up, 0)) + 16000 * max(0., min(1., (s.elev + 6) / 30)) ** 1.3 * (1 - .55 * s.cover) * math.exp(-.012 * d['precip'])
        m = int(d['lamps'] + .5)
        s.on = m == 1 or (m == 0 and (s.lux < 9000 or (s.on and s.lux < 12000)))           # like a twilight switch: it does not flicker around the limit
        # wind: blowing towards winddir, seen from the court
        a = math.radians(d['winddir'])
        s.dir = (math.sin(a), math.cos(a))
        s.sig = d['wind'] * (.08 + .32 * d['gust'] / 100)
        s.shelter = .62                                                     # stands and screens take speed out of the lowest metres
        s.prof = [(q * s.dir[0], 0., q * s.dir[1]) for q in (d['wind'] * (max(y / 5, .05) / 10.) ** .16 * (s.shelter + (1 - s.shelter) * min(1., max(0., (y / 5 - 2.) / 6.))) for y in range(101))]
        # court: heated by sun, cooled by sky and evaporation
        s.t_eq = T + 24 * float(s.beam[1]) * s.gap * max(up, 0) * (1 - .55 * min(1, s.snow / 3)) - 3.5 * (1 - s.cover) * (1 if s.elev < 0 else .2)
        s.ball()
        s.strings()

    @property
    def year(s):
        """where the trees are in their year: 0 budding, 1 deep green, 2 autumn colours, 3 bare. In the tropics they stay green"""
        q = (s.d['day'] + (182.6 if s.d['latitude'] < 0 else 0)) % 365.24
        y = float(np.interp(q, (0, 88, 105, 165, 262, 300, 330, 366), (3.3, 3.3, 3.75, 4.9, 5.35, 6., 6.9, 7.3))) % 4
        return 1. if abs(s.d['latitude']) < 27 else y

    # ---------------------------------------------------------------- water, snow and ice on the court
    def step(s, dt):
        """dt seconds of play; the weather clock may run faster (dial 'speed')"""
        s.t += dt
        h = dt * s.d['speed'] / 3600.                                       # hours
        q = s.d['hour'] + dt * s.d['clock'] / 3600.
        s.d['hour'], s.d['day'] = q % 24., (s.d['day'] - 1 + (q >= 24.)) % 365 + 1
        if h <= 0:
            return
        s.ground += (s.t_eq - s.ground) * (1 - math.exp(-h * 2.2))
        tg = s.ground
        u = max(.3, s.d['wind'] * s.shelter)
        dry = max(0., svp(tg) - s.e)
        ev = (.18 + .13 * u) * dry / 1000. * (1.6 if tg > s.d['temp'] else 1)   # Dalton: mm per hour
        s.water += s.rain * h
        s.snow += s.snowfall * h
        melt = min(s.snow, max(0., .35 * (tg + .3) + .012 * s.rain * max(s.d['temp'], 0)) * h) if tg > -.3 else 0.
        s.snow -= melt
        s.water += melt
        if tg < -.2:
            f = min(s.water, -.45 * tg * h)
            s.water -= f
            s.ice += f
        else:
            f = min(s.ice, .5 * (tg + .2) * h)
            s.ice -= f
            s.water += f
        s.water -= min(s.water, ev * h)
        s.snow -= min(s.snow, .25 * ev * h)
        s.water -= max(0., s.water - .25) * (1 - math.exp(-h * 3.5))          # the slab slopes one centimetre per metre; hollows keep the rest
        s.water, s.snow, s.ice = max(0., s.water), min(max(0., s.snow), 3.5), max(0., s.ice)

    @property
    def wet(s):
        """(how damp the paint is 0..1, level up to which the hollows are filled)"""
        w = s.water + .4 * s.ice
        return 1 - math.exp(-w / .035), .22 + .33 * (1 - math.exp(-w / .75))

    @property
    def snow_mm(s):
        return s.snow * (12. if s.d['temp'] < -1 else 7.)                     # fresh snow is ten times lighter than water

    def balance(s, hours=1.5):
        """where the court ends up if this weather lasts (used when a preset is chosen)"""
        q, c, s.d['speed'], s.d['clock'] = s.d['speed'], s.d['clock'], 3600., 0.
        s.ground = s.t_eq
        t = s.t
        for _ in range(int(hours * 40)):
            s.step(.025)
        s.d['speed'], s.d['clock'], s.t = q, c, t
        s.derive()
        return s

    # ---------------------------------------------------------------- wind
    def mean(s, y):
        """mean wind at height y (power law over open ground, sheltered low down)"""
        return s.prof[max(0, min(100, int(y * 5)))]

    def blow(s, x, y, z, t):
        """wind at a place and time: the mean plus eddies that drift along with it (Taylor's frozen turbulence)"""
        ux, _, uz = s.mean(y)
        if s.sig <= 0:
            return ux, 0., uz
        t = t - (x * s.dir[0] + z * s.dir[1]) / max(1., s.d['wind'])
        g = [0., 0., 0.]
        for i in range(14):
            a, w = s.a[i], s.w[i] * t
            g[0] += a * math.sin(w + s.ph[0][i])
            g[1] += a * math.sin(w + s.ph[1][i])
            g[2] += a * math.sin(w + s.ph[2][i])
        q = s.sig * (s.shelter + (1 - s.shelter) * min(1., y / 8.))
        a, b, c = q * g[0], .72 * q * g[1], .45 * q * g[2] * min(1., y / 3.)
        return ux + a * s.dir[0] - b * s.dir[1], c, uz + a * s.dir[1] + b * s.dir[0]

    # ---------------------------------------------------------------- ball, court and shoes
    def ball(s):
        n, over, s.m, s.fuzz, gas, s.shell = BALLS[int(s.d['ball'] + .5)]
        s.gauge = (101.325 + over) * s.T / 293.15 - s.p / 1000.                 # sealed gas: warmth and thin air outside pump the ball up
        warm = lambda T: math.sqrt(max(T - 236., 1.) / (T - 176.))               # rubber and gas lose less when warm (Allen & Allen 2022)
        s.lively = warm(s.T) / warm(293.15) * (1 + (gas * .42 * max(-.6, min(.6, (s.gauge - 82.) / 82.)) if gas else -.02))
        s.kd = s.rho * s.fuzz / 1.2041

    def ground_e(s, vy, film=0.):
        """rebound speed / landing speed"""
        e = max(.42, .838 - .0107 * abs(vy)) * s.lively * (1 - .10 * film)
        d = s.snow_mm
        return max(.03, e * math.exp(-d / 9.))                                   # loose snow swallows the bounce

    def ground_mu(s, film=0.):
        w = s.wet[0]
        m = .64 - .12 * w                                                         # sand in the paint; damp; water between felt and paint
        m += (.30 - m) * film * w
        i = min(1., s.ice / .3)
        m += (.10 - m) * i
        return m + (.42 - m) * min(1., s.snow_mm / 15.) - (.05 * min(1., s.d['dust'] / 60.) if w < .1 else 0)

    def shoe_mu(s, film=0.):
        w = s.wet[0]
        m = .98 - .10 * w - .24 * w * film
        m += (.16 - m) * min(1., s.ice / .3)
        m += (.38 - m) * min(1., s.snow_mm / 12.)
        return m - (.12 * min(1., s.d['dust'] / 60.) if w < .1 else 0)

    def strings(s):
        n, k, r, s.loss, keep = RACKETS[int(s.d['racket'] + .5)]
        s.f_frame = 158. * math.sqrt(k / r)                                       # first bending of the frame, Hz
        s.f_bed = 560. * math.sqrt(s.d['tension'] / 24.)                          # string bed: a membrane under tension
        s.e_racket = .78 * (1 + .30 * (s.lively - 1)) * (1 - .0045 * (s.d['tension'] - 24)) * (1 - keep)

    # ---------------------------------------------------------------- light
    UNIT = 12.                                                  # radiometric unit of the pictures: what the sun above the air delivers

    @property
    def drift(s):
        """km that the clouds have moved"""
        return s.t * s.d['speed'] * .1 * s.d['wind'] / 1000. % 400.

    def atmos(s):
        """numbers for native/sky.h (struct Atmos)"""
        g = .16 + .62 * min(1., s.snow_mm / 25.)
        moon = 1.6e-4 * s.UNIT * (1 + 3 * s.cover)                    # stars, moon and the glow of the town, which clouds throw back
        return np.array([*s.sun, s.cover, *(SOLAR * s.UNIT), s.cloud_tau, *T_RAY, s.air, *T_O3, s.aer, *s.aer_col, s.drift, *s.aer_alb, g, *s.dir, moon, s.fog], np.float32)

    def sky(s, W=1024, H=256):
        """paints the sky map of the engine; -> beam and diffuse light on the ground, share of the sun that comes through the clouds"""
        import ctypes as C
        import engine
        o = np.zeros(7, np.float32)
        engine.dll().sky_make(s.atmos().ctypes.data_as(C.c_void_p), W, H, o.ctypes.data_as(C.c_void_p))
        return o[:3], o[3:6], float(o[6])

    # ---------------------------------------------------------------- body and cloth
    def sweat_evaporation(s, u):
        """g per m2 and second that wet skin gives to this air at relative speed u; cold air cools the skin, and cold skin gives off little"""
        ts = max(22., min(37., 34 + .33 * (s.d['temp'] - 28)))
        return 1.25e-4 * 1000 * (.35 + u) ** .6 * max(0., svp(ts) - s.e) / 5320. * .75

    # ---------------------------------------------------------------- sound
    def absorb(s, f):
        """air absorption in dB per metre (ISO 9613-1): dry air dulls high tones, warm damp air carries them"""
        f = np.asarray(f, float)
        pa, T = s.p / 101325., s.T
        h = 100 * s.e / s.p
        fo = pa * (24 + 4.04e4 * h * (.02 + h) / (.391 + h))
        fn = pa * (T / 293.15) ** -.5 * (9 + 280 * h * math.exp(-4.17 * ((T / 293.15) ** (-1 / 3) - 1)))
        return 8.686 * f * f * (1.84e-11 / pa * (T / 293.15) ** .5 + (T / 293.15) ** -2.5 * (.01275 * math.exp(-2239.1 / T) / (fo + f * f / fo) + .1068 * math.exp(-3352. / T) / (fn + f * f / fn)))


W = World()                                                 # the one world everybody shares


if __name__ == '__main__':
    for n, k in PRESETS.items():
        w = World(**k).balance()
        g = np.array([w.blow(0, 2, 0, t * .05) for t in range(4000)])
        print(f'{n:11s} sun {w.elev:5.1f} deg {np.round(w.sun, 2)} beam {np.round(w.beam, 2)} lux {w.lux:7.0f} lamps {"on " if w.on else "off"} air {w.rho:.3f} c {w.c:.0f} '
              f'rain {w.rain:4.1f} snow {w.snowfall:4.1f} | water {w.water:.2f} mm snow {w.snow_mm:4.1f} mm ice {w.ice:.2f} court {w.ground:.0f}C wet {w.wet[0]:.2f} {w.wet[1]:.2f} | '
              f'ball e {w.ground_e(-7.06):.3f} mu {w.ground_mu(.5):.2f} shoe {w.shoe_mu(.5):.2f} racket {w.e_racket:.2f} | wind {np.hypot(g[:, 0], g[:, 2]).mean():.1f} max {np.hypot(g[:, 0], g[:, 2]).max():.1f} | '
              f'sweat {w.sweat_evaporation(2) * 3600:.0f} g/m2h 4kHz {1000 * w.absorb(4000):.0f} dB/km sight {3.9 / w.fog / 1000:.1f} km')
