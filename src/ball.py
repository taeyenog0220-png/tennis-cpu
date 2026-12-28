"""Tennis ball physics: aerodynamic drag + Magnus lift, court bounce, racket impulse, and the
inverse problem (which launch velocity lands where / which racket motion makes that launch)."""
import math
import numpy as np
from world import W

G = 9.81
R = 0.0335          # ball radius
M = 0.058           # ball mass
I = 0.55 * M * R * R  # hollow-ish sphere
AREA = math.pi * R * R
KD = .5 * 1.2041 * AREA                             # per W.kd: air of today and felt of this ball against a normal ball in normal air
M_RACKET = 0.26     # effective racket mass felt by the ball
HALF_L, HALF_W, SERVICE = 11.885, 4.115, 6.40
NET_C, NET_P, POST_X = 0.914, 1.07, 5.03


def net_height(x):
    return NET_C + (NET_P - NET_C) * min(1.0, abs(x) / POST_X)


_level = None
soaked = 0.                                        # kg of water the felt carries at the moment (kept by match.py)


def film(x, z):
    """0 = damp paint .. 1 = puddle; the very slab the renderer paints the water on, filled up to the level of now"""
    global _level
    damp, lvl = W.wet
    if damp < .02:
        return 0.
    if _level is None:
        import ctypes as C
        import engine
        _level = np.empty((741, 381), np.float32)
        engine.dll().level_map(*map(C.c_float, (-9.5, -18.5, .05)), 381, 741, _level.ctypes.data_as(C.c_void_p))
        _level = _level.tolist()
    i, j = int((x + 9.5) * 20 + .5), int((z + 18.5) * 20 + .5)
    if not (0 <= i < 381 and 0 <= j < 741):
        return 0.
    u = max(0., min(1., (lvl - _level[j][i]) / .035))
    return u * u * (3 - 2 * u) * damp


def accel(vx, vy, vz, wx, wy, wz, u=(0., 0., 0.)):
    """gravity, drag and Magnus lift in air that moves with u; coefficients measured on tennis balls by Stepanek (1988): both depend on spin / speed"""
    vx, vy, vz = vx - u[0], vy - u[1], vz - u[2]
    s = math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-9
    w = math.sqrt(wx * wx + wy * wy + wz * wz) + 1e-9
    q = s / (w * R)
    cd = .508 + (22.503 + 4.196 * min(q, 1e3) ** 2.5) ** -.4
    cl = 1 / (2.022 + .981 * q)
    m = KD * W.kd / (W.m + soaked)
    d = -m * cd * s
    k = m * cl * s / w            # lift acts along omega x v
    lx, ly, lz = wy * vz - wz * vy, wz * vx - wx * vz, wx * vy - wy * vx
    return d * vx + k * lx, d * vy + k * ly - G, d * vz + k * lz


def restitution(vy, wet=0.):
    """the faster the ball lands the more it buckles and the less comes back (dropped from 2.54 m it must come back to 1.35 .. 1.47 m, air drag included: laws.py); pushing water aside costs more"""
    return W.ground_e(vy, wet)


def ground_bounce(v, w, x=None, z=None):
    """Impulse with Coulomb friction: slides, or grips and rolls out. The film of water under the ball lowers friction and rebound."""
    vx, vy, vz = v
    wx, wy, wz = w
    f = 0. if x is None else film(x, z)
    jn = -(1 + (restitution(vy, f) if vy < -0.6 else 0.0)) * vy   # per unit mass
    # contact point velocity:  v + w x (0,-R,0) = (vx + wz*R, ., vz - wx*R)
    sx, sz = vx + wz * R, vz - wx * R
    s = math.hypot(sx, sz) + 1e-9
    k = 1.0 / (1.0 + M * R * R / I)
    jt = min(W.ground_mu(f) * jn, k * s)
    jx, jz = -jt * sx / s, -jt * sz / s
    c = M * R / I
    return (vx + jx, vy + jn, vz + jz), (wx - c * jz, wy * 0.9, wz + c * jx)


def predict(p, v, w, tmax=3.0, dt=0.01, bounces=2):
    """Forward simulation used by the players to 'read' the ball: they feel the steady wind, gusts surprise them. -> list of (t,pos,vel,nb)."""
    x, y, z = p
    vx, vy, vz = v
    wx, wy, wz = w
    out = [(0.0, (x, y, z), (vx, vy, vz), 0)]
    t = 0.0
    nb = 0
    while t < tmax:
        ax, ay, az = accel(vx, vy, vz, wx, wy, wz, W.mean(y))
        x += vx * dt + .5 * ax * dt * dt
        y += vy * dt + .5 * ay * dt * dt
        z += vz * dt + .5 * az * dt * dt
        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        t += dt
        if y < R and vy < 0:
            (vx, vy, vz), (wx, wy, wz) = ground_bounce((vx, vy, vz), (wx, wy, wz), x, z)
            y = R + (R - y) * .74
            nb += 1
            out.append((t, (x, y, z), (vx, vy, vz), nb))
            if nb >= bounces:
                break
            continue
        out.append((t, (x, y, z), (vx, vy, vz), nb))
    return out


def landing(p, v, w, dt=0.012):
    """First landing point and net-plane height."""
    x, y, z = p
    vx, vy, vz = v
    ny = None
    for _ in range(400):
        ax, ay, az = accel(vx, vy, vz, *w, W.mean(y))
        x1 = x + vx * dt + .5 * ax * dt * dt
        y1 = y + vy * dt + .5 * ay * dt * dt
        z1 = z + vz * dt + .5 * az * dt * dt
        if (z < 0) != (z1 < 0) and ny is None:
            a = z / (z - z1)
            ny = (x + (x1 - x) * a, y + (y1 - y) * a)
        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        if y1 < R:
            a = (y - R) / (y - y1)
            return x + (x1 - x) * a, z + (z1 - z) * a, ny
        x, y, z = x1, y1, z1
    return x, z, ny


def solve_shot(p, target, speed, topspin, sidespin=0.0, clear=0.18):
    """Shooting method: launch velocity (and spin) from p that lands on target=(x,z)."""
    for _ in range(14):
        dx, dz = target[0] - p[0], target[1] - p[2]
        d = math.hypot(dx, dz)
        T = d / (speed * 0.86)
        vy = (R - p[1]) / T + .5 * G * T + topspin * 0.004
        vh = speed
        ang = math.atan2(dx, dz)
        for _ in range(9):
            ux, uz = math.sin(ang), math.cos(ang)
            w = (topspin * uz, sidespin, -topspin * ux)
            v = (vh * ux, vy, vh * uz)
            lx, lz, ny = landing(p, v, w)
            ex, ez = lx - p[0], lz - p[2]
            err = math.hypot(ex, ez) - d
            da = math.atan2(ex, ez) - math.atan2(dx, dz)
            da = (da + math.pi) % (2 * math.pi) - math.pi
            ang -= da
            vy -= err * (0.10 * speed / 9.0 + .12) * 9.0 / max(d, 4)
            if abs(err) < .03 and abs(da) < .003:
                break
        if ny is None or ny[1] > net_height(ny[0]) + R + clear:
            break
        speed *= 0.94
    return np.array(v), np.array(w), speed


def racket_for(v_in, w_in, v_out, w_out):
    """Racket face normal + face velocity that turns (v_in,w_in) into (v_out,w_out)."""
    dv = v_out - v_in
    J = np.linalg.norm(dv)
    # spin change: dW = (M/I) * r_c x dv, r_c = -R n  -> tangential part of dv
    dw = w_out - w_in
    d = dv / J
    dw = dw - d * (dw @ d)
    jt = np.linalg.norm(dw) * I / (M * R)
    s = min(.6, jt / J)
    ax = dw / (np.linalg.norm(dw) + 1e-9)
    c = math.sqrt(1 - s * s)
    # n x-rotated from d about ax ; sign chosen so that (-R n) x dv is along +dw
    n = d * c + np.cross(ax, d) * s
    if np.cross(-n, dv) @ dw < 0:
        n = d * c - np.cross(ax, d) * s
    e = W.e_racket
    k = (1 + e) / (1 + M / M_RACKET)
    # ball normal change = k*(u_n - v_in_n)
    un = (dv @ n) / k + v_in @ n
    # sticking contact: surface speed of ball equals racket tangential speed after impact
    surf = v_out + np.cross(w_out, -R * n)
    ut = surf - n * (surf @ n)
    return n, n * un + ut


def racket_hit(v, w, n, u, off=(0., 0.), axis=None):
    """Ball leaves string bed. n = face normal (towards outgoing side), u = face velocity.
    off = distance of the impact from the centre along the racket and across it: there the frame gives way (less racket mass behind the
    ball) and twists in the hand, which turns the face; axis = direction of the handle."""
    m = 1 / (1 / M_RACKET + off[0] ** 2 / .030 + off[1] ** 2 / .0016)
    rel = v - u
    if axis is not None:
        J = M * 1.5 * abs(rel @ n)
        a = max(-.05, min(.05, .18 * J * off[1] / .0016 * .0025))      # the grip holds back most of it during the 5 ms of contact
        n = n * math.cos(a) + np.cross(axis, n) * math.sin(a)
    rn = rel @ n
    k = (1 + W.e_racket) / (1 + M / m)
    jn = -k * rn
    s = rel - n * rn + np.cross(w, -R * n)
    sl = np.linalg.norm(s) + 1e-9
    jt = min(1.1 * jn, sl / (1 + M * R * R / I))
    dv = n * jn - s / sl * jt
    return v + dv, w + (M / I) * np.cross(-R * n, dv), dv * M
