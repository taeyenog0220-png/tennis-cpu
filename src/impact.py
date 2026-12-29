"""High-speed soft-body simulation of the ball: a pressurised elastic shell (2562 point masses) hitting
either a tensioned string bed (all 16 x 19 strings, 4 nodes between crossings) or the court."""
import math
import numpy as np
import ball as B
from body import RX, RY, nz
from player import HEAD_C


def icosphere(n=4):
    p = (1 + 5 ** .5) / 2
    v = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2),
         (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v, f = nz(np.array(v, float)), np.array(f)
    for _ in range(n):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        m = nz(v[u[:, 0]] + v[u[:, 1]])
        a, b, c = np.split(inv.reshape(-1) + len(v), 3)
        f = np.concatenate([np.stack([f[:, 0], a, c], 1), np.stack([f[:, 1], b, a], 1), np.stack([f[:, 2], c, b], 1), np.stack([a, b, c], 1)])
        v = np.concatenate([v, m])
    return v, f


def seam_mask(r):
    f = r[:, 0] ** 2 - r[:, 1] ** 2
    q = np.abs(f * 1.18 - r[:, 2])
    g = np.stack([2 * r[:, 0] * 1.18, -2 * r[:, 1] * 1.18, -np.ones(len(r))], 1)
    g -= r * (g * r).sum(1, keepdims=True)
    return q / (np.linalg.norm(g, axis=1) + .05)


class SoftBall:
    def __init__(s, pos, vel, w, R0=np.eye(3)):
        s.u, s.f = icosphere(4)
        s.x = (s.u @ np.asarray(R0).T) * B.R + pos
        s.v = np.asarray(vel, float) + np.cross(np.asarray(w, float), s.x - pos)
        n = len(s.u)
        s.m = B.M / n
        e = np.sort(np.concatenate([s.f[:, [0, 1]], s.f[:, [1, 2]], s.f[:, [2, 0]]]), 1)
        o = np.lexsort((e[:, 1], e[:, 0]))
        opp = np.concatenate([s.f[:, 2], s.f[:, 0], s.f[:, 1]])[o]
        e = e[o]
        bend = np.stack([opp[0::2], opp[1::2]], 1)
        e = e[0::2]
        s.e = np.concatenate([e, bend])
        s.L = np.linalg.norm(s.x[s.e[:, 0]] - s.x[s.e[:, 1]], axis=1)
        s.k = np.concatenate([np.full(len(e), 9500.), np.full(len(bend), 9000.)])
        s.V0 = s.vol()
        s.c = .60                                                 # rubber and felt soak up the short waves of the wall within half a millisecond
        s.p0 = 0.9e5
        s.u0 = s.u * B.R
        s.ks = 8.                                                 # 3 mm rubber wall: resists large shape change as a whole

    def vol(s):
        a, b, c = s.x[s.f[:, 0]], s.x[s.f[:, 1]], s.x[s.f[:, 2]]
        return (a * np.cross(b, c)).sum() / 6

    def force(s):
        i, j = s.e[:, 0], s.e[:, 1]
        d = s.x[j] - s.x[i]
        l = np.sqrt((d * d).sum(1))
        rv = ((s.v[j] - s.v[i]) * d).sum(1) / l
        t = ((l - s.L) * s.k + s.c * rv) / l
        F = np.zeros_like(s.x)
        a, b, c = s.x[s.f[:, 0]], s.x[s.f[:, 1]], s.x[s.f[:, 2]]
        nn = np.cross(b - a, c - a) / 6
        V = (a * np.cross(b, c)).sum() / 6
        P = (1.0e5 + s.p0) * (s.V0 / V) - (1.0e5 + s.p0)          # isothermal gas, rest state balanced by shell pre-stress
        nn = nn * P
        n = len(s.x)
        for ax in range(3):
            q = t * d[:, ax]
            F[:, ax] = (np.bincount(i, q, n) - np.bincount(j, q, n) + np.bincount(s.f[:, 0], nn[:, ax], n) + np.bincount(s.f[:, 1], nn[:, ax], n)
                        + np.bincount(s.f[:, 2], nn[:, ax], n))
        c = s.x.mean(0)                                           # elastic memory about the best-fitting rigid pose (momentum-free)
        U, _, Vt = np.linalg.svd((s.x - c).T @ s.u0)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        F += s.ks * (s.u0 @ R.T + c - s.x)
        return F


class StringBed:
    """strings in racket coordinates (x lateral, y axis, z normal)"""
    SUB = 4

    def __init__(s, tension=330.):
        xs = np.linspace(-1, 1, 16)
        s.xs = np.sign(xs) * np.abs(xs) ** 1.08 * .92 * RX
        ys = np.linspace(-1, 1, 19)
        s.ys = np.sign(ys) * np.abs(ys) ** 1.05 * .93 * RY
        # crossings form a grid; nodes outside the hoop are clamped on it
        X, Y = np.meshgrid(s.xs, s.ys, indexing='ij')
        s.inside = (X / RX) ** 2 + (Y / RY) ** 2 < .985
        s.X, s.Y = X, Y
        s.z = np.zeros_like(X)
        s.dx, s.dy = np.zeros_like(X), np.zeros_like(X)            # in-plane string movement (gives the snap-back)
        s.vz, s.vx, s.vy = np.zeros_like(X), np.zeros_like(X), np.zeros_like(X)
        s.T = tension
        s.m = .016 / s.inside.sum()

    def step(s, dt, fz, fx, fy):
        gx, gy = np.diff(s.xs)[:, None], np.diff(s.ys)[None]
        for q, v, f, k in ((s.z, s.vz, fz, 1.), (s.dx, s.vx, fx, 1.6), (s.dy, s.vy, fy, 1.6)):
            a = np.zeros_like(q)
            t = s.T * k * (q[1:] - q[:-1]) / gx
            a[:-1] += t
            a[1:] -= t
            t = s.T * k * (q[:, 1:] - q[:, :-1]) / gy
            a[:, :-1] += t
            a[:, 1:] -= t
            v += dt * ((a + f) / s.m - 60. * v)
            v *= s.inside
            q += dt * v

    def lines(s, z=None, dx=None, dy=None):
        """polyline segments (a,b) of all strings in racket coords"""
        z, dx, dy = (s.z, s.dx, s.dy) if z is None else (z, dx, dy)
        P = np.stack([s.X + dx, s.Y + dy + HEAD_C, z], -1)
        A, Bb = [], []
        for i in range(16):
            j = np.nonzero(s.inside[i])[0]
            e = np.sqrt(max(1 - (s.xs[i] / RX) ** 2, 0)) * RY
            q = np.concatenate([[[s.xs[i], HEAD_C - e, 0]], P[i, j], [[s.xs[i], HEAD_C + e, 0]]])
            A.append(q[:-1]), Bb.append(q[1:])
        for j in range(19):
            i = np.nonzero(s.inside[:, j])[0]
            e = np.sqrt(max(1 - (s.ys[j] / RY) ** 2, 0)) * RX
            q = np.concatenate([[[-e, HEAD_C + s.ys[j], 0]], P[i, j], [[e, HEAD_C + s.ys[j], 0]]])
            q[:, 2] += .0011
            A.append(q[:-1]), Bb.append(q[1:])
        return np.concatenate(A), np.concatenate(Bb)


class Drops:
    """water beads: stuck to a surface until the acceleration tears them off, then ballistic"""
    def __init__(s, n, rng, lo=.00018, hi=.0011):
        s.r = lo * (hi / lo) ** (rng.random(n) ** 1.7)
        s.free = np.zeros(n, bool)
        s.x, s.v = np.zeros((n, 3)), np.zeros((n, 3))


def racket_impact(vin, win, off, R0, u=np.zeros(3), t_pre=.004, t_end=.014, dt=6e-6, every=16, seed=1):
    """all vectors in racket coordinates, ball comes from +z side (vin_z < 0) relative to the racket (velocity u removed).
    returns recorded frames of ball vertices, string displacement, droplets"""
    rng = np.random.default_rng(seed)
    vin = np.asarray(vin, float)
    p0 = np.array([off[0], HEAD_C + off[1], B.R + .0012]) - vin * t_pre
    b = SoftBall(p0, vin, win, R0)
    bed = StringBed()
    fr = np.linalg.inv(np.asarray(R0))
    nd = 2600
    d = Drops(nd, rng, .00025, .0015)
    host = rng.integers(0, len(b.x), nd)                          # beads sitting in the felt
    ns = 1500
    ds = Drops(ns, rng, .00025, .0011)                            # beads on the strings
    q = np.argwhere(bed.inside)
    sh = q[rng.integers(0, len(q), ns)]
    jit = rng.normal(0, .003, (ns, 2)) * (rng.random((ns, 1)) < .5)[:, ::-1]
    out = []
    lastv = b.v.copy()
    lvz = bed.vz.copy()
    N = int((t_pre + t_end) / dt)
    for it in range(N):
        F = b.force()
        # contact with the membrane interpolated between string crossings
        near = np.nonzero(b.x[:, 2] < .02)[0]
        fz, fx, fy = np.zeros_like(bed.z), np.zeros_like(bed.z), np.zeros_like(bed.z)
        if len(near):
            x = b.x[near]
            gx, gy = x[:, 0] - bed.dx.mean() * 0, x[:, 1] - HEAD_C
            i = np.clip(np.searchsorted(bed.xs, gx) - 1, 0, 14)
            j = np.clip(np.searchsorted(bed.ys, gy) - 1, 0, 17)
            a = np.clip((gx - bed.xs[i]) / (bed.xs[i + 1] - bed.xs[i]), 0, 1)
            c = np.clip((gy - bed.ys[j]) / (bed.ys[j + 1] - bed.ys[j]), 0, 1)
            W = np.stack([(1 - a) * (1 - c), a * (1 - c), (1 - a) * c, a * c], 1)
            I = np.stack([i, i + 1, i, i + 1], 1)
            J = np.stack([j, j, j + 1, j + 1], 1)
            zz = (W * bed.z[I, J]).sum(1)
            vz = (W * bed.vz[I, J]).sum(1)
            pen = zz + .0008 - x[:, 2]
            m = pen > 0
            if m.any():
                k = near[m]
                fn = np.maximum(pen[m] * 9000. - .10 * (b.v[k, 2] - vz[m]), 0)
                vt = b.v[k, :2] - np.stack([(W * bed.vx[I, J]).sum(1), (W * bed.vy[I, J]).sum(1)], 1)[m]
                l = np.linalg.norm(vt, axis=1, keepdims=True) + 1e-9
                ft = -vt / l * np.minimum(.5 * fn[:, None], .30 * l * .25)
                F[k, 2] += fn
                F[k, :2] += ft
                np.add.at(fz, (I[m], J[m]), -(W[m] * fn[:, None]))
                np.add.at(fx, (I[m], J[m]), -(W[m] * ft[:, :1]))
                np.add.at(fy, (I[m], J[m]), -(W[m] * ft[:, 1:]))
        b.v += dt * F / b.m
        b.x += dt * b.v
        bed.step(dt, fz, fx, fy)
        if it % every == 0:
            H = every * dt
            nv = b.v
            # tear-off test: bead leaves when its host accelerates away harder than surface tension can hold
            acc = np.linalg.norm(nv - lastv, axis=1) / H
            lastv = nv.copy()
            hold = 500. * (.0006 / d.r) ** 1.5
            go = ~d.free & (acc[host] > hold * (1 + 4 * ((host * 7919) % 97) / 97.))
            d.v[go] = nv[host[go]] + rng.normal(0, 1.0, (go.sum(), 3)) * (.6 + .05 * np.abs(vin[2]))
            nrm = nz(b.x[host] - b.x.mean(0))
            d.v[go] += nrm[go] * rng.uniform(.5, 5.5, (go.sum(), 1))
            d.x[~d.free] = (b.x[host] + nrm * (d.r[:, None] + .0006))[~d.free]
            d.free |= go
            d.x[d.free] += d.v[d.free] * H
            d.v[d.free] *= 1 - H * 2.
            bz, bv = bed.z[sh[:, 0], sh[:, 1]], bed.vz[sh[:, 0], sh[:, 1]]
            av = np.abs(bv - lvz[sh[:, 0], sh[:, 1]]) / H
            lvz = bed.vz.copy()
            go = ~ds.free & (av > 2500. * (.0005 / ds.r) ** 1.2)
            ds.v[go] = np.stack([rng.normal(0, 1.2, go.sum()), rng.normal(0, 1.2, go.sum()), bv[go] * rng.uniform(.3, 1.1, go.sum())], 1)
            st = ~ds.free
            ds.x[st] = np.stack([bed.xs[sh[:, 0]] + bed.dx[sh[:, 0], sh[:, 1]] + jit[:, 0], HEAD_C + bed.ys[sh[:, 1]] + bed.dy[sh[:, 0], sh[:, 1]] + jit[:, 1], bz - ds.r - .0005], 1)[st]
            ds.free |= go
            ds.x[ds.free] += ds.v[ds.free] * H
            out.append((it * dt - t_pre, b.x.astype(np.float32), bed.z.copy(), bed.dx.copy(), bed.dy.copy(), np.concatenate([d.x, ds.x]).astype(np.float32)))
    return dict(t=np.array([o[0] for o in out]), ball=np.array([o[1] for o in out]), z=np.array([o[2] for o in out]), dx=np.array([o[3] for o in out]),
                dy=np.array([o[4] for o in out]), drops=np.array([o[5] for o in out]), dr=np.concatenate([d.r, ds.r]), vout=b.v.mean(0))


def ground_impact(pos, vin, win, R0, t_pre=.010, t_end=.060, dt=7e-6, every=28, seed=2):
    """ball meets the wet court. The film squeezed out of the growing contact patch is thrown out as droplets."""
    rng = np.random.default_rng(seed)
    vin = np.asarray(vin, float)
    p0 = np.array([pos[0], B.R + .0003, pos[2]]) - vin * t_pre
    b = SoftBall(p0, vin, win, R0)
    nd = 5200
    r = .00016 * (.0016 / .00016) ** (rng.random(nd) ** 2.1)
    x, v = np.zeros((nd, 3)), np.zeros((nd, 3))
    born = np.zeros(nd, bool)
    nn = 0
    nb = 1500                                                    # beads carried by the felt, shed by the shock
    host = rng.integers(0, len(b.x), nb)
    fd = Drops(nb, rng, .00016, .0008)
    lastv = b.v.copy()
    out, rip = [], []
    rad0 = 0.
    N = int((t_pre + t_end) / dt)
    active = True
    for it in range(N):
        F = b.force() if active or it % 1 == 0 else 0
        k = np.nonzero(b.x[:, 1] < 0)[0]
        if len(k):
            fn = np.maximum(-b.x[k, 1] * 14000. - .10 * b.v[k, 1], 0)
            vt = b.v[k][:, [0, 2]]
            l = np.linalg.norm(vt, axis=1, keepdims=True) + 1e-9
            ft = -vt / l * np.minimum(.46 * fn[:, None], .08 * l)
            F[k, 1] += fn
            F[k, 0] += ft[:, 0]
            F[k, 2] += ft[:, 1]
        b.v += dt * F / b.m
        b.v[:, 1] -= 9.81 * dt
        b.x += dt * b.v
        if it % every == 0:
            H = every * dt
            c = b.x.mean(0)
            k = np.nonzero(b.x[:, 1] < .0007)[0]
            if len(k):
                pc = b.x[k].mean(0)
                rad = np.sqrt(((b.x[k] - pc)[:, [0, 2]] ** 2).sum(1)).max() + .003
                gr = max(0., (rad - rad0) / H)
                rad0 = max(rad0, rad)
                cv = b.v.mean(0)
                # squeezed volume ~ patch growth ; ejection speed follows the edge speed of the patch
                n = int(min(nd - nn, 40 + gr * 34 + 160 * (abs(cv[1]) > 1.5)))
                if n > 0:
                    a = rng.uniform(0, 2 * np.pi, n)
                    e = np.radians(rng.normal(38, 13, n).clip(6, 80))
                    sp = (1.2 + .26 * min(gr, 25.) + .16 * abs(cv[1])) * rng.lognormal(-.10, .45, n)
                    q = slice(nn, nn + n)
                    d = np.stack([np.cos(a) * np.cos(e), np.sin(e), np.sin(a) * np.cos(e)], 1)
                    x[q] = pc * [1, 0, 1] + d * [1, 0, 1] * (rad / np.cos(e)[:, None]) + [0, .0008, 0]
                    v[q] = d * sp[:, None] * (.0006 / (r[q] + .0003))[:, None] ** .25 + cv * [1, 0, 1] * rng.uniform(.10, .5, (n, 1))
                    born[q] = True
                    nn += n
                    rip.append((it * dt - t_pre, pc[0], pc[2], rad, 1.))
            acc = np.linalg.norm(b.v - lastv, axis=1) / H
            lastv = b.v.copy()
            nrm = nz(b.x[host] - c)
            go = ~fd.free & (acc[host] > 700. * (.0005 / fd.r) ** 1.5 * (1 + 3 * ((host * 7919) % 97) / 97.))
            fd.v[go] = b.v[host[go]] * .7 + rng.normal(0, .5, (go.sum(), 3)) + nrm[go] * rng.uniform(.2, 2.2, (go.sum(), 1))
            fd.x[~fd.free] = (b.x[host] + nrm * (fd.r[:, None] + .0006))[~fd.free]
            fd.free |= go
            for X, Vv, rr, m in ((x, v, r, born), (fd.x, fd.v, fd.r, fd.free)):
                s = np.linalg.norm(Vv, axis=1, keepdims=True)
                Vv[m] += (H * (np.array([0, -9.81, 0]) - .5 * 1.2 * .6 * s * Vv / (1000 * 4 / 3 * rr[:, None])))[m]
                X[m] += Vv[m] * H
                dead = m & (X[:, 1] < rr) & (Vv[:, 1] < 0)
                if dead.any():
                    for g in np.nonzero(dead)[0][:12]:
                        rip.append((it * dt - t_pre, X[g, 0], X[g, 2], .002, rr[g] / .0012 * .5))
                    X[dead, 1] = -1
                    Vv[dead] = 0
            pd = np.concatenate([np.where(born[:, None], x, -1.), fd.x])
            out.append((it * dt - t_pre, b.x.astype(np.float32), pd.astype(np.float32)))
    return dict(t=np.array([o[0] for o in out]), ball=np.array([o[1] for o in out]), drops=np.array([o[2] for o in out]), dr=np.concatenate([r, fd.r]),
                rip=np.array(rip), vout=b.v.mean(0))


if __name__ == '__main__':
    import time
    t = time.time()
    r = racket_impact((3., 2., -38.), (60, 0, 0), (.01, .02), np.eye(3))
    c = r['ball'].mean(1)
    z = r['ball'][..., 2]
    print('racket: out', r['vout'], 'min thickness', (z.max(1) - z.min(1)).min(), 'bed', r['z'].min(), 'contact', np.ptp(r['t'][r['z'].min((1, 2)) < -.001]), len(r['t']), round(time.time() - t, 1))
    t = time.time()
    r = ground_impact((0, 0, 0), (6, -8., 22.), (120, 0, -30), np.eye(3))
    y = r['ball'][..., 1]
    print('court: out', r['vout'], 'min thickness', (y.max(1) - y.min(1)).min(), 'drops', (r['drops'][-1][:, 1] > 0).sum(), len(r['t']), round(time.time() - t, 1), 'nan', np.isnan(y).any())
