"""Joint and contact audit. python src/joints.py [first seed] [count] [baseline DLL]"""
import collections
import ctypes as C
import sys
import time
import numpy as np
import body as B
import engine
from match import Match, DT, W
from player import (PEL, HPL, HPR, NCK, SHL, SHR, ELL, WRL, KNL, ANL, TOL, GRP, TIP, SID, HDL)


def timing(states, baseline):
    """Paired, warmed calls on independent copies. Never feed benchmark results to Match."""
    old, new = C.CDLL(baseline), engine.dll()
    src = np.array(states)
    if old.b_size() != new.b_size() or old.b_size() != src.shape[1]:
        raise ValueError('incompatible Body layout')
    buf, dt = src.copy(), C.c_double(DT)
    ptr = [C.c_void_p(q.ctypes.data) for q in buf]
    times = np.empty((13, 2))
    for r in range(len(times)):
        for j in ((1, 0) if r%2 else (0, 1)):
            buf[:] = src
            step = (old, new)[j].b_step
            start = time.perf_counter_ns()
            for q in ptr:
                step(q, dt)
            times[r, j] = (time.perf_counter_ns()-start)/len(ptr)
    a, b = np.median(times[1:], axis=0)
    print(f'b_step {len(ptr)} states  {a:.1f} -> {b:.1f} ns  {100*(b/a-1):+.2f}%', flush=True)
    return a, b


def simulate(seed, states=None):
    W.__init__()
    m = Match(seed, record=False)
    rows, labels, low = [[], []], ['', ''], [False, False]
    falls, height = 0, 10.
    for step in range(round(400 / DT)):
        m.step()
        for i, p in enumerate(m.P):
            y = p.x[PEL, 1]
            if not np.isfinite(y):
                raise ValueError((seed, step, 'nonfinite pelvis'))
            falls += int(y < .55 and not low[i])
            low[i], height = y < .55, min(height, y)
            if (step + 1) % 10:
                continue
            if states is not None and (step+1) % 50 == 0:
                states.append(p.buf.copy())
            mode = p.mode
            if p.swing and mode in ('prep', 'swing', 'follow'):
                if mode != 'follow' or not labels[i]:
                    labels[i] = ('serve' if p.swing.get('serve') else 'slice' if (m.plans[i] or {}).get('kind') == 'slice'
                                 else 'forehand' if p.swing['side'] > 0 else 'backhand')
                mode = labels[i] + '/' + mode
            elif mode in ('idle', 'ready') and p.moving:
                mode = 'run'
            rows[i].append((mode, p.x.copy(), None if p.look is None else p.look.copy(), p.stance.copy()))
        if m.done:
            break
    if not m.done:
        raise RuntimeError(f'seed {seed} unfinished at {m.t:g}')
    pts = [(e['why'], e['rally']) for e in m.events if e['kind'] == 'point']
    return m.P, rows, pts, falls, height

# Athletic adult envelopes in degrees. Positive ankle = dorsiflexion, positive wrist deviation = radial.
LIMIT = {'knee': (0, 155), 'stance knee': (5, 155), 'plane pelvis': (-55, 55), 'plane foot': (-35, 35),
         'hip flex': (-35, 130), 'hip abduction': (-35, 60), 'ankle': (-55, 35),
         'elbow': (0, 155), 'elevation': (0, 180), 'humeral ER': (-90, 125),
         'wrist flex': (-80, 85), 'deviation': (-45, 25), 'neck': (-80, 80), 'trunk': (-60, 60),
         'elbow mm': (0, 10), 'wrist mm': (0, 10), 'forearm mm': (0, 10), 'hand mm': (0, 10)}
BONES = {'thigh': B.B_THL, 'shank': B.B_SHL, 'upper arm': B.B_UAL, 'forearm': B.B_FAL,
         'half roll': B.B_T1L, 'full roll': B.B_T2L}
for name in BONES:
    LIMIT[name + ' rad/s'] = (0, 25)


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def unit(a):
    return a / np.maximum(np.sqrt(dot(a, a)), 1e-12)[..., None]


def normal(a, axis):
    return unit(a - dot(a, axis)[..., None] * axis)


def turn(a, b, axis):
    return np.degrees(np.arctan2(dot(np.cross(a, b), axis), dot(a, b)))


def angle(a, b):
    return np.degrees(np.arccos(np.clip(dot(a, b), -1, 1)))


def axial(R):
    # Remove the shortest rotation taking the old bone to the new one before measuring roll.
    a, b = R[:-1, :, 1], R[1:, :, 1]
    z = R[:-1, :, 2]
    t = z - (a + b) * (dot(z, b) / np.maximum(1 + dot(a, b), 1e-12))[:, None]
    return np.abs(np.radians(turn(t, R[1:, :, 2], b))) * 60


def contacts(p, fem, R, T, X):
    """Maximize the sum of radii minus separation over two tapered segments and their caps."""
    rest = B.rest_particles(p)
    R0, T0 = B.frames(rest, rest=True)
    prim = B.body_prims(p, rest, fem)
    for s in (0, 1):
        E, W, H = X[ELL+s], X[WRL+s], X[GRP if s else HDL]
        g = .8 if fem else .9
        radii = np.array([.038*g, .042*g, .0265*(1 if fem else 1.05), .033]) * p.k
        pts = [E, E + .30*(W-E), W, H]
        depth = np.zeros((4, len(E)))
        for j, a, b, ra, rb, _ in prim:
            if j not in (B.B_PEL, B.B_MID, B.B_CHE):
                continue
            A = T[:, j] + R[:, j] @ (R0[j].T @ (a-T0[j]))
            D = R[:, j] @ (R0[j].T @ (b-a))
            # Broad phase includes the entire arm segment.
            I = np.flatnonzero(dot(A-W, A-W) < (p.farm + np.linalg.norm(b-a) + max(ra, rb) + .045)**2)
            if not len(I):
                continue
            d, dr = D[I], rb-ra
            dd = dot(d, d)
            for k in range(3):
                x, v = pts[k][I]-A[I], pts[k+1][I]-pts[k][I]
                r, dv = radii[k]+ra, radii[k+1]-radii[k]
                vv, vd, xd, xv = dot(v, v), dot(v, d), dot(x, d), dot(x, v)
                def overlap(t):
                    # Closest sphere on a tapered trunk capsule for a fixed arm point.
                    q = x + np.asarray(t)[..., None]*v
                    z = (xd + t*vd)/dd
                    h = np.sqrt(np.maximum(0, (dot(q, q)-dd*z*z)/(dd-dr*dr)))
                    u = np.clip(z + dr*h, 0, 1)
                    e = q-u[:, None]*d
                    return r+t*dv+u*dr-np.sqrt(dot(e, e))
                l, h = overlap(0.), overlap(1.)
                if k in (0, 2):
                    depth[k//2, I] = np.maximum(depth[k//2, I], l)
                # The distance to the cone minus local radius is convex. Solve for interior
                # closest approach in the plane perpendicular to the trunk, then both caps.
                best = np.maximum(l, h)
                for u in (0., 1., None):
                    if u is None:
                        m = np.maximum(1e-15, vv-vd*vd/dd)
                        t = (xd*vd/dd-xv)/m
                        slope = (dv+dr*vd/dd)/np.sqrt(1-dr*dr/dd)
                        q = x+t[:, None]*v-((xd+t*vd)/dd)[:, None]*d
                    else:
                        m, t, slope = vv, (u*vd-xv)/vv, dv
                        q = x+t[:, None]*v-u*d
                    t = t + slope*np.sqrt(dot(q, q)/np.maximum(1e-15, m*(m-slope*slope)))
                    best = np.maximum(best, overlap(np.clip(t, 0, 1)))
                j2 = 2 + (k == 2)
                depth[j2, I] = np.maximum(depth[j2, I], best)
        yield depth * 1000


def measure(p, rows, fem, add):
    mode, x, look, stance = zip(*rows)
    mode, x, stance = np.array(mode), np.array(x), np.array(stance)
    if p.lefty:
        x *= B.MIR
        look = [None if q is None else q*B.MIR for q in look]
    if not np.isfinite(x).all():
        raise ValueError('nonfinite body')
    R, T = np.empty((len(x), B.NB, 3, 3)), np.empty((len(x), B.NB, 3))
    for i, (a, b) in enumerate(zip(x, look)):
        R[i], T[i] = B.frames(a, b, previous=R[i-1] if i else None)
    X = x.transpose(1, 0, 2)
    spine = unit(X[NCK]-X[PEL])
    front = R[:, B.B_CHE, :, 2]
    left = unit(X[HPL]-X[HPR])
    pf = unit(np.cross(left, spine))
    up = np.cross(pf, left)
    add('neck', turn(front, normal(R[:, B.B_HEAD, :, 2], spine), spine), mode)
    add('trunk', turn(pf, front, spine), mode)
    for s, depth in enumerate(contacts(p, fem, R, T, X)):
        sg = 1-2*s
        for name, q in zip(('elbow mm', 'wrist mm', 'forearm mm', 'hand mm'), depth):
            add(name, q, mode)
        a, b, f = (unit(X[j+s]-X[i+s]) for i, j in ((HPL, KNL), (KNL, ANL), (ANL, TOL)))
        axis = unit(X[ANL+s]-X[HPL+s])
        bend = normal(a, axis)
        knee = angle(a, b)*np.where(dot(bend, pf) >= 0, 1, -1)
        add('knee', knee, mode)
        on = stance[:, s] > 0
        add('stance knee', knee[on], mode[on])
        add('plane pelvis', sg*turn(normal(pf, axis), bend, axis), mode)
        add('plane foot', sg*turn(normal(f, b), normal(a, b), b), mode)
        add('hip flex', np.degrees(np.arctan2(dot(a, pf), -dot(a, up))), mode)
        add('hip abduction', 90-angle(a, left*sg), mode)
        add('ankle', angle(b, f)-np.degrees(np.arctan2(p.foot, p.ankh-.03)), mode)
        a, b = unit(X[ELL+s]-X[SHL+s]), unit(X[WRL+s]-X[ELL+s])
        c = unit(X[GRP if s else HDL]-X[WRL+s])
        add('elbow', angle(a, b), mode)
        add('elevation', angle(a, -spine), mode)
        # Transport anterior from a low scaption reference. Avoid the overhead singularity.
        ref = unit(sg*R[:, B.B_CHE, :, 0]-R[:, B.B_CHE, :, 1])
        zero = front - (ref+a)*(dot(front, a)/np.maximum(1+dot(ref, a), 1e-12))[:, None]
        add('humeral ER', -sg*turn(zero, normal(b, a), a), mode)
        # Anatomical axes, independent of skin inertia. Thumb towards the flexor
        # side of the elbow in neutral, with bounded roll from the grip.
        thumb = normal(-a, b)
        if s:
            xx = np.cross(thumb, b)
            l = normal(X[SID]-X[GRP], unit(X[TIP]-X[GRP]))
            thumb = unit(thumb + xx*(.67*dot(l, xx))[:, None])
        palm = -sg*np.cross(thumb, b)
        add('wrist flex', np.degrees(np.arctan2(dot(c, palm), dot(c, b))), mode)
        add('deviation', 90-angle(c, thumb), mode)
        ok = ~np.char.endswith(mode[1:], '/swing')
        for name, j in BONES.items():
            add(name+' rad/s', axial(R[:, j+s])[ok], mode[1:][ok])


def audit(data):
    stats, counts, points = {}, collections.Counter(), []
    falls, low = 0, 10.
    def add(name, q, modes):
        if not len(q):
            return
        if not np.isfinite(q).all():
            raise ValueError(name)
        lo, hi = LIMIT[name]
        n, bad, mn, mx, worst, mode = stats.get(name, (0, 0, np.inf, -np.inf, 0, ''))
        err = np.maximum(lo-q, q-hi)
        upper = name.endswith(('mm', 'rad/s')) or name == 'elevation'
        i = int((q if upper else err).argmax())
        if not mode or (q[i] > worst if upper else err[i] > max(lo-worst, worst-hi)):
            worst, mode = q[i], f'{modes[i]} #{seed}/{side}'
        stats[name] = n+len(q), bad+int((err>1e-6).sum()), min(mn,q.min()), max(mx,q.max()), worst, mode

    for seed, (players, rows, pts, f, y) in data:
        points.extend(pts)
        falls, low = falls+f, min(low, y)
        for side, p in enumerate(players):
            counts.update(t[0].split('/')[0] for t in rows[side])
            measure(p, rows[side], bool(side), add)
        print('seed', seed, len(rows[0]), 'frames per player', len(pts), 'points', flush=True)
    print('60 Hz player frames', sum(counts.values()), dict(counts))
    print('points', len(points), 'mean rally', np.mean([q for _, q in points]), 'falls', falls, 'lowest pelvis', low)
    ends = collections.Counter(q for q, _ in points)
    for key in ('winner', 'ace', 'net', 'out', 'double fault'):
        print(key, ends[key], f'{100*ends[key]/len(points):.3f}%')
    failed = any(not counts[k] for k in ('run','serve','forehand','backhand','slice','win')) or bool(falls)
    print('metric             limits     samples   outside     share       min       max     worst  mode seed/player')
    for key, (lo, hi) in LIMIT.items():
        n, bad, mn, mx, worst, mode = stats[key]
        tol = 0 if key.endswith(('mm','rad/s')) else 5
        fail = mx > hi+tol or mn < lo-tol or (key=='knee' and mn<0)
        failed |= fail
        print(f'{key:16} {lo:4} {hi:4} {n:10} {bad:9} {100*bad/n:8.4f}% {mn:9.3f} {mx:9.3f} {worst:9.3f}  {mode}', '*' if fail else '')
    return int(bool(failed))


def run(start=1, count=12, baseline=None):
    times = []
    def matches():
        for seed in range(start, start+count):
            states = [] if baseline else None
            result = simulate(seed, states)
            if baseline:
                times.append(timing(states, baseline))
            yield seed, result
    bad = audit(matches())
    if times:
        a, b = np.median(times, axis=0)
        print(f'median b_step {a:.1f} -> {b:.1f} ns  {100*(b/a-1):+.2f}%')
        bad |= int(b > 1.15*a)
    return bad


if __name__ == '__main__':
    sys.exit(run(*map(int, sys.argv[1:3]), *sys.argv[3:]))


