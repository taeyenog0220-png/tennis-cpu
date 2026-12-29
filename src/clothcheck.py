"""CPU garment checks. Run from project root, e.g. python src/clothcheck.py --player 0 --modes live4 film2."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import engine
from body import avatar, MIR, B_UAL, B_UAR, B_FAL, B_FAR
from cloth import Wardrobe, Mane, Tail, _net, cloth_mesh
from highlight import Tape
from still import spec
from sweat import Sweat
from world import W


def norm(x):
    return np.sqrt(np.einsum('...i,...i->...', x, x))


def rms(x):
    return float(np.sqrt(np.mean(norm(x) ** 2)))


def wardrobe(av, pool):
    w = Wardrobe(av, pool)
    if pool:
        w.tail = Tail(av.pl.k, 60, 15) if av.fem else Mane(av, quick=True)
    return w


def artificial(w, T, p, hz, sub):
    W.__init__()
    X, look = T.pose(1., p).astype(float), T.ball(1.)[0]
    out = {}

    def run(name, frames, speed=0., wind=0.):
        w.reset(X, look)
        for i in range(1, frames * hz // 30 + 1):
            t = i / hz
            offset = np.array([speed * min(t, .5), 0., 0.])
            check = i * 30 in [j * hz for j in (6, 15, 16, 21, 30)]
            if check:
                old = w.get()[0]
            w.step(X + offset, look + offset, 1 / hz, sub, (wind, 0., 0.))
            if check:
                x = w.get()[0]
                v = np.concatenate([(x[n] - old[n]) * hz for n in x])
                if t <= .5:
                    v[:, 0] -= speed * (-1 if w.av.left else 1)
                out[name + str(round(t, 3))] = [1000 * rms(v), 1000 * float(norm(v).max())]
        return np.concatenate(list(x.values()))
    run('rest', 30)
    # Sampling every third solve can conceal a repeating contact oscillation.
    # Check the same pose directly on the material clock as well.
    if hz == 30:
        w.reset(X, look)
        for i in range(45):
            old = w.get()[0] if i == 44 else None
            w.step(X, look, 1 / 90, 1)
        x = w.get()[0]
        v = np.concatenate([(x[n] - old[n]) * 90 for n in x])
        out['material0.5'] = [1000 * rms(v), 1000 * float(norm(v).max())]
    run('run_stop', 30, speed=4.)
    for u in (3, 10):
        x = run('wind%d_' % u, 15, wind=u)
        if u == 3:
            y = x
    out['wind_difference_mm'] = 1000 * rms(x - y)
    return out


def surface(x, caps, trunk, bones):
    # Match body.rcone. Also record intersections with arms excluded by the solver.
    best, all_d, idx = np.full(len(x), np.inf), np.inf, np.zeros(len(x), int)
    for k, c in enumerate(caps):
        a, b = c[:3], c[4:7] - c[:3]
        d = x - a
        h = np.clip((d @ b) / (b @ b + 1e-12), 0, 1)
        gap = norm(d - h[:, None] * b) - (c[3] + h * (c[7] - c[3]))
        all_d = min(all_d, gap.min())
        if bones[k] in (B_UAL, B_UAR):
            gap[trunk] = np.inf
        m = gap < best
        best[m], idx[m] = gap[m], k
    c = caps[idx]
    b = c[:, 4:7] - c[:, :3]
    d = x - c[:, :3]
    h = np.clip((d * b).sum(1) / ((b * b).sum(1) + 1e-12), 0, 1)
    d -= h[:, None] * b
    return best, all_d, bones[idx], x - d * (best / (norm(d) + 1e-12))[:, None]


def jitter(history):
    # Even extension removes the fictitious jump from the last frame to the first.
    a = np.array(history)
    f = np.fft.rfft(np.concatenate([a, a[::-1]]), axis=0)
    f[np.fft.rfftfreq(len(a) * 2, 1 / 30) <= 8] = 0
    return 1000 * rms(np.fft.irfft(f, axis=0))


def play(w, T, p, hz, sub, start, frames, full, wet):
    av = w.av
    W.load(T.sky(start))
    if wet:
        sw = Sweat(full)
        for t in np.arange(.5, start + 1e-6, .5):
            sw.step(.5, T.pose(t, p), T.ball(t)[0])
        w.soak(sw)
    bones = w.bone
    mesh = {}
    for n, (v, tri) in av.gar.items():
        i, j, _, rim = _net(tri, len(v))
        i, j = i[i < j], j[i < j]
        arm = av.gw[n][:, [B_UAL, B_UAR]].sum(1)
        trunk = arm < .12 if n == 'shirt' else v[:, 1] > av.x0[1, 1] - .03
        if n == 'shirt':
            hem = rim & (v[:, 1] < v[:, 1].min() + .035)
            cuff = rim & (abs(v[:, 0]) > .19 * av.pl.k) & ~hem
            assert hem.any() and cuff.any()
            area = norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])) / 6
            area = sum(np.bincount(k, area, len(v)) for k in tri.T) * trunk
        group = w.sim.groups[n]
        mesh[n] = i, j, norm(v[i] - v[j]), trunk, group.ravel()
    t0 = start - .5
    w.reset(T.pose(t0, p), T.ball(t0)[0])
    H, S, mapped, timings, speeds, volumes = [], [], [], [], [], []
    skin_speed, strained, inside = [], [], []
    count = edges = 0
    peak = dict(pen_mm=0., all_pen_mm=0., stretch_pct=0., rise_mm=0., rise_any_mm=0., slip_mm=0., peak_speed=0.)
    for step in range(1, hz // 2 + frames * (hz // 30) + 1):
        t = t0 + step / hz
        X, lk = T.pose(t, p).astype(float), T.ball(t)[0]
        wind = W.blow(X[3, 0], 1.2, X[3, 2], t)
        original = X, lk, wind
        if av.left:
            X, lk, wind = X * MIR, lk * MIR, np.asarray(wind) * MIR
        B = A, tr, R, P = av.bones(X, lk)
        tick = time.perf_counter_ns()
        if av.fine:
            w.step(original[0], original[1], 1 / hz, sub, original[2])
        else:
            w.step(X, lk, 1 / hz, sub, wind, B)
        timings.append((time.perf_counter_ns() - tick) * 1e-6)
        if step < hz // 2 or step % (hz // 30):
            continue
        pos = w.get()[0]
        bv = full.skin(full.bv, full.bw, A, tr)
        if step > hz // 2:
            # Keep the nearest skin vertex's identity across the interval. Do not difference nearest distances.
            cloth = np.concatenate(list(pos.values()))
            idx = np.empty(len(cloth), np.int32)
            q = engine.Args()
            engine.dll().c_nearest(len(bv), q(bv), len(cloth), q(cloth), q(idx, np.int32))
            skin_speed.append(norm(30 * ((cloth - np.concatenate(list(old.values()))) - (bv[idx] - oldbv[idx]))))
            sample, velocity = [], []
            for n, x in pos.items():
                assert np.isfinite(x).all()
                i, j, rest, trunk, group = mesh[n]
                gap, depth, bone, skin = surface(x, w.last, trunk, bones)
                peak['pen_mm'] = max(peak['pen_mm'], -1000 * gap.min())
                peak['all_pen_mm'] = max(peak['all_pen_mm'], -1000 * depth)
                strain = norm(x[i] - x[j]) / rest - 1
                peak['stretch_pct'] = max(peak['stretch_pct'], 100 * strain.max())
                strained.append(np.count_nonzero(strain >= .06))
                inside.append(np.count_nonzero(gap <= -.002))
                count += len(x)
                edges += len(strain)
                # Transport this skin point back by the SAME bone. Nearest-feature switches are not slip.
                bone = np.maximum(bone, 0)                          # hands and racket have no bone of their own here
                local = np.einsum('nji,nj->ni', A[bone], skin - tr[bone])
                oldskin = np.einsum('nij,nj->ni', oldA[bone], local) + oldtr[bone]
                velocity.append(30 * (x - old[n] - (skin - oldskin)))
                if av.fine:
                    sample.append(np.stack([np.bincount(group, u) for u in x.T], 1) / np.bincount(group)[:, None])
                else:
                    sample.append(x)
                if n == 'shirt':
                    v = av.gar[n][0]
                    h = (x[hem] - tr[0]) @ A[0] - v[hem]
                    H.append(h)
                    sleeve = []
                    for side, b in enumerate((B_UAL, B_UAR)):
                        m = cuff & ((v[:, 0] > 0) == (side == 0))
                        d = (x[m] - tr[b]) @ A[b] - v[m]
                        axis = av.x0[7 + side] - av.x0[4 + side]
                        peak['slip_mm'] = max(peak['slip_mm'], 1000 * abs(np.mean(d @ axis / norm(axis))))
                        sleeve.append(d)
                    S.append(np.concatenate(sleeve))
                    if not any(-1. < t - u['t'] < .4 for u in T.ev if u.get('serve') and u['player'] == p):
                        peak['rise_mm'] = max(peak['rise_mm'], 1000 * h[:, 1].max())
                    peak['rise_any_mm'] = max(peak['rise_any_mm'], 1000 * h[:, 1].max())
                    volumes.append(1000 * (area @ np.maximum(gap, 0)))
            mapped.append(np.concatenate(sample))
            vel = np.concatenate(velocity)
            speeds.append(rms(vel))
            peak['peak_speed'] = max(peak['peak_speed'], norm(vel).max())
        old, oldA, oldtr, oldbv = pos, A, tr, bv
    peak.update(skin_rms=np.mean(np.square(skin_speed)) ** .5, skin_max=np.max(skin_speed),
                stretched_edges_pct=100 * sum(strained) / edges, penetrating_pct=100 * sum(inside) / count)
    peak.update(hem_hf_mm=jitter(H), sleeve_hf_mm=jitter(S), speed_rms=np.mean(np.square(speeds)) ** .5,
                litres=np.mean(volumes), peak_litres=max(volumes), ms=np.median(timings), mean_ms=np.mean(timings))
    return {k: float(v) for k, v in peak.items()}, np.array(mapped)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--player', type=int, choices=(0, 1))
    a.add_argument('--modes', nargs='+', default=['live4', 'film2'], choices=['live3', 'live4', 'live5', 'live12', 'film1', 'film2'])
    a.add_argument('--start', type=float, default=2.1)
    a.add_argument('--frames', type=int, default=60)
    a.add_argument('--only', choices=['art', 'play'])
    a.add_argument('--dry', action='store_true')
    a.add_argument('--out', help='JSON output path')
    o = a.parse_args()
    engine.threads(1)
    T = Tape('build/match.npz')
    assert .5 <= o.start and o.start + o.frames / 30 <= T.T and o.frames > 0
    results = {}
    for p in (0, 1) if o.player is None else (o.player,):
        full = avatar(spec(p), bool(p))
        live = cloth_mesh(full.far())
        paths = {}
        with ThreadPoolExecutor(2) as pool:
            for mode in o.modes:
                film = mode.startswith('film')
                hz, sub = (600 if film else 30), int(mode[4:])
                w = wardrobe(full if film else live, None if film else pool)
                row = results[str(p) + mode] = {}
                if o.only != 'play':
                    row['art'] = artificial(w, T, p, hz, sub)
                if o.only != 'art':
                    row['play'], paths[mode] = play(w, T, p, hz, sub, o.start, o.frames, full, not o.dry)
                    for other, x in paths.items():
                        if other != mode:
                            row[other + '_mm'] = 1000 * rms(x - paths[mode])
                missing = []
                if 'art' in row:
                    for k, value, goal in zip(('rest_rms', 'rest_max'), row['art']['rest0.5'], (4, 20)):
                        if value >= goal:
                            missing.append(k)
                    if 'material0.5' in row['art']:
                        x, y = row['art']['material0.5']
                        if x >= 4 or y >= 20:
                            missing.append('material0.5')
                if 'play' in row:
                    for k, goal in (('pen_mm', 2), ('all_pen_mm', 2), ('stretch_pct', 6), ('hem_hf_mm', .6), ('sleeve_hf_mm', .6)):
                        if row['play'][k] >= goal:
                            missing.append(k)
                    if row['play']['rise_mm'] > 50:
                        missing.append('rise_mm')
                    for k, value in row.items():
                        if k.endswith('_mm') and value > 8:
                            missing.append(k)
                row['missed'] = missing
                print(p, mode, json.dumps(row, allow_nan=False), flush=True)
                if o.out:
                    with open(o.out, 'w') as f:
                        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
