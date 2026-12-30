"""A match against the computer played with written-down key presses. Every line of the file is one press:  from  to  key  (seconds of the match, one of w a s d f g v b).
The keys go the same way as in game.py (read 100 times a second, same meaning), so the player can do nothing a person at the keyboard could not do.

    python src/keyplay.py build/keys.txt [--seed 7] [--save build/match.npz]

It plays on to the next moment that asks for a decision (own serve, or the computer has hit the ball) behind the last press, and tells what can be seen then."""
import argparse
import numpy as np

KINDS = dict(f=None, g='flat', v='slice', b='lob')


def read(path):
    o = []
    for l in open(path, encoding='utf8'):
        q = l.split('#')[0].split()
        if q:
            o.append((float(q[0]), float(q[1]), q[2].lower()))
    return o


def held(presses, t):
    return {k for a, b, k in presses if a <= t < b}


def state(k):
    """what game.py makes of the held keys"""
    x, z = ('a' in k) - ('d' in k), ('w' in k) - ('s' in k)
    n = max(1., float(np.hypot(x, z)))
    hit = [q for q in 'bvgf' if q in k]                                       # the game takes the highest number: lob, slice, flat, drive
    return dict(move=(x / n, z / n), dirx=float(x), hit=bool(hit), kind=KINDS[hit[0]] if hit else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('keys'), ap.add_argument('--seed', type=int, default=7), ap.add_argument('--save', default=''), ap.add_argument('--games', type=int, default=1)
    ap.add_argument('--until', type=float, default=0.)
    A = ap.parse_args()
    import ball as B
    from match import Match
    from player import HPL, HPR
    P = read(A.keys)
    last = max([b for _, b, _ in P] or [0.])
    me = dict(move=(0, 0))
    m = Match(A.seed, 5, humans=(me, None), games=A.games)
    seen, asked = 0, False
    com = lambda p: (p.x[HPL] + p.x[HPR]) / 2
    while not m.done and m.t < 400:
        if m.k % 6 == 0:
            me.update(state(held(P, m.t)))
        m.step()
        new, seen = m.events[seen:], len(m.events)
        stop = False
        for e in new:
            if e['kind'] in ('hit', 'bounce', 'point', 'net', 'fault'):
                print('%7.2f %-6s' % (m.t, e['kind']), 'me' if e.get('player') == 0 else 'cpu' if e.get('player') == 1 else '', {k: np.round(v, 2).tolist() if isinstance(v, np.ndarray) else round(v, 2) if isinstance(v, float) else v
                                                                                                                               for k, v in e.items() if k in ('pos', 'speed', 'why', 'winner', 'serve', 'score', 'side', 'in')}, 'score', m.score, m.pts)
            stop |= e['kind'] == 'hit' and e['player'] == 1 and m.t > last
        ask = m.phase == 'serve' and m.stage == 0 and m.server == 0
        if ask and not asked and m.t > last:
            print('%7.2f YOUR SERVE' % m.t)
            stop = True
        asked = ask
        if ask and m.t > last + 4 and m.t_phase > 4:
            print('%7.2f STILL YOUR SERVE' % m.t)
            stop = True
        if A.until:
            stop = m.t >= A.until
        if stop:
            c, o = com(m.P[0]), com(m.P[1])
            print('now %.2f  %s  me x %.2f z %.2f   cpu x %.2f z %.2f' % (m.t, m.phase, c[0], c[2], o[0], o[2]))
            if m.phase in ('rally', 'serve') and m.last is not None:
                nb0 = 0
                for t, p, v, nb in B.predict(m.bp, m.bv, m.bw)[::14]:
                    if p[2] < 1 and nb <= 1:
                        print('   ball at %.2f: x %.2f y %.2f z %.2f %s' % (m.t + t, *p, 'after the bounce' if nb else ''))
            break
    if m.done:
        print('match over', m.score, 'at %.1f' % m.t)
    if A.save:
        m.save(A.save)


if __name__ == '__main__':
    main()
