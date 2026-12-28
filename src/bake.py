"""Measures how the stadium passes on light, for one window size, with many samples. It is the same for every weather and hour, so it is done once,
on whatever computer has the time (cloud/README.md), and the game only reads the result.

    python src/bake.py 2560x1440 [--spp 1024]"""
import argparse
import ctypes as C
import time
import engine
import stage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('size', nargs='+')
    ap.add_argument('--spp', type=int, default=stage.BEST)
    A = ap.parse_args()
    for q in A.size:
        t = time.time()
        s = stage.Stage.__new__(stage.Stage)
        s.w, s.h = map(int, q.split('x'))
        s.d = engine.dll()
        s.E = C.c_void_p(s.d.e_new(16, 16))
        s.G = C.c_void_p(s.d.g_new(C.c_void_p(s.d.e_scene(s.E)), s.w, s.h))
        s.plate(lambda m: print(m, flush=True) if m[-1] != '%' or m[-2] == '0' else None, A.spp)
        print(q, f'{time.time() - t:.0f} s', flush=True)


if __name__ == '__main__':
    main()
