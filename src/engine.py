"""Compiles src/native (C++ with AVX2 and threads, CPU only) on first use and wraps it for numpy."""
import ctypes as C
import hashlib
import os
import subprocess
import sys
import numpy as np

F = np.float32
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_dll = None
EXT = '.dll' if os.name == 'nt' else '.so'


def compile_native():
    d = os.path.join(HERE, 'native')
    h = hashlib.md5(b''.join(open(os.path.join(d, n), 'rb').read() for n in sorted(os.listdir(d)))).hexdigest()[:10]
    out = os.path.join(ROOT, 'build', f'engine_{h}' + EXT)
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        print('compiling the engine ...', flush=True)
        cache = os.path.join(ROOT, 'build', 'zig')
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=cache, ZIG_LOCAL_CACHE_DIR=cache)
        tmp = f'{out}.{os.getpid()}{EXT}'
        subprocess.run([sys.executable, '-m', 'ziglang', 'c++', '-std=c++20', '-O3', '-march=native', *(['-fPIC', '-lpthread'] if os.name != 'nt' else []), '-ffast-math', '-fno-finite-math-only', '-shared', '-s', '-w',
                        '-o', tmp, os.path.join(d, 'engine.cpp')], env=env, check=True, cwd=ROOT)
        try:
            os.replace(tmp, out)
        except OSError:                                  # another process was faster
            pass
    return out


def dll():
    global _dll
    if _dll is None:
        _dll = C.CDLL(compile_native())
        for n in ('g_relight', 'sky_shade'):
            getattr(_dll, n).restype = C.c_float
        for n in ('e_new', 'c_new', 'g_new', 'e_scene'):
            getattr(_dll, n).restype = C.c_void_p
    return _dll


def quick():
    """the same library for calls of a few microseconds: Python keeps its lock, so another thread cannot slip in and hold up this one"""
    global _quick
    if _quick is None:
        _quick = C.PyDLL(dll()._name)
    return _quick


_quick = None


def awake():
    """tells Windows that this program must not be slowed down to save energy while it runs (picture, physics, sound)"""
    if os.name == 'nt' and not os.environ.get('NOAWAKE'):
        k = C.WinDLL('kernel32')
        k.GetCurrentProcess.restype = C.c_void_p
        k.SetProcessInformation(C.c_void_p(k.GetCurrentProcess()), 4, (C.c_ulong * 3)(1, 5, 0), 12)


def skin(v, n, w, A, t):
    """points and normals carried by weighted bones"""
    a = Args()
    p, q = np.empty((len(v), 3), F), None if n is None else np.empty((len(v), 3), F)
    d = lambda x: None if x is None else x.ctypes.data_as(C.c_void_p)
    quick().e_skin(len(v), w.shape[1], a(v), None if n is None else a(n), a(w), a(A), a(t), d(p), d(q))
    return p if n is None else (p, q)


def dll_sky_light():
    """what the whole painted sky sends onto level ground"""
    o = np.zeros(3, F)
    dll().sky_light(o.ctypes.data_as(C.c_void_p))
    return o.astype(float)


def ptr(a, t=F):
    a = np.ascontiguousarray(a, t)
    return a, a.ctypes.data_as(C.c_void_p)


def threads(n):
    dll().e_threads(int(n))


class Args:
    """keeps converted arrays alive during a call"""
    def __init__(s):
        s.k = []

    def __call__(s, a, t=F):
        a, p = ptr(a, t)
        s.k.append(a)
        return p


def merge(px, cams, m, z):
    """picture m of a run of neighbouring pictures (n,h,w,3), cleaned with what the others saw of the same places"""
    n, h, w = px.shape[:3]
    out = np.empty((h, w, 3), np.uint8)
    a = Args()
    dll().e_merge(w, h, n, int(m), a(px, np.uint8), a(cams), a(z), out.ctypes.data_as(C.c_void_p))
    return out


class Renderer:
    """path tracer + film finishing; the stadium is built once, the moving part for every frame"""
    def __init__(s, w, h, static=None):
        s.d, s.w, s.h = dll(), w, h
        s.p = C.c_void_p(s.d.e_new(w, h))
        if static is not None:
            s.geo(0, static)

    def geo(s, slot, g):
        a = Args()
        s.d.e_geo(s.p, slot, a(g['v0']), a(g['v1']), len(g['tri']), a(g['tri'], np.int32), len(g['r']), a(g['a0']), a(g['b0']), a(g['a1']), a(g['b1']), a(g['r']),
                  a(g['flags'], np.int32), a(g['idx'], np.int32), len(g['vn']), a(g['vn']), a(g['vr']))

    def scene(s, fr):
        s.geo(1, fr)
        a = Args()
        s.d.e_frame(s.p, a(fr['mats']), len(fr['mats']), a(fr['lights']), len(fr['lights']), a(fr['cam']), a(fr['wave']), int(fr['wn']), a(fr['ballrot']))
        q = fr.get('fall')
        q, snow = (np.zeros((0, 7), F), 0) if q is None else (np.concatenate([q[0], q[1], q[2][:, None]], 1), q[3] == 'white')
        s.d.e_fall(s.p, len(q), a(q), int(snow))

    def size(s, w, h):
        s.w, s.h = w, h
        s.d.e_size(s.p, w, h)

    def render(s, spp, maxb=5):
        s.d.e_render(s.p, int(spp), int(maxb))

    def depth(s):
        o = np.empty((s.h, s.w), F)
        s.d.e_depth(s.p, o.ctypes.data_as(C.c_void_p))
        return o

    def finish(s, expo=1., bloom=.10, frame=0, fade=(0, 0, 0, 0), k=.55, denoise=True, keep=.02):
        out = np.empty((s.h, s.w, 3), np.uint8)
        a = Args()
        s.d.e_finish(s.p, C.c_float(expo), C.c_float(bloom), int(frame), a(fade), C.c_float(k), int(denoise), C.c_float(keep), out.ctypes.data_as(C.c_void_p))
        return out
