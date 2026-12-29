"""Tiny line/point rasteriser + PNG/MP4 output (no external drawing library)."""
import os, struct, subprocess, sys, zlib
import numpy as np


def png(path, img):
    img = np.ascontiguousarray(img[..., :3].astype(np.uint8))
    h, w, _ = img.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), img.reshape(h, -1)], 1).tobytes()
    c = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + c(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + c(b'IDAT', zlib.compress(raw, 4)) + c(b'IEND', b''))


def writer(path, w, h, fps=30, crf=15, master=False):
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    if master:                                                 # a piece of a film, as good as unchanged
        return subprocess.Popen([exe, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264rgb', '-preset', 'veryfast', '-crf', '4', path], stdin=subprocess.PIPE)
    return subprocess.Popen([exe, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
                             '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf), '-pix_fmt', 'yuv420p',
                             '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', path], stdin=subprocess.PIPE)


class Cam:
    def __init__(s, eye, at, fov=40, w=640, h=360):
        s.w, s.h = w, h
        s.eye = np.asarray(eye, float)
        f = np.asarray(at, float) - s.eye
        s.f = f / np.linalg.norm(f)
        r = np.cross(s.f, [0, 1, 0])
        s.r = r / np.linalg.norm(r)
        s.u = np.cross(s.r, s.f)
        s.k = h / 2 / np.tan(np.radians(fov) / 2)

    def proj(s, p):
        d = np.asarray(p, float) - s.eye
        z = d @ s.f
        zz = np.maximum(z, 1e-3)
        return np.stack([s.w / 2 + s.k * (d @ s.r) / zz, s.h / 2 - s.k * (d @ s.u) / zz], -1), z


class Canvas:
    def __init__(s, w, h, bg=(10, 14, 24)):
        s.w, s.h = w, h
        s.a = np.zeros((h, w, 3), np.float32) + np.array(bg, np.float32)

    def points(s, xy, col, r=0, add=False):
        xy = np.asarray(xy).reshape(-1, 2)
        ok = np.isfinite(xy).all(1) & (np.abs(xy) < 1e5).all(1)
        q = np.round(xy[ok]).astype(int)
        c = np.broadcast_to(np.asarray(col, np.float32), (len(xy), 3))[ok]
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx * dx + dy * dy > r * r + .5:
                    continue
                x, y = q[:, 0] + dx, q[:, 1] + dy
                m = (x >= 0) & (x < s.w) & (y >= 0) & (y < s.h)
                if add:
                    np.add.at(s.a, (y[m], x[m]), c[m])
                else:
                    s.a[y[m], x[m]] = c[m]

    def lines(s, cam, a, b, col, r=0, add=False):
        a, b = np.asarray(a, float).reshape(-1, 3), np.asarray(b, float).reshape(-1, 3)
        za, zb = (a - cam.eye) @ cam.f, (b - cam.eye) @ cam.f
        n = .05
        ok = (za > n) | (zb > n)
        a, b, za, zb = a[ok], b[ok], za[ok], zb[ok]
        if not len(a):
            return
        t = np.where(za < n, (n - za) / (zb - za + 1e-12), 0)[:, None]
        u = np.where(zb < n, (n - zb) / (za - zb + 1e-12), 0)[:, None]
        a, b = a + (b - a) * t, b + (a - b) * u
        pa, _ = cam.proj(a)
        pb, _ = cam.proj(b)
        pa, pb = np.clip(pa, -3000, 5000), np.clip(pb, -3000, 5000)
        L = np.abs(pa - pb).max(1)
        N = np.maximum(np.ceil(L).astype(int), 1) + 1
        idx = np.repeat(np.arange(len(N)), N)
        off = np.arange(N.sum()) - np.repeat(np.cumsum(N) - N, N)
        t = (off / (N[idx] - 1))[:, None]
        c = np.broadcast_to(np.asarray(col, np.float32), (len(ok), 3))[ok][idx]
        s.points(pa[idx] * (1 - t) + pb[idx] * t, c, r, add)

    def out(s):
        return np.clip(s.a, 0, 255).astype(np.uint8)
