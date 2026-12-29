// Path tracer for the film: area lights with multiple importance sampling, thin lens, motion blur, refraction, wet ground, haze.
#pragma once
#include "sky.h"
namespace e {
inline void lweights(const Scene &S, float3 p, float *w, float &sum) {
  sum = 0; for (int k = 0; k < S.nl; k++) { const Light &l = S.L[k]; float3 q = l.c.xyz - p; float d2 = dot(q, q); float c = max(-dot(S.LN[k], q) / sqrt(d2), 0.f); w[k] = l.c.w * l.e.y * c / (d2 + .5f) + 1e-9f; sum += w[k]; }
}
inline float light_pdf(const Scene &S, int i, float3 p, float t, float3 d) { float ws[8], w; lweights(S, p, ws, w); float c = -dot(S.LN[i], d); return c > 1e-4f ? ws[i] / w * t * t / (S.L[i].c.w * c) : 0; }
inline void disc(float &a, float &b) { float r = sqrt((a + 1) * .5f), t = b * PI; a = r * cos(t); b = r * sin(t); }      // the sun (light with e.w > 0) is round and very far away
inline float air(float t) { return min(t, 40.f); }                                                                        // its radiance is meant as it arrives here
inline bool light_sample(const Scene &S, float3 p, Rng *r, float3 *d, float *t, float3 *E, float *pdf, int *li = nullptr) {
  float ws[8], w; lweights(S, p, ws, w); float u = rnd(r) * w; int i = 0; while (i < S.nl - 1 && u >= ws[i]) { u -= ws[i]; i++; } if (li) *li = i;
  float a = rnd(r) * 2 - 1, b = rnd(r) * 2 - 1; if (S.L[i].e.w > 0) disc(a, b); float3 q = S.L[i].c.xyz + S.L[i].u.xyz * a + S.L[i].v.xyz * b - p; float D = length(q); *d = q / D; *t = D; float c = -dot(S.LN[i], *d);
  if (c < 1e-3f) return false; *E = S.L[i].e.xyz; *pdf = ws[i] / w * D * D / (S.L[i].c.w * c); return true;
}
inline bool hit_lights(const Scene &S, float3 o, float3 d, float *t, int *li, float3 *E, float2 *uv) {
  bool h = false;
  for (int k = 0; k < S.nl; k++) {
    float3 n = S.LN[k]; float dn = dot(n, d); if (dn > -1e-7f) continue; float3 U = S.L[k].u.xyz, V = S.L[k].v.xyz;
    float3 q = S.L[k].c.xyz - o; float tt = dot(n, q) / dn; if (tt < 1e-4f || tt > *t) continue;
    q = o + d * tt - S.L[k].c.xyz; float a = dot(q, U) / dot(U, U), b = dot(q, V) / dot(V, V); if (S.L[k].e.w > 0 ? a * a + b * b > 1 : fabs(a) > 1 || fabs(b) > 1) continue;
    *t = tt; *li = k; *E = S.L[k].e.xyz; *uv = F2(a, b); h = true;
  }
  return h;
}
inline bool trace(const Scene &S, float3 o, float3 d, float tm, float time, Hit *h) {
  h->t = tm; h->prim = -1; bool a = false; for (int g = 1; g >= 0; g--) if (S.g[g].bvh.trace<false>(o, d, time, *h)) h->geo = g, a = true; return a;
}
inline float shadow(const Scene &S, float3 p, float3 d, float t, float time) { Hit h; h.t = t; for (int g = 1; g >= 0; g--) if (S.g[g].bvh.trace<true>(p, d, time, h)) return 0; return 1; }
inline float ground_t(float3 o, float3 d) { if (d.y > -1e-5f) return INF; float t = -o.y / d.y; return t < 1e-4f || t > 140 ? INF : t; }

// what a floodlight shares out along a view ray through haze: one equi-angular sample
inline float3 haze(const Scene &S, float3 o, float3 d, float seg, float3 T, float time, Rng *r) {
  const Cam *C = S.C; float ws = 0; for (int k = 0; k < S.nl; k++) ws += S.L[k].e.y * S.L[k].c.w; float u = rnd(r) * ws; int i = 0; while (i < S.nl - 1 && u >= S.L[i].e.y * S.L[i].c.w) { u -= S.L[i].e.y * S.L[i].c.w; i++; }
  const Light &l = S.L[i]; float pl = l.e.y * l.c.w / ws, dl = dot(l.c.xyz - o, d), D = max(length(o + dl * d - l.c.xyz), .3f);
  float a0 = atan(-dl / D), a1 = atan((seg - dl) / D), a = mix(a0, a1, rnd(r)), tt = D * tan(a), x = clamp(dl + tt, 0.f, seg), px = D / ((a1 - a0) * (D * D + tt * tt));
  float ua = rnd(r) * 2 - 1, ub = rnd(r) * 2 - 1; if (l.e.w > 0) disc(ua, ub); float3 q = o + d * x, z = l.c.xyz + l.u.xyz * ua + l.v.xyz * ub - q; float zd = length(z); z = z / zd; float c = -dot(S.LN[i], z); if (c <= 0 || q.y <= 0) return F3(0);
  float g = .62f, den = 1 + g * g - 2 * g * dot(d, z), ph = (1 - g * g) / (4 * PI * den * sqrt(den)), hgt = exp(-q.y * .10f);
  float3 w = T * C->fog.xyz * (C->fog.w * hgt * ph * c * l.c.w / (zd * zd) / (pl * px) * exp(-C->fog.w * (x + air(zd)))) * l.e.xyz; float m = max(w.x, max(w.y, w.z)); if (m < 1e-5f) return F3(0);
  return min(w, F3(6)) * shadow(S, q, z, zd - .05f, time);
}

// one path. returns radiance; feature buffers from the first surface
float3 path(const Scene &S, float3 o, float3 d, float time, Rng *r, float4 *fa, float4 *fn, int maxb) {
  const Cam *C = S.C; float3 L = F3(0), T = F3(1); float bpdf = 0; bool spec = true; int glass = 0; *fa = F4(0); *fn = F4(0, 0, 0, 60);
  for (int b = 0; b < maxb; b++) {
    Hit h; float tg = ground_t(o, d); trace(S, o, d, tg, time, &h); while (S.skip && b == 0 && h.prim >= 0 && ((S.g[h.geo].I[h.prim].w & 255) == S.skip || (S.g[h.geo].I[h.prim].w & 255) == S.skip + 1)) { float a = h.t + 1e-3f; Hit q; trace(S, o + d * a, d, tg < INF ? tg - a : INF, time, &q); q.t += a; h = q; }
    float t = h.t; if (h.prim < 0 && tg < INF) h.prim = -2;
    float tl = t; int li = -1; float3 E; float2 uv; bool lh = !(S.nolamp && b == 0) && hit_lights(S, o, d, &tl, &li, &E, &uv); float seg = min(tl, 90.f);
    if (C->fog.w > 0 && b < 2 && glass == 0) { L += haze(S, o, d, seg, T, time, r); float k = exp(-C->fog.w * seg); if (seg < 89 || h.prim != -1) L += T * horizon(d) * (1 - k); T *= k; }
    if (lh) {
      float2 gq = (uv * .5f + .5f) * F2(10, 6), gf = fabs(gq - floor(gq) - .5f); float led = 1; if (glass == 0 && b == 0 && S.L[li].e.w == 0) led = mix(1.f, .80f + .50f * smoothstep(.46f, .30f, length(gf)), smoothstep(12.f, 5.f, tl * C->eye0.w * 720 / C->dim.y));
      float w = 1; if (!spec) { float lp = light_pdf(S, li, o, tl, d); w = bpdf * bpdf / (bpdf * bpdf + lp * lp); }
      float3 e = E * led * w; if (b == 0) e = min(e, F3(glass ? 3 : 60)); e = T * e;      // a lamp seen through a falling drop is a glint, not a spark that fills the pixel
      if (b > 1 && !spec) e = min(e, F3(3)); if (b > 0 && spec) e = min(e, F3(.8f)); L += e;      // light gathered by a drop far from the lens: too rare to be found evenly, its sparks would only be specks
      if (b == 0) { *fa = F4(1, 1, 1, glass ? 1 : 0); *fn = F4(0, 0, 0, tl); } break;
    }
    if (h.prim == -1) { L += T * sky(d); if (b == 0) *fa = F4(1, 1, 1, glass ? 1 : 0); break; }
    Surf s; shade(S, o, d, h, time, &s);
    if (s.type == T_BALL) {                             // rotate the hit normal into the ball frame
      float3 n = s.n; float3 q = dot(s.r, s.r) > .5f ? normalize(s.r) : F3(dot(S.BR[0].xyz, n), dot(S.BR[1].xyz, n), dot(S.BR[2].xyz, n)); ball(q, &s, t); s.n = normalize(s.n);
    }
    if (b == 0) { *fa = F4(s.type == T_GLASS ? F3(1) : (s.metal > .5f ? F3(.6f) : s.col), s.type == T_GLASS || glass ? 1 : s.type == T_HAIR ? -1 : 0); *fn = F4(s.type == T_GLASS || glass ? F3(0) : s.type == T_GROUND ? mix(s.n, s.cn, s.coat) : s.n, t); }      // w: share of the paths that meet water drops first; what is seen in a drop has nothing to do with the drop's own shape
    if (s.em.x + s.em.y + s.em.z > 0) { if (spec || b < 1 || bpdf > 15.f) L += T * (glass ? min(s.em, F3(.6f)) : s.em); if (s.type == T_EMIT) break; }
    if (s.type == T_GLASS) {
      bool in = dot(s.n, d) > 0; float3 n = in ? -s.n : s.n; float eta = in ? s.f0 : 1 / s.f0, c = -dot(d, n), k = 1 - eta * eta * (1 - c * c);
      float F = 1; if (k > 0) { float ct = sqrt(k), n1 = in ? s.f0 : 1, n2 = in ? 1 : s.f0; float rs = (n1 * c - n2 * ct) / (n1 * c + n2 * ct), rp = (n2 * c - n1 * ct) / (n2 * c + n1 * ct); F = .5f * (rs * rs + rp * rp); }
      const float pr = glass || F >= 1 ? F : max(F, .25f);      // the first reflection is faint but shows the lamps: look there often, count it for less
      if (rnd(r) < pr) d = d + 2 * c * n, T *= F / pr; else { T *= pr < 1 ? (1 - F) / (1 - pr) : 1.f; d = normalize(eta * d + (eta * c - sqrt(max(k, 0.f))) * n); T *= s.col; }
      o = s.p + d * 2e-5f; spec = true; if (++glass > 7) break; b--; if (glass > 6) maxb = b + 1; continue;
    }
    float3 wo = -d; Lobe B = lobe(&s, wo); if (dot(B.sn, wo) < .02f) B.sn = normalize(B.sn + wo * (.03f - dot(B.sn, wo)));
    float eps = 1e-4f + t * 2e-5f; float3 po = s.p + s.ng * eps; float3 ld, LE; float lt, lp;
    if (light_sample(S, s.p, r, &ld, &lt, &LE, &lp)) {
      float bp; float3 f = bsdf_eval(&B, &s, wo, ld, &bp);
      if (max(f.x, max(f.y, f.z)) > 1e-6f) {
        float w = lp * lp / (lp * lp + bp * bp); float3 c = T * f * LE * (w / lp * exp(-C->fog.w * air(lt))); if (b > 0) c = min(c, F3(4.f));
        float m = max(c.x, max(c.y, c.z)), keep = 1;                                                   // spend shadow rays where they matter
        if (b > 0 && m < .02f) { keep = max(m / .02f, .1f); if (raw(r) > keep) keep = 0; }
        if (keep > 0) L += c / keep * shadow(S, dot(s.ng, ld) > 0 ? s.sp + s.ng * (s.type == T_SKIN ? max(eps, .0030f + .0060f * (1 - dot(s.ng, ld)) * (1 - dot(s.ng, ld))) : eps) : s.p - s.ng * eps, ld, lt - .02f, time);
      }
    }
    if (b == maxb - 1) break;
    float3 wi = bsdf_sample(&B, wo, r); if (dot(s.ng, wi) <= 0) break;
    float3 f = bsdf_eval(&B, &s, wo, wi, &bpdf); if (bpdf < 1e-7f) break;
    T *= f / bpdf; float m = max(T.x, max(T.y, T.z)); if (b > 0) { float q = clamp(m, .08f, .95f); if (raw(r) > q) break; T /= q; } if (!(m > 1e-5f)) break;
    spec = false; o = po; d = wi;
  }
  return L;
}

struct View { float3 e, f, rt, u; float fd, lens, tx, ty; };
inline View view(const Cam *C, float time) {
  View v; v.e = mix(C->eye0.xyz, C->eye1.xyz, time); float3 a = mix(C->at0.xyz, C->at1.xyz, time); v.fd = mix(C->at0.w, C->at1.w, time);
  v.f = normalize(a - v.e); v.rt = normalize(cross(v.f, C->up.xyz)); v.u = cross(v.rt, v.f); v.ty = C->eye0.w; v.tx = v.ty * C->dim.x / C->dim.y; v.lens = C->eye1.w; return v;
}
inline void camera(const Cam *C, float2 px, float time, Rng *r, float3 *o, float3 *d) {
  View v = view(C, time); float3 dir = v.f + v.rt * ((2 * px.x / C->dim.x - 1) * v.tx) + v.u * ((1 - 2 * px.y / C->dim.y) * v.ty);
  float R = sqrt(rnd(r)) * v.lens, th = rnd(r) * 2 * PI; float3 lo = v.rt * (R * cos(th)) + v.u * (R * sin(th)); *o = v.e + lo; *d = normalize(dir * v.fd - lo);
}
inline float filt(float u) { return u < .5f ? sqrt(2 * u) - 1 : 1 - sqrt(max(2 - 2 * u, 0.f)); }   // tent

struct Img { std::vector<float> fall; int snow = 0; const Scene *S = nullptr; int w, h; std::vector<float4> acc, sq, alb, nrm; std::vector<float> b[17]; std::vector<float4> fin, pyr[8]; };

// samples [k0, k1) of one tile
void tile(const Scene &S, Img &I, int x0, int y0, int B, int k0, int kn, int maxb, const uint8_t *edge = nullptr) {
  const int w = I.w, h = I.h; const Cam *C = S.C;
  for (int y = y0; y < std::min(y0 + B, h); y++) for (int x = x0; x < std::min(x0 + B, w); x++) {
    int i = y * w + x; const int k1 = edge ? k0 + (kn - k0) * edge[i] : kn; float3 A = F3(0); float A2 = 0; float4 fa = F4(0), fn = F4(0); float t0 = (hash(i * 31 + C->dim.z * 977) & 0xffffff) / 16777216.f; uint sd = hash(i * 9781 + C->dim.z * 6271 + 17);
    Rng r; r.seed = hash(sd ^ 0x5bd1e995u); r.a = hash(sd + k0 * 7717); r.b = hash(r.a + 91) | 1; raw(&r); raw(&r);
    for (int k = k0; k < k1; k++) {
      r.idx = k; r.dim = 0; float time = t0 + k * .61803399f; time -= floor(time); rnd(&r); rnd(&r); float fx = .5f + k * .75487766f, fy = .5f + k * .56984029f; fx = filt(fx - floor(fx)) * .75f; fy = filt(fy - floor(fy)) * .75f;      // the same places in every pixel: an outline is covered evenly, not by luck
      float3 o, d; camera(C, F2(x + .5f + fx, y + .5f + fy), time, &r, &o, &d); float4 a, n; float3 c = path(S, o, d, time, &r, &a, &n, maxb);
      int bad = 0; for (int q = 0; q < 3; q++) bad |= (as_int(c[q]) & 0x7f800000) == 0x7f800000; if (bad) c = F3(0);
      float lm = max(c.x, max(c.y, c.z)), cap = 24.f; if (lm > cap) c *= cap / lm; A += c; float l = dot(c, F3(.3f, .6f, .1f)); A2 += l * l; fa += a; fn += n;
    }
    I.acc[i] += F4(A, k1 - k0); I.sq[i] += F4(A2); I.alb[i] += fa; I.nrm[i] += fn;
  }
}
// a first even pass measures the noise, the rest of the budget goes where the finished picture would show it (n ~ sigma)
void render(const Scene &S, Img &I, int spp, int maxb) {
  const int w = I.w, h = I.h, B = 16, nx = (w + B - 1) / B, ny = (h + B - 1) / B, base = spp < 12 ? spp : std::max(8, spp * 3 / 8);
  for (auto *q : {&I.acc, &I.sq, &I.alb, &I.nrm}) q->assign(w * h, F4(0));
  par(nx * ny, [&](int j) { tile(S, I, j % nx * B, j / nx * B, B, 0, base, maxb); }); if (base == spp) return;
  // Where two things meet inside a pixel it has no neighbours of its kind to share light with: the denoiser cannot help it, so it gets three times the paths
  std::vector<uint8_t> edge(w * h); std::vector<int> cost(nx * ny);
  par(h, [&](int y) { for (int x = 0; x < w; x++) { const int i = y * w + x; const float q = 1.f / base; float4 a = I.alb[i] * q, n = I.nrm[i] * q; float m = 1 - (dot(n.xyz, n.xyz) > .0001f ? length(n.xyz) : 1.f); bool e = m > .06f;
    for (int k = 0; k < 4 && !e; k++) { const int j = std::clamp(y + (k == 0) - (k == 1), 0, h - 1) * w + std::clamp(x + (k == 2) - (k == 3), 0, w - 1); float3 da = I.alb[j].xyz * q - a.xyz; const float z = I.nrm[j].w * q; e = dot(da, da) > .006f || fabs(z - n.w) > .06f * min(z, n.w); } edge[i] = a.w > 0 ? 6 : a.w < -.2f ? 5 : e ? 3 : 1; } });      // drops: every path takes another way through the water
  par(nx * ny, [&](int j) { int c = 0; for (int y = j / nx * B; y < std::min((j / nx + 1) * B, h); y++) for (int x = j % nx * B; x < std::min((j % nx + 1) * B, w); x++) c += edge[y * w + x]; cost[j] = c; });
  std::vector<float> e(nx * ny), g(nx * ny);
  par(nx * ny, [&](int j) {
    float s = 0; int m = 0; for (int y = j / nx * B; y < std::min((j / nx + 1) * B, h); y++) for (int x = j % nx * B; x < std::min((j % nx + 1) * B, w); x++) {
      int i = y * w + x; float q = 1.f / base, l = dot(I.acc[i].xyz, F3(.3f, .6f, .1f)) * q, v = max(I.sq[i].x * q - l * l, 0.f); s += min(sqrt(v) / (l + .06f) * (l > 6 ? .15f : 1.f), 4.f); m++; }
    e[j] = s / m;
  });
  for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) { float m = 0; for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) { int X = std::clamp(x + a, 0, nx - 1), Y = std::clamp(y + b, 0, ny - 1); m = max(m, e[Y * nx + X] * (a || b ? .6f : 1.f)); } g[y * nx + x] = m; }
  float lo = 0, hi = 1e5f; const int cap = spp * 5 / 2; auto cnt = [&](float k, int j) { return (int)clamp(g[j] * k, (float)base, (float)cap); };
  for (int it = 0; it < 40; it++) { float k = .5f * (lo + hi); double n = 0; for (int j = 0; j < nx * ny; j++) n += (double)base * w * h / (nx * ny) + (double)(cnt(k, j) - base) * cost[j]; if (n > (double)spp * w * h) hi = k; else lo = k; }
  std::vector<int> o(nx * ny); for (int j = 0; j < nx * ny; j++) o[j] = j; std::sort(o.begin(), o.end(), [&](int a, int b) { return g[a] > g[b]; });
  par(nx * ny, [&](int q) { int j = o[q], n = cnt(lo, j); tile(S, I, j % nx * B, j / nx * B, B, base, n, maxb, edge.data()); });
}
// a lone pixel whose brightness comes from one lucky sample is limited to what its neighbours show
void despeck(Img &I) {
  const int w = I.w, h = I.h; std::vector<float> L(w * h), s(w * h, 1.f); par(h, [&](int y) { for (int i = y * w; i < (y + 1) * w; i++) L[i] = dot(I.acc[i].xyz, F3(.3f, .6f, .1f)) / I.acc[i].w; });
  par(h, [&](int y) { for (int x = 0; x < w; x++) {
    int i = y * w + x; float n = I.acc[i].w, l = L[i]; if (l < .01f || I.sq[i].x / (l * l * n * n) < .06f) continue; float a = 0, b = 0, c = 0;
    for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) if (dx || dy) { float q = L[std::clamp(y + dy, 0, h - 1) * w + std::clamp(x + dx, 0, w - 1)]; if (q > a) c = b, b = a, a = q; else if (q > b) c = b, b = q; else if (q > c) c = q; }
    if (l > 1.1f * c) s[i] = 1.1f * c / l; } });
  par(h, [&](int y) { for (int i = y * w; i < (y + 1) * w; i++) if (s[i] < 1) { I.acc[i].xyz *= s[i]; I.sq[i] *= s[i] * s[i]; } });
}

// ------------------------------------------------------------------------------------------ denoiser: variance-guided joint non-local means
inline __m256 ld(const float *p) { return _mm256_loadu_ps(p); }
void varblur(const Img &I, const float *v, float *o) {
  const int w = I.w, h = I.h; float k[3] = {1, exp(-.35f), exp(-1.4f)}, sum = 0; for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) sum += k[std::abs(i)] * k[std::abs(j)];
  par(h, [&](int y) { std::vector<float> t(w + 4); float *q = t.data() + 2;
    for (int x = 0; x < w; x++) { float s = 0; for (int j = -2; j <= 2; j++) s += k[std::abs(j)] * v[std::clamp(y + j, 0, h - 1) * w + x]; q[x] = s; } q[-1] = q[-2] = q[0]; q[w] = q[w + 1] = q[w - 1];
    for (int x = 0; x < w; x++) o[y * w + x] = max((q[x - 2] + q[x + 2]) * k[2] + (q[x - 1] + q[x + 1]) * k[1] + q[x], .25f * sum * v[y * w + x]) / sum; });
}
// c: colour planes 0-2, variance 3 -> o ; features: albedo 4-6, normal 7-9, depth 10
void nlm(Img &I, const float *const *c, float *const *o, int R, float k, int step) {
  const int w = I.w, h = I.h, P = 16, band = 24, W = w + 2 * P; const float *lumA = I.b[11].data();
  static std::vector<float> lum; lum.resize(w * h); par(h, [&](int y) { for (int i = y * w; i < (y + 1) * w; i++) lum[i] = .3f * c[0][i] + .6f * c[1][i] + .1f * c[2][i]; });
  par((h + band - 1) / band, [&](int bnd) {
    const int y0 = bnd * band, y1 = min(y0 + band, h), n = y1 - y0; std::vector<float> E((n + 2) * W), S0(n * w), S1(n * w), S2(n * w), Wt(n * w), Va(n * w);
    for (int y = 0; y < n; y++) for (int x = 0; x < w; x++) { int i = (y0 + y) * w + x, j = y * w + x; S0[j] = c[0][i]; S1[j] = c[1][i]; S2[j] = c[2][i]; Wt[j] = 1; Va[j] = c[3][i]; }
    for (int dy = -R * step; dy <= R * step; dy += step) for (int dx = -R * step; dx <= R * step; dx += step) {
      if (!dx && !dy) continue; int xa = max(0, -dx), xb = min(w, w - dx);
      for (int y = -1; y <= n; y++) {                              // squared difference minus what the noise explains
        int Y = std::clamp(y0 + y, 0, h - 1), Z = std::clamp(Y + dy, 0, h - 1); const float *l0 = &lum[Y * w], *l1 = &lum[Z * w] + dx, *v0 = c[3] + Y * w, *v1 = c[3] + Z * w + dx, *z = &I.b[16][Y * w]; float *e = &E[(y + 1) * W + P];
        for (int x = xa; x < xb; x++) { float q = l0[x] - l1[x], kk = k * z[x]; e[x] = (q * q - (v0[x] + min(v0[x], v1[x]))) / (1e-5f + kk * kk * (v0[x] + v1[x])); } e[xa - 1] = e[xa]; e[xb] = e[xb - 1];
      }
      for (int y = 0; y < n; y++) {
        int Y = y0 + y, Z = Y + dy; if (Z < 0 || Z >= h) continue; const float *e0 = &E[y * W + P], *e1 = e0 + W, *e2 = e1 + W; const int a = Y * w, b = Z * w + dx; int j = y * w; const float *A0 = &I.b[4][0], *A1 = &I.b[5][0], *A2 = &I.b[6][0], *N0 = &I.b[7][0], *N1 = &I.b[8][0], *N2 = &I.b[9][0], *D = &I.b[10][0];
        for (int x = xa; x < xb; x += 8) {
          int m = min(8, xb - x); __m256i mk = _mm256_cmpgt_epi32(_mm256_set1_epi32(m), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)); auto L = [&](const float *p) { return _mm256_maskload_ps(p, mk); };
          auto sq = [](__m256 q) { return _mm256_mul_ps(q, q); }; __m256 fa = _mm256_add_ps(sq(_mm256_sub_ps(L(A0 + a + x), L(A0 + b + x))), _mm256_add_ps(sq(_mm256_sub_ps(L(A1 + a + x), L(A1 + b + x))), sq(_mm256_sub_ps(L(A2 + a + x), L(A2 + b + x)))));
          fa = _mm256_mul_ps(fa, L(lumA + a + x)); __m256 fn = _mm256_add_ps(sq(_mm256_sub_ps(L(N0 + a + x), L(N0 + b + x))), _mm256_add_ps(sq(_mm256_sub_ps(L(N1 + a + x), L(N1 + b + x))), sq(_mm256_sub_ps(L(N2 + a + x), L(N2 + b + x)))));
          __m256 za = L(D + a + x), zb = L(D + b + x), dz = _mm256_div_ps(_mm256_sub_ps(za, zb), _mm256_fmadd_ps(_mm256_min_ps(za, zb), _mm256_set1_ps(.03f), _mm256_set1_ps(.01f)));
          __m256 f = _mm256_fmadd_ps(fn, _mm256_set1_ps(14.f), _mm256_fmadd_ps(_mm256_mul_ps(dz, dz), _mm256_set1_ps(.15f), fa)); __m256 ok = _mm256_and_ps(_mm256_cmp_ps(f, _mm256_set1_ps(7.f), _CMP_LE_OQ), _mm256_castsi256_ps(mk)); if (!_mm256_movemask_ps(ok)) continue;
          auto row = [&](const float *e) { return _mm256_add_ps(ld(e + x - 1), _mm256_add_ps(ld(e + x), ld(e + x + 1))); }; __m256 d = _mm256_mul_ps(_mm256_add_ps(row(e0), _mm256_add_ps(row(e1), row(e2))), _mm256_set1_ps(1 / 9.f));
          __m256 wt = _mm256_and_ps(vexp(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_add_ps(_mm256_max_ps(d, _mm256_setzero_ps()), f))), ok);
          auto add = [&](std::vector<float> &s, __m256 v) { float *p = &s[j + x]; _mm256_maskstore_ps(p, mk, _mm256_add_ps(_mm256_maskload_ps(p, mk), v)); };
          add(S0, _mm256_mul_ps(wt, L(c[0] + b + x))); add(S1, _mm256_mul_ps(wt, L(c[1] + b + x))); add(S2, _mm256_mul_ps(wt, L(c[2] + b + x))); add(Wt, wt); add(Va, _mm256_mul_ps(_mm256_mul_ps(wt, wt), L(c[3] + b + x)));
        }
      }
    }
    for (int y = 0; y < n; y++) for (int x = 0; x < w; x++) { int i = (y0 + y) * w + x, j = y * w + x; float q = 1 / Wt[j]; o[0][i] = S0[j] * q; o[1][i] = S1[j] * q; o[2][i] = S2[j] * q; o[3][i] = Va[j] * q * q; }
  });
}
inline float4 bil(const float4 *s, int w, int h, float x, float y) { x = clamp(x, 0.f, w - 1.001f); y = clamp(y, 0.f, h - 1.001f); int i = (int)x, j = (int)y; x -= i; y -= j; return mix(mix(s[j * w + i], s[j * w + i + 1], x), mix(s[(j + 1) * w + i], s[(j + 1) * w + i + 1], x), y); }
float3 white = F3(1);                                              // how far the camera corrects the colour of today's light
inline float3 tone(float3 c) {
  float l = dot(c, F3(.25f, .65f, .10f)); c = max(mix(F3(l), c, 1.10f), F3(0)) * mix(F3(.93f, 1.0f, 1.10f), F3(1.03f, 1.0f, .96f), smoothstep(.02f, .5f, l));      // cool shadows, warm highlights
  c = clamp(c * (2.30f * c + .16f) / (c * (2.25f * c + .62f) + .22f), F3(0), F3(1)); for (int k = 0; k < 3; k++) c[k] = c[k] < .0031308f ? 12.92f * c[k] : 1.055f * pow(c[k], 1 / 2.4f) - .055f; return c;
}
void bloom(Img &I, float ex) {                                    // light spread inside the lens: a little of everything (veil), much more around what is too bright for the picture. ex: exposure, for "too bright" is meant after it
  int W = I.w, H = I.h; const float4 *p = I.fin.data(); int ws[8], hs[8], n = 7;
  for (int l = 0; l < n; l++) {
    int w = W, h = H; W /= 2; H /= 2; ws[l] = W; hs[l] = H; I.pyr[l].resize(W * H); float4 *d = I.pyr[l].data(); const float4 *s = p; bool first = l == 0;
    par(H, [&, w, h, W, H](int y) { for (int x = 0; x < W; x++) { float4 a = F4(0); for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++) { float4 q = s[std::clamp(2 * y + j, 0, h - 1) * w + std::clamp(2 * x + i, 0, w - 1)]; float k = (i == 0 || i == 1 ? 3 : 1) * (j == 0 || j == 1 ? 3 : 1); if (first) { const float m = max(q.x, max(q.y, q.z)); q *= (.07f + .93f * smoothstep(.9f, 3.5f, m * ex)) * min(1.f, 40.f / (m * ex + 1e-6f)); } a += q * k; } d[y * W + x] = a / 64.f; } }); p = d;
  }
  for (int l = n - 1; l > 0; l--) {
    const float4 *s = I.pyr[l].data(); float4 *d = I.pyr[l - 1].data(); int w = ws[l], h = hs[l], W = ws[l - 1], H = hs[l - 1];
    par(H, [&](int y) { for (int x = 0; x < W; x++) { float fx = (x + .5f) * w / W - .5f, fy = (y + .5f) * h / H - .5f; float4 a = F4(0); for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) a += bil(s, w, h, fx + i, fy + j) * ((2 - std::abs(i)) * (2 - std::abs(j)) / 16.f); d[y * W + x] += a * .85f; } });
  }
}
// Rain and snow in front of the camera. A drop crosses a pixel for a fraction of the exposure: that share is computed exactly for every pixel its trail touches,
// so there is nothing left to chance and no speck to filter. What a drop shows is the light it scatters towards the lens (geometric optics: mostly forwards).
void streaks(Img &I) {
  const int n = (int)I.fall.size() / 7, w = I.w, h = I.h; if (!n || !I.S) return; const Scene &S = *I.S; const Cam *C = S.C; struct Tr { float x0, y0, x1, y1, z, R, a; float3 L; float bg; }; std::vector<Tr> q(n);
  const View V[2] = {view(C, 0), view(C, 1)}; const float px = h / (2 * V[0].ty), g = I.snow ? .15f : .86f;
  par(n, [&](int i) {
    const float *f = &I.fall[7 * i]; Tr &t = q[i]; t.a = 0; float2 s[2]; float z[2];
    for (int k = 0; k < 2; k++) { float3 e = F3(f[3 * k], f[3 * k + 1], f[3 * k + 2]) - V[k].e; z[k] = dot(e, V[k].f); if (z[k] < .3f) return; s[k] = F2(w * .5f + dot(e, V[k].rt) / z[k] * px, h * .5f - dot(e, V[k].u) / z[k] * px); }
    t.z = .5f * (z[0] + z[1]); const float r = f[6] * px / t.z, coc = V[0].lens * fabs(1 / t.z - 1 / V[0].fd) * px; t.R = sqrt(r * r + .8f + coc * coc); t.x0 = s[0].x; t.y0 = s[0].y; t.x1 = s[1].x; t.y1 = s[1].y;
    const float l = length(s[1] - s[0]); t.a = PI * r * r / (4 / 3.f * t.R * l + PI * .5f * t.R * t.R); if (std::max(s[0].x, s[1].x) < -t.R || std::min(s[0].x, s[1].x) > w + t.R || std::max(s[0].y, s[1].y) < -t.R || std::min(s[0].y, s[1].y) > h + t.R) { t.a = 0; return; }
    const float3 p = F3(f[0], f[1], f[2]), d = normalize(p - V[0].e), u = normalize(cross(d, F3(.3f, 1, .2f))), v = cross(d, u); float3 L = F3(0); float bg = 0; const int K = 12;
    for (int k = 0; k < K; k++) { float c = (1 - g * g) / (1 - g + 2 * g * (k + .5f) / K); c = (1 + g * g - c * c) / (2 * g); float a = k * 2.399963f + i, m = sqrt(max(1 - c * c, 0.f)); float3 o = d * c + (u * cos(a) + v * sin(a)) * m; if (o.y > .15f) L += min(sky(o), F3(20)); else if (I.snow) L += skymap_amb() * (.5f / PI); else bg += 1; }
    L = L / (float)K; t.bg = bg / K;
    for (int k = 0; k < S.nl; k++) { const Light &li = S.L[k]; float3 e = li.c.xyz - p; float D = length(e); e = e / D; float c = max(-dot(S.LN[k], e), 0.f), m = dot(d, e), den = 1 + g * g - 2 * g * m; L += li.e.xyz * (li.c.w * c / (D * D) * (1 - g * g) / (4 * PI * den * sqrt(den))); }
    t.L = L * (I.snow ? .9f : .95f);
  });
  const int B = 16; par((h + B - 1) / B, [&](int b) { const int y0 = b * B, y1 = std::min(y0 + B, h);
    for (const Tr &t : q) { if (t.a <= 0) continue; const int ya = std::max(y0, (int)(std::min(t.y0, t.y1) - t.R)), yb = std::min(y1, (int)(std::max(t.y0, t.y1) + t.R) + 1), xa = std::max(0, (int)(std::min(t.x0, t.x1) - t.R)), xb = std::min(w, (int)(std::max(t.x0, t.x1) + t.R) + 1);
      const float ex = t.x1 - t.x0, ey = t.y1 - t.y0, l2 = ex * ex + ey * ey + 1e-6f;
      for (int y = ya; y < yb; y++) for (int x = xa; x < xb; x++) { const float X = x + .5f - t.x0, Y = y + .5f - t.y0, u = clamp((X * ex + Y * ey) / l2, 0.f, 1.f), dx = X - u * ex, dy = Y - u * ey, k = 1 - (dx * dx + dy * dy) / (t.R * t.R); if (k <= 0) continue;
        const int i = y * w + x; if (I.nrm[i].w / I.acc[i].w < t.z) continue; const float a = min(t.a * k, .95f); float3 c = I.fin[i].xyz; I.fin[i] = F4(c * (1 - a) + (t.L + c * t.bg) * a, 1); } } });
}
// denoised linear picture -> I.fin
void resolve(Img &I, float k, bool denoise, float keep) {
  const int w = I.w, h = I.h, n = w * h; for (auto &b : I.b) b.resize(n); I.fin.resize(n); if (denoise) despeck(I);
  // How many paths of a pixel meet a drop is partly luck. Taken as it is, that luck would make neighbours look like different things and keep the filter away: near drops the guides are averaged first
  // The same holds out of focus: which leaf or which piece of sky a path meets there is luck too
  std::vector<float4> ga(I.alb), gn(I.nrm); if (denoise && I.S) { const View V = view(I.S->C, .5f); const float px = V.lens * h / (2 * V.ty); par(h, [&](int y) { for (int i = y * w; i < (y + 1) * w; i++) if (px * fabs(1 / max(I.nrm[i].w / I.acc[i].w, .05f) - 1 / V.fd) > 1.5f) I.alb[i].w = max(I.alb[i].w, 1e-3f); }); }
  if (denoise) par(h, [&](int y) { for (int x = 0; x < w; x++) { const int i = y * w + x; if (I.alb[i].w <= 0) continue; float4 a = F4(0), m = F4(0); float s = 0;
    for (int dy = -3; dy <= 3; dy++) for (int dx = -3; dx <= 3; dx++) { const int j = std::clamp(y + dy, 0, h - 1) * w + std::clamp(x + dx, 0, w - 1); if (I.alb[j].w <= 0) continue; const float k = exp(-.2f * (dx * dx + dy * dy)) / I.acc[j].w; a += I.alb[j] * k; m += I.nrm[j] * k; s += k * I.acc[j].w; } ga[i] = a * (I.acc[i].w / s); gn[i] = m * (I.acc[i].w / s); } });
  par(h, [&](int y) { for (int i = y * w; i < (y + 1) * w; i++) {
    float q = 1 / I.acc[i].w; float3 A = ga[i].xyz * q + .045f, col = I.acc[i].xyz * q; float l = dot(col, F3(.3f, .6f, .1f)), v = max(I.sq[i].x * q - l * l, 0.f) * q, la = 1 / (.3f / A.x + .6f / A.y + .1f / A.z); float4 N = gn[i] * q;
    for (int c = 0; c < 3; c++) I.b[c][i] = col[c] / A[c], I.b[4 + c][i] = A[c], I.b[7 + c][i] = N[c]; I.b[3][i] = v / (la * la); I.b[10][i] = N.w; I.b[11][i] = 1 / ((.0008f + .02f * dot(A, A)) * (ga[i].w > 0 && denoise ? 8.f : 1.f)); } });
  par(h, [&](int y) { for (int i = y * w; i < (y + 1) * w; i++) I.b[16][i] = I.b[10][i] > 45 ? 1.8f : 1 - .72f * clamp(-1.5f * I.alb[i].w / I.acc[i].w, 0.f, 1.f); });      // every hair is a line of its own: hardly anything is shared there
  float *a[4] = {I.b[0].data(), I.b[1].data(), I.b[2].data(), I.b[3].data()}, *t[4] = {I.b[12].data(), I.b[13].data(), I.b[14].data(), I.b[3].data()}; float *var = I.b[15].data();
  if (denoise) {
    static std::vector<float> v2; v2.resize(n); const bool big = h > 1500; int st[4] = {1, 2, 5, 11}, R[4] = {big ? 3 : 4, 3, 3, 3}; float ks[4] = {1, .8f, .6f, .5f};      // four times the pixels: what one grain of noise covers must be looked at over the same part of the picture
    for (int p = 0; p < (big ? 4 : 3); p++) { varblur(I, I.b[3].data(), var); const float *in[4] = {a[0], a[1], a[2], var}; float *o[4] = {t[0], t[1], t[2], v2.data()}; nlm(I, in, o, R[p], k * ks[p], st[p]); std::swap(I.b[3], v2); for (int c = 0; c < 3; c++) std::swap(a[c], t[c]); }
  }
  par(h, [&](int y) { for (int i = y * w; i < (y + 1) * w; i++) { float3 r = I.acc[i].xyz / I.acc[i].w, c = F3(a[0][i], a[1][i], a[2][i]) * F3(I.b[4][i], I.b[5][i], I.b[6][i]); I.fin[i] = F4(mix(c, r, denoise ? keep : 1.f), 1); } }); streaks(I);
}
// Neighbouring pictures of one take show the same walls, ground and sky again, traced with other paths. Each is carried over to where the camera of this picture sees it;
// what does not agree with the surroundings here (somebody moved) is limited to what is seen here. px: n pictures of 8 bit, C: their cameras, z: distances of picture m
void merge(int w, int h, int n, int m, const uint8_t *const *px, const Cam *C, const float *z, uint8_t *out) {
  std::vector<View> V(n); for (int k = 0; k < n; k++) V[k] = view(&C[k], .3f); const uint8_t *a = px[m];
  par(h, [&](int y) { for (int x = 0; x < w; x++) {
    float mu[3] = {0, 0, 0}, sd[3] = {0, 0, 0}; for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) { const uint8_t *q = a + 3 * ((size_t)std::clamp(y + j, 0, h - 1) * w + std::clamp(x + i, 0, w - 1)); for (int c = 0; c < 3; c++) mu[c] += q[c], sd[c] += (float)q[c] * q[c]; }
    for (int c = 0; c < 3; c++) mu[c] /= 25, sd[c] = 1.2f * sqrt(max(sd[c] / 25 - mu[c] * mu[c], 0.f)) + 1.5f;
    const size_t o = 3 * ((size_t)y * w + x); float s[3] = {(float)a[o], (float)a[o + 1], (float)a[o + 2]}, W = 1; const View &v = V[m]; const float t = z[(size_t)y * w + x];
    const float3 d = normalize(v.f + v.rt * ((2 * (x + .5f) / w - 1) * v.tx) + v.u * ((1 - 2 * (y + .5f) / h) * v.ty)), P = v.e + d * (t > 58 ? 1e5f : t);
    for (int k = 0; k < n; k++) { if (k == m) continue; const View &u = V[k]; const float3 q = P - u.e; const float D = dot(q, u.f); if (D < .1f) continue;
      const float X = (dot(q, u.rt) / (D * u.tx) + 1) * .5f * w - .5f, Y = (1 - dot(q, u.u) / (D * u.ty)) * .5f * h - .5f; if (!(X >= 1 && Y >= 1 && X < w - 2.01f && Y < h - 2.01f)) continue;
      float far = 0; { const int a = (int)(X + .5f), b = (int)(Y + .5f); float e[3] = {0, 0, 0}; for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) { const uint8_t *r = px[k] + 3 * ((size_t)std::clamp(b + j, 0, h - 1) * w + std::clamp(a + i, 0, w - 1)); for (int c = 0; c < 3; c++) e[c] += r[c]; } for (int c = 0; c < 3; c++) far = max(far, fabs(e[c] / 25 - mu[c])); }
      const float g = exp(-far * far / 16); if (g < .02f) continue;      // something else is there in that picture: somebody moved, nothing to learn from it
      const int i = (int)X, j = (int)Y; const float fx = X - i, fy = Y - j; auto cr = [](float f, float *r) { r[0] = f * (-.5f + f * (1 - .5f * f)); r[1] = 1 + f * f * (1.5f * f - 2.5f); r[2] = f * (.5f + f * (2 - 1.5f * f)); r[3] = f * f * (.5f * f - .5f); }; float gx[4], gy[4]; cr(fx, gx); cr(fy, gy);
      for (int c = 0; c < 3; c++) { float e = 0; for (int b = 0; b < 4; b++) { const uint8_t *r = px[k] + 3 * ((size_t)(j + b - 1) * w + i - 1) + c; e += gy[b] * (gx[0] * r[0] + gx[1] * r[3] + gx[2] * r[6] + gx[3] * r[9]); } s[c] += g * clamp(e, mu[c] - sd[c], mu[c] + sd[c]); } W += g; }
    const uint q = hash((uint)(o * 7919 + m)); for (int c = 0; c < 3; c++) out[o + c] = (uint8_t)clamp(s[c] / W + (W > 1 ? ((q >> (8 * c)) & 255) / 255.f : .5f), 0.f, 255.f); } });
}
void finish(Img &I, float expo, float blm, int frame, const float *fade, float k, bool denoise, float keep, uint8_t *out) {
  const int w = I.w, h = I.h; resolve(I, k, denoise, keep); bloom(I, expo); const float4 *bl = I.pyr[0].data();
  if (out) par(h, [&](int y) { for (int x = 0; x < w; x++) {
    int i = y * w + x; float2 uv = (F2((x + .5f) / w, (y + .5f) / h) - .5f) * F2((float)w / h, 1); float3 c = (I.fin[i].xyz + bil(bl, w / 2, h / 2, x * .5f - .25f, y * .5f - .25f).xyz * blm) * white * (expo * (1 - .30f * smoothstep(.15f, 1.15f, dot(uv, uv))));
    float l = dot(c, F3(.25f, .65f, .10f)); c = tone(c); uint q = hash(i * 7919 + frame * 104729); (void)l;
    c = mix(c, F3(fade[0], fade[1], fade[2]), fade[3]); c = clamp(c * 255.f + ((hash(q + 5) & 0xffff) / 65535.f - .5f), F3(0), F3(255)); for (int k = 0; k < 3; k++) out[i * 3 + k] = (uint8_t)(c[k] + .5f); } });
}
}
