// Light transport of the stadium, stored instead of a finished picture. Light is linear: what a point sends to the camera is a fixed set of numbers
// (how much of each direction of the sky reaches it, straight and after bounces) times whatever the sky happens to be.
//  measure(): the heavy part, once and for all weathers (this is what can be computed on other machines)
//  relight(): any sky, sun, lamps, water, snow -> picture, a fraction of a second, in the background while the game runs
#pragma once
#include "film.h"
#include <atomic>
#include <mutex>
namespace e {
constexpr int SS = 4, NT = 24;                               // surface samples per pixel; 9 straight + 4 x rgb bounced + rgb lamps
struct Samp { uint8_t a[3], kind; int8_t n[3]; uint8_t rough; float t; uint8_t lvl, tr, ty, pad; };       // kind: 0 surface, 1 glowing bulb, 2 lamp panel, 3 sky, 4 metal, 5 court
struct Layer { int n = 0; std::vector<Samp> s; std::vector<uint16_t> T; };
struct Look {                                                 // one finished state of the light, ready to be swapped in
  std::vector<uint16_t> col; std::vector<float> dep; std::vector<float4> kd, coat, nr, env[2]; std::vector<uint8_t> sway; float3 hz, cord, tape[2], flake; Light L[8]; int nl = 0; float expo = 1, fogd = 0;
};
struct Lamp { float4 sh[9]; float3 beam, sun; float sunT, lamps, expo, snowlight; };

inline void sh9(float3 d, float *y) { y[0] = .282095f; y[1] = .488603f * d.y; y[2] = .488603f * d.z; y[3] = .488603f * d.x; y[4] = 1.092548f * d.x * d.y; y[5] = 1.092548f * d.y * d.z; y[6] = .315392f * (3 * d.y * d.y - 1); y[7] = 1.092548f * d.x * d.z; y[8] = .546274f * (d.z * d.z - d.x * d.x); }
inline float3 oct(float x, float y) { float z = 1 - fabs(x) - fabs(y); if (z < 0) { float a = (1 - fabs(y)) * (x >= 0 ? 1 : -1), b = (1 - fabs(x)) * (y >= 0 ? 1 : -1); x = a; y = b; } return normalize(F3(x, z, y)); }
constexpr float SX[SS] = {-.125f, .375f, -.375f, .125f}, SY[SS] = {-.375f, -.125f, .125f, .375f};

struct Relight {
  static constexpr int EN = 48;
  int W = 0, H = 0, w2 = 0, h2 = 0; float tx, ty; float3 eye, f, rt, u; Layer A, M, P; std::vector<uint8_t> vis[3]; float3 vsun = F3(0); std::vector<float4> mir; std::vector<std::vector<float4>> mp; Img I; float expo = 0;
  float3 dir(float x, float y) const { return normalize(f + rt * ((2 * x / W - 1) * tx) + u * ((1 - 2 * y / H) * ty)); }
};

inline bool see(const Scene &S, float3 o, float3 d, Hit *h) {
  float tg = ground_t(o, d); trace(S, o, d, tg, 0, h); while (S.skip && h->prim >= 0 && ((S.g[h->geo].I[h->prim].w & 255) == S.skip || (S.g[h->geo].I[h->prim].w & 255) == S.skip + 1)) { float a = h->t + 1e-3f; Hit q; trace(S, o + d * a, d, tg < INF ? tg - a : INF, 0, &q); q.t += a; *h = q; }
  if (h->prim < 0 && tg < INF) h->prim = -2, h->t = tg; return h->prim != -1;
}
inline Samp sample_of(const Scene &S, float3 o, float3 d, Surf *s) {
  Samp q; memset(&q, 0, sizeof q); Hit h; bool hit = see(S, o, d, &h); float tl = hit ? h.t : 1e6f; int li; float3 E; float2 uv;
  if (hit_lights(S, o, d, &tl, &li, &E, &uv) && !(S.L[li].e.w > 0)) { q.kind = 2; q.t = tl; float2 gq = (uv * .5f + .5f) * F2(10, 6), gf = fabs(gq - floor(gq) - .5f); q.a[0] = (uint8_t)(255 * mix(.45f, smoothstep(.46f, .30f, length(gf)), smoothstep(12.f, 5.f, tl))); return q; }
  if (!hit) { q.kind = 3; q.t = 1e6f; return q; } shade(S, o, d, h, 0, s); q.t = h.t; q.kind = s->type == T_EMIT ? 1 : s->type == T_GLASS ? 4 : s->metal > .5f ? 4 : h.prim == -2 ? 5 : 0; if (s->type == T_GLASS) s->col = F3(.55f), s->rough = .1f;
  if (q.kind == 1) { float m = max(s->em.x, max(s->em.y, s->em.z)) + 1e-6f; for (int k = 0; k < 3; k++) q.a[k] = (uint8_t)(255 * s->em[k] / m); return q; }
  for (int k = 0; k < 3; k++) q.a[k] = (uint8_t)clamp(sqrt(max(s->col[k], 0.f)) * 255 + .5f, 0.f, 255.f), q.n[k] = (int8_t)clamp(s->n[k] * 127, -127.f, 127.f); q.rough = (uint8_t)(clamp(s->rough, 0.f, 1.f) * 255); q.lvl = (uint8_t)(clamp(s->lvl, 0.f, 1.f) * 255); q.tr = (uint8_t)clamp(s->trans * 127, 0.f, 255.f); q.ty = s->type; return q;
}
// light that arrives at a point, as response to the sky's harmonics and to the lamps
void transfer(const Scene &S, float3 p, float3 n, float3 ng, float tr, int spp, uint sd, float *T) {
  for (int k = 0; k < NT; k++) T[k] = 0; Rng r{hash(sd + 5), hash(sd * 7 + 1) | 1, hash(sd), 0, 0, 0}; raw(&r); float y[9];
  for (int k = 0; k < spp; k++) {
    r.idx = k; r.dim = 0; float3 o = p, m = n, g = ng; float3 thr = F3(1); if (tr > 0 && (k & 1)) m = -m, g = -g, thr *= tr; if (tr > 0) thr *= 1.f;
    for (int b = 0; b < 4; b++) {
      { float3 ld, E; float lt, lp; int li; if (light_sample(S, o, &r, &ld, &lt, &E, &lp, &li)) { float c = dot(m, ld); if (c > 0) { float3 q = min(thr * E * (c / PI / lp), F3(4)); if (max(q.x, max(q.y, q.z)) > 1e-4f) q *= shadow(S, o + g * 2e-3f, ld, lt - .02f, 0), T[21] += q.x, T[22] += q.y, T[23] += q.z; } } }
      float a = rnd(&r), q = rnd(&r) * 2 * PI, s = sqrt(a); float3 t, v; basis(m, &t, &v); float3 d = t * (s * cos(q)) + v * (s * sin(q)) + m * sqrt(1 - a); if (dot(d, g) <= 0) break; Hit h;
      if (!see(S, o + g * 2e-3f, d, &h)) { sh9(d, y); if (b == 0) for (int i = 0; i < 9; i++) T[i] += thr.x * y[i]; else for (int i = 0; i < 4; i++) for (int c = 0; c < 3; c++) T[9 + 3 * i + c] += thr[c] * y[i]; break; }
      if (b == 3) break; Surf s2; shade(S, o, d, h, 0, &s2); if (s2.type == T_EMIT) break; thr *= s2.metal > .5f ? F3(.45f) : s2.col; float mx = max(thr.x, max(thr.y, thr.z)); if (b > 0) { float z = clamp(mx * 1.6f, .1f, 1.f); if (raw(&r) > z) break; thr /= z; }
      o = o + g * 2e-3f + d * h.t; m = g = dot(s2.ng, d) < 0 ? s2.ng : -s2.ng; r.dim = 0; r.idx = hash(k * 31 + b * 977 + sd); }
  }
  float q = (tr > 0 ? 2.f : 1.f) / spp; for (int k = 0; k < NT; k++) T[k] *= q;
}
inline void put(uint16_t *o, const float *T) { for (int k = 0; k < NT; k += 8) _mm_storeu_si128((__m128i *)(o + k), _mm256_cvtps_ph(_mm256_loadu_ps(T + k), 0)); }
inline void get(const uint16_t *o, float *T) { for (int k = 0; k < NT; k += 8) _mm256_storeu_ps(T + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + k)))); }

// the heavy job. rows [y0, y1) of the half-resolution grid, so that several machines can share it
void measure(Relight &R, Scene &S, int spp, int y0, int y1) {
  Cam *C = S.C; if (!R.W) { View v = view(C, 0); R.W = C->dim.x & ~1; R.H = C->dim.y & ~1; R.w2 = R.W / 2; R.h2 = R.H / 2; R.eye = v.e; R.f = v.f; R.rt = v.rt; R.u = v.u; R.tx = v.tx; R.ty = v.ty; R.A.s.resize((size_t)R.W * R.H * SS); R.A.T.assign((size_t)R.w2 * R.h2 * NT, 0); R.M.s.resize((size_t)R.w2 * R.h2); R.M.T.assign((size_t)R.w2 * R.h2 * NT, 0); }
  const int W = R.W, w2 = R.w2;
  par(y1 - y0, [&](int j) { int y = y0 + j; float T[NT]; Surf s; for (int x = 0; x < w2; x++) {
    for (int q = 0; q < 4; q++) { int X = 2 * x + (q & 1), Y = 2 * y + (q >> 1); for (int k = 0; k < SS; k++) R.A.s[((size_t)Y * W + X) * SS + k] = sample_of(S, R.eye, R.dir(X + .5f + SX[k], Y + .5f + SY[k]), &s); }
    const size_t i = (size_t)y * w2 + x; float3 d = R.dir(2 * x + 1, 2 * y + 1); Samp c = sample_of(S, R.eye, d, &s); Samp &m = R.M.s[i]; memset(&m, 0, sizeof m); m.kind = 255; if (c.kind == 1 || c.kind == 2 || c.kind == 3) continue; bool leaf = s.type == T_PLASTIC && s.trans > .9f;
    float3 ng = dot(s.ng, d) < 0 ? s.ng : -s.ng, n = dot(s.n, ng) > .1f ? s.n : ng; if (c.kind == 5) n = F3(0, 1, 0); transfer(S, s.p, n, ng, leaf ? s.trans : 0, spp, (uint)i + 1, T); put(&R.A.T[i * NT], T);
    if (c.kind == 5) { float3 o = s.p + F3(0, 1e-3f, 0), e = F3(d.x, -d.y, d.z); m = sample_of(S, o, e, &s); if (m.kind == 0 || m.kind == 4) { bool lf = s.type == T_PLASTIC && s.trans > .9f; float3 g = dot(s.ng, e) < 0 ? s.ng : -s.ng; transfer(S, s.p, dot(s.n, g) > .1f ? s.n : g, g, lf ? s.trans : 0, std::max(8, spp / 2), (uint)i * 3 + 7, T); put(&R.M.T[i * NT], T); } }
  } });
}
void measure_probes(Relight &R, Scene &S, int spp) {
  const int N = Relight::EN; R.P.s.resize(2 * N * N); R.P.T.assign((size_t)2 * N * N * NT, 0); par(2 * N * N, [&](int i) { float T[NT]; Surf s; int k = i % (N * N); float3 o = F3(0, 1.f, i >= N * N ? 11.f : -11.f), d = oct((k % N + .5f) / N * 2 - 1, (k / N + .5f) / N * 2 - 1); Samp &q = R.P.s[i]; q = sample_of(S, o, d, &s); if (q.kind == 0 || q.kind >= 4) { float3 g = dot(s.ng, d) < 0 ? s.ng : -s.ng; transfer(S, s.p, q.kind == 5 ? g : s.n, g, 0, spp * 4, i + 99, T); put(&R.P.T[(size_t)i * NT], T); } });
}
// noise out of the stored light: neighbours on the same surface see the same sky
void smooth_transfer(Relight &R) {
  const int w = R.w2, h = R.h2; std::vector<uint16_t> t(R.A.T.size());
  for (int lay = 0; lay < 2; lay++) { auto &TT = lay ? R.M.T : R.A.T; auto key = [&](size_t i, int x, int y) -> const Samp & { return lay ? R.M.s[i] : R.A.s[((size_t)(2 * y) * R.W + 2 * x) * SS + 3]; };
    for (int st : {1, 2, 4}) { par(h, [&](int y) { float T[NT], a[NT]; for (int x = 0; x < w; x++) { size_t i = (size_t)y * w + x; const Samp &c = key(i, x, y); if (c.kind == 3 || c.kind == 255 || c.kind == 1 || c.kind == 2) { memcpy(&t[i * NT], &TT[i * NT], NT * 2); continue; } float ws = 0; for (float &q : a) q = 0;
      for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) { int X = x + dx * st, Y = y + dy * st; if (X < 0 || Y < 0 || X >= w || Y >= h) continue; size_t j = (size_t)Y * w + X; const Samp &q = key(j, X, Y); if (q.kind != c.kind || q.ty != c.ty) continue; float dz = fabs(q.t - c.t) / (c.t * (c.kind == 5 ? .25f : .02f)), dn = 0; for (int k = 0; k < 3; k++) { float e = (q.n[k] - c.n[k]) / 127.f; dn += e * e; }
        float W = exp(-dz - (c.kind == 5 ? 0 : dn * (c.ty == T_PLASTIC && c.tr > 100 ? .8f : 9.f)) - (dx * dx + dy * dy) * .25f); if (W < .02f) continue; get(&TT[j * NT], T); for (int k = 0; k < NT; k++) a[k] += T[k] * W; ws += W; }
      for (float &q : a) q /= ws; put(&t[i * NT], a); } }); std::swap(TT, t); } }
}

// ------------------------------------------------------------------------------------------ any light
inline float3 sq3(const uint8_t *a) { const float k = 1 / 255.f; float3 c = F3(a[0] * k, a[1] * k, a[2] * k); return c * c; }
struct Lit { float3 dir, ind, lamp; };
inline Lit gather(const float *T, const Lamp &Q, const float3 *si) {
  float4 d = F4(0); for (int i = 0; i < 9; i++) d += Q.sh[i] * T[i]; float3 n = F3(0); for (int i = 0; i < 4; i++) n += F3(T[9 + 3 * i], T[10 + 3 * i], T[11 + 3 * i]) * si[i]; return {max(d.xyz, F3(0)), max(n, F3(0)) * Q.snowlight, F3(T[21], T[22], T[23]) * Q.lamps};
}
// one stored surface under the present light; d: view ray, v: share of the sun it sees
// mirror image of a lamp panel in a surface of roughness a: the reflected ray meets the panel's plane; the lobe (long towards the viewer, narrow across) smears its edges
inline float3 panels(const Light *L, const float3 *LN, int nl, float3 p, float3 d, float3 n, float a) {
  float3 r = d - n * (2 * dot(d, n)), out = F3(0); auto f = [](float x) { return .5f * x / sqrt(1 + x * x); }; for (int k = 0; k < nl; k++) { if (L[k].e.w > 0) continue; float c = dot(r, LN[k]); if (c > -.02f) continue; float t = dot(L[k].c.xyz - p, LN[k]) / c; if (t <= 0) continue; float3 h = p + r * t - L[k].c.xyz;
    const float lu = length(L[k].u.xyz), lv = length(L[k].v.xyz), x = dot(h, L[k].u.xyz) / (lu * lu), y = dot(h, L[k].v.xyz) / (lv * lv), s = 1.5f * a * t + .02f, su = s * max(fabs(d.y), .05f) / lu, sv = s / (lv * max(-c, .2f)); out += L[k].e.xyz * ((f((x + 1) / su) - f((x - 1) / su)) * (f((y + 1) / sv) - f((y - 1) / sv))); }
  return out;
}
inline float3 show(const Cam *C, const Samp &q, const float *T, const Lamp &Q, const float3 *si, float3 d, float v, float3 p, float *film, float3 *kd, float *ca) {
  if (q.kind == 3) return sky(d); if (q.kind == 2) return Q.lamps > 0 ? F3(1.f, .97f, .92f) * (Q.lamps * 14.f * (.35f + .65f * q.a[0] / 255.f)) : Q.sh[0].xyz * .02f; if (q.kind == 1) return F3(q.a[0], q.a[1], q.a[2]) / 255.f * (Q.lamps * 1.2f + .001f);
  const bool tree = q.ty == T_PLASTIC && q.tr > 120; float3 lc = sq3(q.a); if (tree) { const float u = (hash((uint8_t)q.n[0] * 7919 + (uint8_t)q.n[1] * 104729 + (uint8_t)q.n[2]) & 255) / 255.f, yr = C->sky1.w; if (p.y < .06f) { if (fabs(yr - 2.5f) > .7f) lc = F3(.040f, .108f, .092f); } else if (!foliage(yr, u, &lc)) return sky(d); }
  Surf s; s.col = lc; s.n = s.ng = s.cn = normalize(F3(q.n[0], q.n[1], q.n[2]) + 1e-5f); s.rough = q.rough / 255.f; s.lvl = q.lvl / 255.f; s.trans = q.tr / 127.f; s.type = q.ty; s.coat = 0; s.crough = .3f; s.f0 = .04f; s.metal = q.kind == 4; s.p = p; if (q.kind == 5) s.ng = s.cn = F3(0, 1, 0); weather(C, &s, q.kind == 5 ? 1.f : 0.f);
  Lit l = gather(T, Q, si); const float nl = dot(s.n, Q.sun); const bool leaf = s.trans > .9f; float3 E = l.dir + l.ind + l.lamp, sunE = Q.beam * (Q.sunT * v / PI), c; float k = max(nl, 0.f) + (leaf ? s.trans * max(-nl, 0.f) : 0.f);
  float3 wo = -d, r = d - 2 * dot(d, s.cn) * s.cn; const float occ = clamp(T[0] / .2820948f, 0.f, 1.f), nv = clamp(dot(s.cn, wo), .02f, 1.f);
  float3 R = r.y > 0 ? sky(r) * occ + l.ind : (Q.sh[0].xyz * .05f + Q.beam * (max(Q.sun.y, 0.f) * .03f * Q.sunT));
  if (q.kind == 4) { float3 h = normalize(wo + Q.sun); float a = max(s.rough * s.rough, .02f), nh = max(dot(s.n, h), 0.f); return s.col * (mix(R, E, .5f) + Q.beam * (v * Q.sunT * min(ggxD(nh, a) * .25f, 8.f) * max(nl, 0.f))); }
  c = s.col * (E + sunE * k); float f = fresnel(nv, .03f), a = max(mix(s.rough, s.crough, s.coat), .03f), gloss = s.coat + (1 - s.coat) * (1 - s.rough) * .7f; a = max(a * a, .0012f); if (kd) *kd = s.col, *film = s.coat, *ca = a, f = fresnel(nv, .021f) * s.coat;
  if (nl > 0 && v > 0) { float3 h = normalize(wo + Q.sun); float nh = max(dot(s.cn, h), 0.f), vh = max(dot(wo, h), 0.f); c += Q.beam * (Q.sunT * v * min(ggxD(nh, a) * fresnel(vh, .03f) * smithV(max(dot(s.cn, Q.sun), .001f), nv, a) * max(dot(s.cn, Q.sun), 0.f), 40.f) * (kd ? s.coat : gloss)); }
  return kd ? c : c * (1 - f * gloss) + R * (f * gloss);
}
inline float3 cnorm(const Cam *C, const Samp &q, float3 p) { Surf s; s.col = F3(.1f); s.p = p; s.n = s.cn = s.ng = F3(0, 1, 0); s.lvl = q.lvl / 255.f; s.coat = 0; s.rough = .8f; s.crough = .5f; s.trans = s.metal = 0; s.type = T_GROUND; if (C->wet.x > .01f && p.z < 14) weather(C, &s, 1.f); return s.cn; }
void sunlight(Relight &R, const Bvh &B, float3 sun) {      // which places the sun reaches: traced again only when it has moved
  if (R.vis[0].size() && dot(sun, R.vsun) > .999996f) return; R.vsun = sun; const int w = R.w2, h = R.h2, N = Relight::EN; float3 a, b; basis(sun, &a, &b); for (int k = 0; k < 3; k++) R.vis[k].assign(k < 2 ? (size_t)w * h : 2 * N * N, 0); if (sun.y < -.01f) return;
  auto V = [&](float3 p, float3 n, float tr, uint sd) { if (dot(n, sun) <= 0 && tr < .9f) return 0; int c = 0; uint q = hash(sd); for (int k = 0; k < 4; k++) { float t = (k + (q & 255) / 256.f) * 1.570796f, r = .0058f * sqrt((k + .5f) / 4); float3 d = normalize(sun + a * (r * cos(t)) + b * (r * sin(t))); Hit z; z.t = 400; c += !B.trace<true>(p + n * (dot(n, sun) > 0 ? 4e-3f : -4e-3f), d, 0, z); } return c * 255 / 4; };
  auto N3 = [](const Samp &q) { return normalize(F3(q.n[0], q.n[1], q.n[2]) + 1e-5f); };
  par(h, [&](int y) { for (int x = 0; x < w; x++) { size_t i = (size_t)y * w + x; const Samp &q = R.A.s[((size_t)(2 * y) * R.W + 2 * x) * SS + 3]; if (q.kind == 0 || q.kind >= 4) { float3 d = R.dir(2 * x + .5f + SX[3], 2 * y + .5f + SY[3]), p = R.eye + d * q.t; R.vis[0][i] = V(p, q.kind == 5 ? F3(0, 1, 0) : N3(q), q.tr / 127.f, (uint)i); }
    const Samp &m = R.M.s[i]; if (m.kind == 0 || m.kind == 4) { float3 d = R.dir(2 * x + 1, 2 * y + 1), p = R.eye + d * ground_t(R.eye, d), e = F3(d.x, -d.y, d.z); R.vis[1][i] = V(p + e * m.t, N3(m), m.tr / 127.f, (uint)i + 9); } } });
  par(2 * N * N, [&](int i) { const Samp &q = R.P.s[i]; int k = i % (N * N); float3 o = F3(0, 1.f, i >= N * N ? 11.f : -11.f), d = oct((k % N + .5f) / N * 2 - 1, (k / N + .5f) / N * 2 - 1); if (q.kind == 0 || q.kind >= 4) R.vis[2][i] = V(o + d * q.t, q.kind == 5 ? F3(0, 1, 0) : N3(q), 0, i); });
}
// lamps: brightness of the floodlights (0 = off). C: water, snow, dust and haze of the moment
void relight(Relight &R, const Bvh &B, const Scene &S, const Cam *C, float lamps, float key, float adapt, Look &O) {
  const SkyMap &K = skymap; Lamp Q; Q.sun = F3(K.A.sun[0], K.A.sun[1], K.A.sun[2]); Q.beam = K.beam; Q.sunT = K.sunT; Q.lamps = lamps; const float snow = smoothstep(.3f, 6.f, C->wet.w); Q.snowlight = 1 + 3.2f * snow; float y[9]; for (auto &q : Q.sh) q = F4(0); const int ns = 4096;
  for (int k = 0; k < ns; k++) { float z = 1 - 2 * (k + .5f) / ns, r = sqrt(1 - z * z), a = k * 2.3999632f; float3 d = F3(r * cos(a), z, r * sin(a)), L = min(sky(d), F3(60)); sh9(d, y); for (int i = 0; i < 9; i++) Q.sh[i] += F4(L, 0) * (y[i] * 4 * PI / ns); }
  float3 si[4]; sh9(Q.sun, y); for (int i = 0; i < 4; i++) si[i] = Q.sh[i].xyz + Q.beam * (Q.sunT * y[i]); sunlight(R, B, Q.sun);
  const int W = R.W, H = R.H, w = R.w2, h = R.h2, N = Relight::EN; const float fg = C->fog.w; R.mir.resize((size_t)w * h); O.kd.resize((size_t)w * h); O.coat.resize((size_t)w * h); O.nr.resize((size_t)w * h); O.dep.resize((size_t)W * H); O.col.resize((size_t)W * H * 4); R.I.w = W; R.I.h = H; R.I.fin.resize((size_t)W * H);
  float3 lampI = F3(0), il; for (int k = 0; k < S.nl; k++) if (!(S.L[k].e.w > 0) && lamps > 0) { float3 z = S.L[k].c.xyz; const float q = dot(z, z); z /= sqrt(q); lampI += S.L[k].e.xyz * (S.L[k].c.w * max(-dot(S.LN[k], z), 0.f) * z.y / q); }
  il = Q.sh[0].xyz * (.282095f * 3.141593f) + Q.sh[1].xyz * (.488603f * 2.094395f) + Q.beam * (Q.sunT * max(Q.sun.y, 0.f)) + lampI; const float il0 = dot(il, F3(.25f, .65f, .10f)); const float3 glow = lampI * (1.3f / (4 * PI));       // drops, flakes and dust lit by the floodlights
  auto fogl = [&](float3 e, float3 d, float t) { const float k = exp(-fg * t); return e * k + horizon(d) * (1 - k) + glow * (1 - exp(-fg * min(t, 70.f))); };
  // what the court mirrors
  par(h, [&](int y) { float T[NT]; for (int x = 0; x < w; x++) { size_t i = (size_t)y * w + x; const Samp &m = R.M.s[i]; if (m.kind == 255 || m.kind == 2) { R.mir[i] = F4(0); continue; } float3 d = R.dir(2 * x + 1, 2 * y + 1), e = F3(d.x, -d.y, d.z), g = R.eye + d * ground_t(R.eye, d); get(&R.M.T[i * NT], T); float3 c = show(C, m, T, Q, si, e, R.vis[1][i] / 255.f, g + e * m.t, nullptr, nullptr, nullptr); R.mir[i] = F4(m.kind == 3 ? min(c, F3(40)) + glow * (1 - exp(-fg * 70.f)) : fogl(min(c, F3(40)), e, m.t), 1); } });
  int pw = w, ph = h; R.mp.resize(5); const float4 *src = R.mir.data(); int lw[6] = {w}, lh[6] = {h};
  for (int l = 0; l < 5; l++) { int nw = std::max(1, pw / 2), nh = std::max(1, ph / 2); R.mp[l].resize((size_t)nw * nh); float4 *D = R.mp[l].data(); par(nh, [&, src, pw, ph](int y) { for (int x = 0; x < nw; x++) { float4 a = F4(0); for (int j = -1; j <= 2; j++) for (int i = 0; i <= 1; i++) a += src[(size_t)std::clamp(2 * y + j, 0, ph - 1) * pw + std::min(2 * x + i, pw - 1)]; D[(size_t)y * nw + x] = a / 8.f; } }); src = D; pw = nw; ph = nh; lw[l + 1] = nw; lh[l + 1] = nh; }
  auto mirror = [&](float x, float y, float a) { float l = clamp(log2(1 + a * 260.f), 0.f, 4.99f); int k = (int)l; auto at = [&](int k) { const float4 *p = k ? R.mp[k - 1].data() : R.mir.data(); float s = 1.f / (1 << k); float4 q = bil(p, lw[k], lh[k], (x + .5f) * s - .5f, (y + .5f) * s - .5f); return q.w > .02f ? q.xyz / q.w : F3(0); }; return mix(at(k), at(std::min(k + 1, 5)), l - k); };
  par(h, [&](int y) { float T[NT]; for (int x = 0; x < w; x++) { size_t i = (size_t)y * w + x; O.kd[i] = O.coat[i] = O.nr[i] = F4(0); const Samp &q = R.A.s[((size_t)(2 * y) * W + 2 * x) * SS + 3]; O.kd[i].w = q.t; if (q.kind != 5) continue; float3 d = R.dir(2 * x + .5f + SX[3], 2 * y + .5f + SY[3]), p = R.eye + d * q.t, kd; get(&R.A.T[i * NT], T); float f, a, t = exp(-fg * q.t); show(C, q, T, Q, si, d, 1, p, &f, &kd, &a);
    float3 rr = mirror(x, y, a) + panels(S.L, S.LN, S.nl, p, d, cnorm(C, q, p), a); O.kd[i] = F4(kd * (t / PI), q.t); O.nr[i] = F4(0, 1, 0, a); O.coat[i] = F4(rr * (fresnel(-d.y, .021f) * f * t), R.vis[0][i] / 255.f * Q.sunT); } });
  // the picture
  par(H, [&](int Y) { float T[4][NT], TT[NT]; int last = -9; for (int X = 0; X < W; X++) {
    const Samp *q = &R.A.s[((size_t)Y * W + X) * SS]; float gx = (X + .5f) * .5f - .5f, gy = (Y + .5f) * .5f - .5f; int ix = std::clamp((int)floor(gx), 0, w - 2), iy = std::clamp((int)floor(gy), 0, h - 2); gx = clamp(gx - ix, 0.f, 1.f); gy = clamp(gy - iy, 0.f, 1.f); size_t id[4] = {(size_t)iy * w + ix, (size_t)iy * w + ix + 1, (size_t)(iy + 1) * w + ix, (size_t)(iy + 1) * w + ix + 1};
    if (ix != last) { for (int k = 0; k < 4; k++) get(&R.A.T[id[k] * NT], T[k]); last = ix; } float bw[4] = {(1 - gx) * (1 - gy), gx * (1 - gy), (1 - gx) * gy, gx * gy}; float3 c = F3(0); float dep = 0; const Samp *key[4]; for (int k = 0; k < 4; k++) key[k] = &R.A.s[((size_t)(2 * (iy + (k >> 1))) * W + 2 * (ix + (k & 1))) * SS + 3];
    for (int s = 0; s < SS; s++) {
      const Samp &Z = q[s]; float3 d = R.dir(X + .5f + SX[s], Y + .5f + SY[s]); dep = max(dep, Z.t); float v = 0; if (Z.kind == 0 || Z.kind >= 4) { float ws = 1e-6f; for (float &m : TT) m = 0; for (int k = 0; k < 4; k++) { const Samp &G = *key[k]; float dn = 0; for (int m = 0; m < 3; m++) { float e = (G.n[m] - Z.n[m]) / 127.f; dn += e * e; } float g = (bw[k] + .01f) * (G.kind == Z.kind ? 1.f : 1e-3f) * exp(-fabs(G.t - Z.t) / (Z.t * .03f) - (Z.kind == 5 || Z.tr > 100 ? 0.f : 6 * dn)) + 1e-6f; ws += g; v += g * R.vis[0][id[k]]; for (int m = 0; m < NT; m += 8) _mm256_storeu_ps(TT + m, _mm256_fmadd_ps(_mm256_set1_ps(g), _mm256_loadu_ps(T[k] + m), _mm256_loadu_ps(TT + m))); } float z = 1 / ws; for (float &m : TT) m *= z; v *= z / 255.f; }
      float3 p = R.eye + d * min(Z.t, 200.f), e; if (Z.kind == 5) { float f, a; float3 kd; e = show(C, Z, TT, Q, si, d, v, p, &f, &kd, &a); e = min(e, F3(40)) + (mirror((X + SX[s]) * .5f - .25f, (Y + SY[s]) * .5f - .25f, a) + panels(S.L, S.LN, S.nl, p, d, cnorm(C, Z, p), a)) * (fresnel(-d.y, .021f) * f); } else e = show(C, Z, TT, Q, si, d, v, p, nullptr, nullptr, nullptr);
      c += Z.kind == 3 ? min(e, F3(30)) + glow * (1 - exp(-fg * 70.f)) : fogl(min(e, F3(30)), d, Z.t);
    } R.I.fin[(size_t)Y * W + X] = F4(c / (float)SS, 1); O.dep[(size_t)Y * W + X] = dep;
  } });
  // where leaves are, so that the wind can move them
  O.sway.assign((size_t)w * h, 0); par(h, [&](int y) { for (int x = 0; x < w; x++) { int n = 0; for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { const int X = std::clamp(2 * (x + i), 0, W - 1), Y = std::clamp(2 * (y + j), 0, H - 1); for (int k = 0; k < SS; k++) { const Samp &q = R.A.s[((size_t)Y * W + X) * SS + k]; n += q.ty == T_PLASTIC && q.tr > 120 && q.t > 26 && q.kind == 0; } } O.sway[(size_t)y * w + x] = (uint8_t)std::min(255, n * 24); } });
  // eyes and film adapt to the brightness in front of them (logarithmic mean, most weight on the court)
  double ls = 0, lw_ = 0; for (int Y = 4; Y < H; Y += 9) for (int X = 4; X < W; X += 9) { float l = dot(R.I.fin[(size_t)Y * W + X].xyz, F3(.25f, .65f, .1f)), g = Y > H / 3 ? 1.f : .35f; ls += g * log(l + 1e-5f); lw_ += g; } const float seen = pow((float)exp(ls / lw_), .30f) * pow(il0 * .041f, .70f) * pow(max(1.f, dot(il - lampI - Q.beam * (Q.sunT * max(Q.sun.y, 0.f)), F3(.25f, .65f, .10f)) / (il0 * (.13f + .45f * snow)) / 3.5f), .6f);      // half what is seen, half what falls on it: snow stays white, night stays dark
  float ex = key / seen, dim = pow(clamp(seen / .4f, 1e-3f, 1.f), .17f); ex = min(ex * dim, 60.f); R.expo = R.expo > 0 ? R.expo * pow(ex / R.expo, adapt) : ex; const float x0 = R.expo; O.expo = x0;
  // white balance: eye and camera go most of the way towards the colour of the light on the court, not all of it
  const float3 film = F3(pow(K.A.solar[1] / K.A.solar[0], .64f), 1.f, pow(K.A.solar[1] / K.A.solar[2], .64f)), x = film * F3(pow(il0 / (il.x + 1e-9f), .36f), pow(il0 / (il.y + 1e-9f), .36f), pow(il0 / (il.z + 1e-9f), .36f)) * x0;
  par(H, [&](int Y) { for (int X = 0; X < W; X++) R.I.fin[(size_t)Y * W + X].xyz *= x; }); bloom(R.I, 1);
  par(H, [&](int Y) { for (int X = 0; X < W; X++) { float4 c = R.I.fin[(size_t)Y * W + X]; c.xyz += bil(R.I.pyr[0].data(), W / 2, H / 2, X * .5f - .25f, Y * .5f - .25f).xyz * .10f; _mm_storel_epi64((__m128i *)&O.col[((size_t)Y * W + X) * 4], _mm_cvtps_ph((__m128)c, 0)); } });
  par((int)O.coat.size() / 4096 + 1, [&](int j) { for (size_t i = (size_t)j * 4096; i < std::min(O.coat.size(), (size_t)(j + 1) * 4096); i++) O.coat[i].xyz *= x; });
  for (int s = 0; s < 2; s++) { O.env[s].resize(N * N); par(N, [&](int j) { float T[NT]; for (int k = j * N; k < (j + 1) * N; k++) { int i = s * N * N + k; const Samp &q = R.P.s[i]; float3 d = oct((k % N + .5f) / N * 2 - 1, (k / N + .5f) / N * 2 - 1); get(&R.P.T[(size_t)i * NT], T); float3 c = q.kind == 2 ? F3(0) : show(C, q, T, Q, si, d, R.vis[2][i] / 255.f, F3(0, 1, s ? 11.f : -11.f) + d * min(q.t, 200.f), nullptr, nullptr, nullptr); O.env[s][k] = F4(min(c, F3(20)) * x, 1); } }); }
  float3 hz = F3(0); for (int k = 0; k < 64; k++) hz += K.hz[k] / 64.f; O.hz = (hz + glow) * x; O.flake = il * (x * .24f); O.fogd = fg; O.nl = S.nl; for (int k = 0; k < S.nl; k++) { O.L[k] = S.L[k]; O.L[k].e.xyz = S.L[k].e.w > 0 ? S.L[k].e.xyz * (x * Q.sunT) : S.L[k].e.xyz * (lamps * x); }
  auto am = [&](float3 n) { float3 a = F3(0), u, v; basis(n, &u, &v); for (int i = 0; i < 400; i++) { float q = (i + .5f) / 400, t = i * 2.399963f, r = sqrt(q); float3 d = u * (r * cos(t)) + v * (r * sin(t)) + n * sqrt(1 - q); float s = fabs(d.x) + fabs(d.y) + fabs(d.z), X = d.x / s, Z = d.z / s; if (d.y < 0) { float A = (1 - fabs(Z)) * (X >= 0 ? 1 : -1), B = (1 - fabs(X)) * (Z >= 0 ? 1 : -1); X = A; Z = B; } a += bil(O.env[0].data(), N, N, (X * .5f + .5f) * N - .5f, (Z * .5f + .5f) * N - .5f).xyz / 400.f; } return a; };
  auto dl = [&](float3 p, float3 n) { float3 a = F3(0); for (int k = 0; k < S.nl; k++) { float3 z = O.L[k].c.xyz - p; float q = length(z); z /= q; a += O.L[k].e.xyz * (O.L[k].c.w * max(-dot(S.LN[k], z), 0.f) * max(dot(n, z), 0.f) / (q * q)); } return a / PI; };
  for (int s = 0; s < 2; s++) { float3 n = normalize(F3(0, .25f, -1)); O.tape[s] = F3(.72f, .73f, .74f) * (dl(F3(s ? 5.f : -5.f, .95f, 0), n) + am(n)); } O.cord = (dl(F3(0, .6f, 0), F3(0, .5f, -.86f)) + am(F3(0, 0, -1))) * .018f;
}
}
