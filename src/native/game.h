// Real-time picture of the game, 1280x720 on the CPU.
//  - the stadium is path-traced once (film renderer) from the TV camera's fixed position into a wide plate; the camera pans over it
//  - players, rackets, ball and net are ray-traced every picture: several samples over lens, shutter time and lights, one bounce into light probes
//  - their soft shadows and their reflections in the wet court are ray-traced and exchanged against what the plate shows there
#pragma once
#include "relight.h"
#include <array>
namespace e {
struct SMap { int k, ob, x0, z0, w, h; float cell; std::vector<float> o, t; std::vector<uint8_t> on; };
constexpr int TW = 800, TH = 1520; constexpr float TC = .025f;                    // traces on the ground: 20 x 38 m in cells of 25 mm
struct Game {
  std::vector<uint8_t> trace; std::vector<short> tlo, thi; bool marked = false; float marksnow = 0;
  int w, h; Scene *S; Img I;
  // plate
  int pw = 0, ph = 0; float ptx, pty; float3 eye, pf, pr, pu; std::vector<uint16_t> col; std::vector<float> dep; std::vector<float4> kd, coat, nr; float3 hz; float fogd; Relight R; Look next; std::mutex swap_; bool ready = false; float expo = 1; std::vector<uint8_t> sway; float3 flake; float air[10] = {}; float3 fall[4] = {}; double clock = 0;      // kd, coat, nr: half resolution
  static constexpr int EN = 48; std::vector<float4> env[2]; float3 cord, tape[2];
  // rig
  int nv = 0, ns = 0, nt = 0, nc = 0; std::vector<float> rv, rn, bw, p0, p1, pc, ca0, cb0, ca1, cb1, cr; std::vector<float4> ta[2]; std::vector<uint8_t> was, swb, calm[2]; /* calm: this point lay inside one smooth surface in the last picture */ std::vector<int> bi, tri, cap, flags; bool fresh = true;
  // frame
  float3 b0, b1; float br = .04f; float3 cf, crt, cu; float tx, ty, focus, lens; const float *net; float nx0, nx1; const float *nh; int frame = 0; float bbox[2][6];
  std::vector<float4> hl[2], hn[2], mot; std::vector<int> hj[2]; float3 qf, qrt, qu; int hb = 0;       // lighting of the previous pictures
  std::vector<uint8_t> tile, mir; std::vector<float4> dyn, refl, alb, nrm, tmp; std::vector<SMap> maps; float ms[8];
};

inline float3 envmap(const Game &G, float3 p, float3 d) {
  const auto &E = G.env[p.z > 0]; const int N = Game::EN; float s = fabs(d.x) + fabs(d.y) + fabs(d.z); float x = d.x / s, y = d.z / s; if (d.y < 0) { float a = (1 - fabs(y)) * (x >= 0 ? 1 : -1), b = (1 - fabs(x)) * (y >= 0 ? 1 : -1); x = a; y = b; }
  return bil(E.data(), N, N, (x * .5f + .5f) * N - .5f, (y * .5f + .5f) * N - .5f).xyz;
}
// ------------------------------------------------------------------------------------------ rig
void pose(Game &G, const float *M, const float *raw, const float *rawn) {      // skinned vertices first, then those simulated or bent elsewhere
  Geo &g = G.S->g[1]; const int n = G.nv, s = G.ns; bool f = G.fresh;
  par((n + 2047) / 2048, [&](int j) { for (int i = j * 2048; i < std::min(n, (j + 1) * 2048); i++) {
    float3 p, q; if (i < s) {
      const float *v = &G.rv[3 * i], *m = &G.rn[3 * i]; __m256 A = _mm256_setzero_ps(); __m128 B = _mm_setzero_ps(); for (int k = 0; k < 4; k++) { float w = G.bw[4 * i + k]; if (w == 0) continue; const float *X = M + 12 * G.bi[4 * i + k]; A = _mm256_fmadd_ps(_mm256_set1_ps(w), _mm256_loadu_ps(X), A); B = _mm_fmadd_ps(_mm_set1_ps(w), _mm_loadu_ps(X + 8), B); }
      float r[12]; _mm256_storeu_ps(r, A); _mm_storeu_ps(r + 8, B); for (int k = 0; k < 3; k++) p[k] = r[4 * k] * v[0] + r[4 * k + 1] * v[1] + r[4 * k + 2] * v[2] + r[4 * k + 3], q[k] = r[4 * k] * m[0] + r[4 * k + 1] * m[1] + r[4 * k + 2] * m[2]; q = normalize(q);
    } else { const float *v = raw + 3 * (i - s), *m = rawn + 3 * (i - s); p = F3(v[0], v[1], v[2]); q = F3(m[0], m[1], m[2]); }
    float3 o = f ? p : F3(G.pc[3 * i], G.pc[3 * i + 1], G.pc[3 * i + 2]); if (dot(p - o, p - o) > 1.f) o = p; float3 a = (o + p) * .5f;                       // shutter open for the second half of the time between two pictures
    for (int k = 0; k < 3; k++) G.p0[3 * i + k] = a[k], G.p1[3 * i + k] = G.pc[3 * i + k] = p[k]; g.VN[i] = F4(q, g.VN[i].w);
  } });
  for (int c = 0; c < G.nc; c++) { int a = G.cap[2 * c], b = G.cap[2 * c + 1]; for (int k = 0; k < 3; k++) { G.ca0[3 * c + k] = G.p0[3 * a + k]; G.cb0[3 * c + k] = G.p0[3 * b + k]; G.ca1[3 * c + k] = G.p1[3 * a + k]; G.cb1[3 * c + k] = G.p1[3 * b + k]; g.VN[n + c][k] = G.p0[3 * a + k]; g.VN[n + G.nc + c][k] = G.p0[3 * b + k]; g.VR[n + c][k] = G.p1[3 * a + k]; g.VR[n + G.nc + c][k] = G.p1[3 * b + k]; } }
  for (int c = 0; c < G.nc; c++) if (G.cr[c] < .001f) for (int k = 0; k < 3; k++) G.cb0[3 * c + k] = G.ca0[3 * c + k] + (k == 0) * 1e-5f, G.cb1[3 * c + k] = G.ca1[3 * c + k] + (k == 0) * 1e-5f;      // strings are drawn by stringbed(), rays need not look for them
  Mesh m{G.p0.data(), G.p1.data(), G.nt, G.tri.data(), G.nc, G.ca0.data(), G.cb0.data(), G.ca1.data(), G.cb1.data(), G.cr.data(), G.flags.data()}; if (f) g.bvh.build(m), G.fresh = false; g.bvh.refit(m);
}

// ------------------------------------------------------------------------------------------ rays against the moving things
template <bool ANY> inline bool hitd(const Game &G, float3 o, float3 d, float time, Hit &h, bool ball = true) {
  bool a = G.S->g[1].bvh.trace<ANY>(o, d, time, h); if (a) { h.geo = 1; if (ANY) return true; } if (!ball) return a;
  float3 q = o - mix(G.b0, G.b1, time); float b = dot(q, d), c = dot(q, q) - G.br * G.br, D = b * b - c; if (D > 0) { float t = -b - sqrt(D); if (t > 1e-4f && t < h.t) { h.t = t; h.prim = -3; h.geo = 1; return true; } } return a;
}
// what falls: air = rain mm/h, snow mm/h, wind x y z, seconds since the last picture, heat above the ground, wind speed, wetness of the court, exposure time.
// Drops and flakes fill a box around the court and repeat; four sizes, each with the speed that its drag and weight give it.
struct Streak { float x0, y0, x1, y1, r, a, z; };
template <class P> void falling(Game &G, P prj, std::vector<Streak> &out) {
  const float rain = G.air[0], snow = G.air[1], dt = G.air[5], ex = G.air[9]; const float3 wind = F3(G.air[2], G.air[3], G.air[4]); const float3 lo = F3(-13, 0, -20.6f), sz = F3(26, 9.5f, 40); const float dvr[4] = {.0010f, .0016f, .0024f, .0036f}, px = G.h / (2 * G.ty);
  for (int kind = 0; kind < 2; kind++) { const float amount = kind ? snow : rain; if (amount < .05f) continue; const int n = std::min(kind ? 14000 : 12000, (int)((kind ? 4200 : 1700) * pow(amount, .55f))) / 4;
    for (int c = 0; c < 4; c++) { const float d = kind ? .0025f + .0012f * c : dvr[c], vt = kind ? .9f + .15f * c : 9.65f - 10.3f * exp(-600 * d); float3 v = wind + F3(0, -vt, 0); float3 &o = G.fall[c]; o += v * dt; for (int k = 0; k < 3; k++) o[k] -= floor(o[k] / sz[k]) * sz[k];
      for (int i = 0; i < n; i++) { uint h = hash(i * 7919 + c * 104729 + kind * 31), h2 = hash(h); float3 p = F3((h & 0xffff) / 65536.f, (h >> 16) / 65536.f, (h2 & 0xffff) / 65536.f) * sz + o; for (int k = 0; k < 3; k++) p[k] -= floor(p[k] / sz[k]) * sz[k]; p += lo; float3 u = v;
        if (kind) { const float a = (h2 >> 16) / 10430.f, w = 1.2f + (h & 7) * .25f; const float t = (float)G.clock; p.x += .16f * sin(a + t * w); p.z += .16f * cos(a * 1.7f + t * w * .8f); u.x += .16f * w * cos(a + t * w); }
        float x0, y0, x1, y1; if (!prj(p, &x0, &y0) || !prj(p - u * ex, &x1, &y1)) continue; const float z = length(p - G.eye); if (z < .8f || (x0 < -40 && x1 < -40) || (x0 > G.w + 40 && x1 > G.w + 40) || y0 < -80 || y1 > G.h + 80) continue;
        const float coc = G.lens * fabs(z - G.focus) / (z * G.focus) * px * .7f, own = d * .5f / z * px, r = sqrt(own * own + coc * coc + .30f), len = hypot(x1 - x0, y1 - y0); float a = kind ? min(1.f, 3.2f * own * own / (r * r) + .25f * own / r) : min(.8f, 1.25f * own / r) * .55f; a *= min(1.f, 2 * r / (len * .35f + 2 * r)) * (kind ? 1.4f : 1.9f); if (a < .008f) continue; out.push_back({x0, y0, x1, y1, r, min(a, .85f), z}); } }
    if (!kind) { const int m = (int)(min(rain, 40.f) * 26 * G.air[8]); for (int i = 0; i < m; i++) { uint h = hash(i * 7919 + G.frame / 2 * 104729), h2 = hash(h); float3 p = F3(((h & 0xffff) / 32768.f - 1) * 9.4f, .012f + .02f * ((h2 >> 16 & 255) / 255.f), ((h >> 16) / 32768.f - 1) * 18.f); float x, y; if (!prj(p, &x, &y)) continue; float z = length(p - G.eye), r = .011f / z * px; out.push_back({x - r, y, x + r, y, max(r * .35f, .55f), .30f * min(1.f, r) * min(1.f, r * .64f), z}); } }      // crowns where they land
  }
}
struct Paint { int mi = -1; float3 r, dn; Surf s; };                         // material of the previous sample of the same pixel
inline float3 lit(const Game &G, float3 o, float3 d, const Hit &h, float time, Rng *r, int nls, float3 *alb, float3 *nn, Paint *pt = nullptr) {
  const Scene &S = *G.S; Surf s; if (h.prim == -3) { s.p = o + d * h.t; s.n = s.ng = normalize(s.p - mix(G.b0, G.b1, time)); s.em = F3(0); s.metal = 0; s.coat = 0; s.crough = .2f; s.type = T_BALL; float3 n = s.n; ball(F3(dot(S.BR[0].xyz, n), dot(S.BR[1].xyz, n), dot(S.BR[2].xyz, n)), &s, 9); } else {
    const Geo &g = S.g[1]; const int4 ix = g.I[h.prim]; const int mi = ix.w; bool same = false; float3 n = F3(0), rr = F3(0); const float u = h.u, v = h.v, w = 1 - u - v;
    if (pt && ix.z >= 0) { n = normalize(g.VN[ix.x].xyz * w + g.VN[ix.y].xyz * u + g.VN[ix.z].xyz * v); n = seen(g, h, n, d, time); rr = g.VR[ix.x].xyz * w + g.VR[ix.y].xyz * u + g.VR[ix.z].xyz * v; float3 q = rr - pt->r; same = pt->mi == mi && dot(q, q) < .02f * .02f; }
    if (same) { s = pt->s; s.p = o + d * h.t; s.ng = n; s.n = s.cn = normalize(n + pt->dn); } else { shade(S, o, d, h, time, &s); if (pt && ix.z >= 0) pt->mi = mi, pt->r = rr, pt->dn = s.n - n, pt->s = s; } }
  if (alb) *alb = s.metal > .5f ? F3(.6f) : s.col; if (nn) *nn = s.n; float3 wo = -d; Lobe B = lobe(&s, wo); if (dot(B.sn, wo) < .02f) B.sn = normalize(B.sn + wo * (.03f - dot(B.sn, wo))); float3 L = F3(0), po = s.p + s.ng * 2e-4f;
  for (int i = 0; i < nls; i++) { float3 ld, E; float lt, lp, bp; int li; if (!light_sample(S, s.p, r, &ld, &lt, &E, &lp, &li)) continue; float3 f = bsdf_eval(&B, &s, wo, ld, &bp); float m = max(f.x, max(f.y, f.z)); if (m < 1e-5f) continue; Hit q; q.t = lt - .02f; if (!hitd<true>(G, dot(s.ng, ld) > 0 ? po : s.p - s.ng * 2e-4f, ld, time, q) && !(S.L[li].e.w > 0 && S.g[0].bvh.trace<true>(po, ld, time, q))) L += min(f * E * (lp / (lp * lp + bp * bp) / nls), F3(6)); }      // stands and trees throw the shadow of the sun
  float3 wi = bsdf_sample(&B, wo, r); if (dot(s.ng, wi) > 0) { float bp; float3 f = bsdf_eval(&B, &s, wo, wi, &bp); if (bp > 1e-6f) { f /= bp; Hit q; q.t = 30; float3 e = envmap(G, s.p, wi); if (hitd<true>(G, po, wi, time, q)) e = e * .15f + F3(.02f); else if (B.ps > 0) { float tl = 500; int li; float3 E; float2 uv; if (hit_lights(S, po, wi, &tl, &li, &E, &uv) && !(S.L[li].e.w > 0 && (q.t = tl - 1, S.g[0].bvh.trace<true>(po, wi, time, q)))) { float lp = light_pdf(S, li, po, tl, wi); e = E * (bp * bp / (bp * bp + lp * lp)); } } L += min(f * e, F3(6)); } }
  return L;
}

// net twine: share of the pixel covered by cords, integrated exactly over the pixel's footprint
inline float bars(float x, float s, float hw, float fw) { auto F = [&](float a) { float k = floor(a / s + .5f); return k * 2 * hw + clamp(a - k * s, -hw, hw); }; return clamp((F(x + fw) - F(x - fw)) / (2 * fw), 0.f, 1.f); }
// Racket strings are far thinner than a pixel. A ray either hits one or misses it and leaves specks; here every pixel gets the exact share that the strings cover in it.
struct Bed { float3 c, u, v, n; float rx, ry, su, sv, D; int y0, y1, x0, x1; };
template <class P> void stringbeds(const Game &G, P prj, std::vector<std::array<Bed, 4>> &out) {
  for (int a = 0; a < G.nc;) { if (G.cr[a] >= .001f) { a++; continue; } int b = a; while (b < G.nc && b - a < 35 && G.cr[b] < .001f) b++; if (b - a < 35) break; std::array<Bed, 4> B; float lx = 1e9f, hx = -1e9f, ly = 1e9f, hy = -1e9f; bool ok = true;
    for (int k = 0; k < 4; k++) { const float t = (k + .5f) / 4; auto P3 = [&](int c, int e) { const int i = 3 * G.cap[2 * c + e]; return mix(F3(G.p0[i], G.p0[i + 1], G.p0[i + 2]), F3(G.p1[i], G.p1[i + 1], G.p1[i + 2]), t); }; Bed &q = B[k];
      const float3 m0 = P3(a + 7, 0), m1 = P3(a + 7, 1), k0 = P3(a + 25, 0), k1 = P3(a + 25, 1); q.v = normalize(m1 - m0); q.u = normalize(k1 - k0); q.n = normalize(cross(q.u, q.v)); q.c = (k0 + k1) * .5f; q.rx = length(k1 - k0) * .5f; q.ry = length(m1 - m0) * .5f; q.su = 2 * .92f * q.rx / 15; q.sv = 2 * .93f * q.ry / 18; q.D = 2 * G.cr[a];
      for (int e = 0; e < 16; e++) { const float h = e * .3927f; float x, y; if (!prj(q.c + q.u * (q.rx * cos(h)) + q.v * (q.ry * sin(h)), &x, &y)) { ok = false; break; } lx = min(lx, x); hx = max(hx, x); ly = min(ly, y); hy = max(hy, y); } }
    if (ok) { for (Bed &q : B) q.x0 = std::max(0, (int)lx - 1), q.x1 = std::min(G.w, (int)hx + 2), q.y0 = std::max(0, (int)ly - 1), q.y1 = std::min(G.h, (int)hy + 2); out.push_back(B); } a = b; }
}
inline float family(float s, float step, float first, float D, float w) { w = max(w, D); const float k0 = floor((s - first) / step + .5f); float c = 0; for (int k = -2; k <= 2; k++) c += max(0.f, 1 - fabs(s - first - (k0 + k) * step) / w); return min(c * D / w, 1.f); }      // tent filter as wide as the pixel
inline float bedcov(const Bed &q, float3 o, float3 d, float pix, float *t) {
  const float dn = dot(d, q.n); if (fabs(dn) < .03f) return 0; *t = dot(q.c - o, q.n) / dn; if (*t <= 0) return 0; const float3 p = o + d * *t - q.c; const float x = dot(p, q.u), y = dot(p, q.v); if (x * x / (q.rx * q.rx) + y * y / (q.ry * q.ry) > 1) return 0;
  const float f = pix * *t, du = dot(d, q.u), dv = dot(d, q.v), wu = f * sqrt(1 + du * du / (dn * dn)), wv = f * sqrt(1 + dv * dv / (dn * dn)); const float a = family(x, q.su, -.92f * q.rx, q.D * sqrt(1 + du * du / (dn * dn)), wu), b = family(y, q.sv, -.93f * q.ry, q.D * sqrt(1 + dv * dv / (dn * dn)), wv); return 1 - (1 - a) * (1 - b);
}
inline float netcov(const Game &G, float3 d, float *tn, float3 *col) {
  float3 e = G.eye; *tn = 0; if (d.z < 1e-3f) return 0; float t = -e.z / d.z; float disp[3] = {0, 0, 0}, u = 0, H = 1, x = 0, y = 0;
  for (int it = 0; it < 2; it++) { float3 p = e + d * t; x = p.x - disp[0]; u = (x - G.nx0) / (G.nx1 - G.nx0) * 96; if (u < 0 || u > 96) return 0; int i = min(u, 95.f); float a = u - i; H = G.nh[i] * (1 - a) + G.nh[i + 1] * a; y = p.y - disp[1]; float v = (y - .03f) / (H - .03f) * 8; if (v < -.5f || v > 8.9f) return 0; v = clamp(v, 0.f, 8.f); int j = min(v, 7.f); float b = v - j;
    for (int k = 0; k < 3; k++) { auto q = [&](int m, int n) { return G.net[(m * 9 + n) * 3 + k]; }; disp[k] = (q(i, j) * (1 - a) + q(i + 1, j) * a) * (1 - b) + (q(i, j + 1) * (1 - a) + q(i + 1, j + 1) * a) * b; } t = (disp[2] - e.z) / d.z; }
  *tn = t; float fw = t * G.ty / G.h + .003f; const float a0 = H - .055f, a1 = H + .011f;           // white band, centre strap, then the twine
  auto over = [&](float c, float lo, float hi) { return clamp((min(c + fw, hi) - max(c - fw, lo)) / (2 * fw), 0.f, 1.f); };
  float band = over(y, a0, a1), strap = over(x, -.026f, .026f) * over(y, 0.f, a0); band = band + strap * (1 - band); float sh = .93f + .07f * sin(x * 9 + y * 60) * sin(x * 31.f + 2); float3 tc = mix(G.tape[0], G.tape[1], clamp(x / 10 + .5f, 0.f, 1.f)) * (sh * (y > H + .004f ? 1.15f : 1.f));
  *col = tc; if (y < .03f || y > H) return band; float cx = bars(x - G.nx0, (G.nx1 - G.nx0) / 223, .0016f, fw), cy = bars(y - .03f, (H - .03f) / 20, .0016f, fw); float cc = (1 - (1 - cx) * (1 - cy)) * (1 - band), all = band + cc; *col = all > 0 ? (tc * band + G.cord * cc) / all : tc; return all;
}

inline float4 plate(const Game &G, float x, float y) {
  x = clamp(x, 0.f, G.pw - 2.001f); y = clamp(y, 0.f, G.ph - 2.001f); int i = (int)x, j = (int)y; float a = x - i, b = y - j; const uint16_t *p = &G.col[(j * G.pw + i) * 4], *q = p + G.pw * 4;
  __m256 s = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p)), _mm256_set1_ps(1 - b), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q)), _mm256_set1_ps(b)));
  return _mm_fmadd_ps(_mm256_castps256_ps128(s), _mm_set1_ps(1 - a), _mm_mul_ps(_mm256_extractf128_ps(s, 1), _mm_set1_ps(a)));
}

void shadows(Game &G) {
  const Scene &S = *G.S; const bool all = G.frame < 4; { std::vector<SMap> keep; for (auto &m : G.maps) if (!all && m.ob < 2 && !(S.L[m.k].e.w > 0) && (m.k + G.frame) % 3) keep.push_back(std::move(m)); G.maps = std::move(keep); } const int old = (int)G.maps.size();
  for (int k = 0; k < S.nl; k++) for (int o = 0; o < 3; o++) {
    float3 c = S.L[k].c.xyz; float x0 = 1e9f, x1 = -1e9f, z0 = 1e9f, z1 = -1e9f, m = 0; const bool sun = S.L[k].e.w > 0; float cell = o < 2 ? sun ? o ? .032f : .02f : .04f : .012f;      // the far player's shadow needs no finer cells than a pixel
    for (int q = 0; q < 8; q++) { float3 p; if (o < 2) { const float *b = G.bbox[o]; p = F3(b[q & 1 ? 3 : 0], b[q & 2 ? 4 : 1], b[q & 4 ? 5 : 2]); } else p = (q & 4 ? G.b0 : G.b1) + F3(q & 1 ? G.br : -G.br, 0, q & 2 ? G.br : -G.br); float t = c.y / (c.y - max(p.y, 0.f)); float3 g = c + (p - c) * t; x0 = min(x0, g.x); x1 = max(x1, g.x); z0 = min(z0, g.z); z1 = max(z1, g.z); m = max(m, p.y * .1f + .04f); }
    if ((o == 2 && G.b1.y > 3.f) || (!all && !sun && o < 2 && (k + G.frame) % 3)) continue; x0 = max(x0 - m, -9.5f); x1 = min(x1 + m, 9.5f); z0 = max(z0 - m, -18.f); z1 = min(z1 + m, 18.f); if (x1 <= x0 || z1 <= z0) continue;
    SMap s; s.k = k; s.ob = o; s.cell = cell; s.x0 = (int)floor(x0 / cell); s.z0 = (int)floor(z0 / cell); s.w = std::min((int)((x1 - x0) / cell) + 2, 560); s.h = std::min((int)((z1 - z0) / cell) + 2, 560); s.o.assign(s.w * s.h, 0); s.on.assign(((s.w + 7) / 8) * ((s.h + 7) / 8), o == 2); G.maps.push_back(std::move(s));
  }
  par((int)G.maps.size(), [&](int i) {                     // only 8x8 cells that some vertex throws its penumbra into
    SMap &s = G.maps[i]; if (s.ob == 2 || i < old) return; const float3 c = S.L[s.k].c.xyz; const int W = (s.w + 7) / 8, H = (s.h + 7) / 8;
    for (int v = 0; v < G.nv; v += 2) { float x = G.p1[3 * v], y = max(G.p1[3 * v + 1], 0.f), z = G.p1[3 * v + 2]; if ((z > 0) != (s.ob == 1)) continue; float t = c.y / (c.y - y), m = y * .13f + .05f; x = c.x + (x - c.x) * t; z = c.z + (z - c.z) * t;
      int a = std::max(0, (int)floor(((x - m) / s.cell - s.x0) / 8)), b = std::min(W - 1, (int)floor(((x + m) / s.cell - s.x0) / 8)), d = std::max(0, (int)floor(((z - m) / s.cell - s.z0) / 8)), e = std::min(H - 1, (int)floor(((z + m) / s.cell - s.z0) / 8)); for (int j = d; j <= e; j++) for (int q = a; q <= b; q++) s.on[j * W + q] = 1; } });
  std::vector<std::pair<int, int>> job; for (int i = old; i < (int)G.maps.size(); i++) for (int j = 0; j < (int)G.maps[i].on.size(); j++) if (G.maps[i].on[j]) job.push_back({i, j});
  par((int)job.size(), [&](int j) { SMap &s = G.maps[job[j].first]; const Light &l = S.L[s.k]; const int W8 = (s.w + 7) / 8, yy = job[j].second / W8 * 8, xx = job[j].second % W8 * 8; for (int y = yy; y < std::min(yy + 8, s.h); y++) for (int x = xx; x < std::min(xx + 8, s.w); x++) {
    uint q = hash((s.x0 + x) * 73856093 ^ (s.z0 + y) * 19349663 ^ s.k * 83492791); float r1 = (q & 0xffff) / 65536.f, r2 = (q >> 16) / 65536.f; int n = 0;
    const int dk = l.e.w > 0 || s.ob == 2 ? 1 : 3;           // the weak floodlights: two rays, the blur below does the rest
    for (int k = 0; k < 4; k += dk) { float a = ((k & 1) + r1) - 1, b = ((k >> 1) + r2) - 1; if (l.e.w > 0) disc(a, b); float3 p = F3((s.x0 + x + ((k * .25f + r2) - floor(k * .25f + r2))) * s.cell, .002f, (s.z0 + y + ((k * .75f + r1) - floor(k * .75f + r1))) * s.cell), z = l.c.xyz + l.u.xyz * a + l.v.xyz * b - p; float d = length(z); Hit h; h.t = 9.f; n += hitd<true>(G, p, z / d, (k + r1) * .25f, h); }
    s.o[y * s.w + x] = n * (dk > 1 ? .5f : .25f); } });
  par((int)G.maps.size(), [&](int i) { if (i < old) return; SMap &s = G.maps[i]; s.t = s.o; for (int y = 1; y < s.h - 1; y++) for (int x = 1; x < s.w - 1; x++) { const float *p = &s.o[y * s.w + x]; int w = s.w; s.t[y * w + x] = (4 * p[0] + 2 * (p[1] + p[-1] + p[w] + p[-w]) + p[w + 1] + p[w - 1] + p[1 - w] + p[-1 - w]) * .0625f; } });
}

typedef float f8 __attribute__((ext_vector_type(8)));
inline f8 S8(float x) { return _mm256_set1_ps(x); }
inline f8 clamp8(f8 x, float a, float b) { return _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(a)), _mm256_set1_ps(b)); }
struct Film { float t[4097]; Film() { for (int i = 0; i <= 4096; i++) { union { uint32_t u; float f; } q; q.u = (((127 - 12) << 8) + i) << 15 | 1 << 14; float c = q.f; c = min(1.f, max(0.f, c * (2.30f * c + .16f) / (c * (2.25f * c + .62f) + .22f))); t[i] = 255 * (c < .0031308f ? c * 12.92f : 1.055f * pow(c, 1 / 2.4f) - .055f); } } };
const Film FILM;
void grade(const float *R, int W, int w, int h, int y, int frame, uint8_t *out) {       // vignette, film curve, half a level of dithering against bands; the same look as the film
  const f8 ix = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7); float uy = (y + .5f) / h - .5f;
  for (int x = 0; x < w; x += 8) {
    f8 r = _mm256_loadu_ps(R + x), g = _mm256_loadu_ps(R + W + x), b = _mm256_loadu_ps(R + 2 * W + x), ux = ((ix + (x + .5f)) / (float)w - .5f) * ((float)w / h), t = clamp8(ux * ux + uy * uy - .15f, 0, 1), v = 1.f - .30f * t * t * (3.f - 2.f * t); r *= v; g *= v; b *= v;
    f8 l = r * .25f + g * .65f + b * .10f; t = clamp8((l - .02f) / .48f, 0, 1); t = t * t * (3.f - 2.f * t); r = (l + (r - l) * 1.10f) * (.93f + .10f * t); g = l + (g - l) * 1.10f; b = (l + (b - l) * 1.10f) * (1.10f - .14f * t);
    __m256i q = _mm256_add_epi32(_mm256_set1_epi32((int)hash(y * 7919 + frame * 104729) + x * 1597), _mm256_setr_epi32(0, 1597, 3194, 4791, 6388, 7985, 9582, 11179)); q = _mm256_mullo_epi32(_mm256_xor_si256(q, _mm256_srli_epi32(q, 15)), _mm256_set1_epi32(0x2c1b3c6d)); q = _mm256_mullo_epi32(_mm256_xor_si256(q, _mm256_srli_epi32(q, 12)), _mm256_set1_epi32(0x297a2d39)); q = _mm256_xor_si256(q, _mm256_srli_epi32(q, 15));
    f8 n = (f8)_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_and_si256(q, _mm256_set1_epi32(0xffff)), _mm256_srli_epi32(q, 16))) / 65535.f - 1.f; n *= .5f; __m256i px = _mm256_set1_epi32((int)0xff000000u); int sh = 16;
    for (f8 c : {r, g, b}) {       // film curve and sRGB from a table over the logarithm of the light: 256 steps for each doubling
      __m256i k = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(clamp8(c, 1.f / 4096, 15.99f)), 15), _mm256_set1_epi32((127 - 12) << 8)); f8 e = _mm256_i32gather_ps(FILM.t, k, 4);
      px = _mm256_or_si256(px, _mm256_slli_epi32(_mm256_cvttps_epi32(clamp8(e + n + .5f, 0, 255)), sh)); sh -= 8;
    }
    if (x + 8 <= w) _mm256_storeu_si256((__m256i *)(out + 4 * x), px); else { uint8_t z[32]; _mm256_storeu_si256((__m256i *)z, px); memcpy(out + 4 * x, z, 4 * (w - x)); }
  }
}

inline double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// q: samples per pixel on moving things
void draw(Game &G, const float *at, int q, uint8_t *out) {
  const Scene &S = *G.S; const int w = G.w, h = G.h, B = 4, nx = w / B, ny = h / B; double T0 = now(); if (G.ready) { std::lock_guard<std::mutex> l(G.swap_); Look &O = G.next; std::swap(G.col, O.col); std::swap(G.dep, O.dep); std::swap(G.kd, O.kd); std::swap(G.coat, O.coat); std::swap(G.nr, O.nr); std::swap(G.env[0], O.env[0]); std::swap(G.env[1], O.env[1]); G.hz = O.hz; G.fogd = O.fogd; G.cord = O.cord; G.tape[0] = O.tape[0]; G.tape[1] = O.tape[1]; G.expo = O.expo; G.flake = O.flake; std::swap(G.sway, O.sway); { const int W2 = G.pw / 2, H2 = G.ph / 2, Q = G.pw / 32 + 1; G.swb.assign((size_t)Q * (G.ph / 32 + 2), 0); for (int j = 0; j < H2; j++) for (int i = 0; i < W2; i++) if (G.sway[(size_t)j * W2 + i]) G.swb[(j / 16) * Q + i / 16] = 1; } for (int k = 0; k < O.nl; k++) G.S->L[k] = O.L[k], G.S->LN[k] = normalize(cross(O.L[k].u.xyz, O.L[k].v.xyz)); G.ready = false; } G.frame++; G.qf = G.cf; G.qrt = G.crt; G.qu = G.cu;
  G.cf = normalize(F3(at[0], at[1], at[2]) - G.eye); G.crt = normalize(cross(G.cf, F3(0, 1, 0))); G.cu = cross(G.crt, G.cf);
  auto ray = [&](float x, float y) { return G.cf + G.crt * ((2 * x / w - 1) * G.tx) + G.cu * ((1 - 2 * y / h) * G.ty); };
  auto prj = [&](float3 p, float *x, float *y) { float3 d = p - G.eye; float z = dot(d, G.cf); if (z < .3f) return false; *x = (dot(d, G.crt) / (z * G.tx) * .5f + .5f) * w; *y = (.5f - dot(d, G.cu) / (z * G.ty) * .5f) * h; return true; };
  // which 8x8 tiles can see a moving thing, directly or mirrored
  G.tile.assign(nx * ny, 0); G.mir.assign(nx * ny, 0); auto mark = [&](std::vector<uint8_t> &t, float x, float y, float m, int v) { int a = std::max(0, (int)floor((x - m) / B)), b = std::min(nx - 1, (int)floor((x + m) / B)), c = std::max(0, (int)floor((y - m) / B)), d = std::min(ny - 1, (int)floor((y + m) / B)); for (int j = c; j <= d; j++) for (int i = a; i <= b; i++) t[j * nx + i] = std::max<int>(t[j * nx + i], v); };
  for (int o = 0; o < 2; o++) for (int k = 0; k < 3; k++) G.bbox[o][k] = 1e9f, G.bbox[o][3 + k] = -1e9f;
  std::mutex bm; par((G.nv + 1023) / 1024, [&](int J) { float BB[2][6]; for (auto &b : BB) for (int k = 0; k < 3; k++) b[k] = 1e9f, b[3 + k] = -1e9f; for (int i = J * 1024; i < std::min(G.nv, (J + 1) * 1024); i++) {
    float3 a = F3(G.p0[3 * i], G.p0[3 * i + 1], G.p0[3 * i + 2]), b = F3(G.p1[3 * i], G.p1[3 * i + 1], G.p1[3 * i + 2]); float x, y, X, Y; { float *bb = BB[b.z > 0]; for (int k = 0; k < 3; k++) bb[k] = min(bb[k], min(a[k], b[k])), bb[3 + k] = max(bb[3 + k], max(a[k], b[k])); }
    if (!prj(a, &x, &y) || !prj(b, &X, &Y)) continue; float mv = fabs(X - x) + fabs(Y - y); int n = std::min(3 * q, q + (int)(mv * .8f)), st = 1 + (int)(mv / 6); for (int k = 0; k <= st; k++) mark(G.tile, x + (X - x) * k / st, y + (Y - y) * k / st, 2.5f, n);
    if (!(i & 1)) { a.y = -b.y; a.x = b.x; a.z = b.z; if (prj(a, &x, &y)) mark(G.mir, x, y, 7.f, 1); }
  } std::lock_guard<std::mutex> lk(bm); for (int o = 0; o < 2; o++) for (int k = 0; k < 3; k++) G.bbox[o][k] = min(G.bbox[o][k], BB[o][k]), G.bbox[o][3 + k] = max(G.bbox[o][3 + k], BB[o][3 + k]); });
  { float x, y, X, Y; if (prj(G.b0, &x, &y) && prj(G.b1, &X, &Y)) { float r = G.br / (length(G.b1 - G.eye) * G.ty) * h * .5f + 2; int st = 1 + (int)((fabs(X - x) + fabs(Y - y)) / 4); for (int k = 0; k <= st; k++) mark(G.tile, x + (X - x) * k / st, y + (Y - y) * k / st, r, std::clamp(q * 6, 8, 24)); float3 m = G.b1; m.y = -m.y; if (prj(m, &x, &y)) mark(G.mir, x, y, 8, 1); } }
  double T1 = now(); shadows(G); double T2 = now();
  // the moving things
  const size_t N = w * h; for (auto *b : {&G.dyn, &G.refl, &G.alb, &G.nrm, &G.tmp, &G.mot, &G.hl[0], &G.hl[1], &G.hn[0], &G.hn[1]}) if (b->size() != N) b->assign(N, F4(0));
  for (auto &c : G.calm) if (c.size() != N) c.assign(N, 0); auto &NC = G.calm[G.hb ^ 1], &OC = G.calm[G.hb]; const auto &PL = G.hl[G.hb], &PN = G.hn[G.hb]; const int edge = q < 2 ? 3 : h > 1200 ? 4 : 5;          // q 1: a hot, slow computer
  std::vector<int> jt, jm; for (int i = 0; i < nx * ny; i++) { if (G.tile[i]) jt.push_back(i); if (G.mir[i]) jm.push_back(i); }
  par(((int)jt.size() + 7) / 8, [&](int J) { for (int j = J * 8; j < std::min(J * 8 + 8, (int)jt.size()); j++) { int t = jt[j], n = G.tile[t]; for (int y = t / nx * B; y < (t / nx + 1) * B; y++) for (int x = t % nx * B; x < (t % nx + 1) * B; x++) {
    int i = y * w + x; Rng r; r.a = hash(i * 9781 + G.frame * 6271); r.b = hash(r.a + 3) | 1; r.seed = hash(r.a ^ 77777); float3 c0 = normalize(ray(x + .5f, y + .5f)); float tn; float3 nc; float cv = netcov(G, c0, &tn, &nc); float px = (dot(c0, G.pr) / dot(c0, G.pf) / G.ptx * .5f + .5f) * G.pw, py = (.5f - dot(c0, G.pu) / dot(c0, G.pf) / G.pty * .5f) * G.ph; float td = G.dep[(size_t)std::clamp((int)py, 0, G.ph - 1) * G.pw + std::clamp((int)px, 0, G.pw - 1)];
    float4 c = F4(0), al = F4(0), nn = F4(0); float t0 = raw(&r); Paint pt; int m0 = -9, used = 0; bool even = true; float3 n0 = F3(0), a0 = F3(0); float z0 = 0; const int first = std::max(2, n / 2), top = std::max(n, edge); float4 mo = F4(0); bool sure = false;
    for (int k = 0; k < top; k++) {
      if (k == 1 && sure) break; if (k == first && even) break;                          // inside one surface or beside it: the earlier pictures and the filter below do the rest
      used++; r.idx = k; r.dim = 0; float time = t0 + k * .61803399f; time -= floor(time); float fx = filt(rnd(&r)) * .75f, fy = filt(rnd(&r)) * .75f, R = sqrt(rnd(&r)) * G.lens, th = rnd(&r) * 2 * PI; float3 lo = G.crt * (R * cos(th)) + G.cu * (R * sin(th)), o = G.eye + lo, d = normalize(ray(x + .5f + fx, y + .5f + fy) * G.focus - lo);
      Hit q; q.t = td * 1.002f; if (!hitd<false>(G, o, d, time, q)) { if (k && m0 != -2) even = false; m0 = -2; continue; } float3 A, M; float3 L = lit(G, o, d, q, time, &r, 1, &A, &M, k & 1 ? &pt : (pt.mi = -1, &pt)); { int m = q.prim < 0 ? -3 : (S.g[1].I[q.prim].w & 255); if (!k) m0 = m, n0 = M, z0 = q.t, a0 = A; else if (m != m0 || dot(M, n0) < .8f || fabs(q.t - z0) > .08f || fabs(A.x - a0.x) + fabs(A.y - a0.y) + fabs(A.z - a0.z) > .12f) even = false; } float T = exp(-G.fogd * q.t); L = L * T + G.hz * (1 - T); if (!(L.x + L.y + L.z < 1e6f)) continue; if (tn > 0 && q.t > tn) L = mix(L, nc, cv); L = min(L, F3(8)); c += F4(L, 1); al += F4(A, 1); nn += F4(M, q.t);
      if (mo.w == 0 && q.prim >= 0 && S.g[1].I[q.prim].z >= 0) {      // where this point of the surface was in the last picture
        const int4 ix = S.g[1].I[q.prim]; const float w0 = 1 - q.u - q.v; float3 p = o + d * q.t, b; for (int m = 0; m < 3; m++) b[m] = p[m] - 2 * (w0 * (G.p1[3 * ix.x + m] - G.p0[3 * ix.x + m]) + q.u * (G.p1[3 * ix.y + m] - G.p0[3 * ix.y + m]) + q.v * (G.p1[3 * ix.z + m] - G.p0[3 * ix.z + m]));
        float X, Y; if (prj(p, &X, &Y)) { float3 e = b - G.eye; float z = dot(e, G.qf); if (z > .3f) mo = F4((dot(e, G.qrt) / (z * G.tx) * .5f + .5f) * w - X, (.5f - dot(e, G.qu) / (z * G.ty) * .5f) * h - Y, length(e), 1); }
        if (!k && mo.w > 0 && n <= 4 && G.frame > 4 && (x + 2 * y + G.frame) % (edge < 4 ? 8 : 4)) {      // seen before and calm then: one new sample is enough
          const int u = (int)(x + mo.x + .5f), v = (int)(y + mo.y + .5f); if (u >= 0 && v >= 0 && u < w && v < h && OC[(size_t)v * w + u] && PL[(size_t)v * w + u].w >= 3 && fabs(PN[(size_t)v * w + u].w - mo.z) < .05f) sure = true; }
      }
    }
    NC[i] = even && m0 != -2; G.dyn[i] = c / used; G.alb[i] = c.w > 0 ? F4(al.xyz / c.w, 1) : F4(0); G.nrm[i] = c.w > 0 ? nn / c.w : F4(0); G.mot[i] = mo;
  } } });
  // carry the light on each surface point over from the last pictures (paint excluded)
  const int hb = G.hb ^= 1; auto &HL = G.hl[hb], &HN = G.hn[hb], &OL = G.hl[hb ^ 1], &ON = G.hn[hb ^ 1]; const bool old = G.frame > 1;
  par(((int)G.hj[hb].size() + 63) / 64, [&](int J) { for (int j = J * 64; j < std::min(J * 64 + 64, (int)G.hj[hb].size()); j++) { int t = G.hj[hb][j]; for (int y = 0; y < B; y++) memset(&HL[(t / nx * B + y) * w + t % nx * B], 0, 16 * B); } });
  G.hj[hb] = jt;
  par(((int)jt.size() + 15) / 16, [&](int J) { for (int j = J * 16; j < std::min(J * 16 + 16, (int)jt.size()); j++) { int t = jt[j]; for (int y = t / nx * B; y < (t / nx + 1) * B; y++) for (int x = t % nx * B; x < (t % nx + 1) * B; x++) {
    int i = y * w + x; float4 c = G.dyn[i]; if (c.w <= 0) continue; float3 l = c.xyz / c.w / (G.alb[i].xyz + .02f); float n = 1; const float4 mo = G.mot[i], N0 = G.nrm[i];
    if (old && mo.w > 0) { float X = x + mo.x, Y = y + mo.y, ws = 0; int a = (int)floor(X), b = (int)floor(Y); X -= a; Y -= b; float4 s = F4(0); const float nl = length(N0.xyz);
      for (int q = 0; q < 4; q++) { int u = a + (q & 1), v = b + (q >> 1); if (u < 0 || v < 0 || u >= w || v >= h) continue; const float4 L = OL[v * w + u], M = ON[v * w + u]; if (L.w <= 0 || fabs(M.w - mo.z) > .07f || dot(M.xyz, N0.xyz) < .8f * nl * length(M.xyz)) continue; float W = (q & 1 ? X : 1 - X) * (q >> 1 ? Y : 1 - Y); s += L * W; ws += W; }
      if (ws > .25f) { s /= ws; n = min(s.w + 1, 14.f); l = mix(s.xyz, l, 1 / n); } }
    HL[i] = F4(l, n); HN[i] = N0;
  } } });
  // calm the remaining noise of the lighting, keep paint, outlines and shape
  par(((int)jt.size() + 7) / 8, [&](int J) { for (int j = J * 8; j < std::min(J * 8 + 8, (int)jt.size()); j++) { int t = jt[j], n = G.tile[t]; for (int y = t / nx * B; y < (t / nx + 1) * B; y++) for (int x = t % nx * B; x < (t % nx + 1) * B; x++) {
    int i = y * w + x; float4 c = G.dyn[i]; if (c.w <= 0) { G.tmp[i] = c; continue; } float4 N0 = G.nrm[i]; float3 A0 = G.alb[i].xyz + .02f, s = F3(0); float ws = 0;
    for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) { int X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= w || Y >= h || !G.tile[Y / B * nx + X / B]) continue; int k = Y * w + X; float4 q = G.dyn[k]; if (q.w <= 0) continue; float3 dn = G.nrm[k].xyz - N0.xyz; float g = dot(dn, dn) * 10 + fabs(G.nrm[k].w - N0.w) * 12 + (dx * dx + dy * dy) * .22f; if (g > 5) continue; float W = exp(-g) * q.w; s += HL[k].xyz * W; ws += W; }
    G.tmp[i] = ws > 0 ? F4(s / ws * A0 * c.w, c.w) : c;
  } } });
  // outlines and paint settle over several pictures: what is seen now, mixed with what was seen of the same place before, kept within its surroundings
  auto &TA = G.ta[hb], &TO = G.ta[hb ^ 1]; if (TA.size() != N) G.ta[0].assign(N, F4(0)), G.ta[1].assign(N, F4(0)), G.was.assign(nx * ny, 0); if ((int)G.was.size() != nx * ny) G.was.assign(nx * ny, 0);
  par(((int)jt.size() + 15) / 16, [&](int J) { for (int j = J * 16; j < std::min(J * 16 + 16, (int)jt.size()); j++) { int t = jt[j]; for (int y = t / nx * B; y < (t / nx + 1) * B; y++) for (int x = t % nx * B; x < (t % nx + 1) * B; x++) {
    const int i = y * w + x; float4 c = G.tmp[i], lo = c, hi = c; float4 mo = G.mot[i]; float z = mo.w > 0 ? G.nrm[i].w : 1e9f;
    for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { const int X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= w || Y >= h) continue; const int k = Y * w + X; if (!G.tile[Y / B * nx + X / B]) { lo = _mm_min_ps(lo, _mm_setzero_ps()); continue; } const float4 q = G.tmp[k]; lo = _mm_min_ps(lo, q); hi = _mm_max_ps(hi, q); if (G.mot[k].w > 0 && G.nrm[k].w < z - .05f) mo = G.mot[k], z = G.nrm[k].w; }
    if (G.frame > 1 && mo.w > 0) { float X = x + mo.x, Y = y + mo.y; const int a = (int)floor(X), b = (int)floor(Y); X -= a; Y -= b;
      if (a >= 0 && b >= 0 && a + 1 < w && b + 1 < h && G.was[(b / B) * nx + a / B]) { float4 s = F4(0); for (int q = 0; q < 4; q++) { const int u = a + (q & 1), v = b + (q >> 1); if (G.was[(v / B) * nx + u / B]) s += TO[(size_t)v * w + u] * ((q & 1 ? X : 1 - X) * (q >> 1 ? Y : 1 - Y)); }
        s = _mm_min_ps(_mm_max_ps(s, lo), hi); c = s + (c - s) * (.13f + .5f * (X * (1 - X) + Y * (1 - Y))); } }
    TA[i] = c;
  } } });
  std::fill(G.was.begin(), G.was.end(), 0); for (int t : jt) G.was[t] = 1;
  double T3 = now();
  // their mirror images in the wet court
  auto look = [&](int x, int y, float3 *d) { *d = normalize(ray(x + .5f, y + .5f)); float z = dot(*d, G.pf); int px = (dot(*d, G.pr) / z / G.ptx * .5f + .5f) * G.pw, py = (.5f - dot(*d, G.pu) / z / G.pty * .5f) * G.ph; return std::clamp(py, 0, G.ph - 1) / 2 * (G.pw / 2) + std::clamp(px, 0, G.pw - 1) / 2; };
  const int nr = std::max(2, q * 3 / 8);
  par(((int)jm.size() + 7) / 8, [&](int J) { for (int j = J * 8; j < std::min(J * 8 + 8, (int)jm.size()); j++) { int t = jm[j]; for (int y = t / nx * B; y < (t / nx + 1) * B; y++) for (int x = t % nx * B; x < (t % nx + 1) * B; x++) {
    int i = y * w + x; G.refl[i] = F4(0); if (G.tile[y / B * nx + x / B] && G.dyn[i].w > .99f) continue; float3 d; int k = look(x, y, &d); if (G.nr[k].w <= 0) continue; float3 p = G.eye + d * G.kd[k].w, wo = -d; p.y = 1e-3f; Lobe L; L.n = L.sn = G.nr[k].xyz; L.a = G.nr[k].w; L.ps = 1; Rng r; r.a = hash(i * 7919 + G.frame * 104729); r.b = hash(r.a) | 1; r.seed = r.a; float4 c = F4(0); float T = exp(-G.fogd * G.kd[k].w);
    for (int m = 0; m < nr; m++) { r.idx = m; r.dim = 0; float3 wi = bsdf_sample(&L, wo, &r); if (wi.y <= 1e-3f) continue; Hit q; q.t = 40; float time = (m + .5f) / nr; if (!hitd<false>(G, p, wi, time, q)) continue; float3 h = normalize(wo + wi); float vh = dot(wo, h), nl = max(dot(L.sn, wi), 0.f), g = fresnel(vh, .021f) * smithV(nl, max(dot(L.sn, wo), 1e-3f), L.a) * nl * 4 * vh / max(dot(L.sn, h), 1e-3f); c += F4(min(lit(G, p, wi, q, time, &r, 1, nullptr, nullptr) * (g * T), F3(4)), 1); }
    G.refl[i] = c / nr;
  } } });
  double T4 = now();
  std::vector<std::array<Bed, 4>> beds; stringbeds(G, prj, beds);
  std::vector<Streak> drops; G.clock += G.air[5]; falling(G, prj, drops); std::vector<std::vector<int>> band((h + 7) / 8); for (int i = 0; i < (int)drops.size(); i++) { const Streak &s = drops[i]; int a = std::max(0, (int)floor((min(s.y0, s.y1) - 2 * s.r - 1) / 8)), b = std::min((int)band.size() - 1, (int)floor((max(s.y0, s.y1) + 2 * s.r + 1) / 8)); for (int k = a; k <= b; k++) band[k].push_back(i); }
  const float clk = (float)fmod(G.clock, 4096.), gust = G.air[7], heat = G.air[6];
  // put the picture together and grade it
  float nyb = -1e9f, nya = 1e9f, nxa = 1e9f, nxb = -1e9f; for (float x : {G.nx0 - .3f, 0.f, G.nx1 + .3f}) for (float y : {0.f, 1.15f}) { float X, Y; if (prj(F3(x, y, 0), &X, &Y)) nya = min(nya, Y - 12), nyb = max(nyb, Y + 12), nxa = min(nxa, X), nxb = max(nxb, X); }
  const int na = (int)clamp(nxa, 0, w), nb = (int)clamp(nxb, 0, w), w8 = (w + 7) & ~7; const float qx = .5f * G.pw / G.ptx, qy = .5f * G.ph / G.pty; const f8 ix = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
  par((h + 7) / 8, [&](int jb) {
    static thread_local std::vector<float> R, PX, PY; static thread_local std::vector<float4> CC; R.resize(3 * w8); PX.resize(w8); PY.resize(w8); CC.resize(w8); float4 *C = CC.data();
    auto K = [&](int x) { return std::clamp((int)(PY[x] + .5f), 0, G.ph - 1) / 2 * (G.pw / 2) + std::clamp((int)(PX[x] + .5f), 0, G.pw - 1) / 2; };
    auto far_ = [&](int x) { return G.dep[(size_t)std::clamp((int)(PY[x] + .5f), 0, G.ph - 1) * G.pw + std::clamp((int)(PX[x] + .5f), 0, G.pw - 1)]; };
    for (int y = jb * 8; y < std::min(jb * 8 + 8, h); y++) {
      // the stadium: where each pixel looks on the plate
      const float3 d0 = ray(.5f, y + .5f), dd = G.crt * (2 * G.tx / w); const float f0 = dot(d0, G.pf), f1 = dot(dd, G.pf), r0 = dot(d0, G.pr) * qx, r1 = dot(dd, G.pr) * qx, u0 = dot(d0, G.pu) * qy, u1 = dot(dd, G.pu) * qy;
      for (int x = 0; x < w; x += 8) { f8 X = ix + (float)x, iz = 1.f / (f0 + f1 * X); _mm256_storeu_ps(&PX[x], (r0 + r1 * X) * iz + (G.pw * .5f - .5f)); _mm256_storeu_ps(&PY[x], (G.ph * .5f - .5f) - (u0 + u1 * X) * iz); }
      if (gust > .5f && y < h * 3 / 5) for (int x8 = 0; x8 < w; x8 += 8) if (const int by = std::clamp((int)PY[x8], 0, G.ph - 1) / 32, bx = std::clamp((int)PX[x8], 0, G.pw - 1) / 32, bz = std::clamp((int)PX[std::min(x8 + 7, w - 1)], 0, G.pw - 1) / 32; G.swb[by * (G.pw / 32 + 1) + bx] | G.swb[by * (G.pw / 32 + 1) + bz]) for (int x = x8; x < std::min(x8 + 8, w); x++) { const int m = G.sway[(size_t)(std::clamp((int)PY[x], 0, G.ph - 1) / 2) * (G.pw / 2) + std::clamp((int)PX[x], 0, G.pw - 1) / 2]; if (m) { const float X = PX[x], Y = PY[x], a = m / 255.f * min(gust, 20.f) * G.ph * 1.6e-4f, q = X * .006f; PX[x] += a * (1.2f + sin(clk * 1.7f + q) + .5f * sin(clk * 4.3f + X * .031f + Y * .02f)); PY[x] += a * .4f * sin(clk * 3.1f + X * .023f - Y * .017f); } }
      if (heat > 6) {                                                       // hot air over the court bends the light
        const float a = min(heat, 40.f) * G.ph * 1.3e-5f, el = d0.y / length(d0);
        auto sn = [](f8 v) { v = v * .15915494f; v = v - (f8)_mm256_round_ps(v, 8); f8 p = v * (8.f - 16.f * (f8)_mm256_andnot_ps(_mm256_set1_ps(-0.f), v)); return p * (.775f + .225f * (f8)_mm256_andnot_ps(_mm256_set1_ps(-0.f), p)); };
        if (el < .22f && (el > 0 || G.eye.y > -16 * el)) for (int x = 0; x < w; x += 8) {
          alignas(32) float z[8]; bool any = false; for (int k = 0; k < 8; k++) { z[k] = far_(std::min(x + k, w - 1)); any |= z[k] > 16; } if (!any) continue;
          f8 Z = _mm256_load_ps(z), X = _mm256_loadu_ps(&PX[x]), Y = _mm256_loadu_ps(&PY[x]), t = clamp8((Z - 16.f) / 18.f, 0, 1), H = _mm256_blendv_ps(5.5f + Z * el, _mm256_set1_ps(9), _mm256_cmp_ps(Z, _mm256_set1_ps(900), _CMP_GT_OQ)), u = clamp8((9.f - H) / 8.f, 0, 1), b = a * t * t * (3.f - 2.f * t) * u * u * (3.f - 2.f * u);
          _mm256_storeu_ps(&PX[x], X + b * sn(Y * .21f + clk * 9.f + X * .013f)); _mm256_storeu_ps(&PY[x], Y + b * .7f * sn(Y * .13f + clk * 7.f + X * .05f)); } }
      for (int x = 0; x < w; x++) C[x] = plate(G, PX[x], PY[x]);
      if (d0.y < 0 && G.marked) {                                           // footprints in snow, wet or scuffed spots
        const float t = -G.eye.y / d0.y, X0 = (G.eye.x + d0.x * t) / TC + TW / 2, X1 = dd.x * t / TC, Z0 = (G.eye.z + d0.z * t) / TC + TH / 2, Z1 = dd.z * t / TC; const int za = std::clamp((int)min(Z0, Z0 + Z1 * w), 0, TH - 1), zb = std::clamp((int)max(Z0, Z0 + Z1 * w), 0, TH - 1); int a = TW, b = 0; for (int z = za; z <= zb; z++) a = std::min(a, (int)G.tlo[z]), b = std::max(b, (int)G.thi[z]);
        if (b >= a) { float l = (a - 2 - X0) / X1, r = (b + 2 - X0) / X1; if (l > r) std::swap(l, r); const float3 dark = mix(F3(.86f, .87f, .88f), F3(.56f, .59f, .63f), G.marksnow); for (int x = std::max(0, (int)l); x < std::min(w, (int)r + 1); x++) { const float X = X0 + X1 * x - .5f, Z = Z0 + Z1 * x - .5f; const int A = (int)X, D = (int)Z; if (A < 1 || D < 2 || A >= TW - 2 || D >= TH - 3) continue; auto at_ = [&](int A, int D, float a, float b) { const uint8_t *o = &G.trace[D * TW + A]; return ((o[0] * (1 - a) + o[1] * a) * (1 - b) + (o[TW] * (1 - a) + o[TW + 1] * a) * b) / 255.f; };
          const float v = at_(A, D, X - A, Z - D), v1 = at_(A, D + 2, X - A, Z - D); if (v + v1 < .004f || far_(x) > 1.03f * t * length(d0 + dd * x) || G.nr[K(x)].w <= 0) continue; C[x].xyz = C[x].xyz * mix(F3(1), dark, v) * (1 + .28f * G.marksnow * (v1 - v)); } } }
      // shadows of the moving things: a picture row is a straight line on the ground (the camera never rolls)
      if (d0.y < 0) {
        const float t = -G.eye.y / d0.y, X0 = G.eye.x + d0.x * t, X1 = dd.x * t, Z0 = G.eye.z + d0.z * t, Z1 = dd.z * t; const SMap *row[32]; int nr = 0, lo = w, hi = 0;
        for (auto &m : G.maps) { float a = 0, b = w; auto cut = [&](float p, float q, float l, float r) { if (fabs(q) < 1e-9f) { if (p < l || p > r) b = -1; return; } float s = (l - p) / q, e = (r - p) / q; a = max(a, min(s, e)); b = min(b, max(s, e)); };
          cut(X0, X1, m.x0 * m.cell, (m.x0 + m.w) * m.cell); cut(Z0, Z1, m.z0 * m.cell, (m.z0 + m.h) * m.cell); if (b > a && nr < 32) row[nr++] = &m, lo = std::min(lo, (int)a), hi = std::max(hi, std::min(w, (int)b + 2)); }
        for (int x = lo; x < hi; x++) {
          const float X = X0 + X1 * x, Z = Z0 + Z1 * x; float occ[8] = {}; bool any = false;
          for (int q = 0; q < nr; q++) { const SMap *m = row[q]; float a = X / m->cell - m->x0 - .5f, b = Z / m->cell - m->z0 - .5f; if (a < 0 || b < 0 || a >= m->w - 1 || b >= m->h - 1) continue; int A = (int)a, D = (int)b; a -= A; b -= D; const float *o = &m->t[D * m->w + A]; float v = (o[0] * (1 - a) + o[1] * a) * (1 - b) + (o[m->w] * (1 - a) + o[m->w + 1] * a) * b; if (v > occ[m->k]) occ[m->k] = v, any = true; }
          int k; if (any && G.nr[k = K(x)].w > 0) { float3 c = C[x].xyz, p = F3(X, 0, Z), sub = F3(0); for (int l = 0; l < S.nl; l++) if (occ[l] > 0) { float3 z = S.L[l].c.xyz - p; float d2 = dot(z, z); sub += S.L[l].e.xyz * (occ[l] * (S.L[l].e.w > 0 ? G.coat[k].w : 1.f) * S.L[l].c.w * max(-dot(S.LN[l], z), 0.f) * z.y / (d2 * d2)); } // surface data has half the resolution of the picture: take the shadow as a share, so the grain of the paint stays as it is
            float4 av = F4(0), kd = F4(0); const int hw = G.pw / 2, qx_ = k % hw, qy_ = k / hw; for (int v = -1; v <= 1; v++) for (int u = -1; u <= 1; u++) { const int X2 = std::clamp(qx_ + u, 0, hw - 1), Y2 = std::clamp(qy_ + v, 0, G.ph / 2 - 1); const size_t m = (size_t)Y2 * hw + X2; if (G.nr[m].w <= 0) continue; kd += F4(G.kd[m].xyz, 1); for (int q = 0; q < 4; q++) av += (float4)_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)&G.col[4 * ((size_t)(2 * Y2 + (q >> 1)) * G.pw + 2 * X2 + (q & 1))])) * .25f; }
            const float3 sh = sub * kd.xyz / (av.xyz + 1e-6f); C[x].xyz = c * max(F3(1) - sh, F3(.12f)); }
        }
      }
      for (int b = 0; b < nx; b++) if (G.mir[y / B * nx + b]) for (int x = b * B; x < (b + 1) * B; x++) {      // mirror images
        const int k = K(x); if (G.nr[k].w <= 0) continue; float4 s = F4(0); float ww = 0; const int D = G.nr[k].w > .002f ? 2 : 0;
        for (int dy = -D; dy <= D; dy++) for (int dx = -D; dx <= D; dx++) { int X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= w || Y >= h || !G.mir[Y / B * nx + X / B]) continue; float g = 1.f / (1 + dx * dx + dy * dy); s += G.refl[Y * w + X] * g; ww += g; }
        s /= ww; if (s.w > 0) { float3 c = C[x].xyz; C[x].xyz = max(c - G.coat[k].xyz * s.w, c * .3f) + s.xyz; }
      }
      if (y > nya && y < nyb) for (int x = na; x < nb; x++) { float tn; float3 nc; float cv = netcov(G, normalize(d0 + dd * x), &tn, &nc); if (cv > 0 && far_(x) > tn) C[x].xyz = mix(C[x].xyz, nc, cv); }
      for (int b = 0; b < nx; b++) if (G.tile[y / B * nx + b]) for (int x = b * B; x < (b + 1) * B; x++) { float4 q = TA[y * w + x]; C[x].xyz = C[x].xyz * (1 - q.w) + q.xyz; }
      for (const auto &B : beds) if (y >= B[0].y0 && y < B[0].y1) { const float3 lit = G.tape[B[0].c.z > 0] * .85f; const float pix = 2 * G.ty / h; for (int x = B[0].x0; x < B[0].x1; x++) { const float3 d = normalize(d0 + dd * x); float a = 0, t = 0, z = 0; for (int k = 0; k < 4; k++) { const float c = bedcov(B[k], G.eye, d, pix, &t); if (c > 0) a += .25f * c, z = t; } if (a <= 0) continue;
          const float4 N = G.nrm[y * w + x]; if (N.w > 0 && G.tile[y / 8 * nx + x / 8] && G.tmp[y * w + x].w > .5f ? N.w < z - .01f : far_(x) < z) continue; C[x].xyz = mix(C[x].xyz, lit, a); } }
      for (int i : band[jb]) { const Streak &s = drops[i]; const float dx = s.x1 - s.x0, dy = s.y1 - s.y0, L2 = dx * dx + dy * dy + 1e-6f, R2 = 2 * s.r; const int a = std::max(0, (int)(min(s.x0, s.x1) - R2)), b = std::min(w - 1, (int)(max(s.x0, s.x1) + R2 + 1)); const float3 col = s.z < 0 ? F3(0) : mix(G.flake, G.hz, .35f);
        for (int x = a; x <= b; x++) { const float t = clamp(((x + .5f - s.x0) * dx + (y + .5f - s.y0) * dy) / L2, 0.f, 1.f), ex = x + .5f - s.x0 - dx * t, ey = y + .5f - s.y0 - dy * t, q = (ex * ex + ey * ey) / (s.r * s.r); if (q > 4) continue; const float4 N = G.nrm[y * w + x]; if (N.w > 0 && G.tile[y / B * nx + x / B] && G.tmp[y * w + x].w > .5f ? N.w < s.z : far_(x) < s.z) continue; C[x].xyz = mix(C[x].xyz, col, s.a * exp(-q)); } }
      for (int x = 0; x < w; x++) R[x] = C[x].x, R[w8 + x] = C[x].y, R[2 * w8 + x] = C[x].z;
      grade(R.data(), w8, w, h, y, G.frame, out + 4 * w * y);
    }
  });
  double T5 = now(); G.ms[0] = T1 - T0; G.ms[1] = T2 - T1; G.ms[2] = T3 - T2; G.ms[3] = T4 - T3; G.ms[4] = T5 - T4; G.ms[5] = jt.size() * 16; G.ms[6] = jm.size() * 16;
}
}
using namespace e;
struct Eng;
API void g_free(Game *G) { delete G; }
API Game *g_new(Scene *S, int w, int h) { Game *G = new Game; G->S = S; G->w = w; G->h = h; return G; }
// heavy part, in rows so that it can be shared between machines; then the probes and the noise filter
API void g_measure(Game *G, int spp, int skip, int y0, int y1) { G->S->skip = skip; measure(G->R, *G->S, spp, y0, y1); G->S->skip = 0; }
API void g_measured(Game *G, int spp, int skip) { G->S->skip = skip; measure_probes(G->R, *G->S, spp); smooth_transfer(G->R); G->S->skip = 0; }
API void g_dims(Game *G, int *o) { o[0] = G->R.w2; o[1] = G->R.h2; }
// the light of the moment. own: threads of its own (0 = all). sun and lamps come physical in S; the exposure is found here
API float g_relight(Game *G, Scene *S, const float *cam, const float *lights, int nl, float lamps, float key, float adapt, int own) {
  static thread_local Pool *few = nullptr; if (own > 0 && !few) few = new Pool(own, true); mine = own > 0 ? few : nullptr; static Scene T; T.nl = nl; memcpy(T.L, lights, nl * sizeof(Light)); for (int k = 0; k < nl; k++) T.LN[k] = normalize(cross(T.L[k].u.xyz, T.L[k].v.xyz)); Cam C; memcpy(&C, cam, sizeof C);
  static std::mutex one; std::lock_guard<std::mutex> a(one); static Look O; relight(G->R, S->g[0].bvh, T, &C, lamps, key, adapt, O); { std::lock_guard<std::mutex> l(G->swap_); std::swap(G->next, O); G->ready = true; } mine = nullptr; Relight &R = G->R; G->pw = R.W; G->ph = R.H; G->eye = R.eye; G->pf = R.f; G->pr = R.rt; G->pu = R.u; G->ptx = R.tx; G->pty = R.ty; return G->R.expo;
}
template <class F> void blob(Game &G, F f) {
  Relight &R = G.R; for (int *p : {&R.W, &R.H, &R.w2, &R.h2}) f(p, 4); f(&R.tx, 4); f(&R.ty, 4); for (float3 *p : {&R.eye, &R.f, &R.rt, &R.u}) f(p, 16); const size_t n = (size_t)R.w2 * R.h2; R.A.s.resize((size_t)R.W * R.H * SS); R.A.T.resize(n * NT); R.M.s.resize(n); R.M.T.resize(n * NT); R.P.s.resize(2 * Relight::EN * Relight::EN); R.P.T.resize(R.P.s.size() * NT);
  for (Layer *l : {&R.A, &R.M, &R.P}) f(l->s.data(), l->s.size() * sizeof(Samp)), f(l->T.data(), l->T.size() * 2);
}
API void g_plate(Game *G, uint8_t *o) { const Look &L = G->ready ? G->next : *(new Look); par(G->R.H, [&](int y) { for (int x = 0; x < G->R.W; x++) { const size_t i = (size_t)y * G->R.W + x; float4 c = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)&L.col[i * 4])); float3 t = tone(c.xyz); for (int k = 0; k < 3; k++) o[i * 3 + k] = (uint8_t)(t[k] * 255 + .5f); } }); }
// presses a mark (ellipse with half axes a, b along yaw) of the given depth into the ground; keep < 1: older marks fade (snow fills them, the sun dries them)
API void g_trace(Game *G, int n, const float *m, float keep, float snow) {
  if (G->trace.empty()) G->trace.assign(TW * TH, 0), G->tlo.assign(TH, TW), G->thi.assign(TH, -1); G->marksnow = snow;
  if (keep < 1 && G->marked) { bool any = false; for (int z = 0; z < TH; z++) if (G->thi[z] >= G->tlo[z]) { int a = TW, b = -1; for (int x = G->tlo[z]; x <= G->thi[z]; x++) { uint8_t &v = G->trace[z * TW + x]; v = (uint8_t)(v * keep); if (v) a = std::min(a, x), b = x; } G->tlo[z] = a; G->thi[z] = b; any |= b >= a; } G->marked = any; }
  for (int i = 0; i < n; i++) { const float *q = m + 6 * i, c = cosf(q[4]), s = sinf(q[4]), R = max(q[2], q[3]) + .03f, X = q[0] / TC + TW / 2, Z = q[1] / TC + TH / 2; for (int z = std::max(0, (int)(Z - R / TC)); z < std::min(TH, (int)(Z + R / TC) + 1); z++) for (int x = std::max(0, (int)(X - R / TC)); x < std::min(TW, (int)(X + R / TC) + 1); x++) {
    const float dx = (x + .5f - X) * TC, dz = (z + .5f - Z) * TC, u = (dx * c + dz * s) / q[2], v = (-dx * s + dz * c) / q[3], r = sqrtf(u * u + v * v), k = q[5] * clamp((1.25f - r) / .4f, 0.f, 1.f); uint8_t &o = G->trace[z * TW + x]; if (k * 255 > o) o = (uint8_t)(k * 255), G->tlo[z] = std::min<short>(G->tlo[z], x), G->thi[z] = std::max<short>(G->thi[z], x), G->marked = true; } }
}
API void g_air(Game *G, const float *a) { memcpy(G->air, a, 40); }
API int g_save(Game *G, const char *p) { FILE *o = fopen(p, "wb"); if (!o) return 0; blob(*G, [&](void *d, size_t n) { fwrite(d, 1, n, o); }); return fclose(o) == 0; }
API int g_load(Game *G, const char *p) { FILE *o = fopen(p, "rb"); if (!o) return 0; bool ok = true; blob(*G, [&](void *d, size_t n) { ok &= fread(d, 1, n, o) == n; }); fclose(o); return ok; }
API void g_rig(Game *G, int ns, int nv, const float *v, const float *n, const int *bi, const float *bw, const float *VR, int nt, const int *tri, int nc, const int *cap, const float *r, const int *I) {
  Geo &g = G->S->g[1]; G->ns = ns; G->nv = nv; G->nt = nt; G->nc = nc; G->rv.assign(v, v + 3 * ns); G->rn.assign(n, n + 3 * ns); G->bi.assign(bi, bi + 4 * ns); G->bw.assign(bw, bw + 4 * ns); G->tri.assign(tri, tri + 3 * nt); G->cap.assign(cap, cap + 2 * nc); G->cr.assign(r, r + nc); G->flags.assign(nt + nc, 2);
  for (auto *p : {&G->p0, &G->p1, &G->pc}) p->assign(3 * nv, 0); for (auto *p : {&G->ca0, &G->cb0, &G->ca1, &G->cb1}) p->assign(3 * nc, 0); g.VN.assign(nv + 2 * nc, F4(0)); g.VR.assign(nv + 2 * nc, F4(0)); memcpy(g.VR.data(), VR, nv * 16ull); g.I.assign((const int4 *)I, (const int4 *)I + nt + nc); G->fresh = true;
}
API void g_wet(Game *G, int at, int n, const float *w) { for (int i = 0; i < n; i++) G->S->g[1].VN[at + i].w = w[i]; }
API void g_rest(Game *G, int at, int n, const float *v) { memcpy(&G->rv[3 * at], v, 12ull * n); }
API void g_pose(Game *G, const float *M, const float *raw, const float *rawn, int rebuild) { double t = now(); if (rebuild) G->fresh = true; pose(*G, M, raw, rawn); G->ms[7] = now() - t; }
API void g_draw(Game *G, const float *at, const float *cam, const float *ball, const float *rot, const float *net, const float *nh, float nx, int q, uint8_t *out, float *ms) {
  G->ty = cam[0]; G->tx = cam[0] * G->w / G->h; G->focus = cam[1]; G->lens = cam[2]; G->b0 = F3(ball[0], ball[1], ball[2]); G->b1 = F3(ball[3], ball[4], ball[5]); G->br = ball[6]; memcpy(G->S->BR, rot, 48); G->net = net; G->nh = nh; G->nx0 = -nx; G->nx1 = nx; draw(*G, at, q, out); memcpy(ms, G->ms, 32);
}
