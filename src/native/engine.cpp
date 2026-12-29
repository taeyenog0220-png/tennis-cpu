// C interface used by engine.py
#include "film.h"
#include "cloth.h"
#include "body.h"
#include <chrono>
#include <stdio.h>
#include "game.h"
using namespace e;
struct Eng { Scene S; Img I; };
API Scene *e_scene(Eng *E) { return &E->S; }
API void level_map(float x0, float z0, float cell, int nx, int nz, float *o) { for (int j = 0; j < nz; j++) for (int i = 0; i < nx; i++) o[j * nx + i] = min(puddle(x0 + i * cell, z0 + j * cell), .97f); }
API void sky_make(const float *a, int W, int H, float *out) { Atmos A; memcpy(&A, a, sizeof A); make_sky(A, W, H); for (int k = 0; k < 3; k++) out[k] = skymap.beam[k], out[3 + k] = skymap.amb[k]; out[6] = skymap.sunT; }
API void sky_get(float *o) { memcpy(o, skymap.p.data(), skymap.p.size() * 16); }
API void sky_light(float *o) { float3 a = F3(0); for (int k = 0; k < 2048; k++) { float u = (k + .5f) / 2048, q = k * 2.399963f, y = sqrtf(1 - u), r = sqrtf(u); a += min(sky(F3(r * cosf(q), y, r * sinf(q))), F3(60)); } for (int k = 0; k < 3; k++) o[k] = a[k] * (PI / 2048); }
API void e_wb(float r, float g, float b) { white = F3(r, g, b); }
API float sky_shade(float drift) { Atmos A = skymap.A; A.drift = drift; return cloud_shade(A, F3(0)); }
API void e_mine(int n) { static thread_local Pool *few = nullptr; if (n && !few) { few = new Pool(abs(n), n < 0); if (n < 0) humble(); } mine = n ? few : nullptr; }      // this thread works with n helpers of its own
API void e_threads(int n) { delete e::pool; e::pool = new Pool(n); }
API Eng *e_new(int w, int h) { Eng *E = new Eng; E->I.w = w; E->I.h = h; E->S.W = nullptr; E->S.wn = 4; E->S.nl = 0; return E; }
API void e_size(Eng *E, int w, int h) { E->I.w = w; E->I.h = h; }
API void e_geo(Eng *E, int slot, const float *v0, const float *v1, int nt, const int *tri, int nc, const float *a0, const float *b0, const float *a1, const float *b1, const float *r, const int *flags, const int *I, int nv, const float *VN, const float *VR) {
  Geo &g = E->S.g[slot]; g.bvh.build(Mesh{v0, v1, nt, tri, nc, a0, b0, a1, b1, r, flags}); g.I.assign((const int4 *)I, (const int4 *)I + nt + nc); g.VN.resize(nv); g.VR.resize(nv); memcpy(g.VN.data(), VN, nv * 16ull); memcpy(g.VR.data(), VR, nv * 16ull);
}
API void e_frame(Eng *E, const float *mats, int nm, const float *lights, int nl, const float *cam, const float *wave, int wn, const float *br) {
  Scene &S = E->S; memcpy(S.M, mats, nm * sizeof(Mat)); memcpy(S.L, lights, nl * sizeof(Light)); memcpy(S.C, cam, sizeof(Cam)); S.wave.assign(wave, wave + (size_t)wn * wn); S.W = S.wave.data(); S.wn = wn; memcpy(S.BR, br, 48); S.nl = nl; for (int k = 0; k < nl; k++) { S.LN[k] = normalize(cross(S.L[k].u.xyz, S.L[k].v.xyz)); }
}
API void e_fall(Eng *E, int n, const float *q, int snow) { E->I.fall.assign(q, q + 7 * (size_t)n); E->I.snow = snow; E->I.S = &E->S; }      // rain or snow of this picture
API void e_depth(Eng *E, float *o) { const Img &I = E->I; par(I.h, [&](int y) { for (int i = y * I.w; i < (y + 1) * I.w; i++) o[i] = I.nrm[i].w / I.acc[i].w; }); }
API void e_merge(int w, int h, int n, int m, const uint8_t *px, const float *cams, const float *z, uint8_t *out) { std::vector<const uint8_t *> p(n); for (int k = 0; k < n; k++) p[k] = px + (size_t)k * w * h * 3; merge(w, h, n, m, p.data(), (const Cam *)cams, z, out); }
API void e_render(Eng *E, int spp, int maxb) { render(E->S, E->I, spp, maxb); }
API void e_finish(Eng *E, float expo, float blm, int frame, const float *fade, float k, int denoise, float keep, uint8_t *out) { finish(E->I, expo, blm, frame, fade, k, denoise, keep, out); }
API Cloth *c_new(int n, int K, const int *adj, const float *rest, int KT, const int *vt, int nt, const int *tri, const float *pin) { return new Cloth(n, K, adj, rest, KT, vt, nt, tri, pin); }
API void c_reset(Cloth *c, const float *x) { c->reset(x); }
API void c_area(Cloth *c, const float *a) { c->area.assign(a, a + c->n); }
API void c_free(Cloth *c) { delete c; }
API void c_step(Cloth *c, const float *tg, const float *c0, const float *c1, int nc, float dt, float thick, int it, float mu, const float *wind, float ks, float kb, float damp) { c->step(tg, c0, c1, nc, dt, thick, it, mu, F3(wind[0], wind[1], wind[2]), ks, kb, damp); }
static void read_cloth(Cloth *c, float *x, float *n) { c->normals(); for (int i = 0; i < c->n; i++) for (int k = 0; k < 3; k++) x[3 * i + k] = c->x[i][k], n[3 * i + k] = c->nn[i][k]; }

API void c_get(Cloth *c, float *x, float *n) {
  if (c->pending < 1e-8) return read_cloth(c, x, n);
  // Dense output of implicit Euler. Extrapolate only the boundary velocity, then
  // integrate a fraction of the resulting velocity. An exposure never commits an impulse.
  Cloth a = *c;
  float u = a.pending * Cloth::hz;
  for (int i = 0; i < a.n; i++) for (int k = 0; k < 3; k++)
    a.goal[3*i+k] = a.target[i][k] + (a.input[3*i+k] - a.target[i][k]) / u;
  for (int i = 0; i < (int)a.caps.size(); i++) a.caps[i] = a.last[i] + (a.caps[i] - a.last[i]) / u;
  a.step(a.goal.data(), nullptr, a.caps.data(), a.caps.size()/8, 1.f/Cloth::hz, a.thick0, a.it0, a.mu0, a.wind0, a.ks0, a.kb0, a.damp0);
  for (int i = 0; i < a.n; i++) a.x[i] = mix(c->x[i], a.x[i], u);
  read_cloth(&a, x, n);
}

// Closest material point of the posed skin mesh for clothcheck. Search both sides of a split
// whenever the current best sphere crosses it. The same index gives its velocity.
API void e_skin_page(int k, int n, const uint8_t *q, int pn, const float *pos) {
  for (int i = 0; i < 256; i++) { const float c = i / 255.f; LIN[i] = c < .04045f ? c / 12.92f : powf((c + .055f) / 1.055f, 2.4f); }
  Page &P = PAGE[k]; P.mip.clear(); P.n.clear(); P.pn = pn; P.pos.assign(pos, pos + 3 * (size_t)pn * pn); P.mip.emplace_back(q, q + 4 * (size_t)n * n); P.n.push_back(n);
  while (n > 8) { const auto &a = P.mip.back(); const int m = n / 2; std::vector<uint8_t> b(4 * (size_t)m * m); par(m, [&](int y) { for (int x = 0; x < m; x++) for (int c = 0; c < 4; c++) { const uint8_t *p = &a[4 * ((size_t)2 * y * n + 2 * x) + c], *r = p + 4 * n; if (c == 3) b[4 * ((size_t)y * m + x) + c] = (p[0] + p[4] + r[0] + r[4] + 2) / 4; else { const float l = (LIN[p[0]] + LIN[p[4]] + LIN[r[0]] + LIN[r[4]]) / 4; b[4 * ((size_t)y * m + x) + c] = (uint8_t)(255 * (l < .0031308f ? l * 12.92f : 1.055f * powf(l, 1 / 2.4f) - .055f) + .5f); } } }); P.mip.push_back(std::move(b)); P.n.push_back(m); n = m; }
}

API void c_nearest(int n, const float *skin, int m, const float *cloth, int *out) {
  struct Point { float3 x; int id; };
  std::vector<Point> p(n);
  for (int i = 0; i < n; i++) p[i] = {F3(skin[3*i], skin[3*i+1], skin[3*i+2]), i};
  auto build = [&](auto &self, int l, int r, int a) -> void {
    if (r-l <= 16) return;
    int k = (l+r)/2;
    std::nth_element(p.begin()+l, p.begin()+k, p.begin()+r, [a](Point u, Point v) { return u.x[a] < v.x[a]; });
    self(self, l, k, (a+1)%3); self(self, k+1, r, (a+1)%3);
  };
  build(build, 0, n, 1);
  par((m + 1023) / 1024, [&](int J) { for (int i = J * 1024; i < std::min(m, J * 1024 + 1024); i++) {
    float3 x = F3(cloth[3*i], cloth[3*i+1], cloth[3*i+2]); float best = INF;
    auto test = [&](int k) {
      float3 v = x - p[k].x; float d = dot(v, v);
      if (d < best) best = d, out[i] = p[k].id;
    };
    auto find = [&](auto &self, int l, int r, int a) -> void {
      if (r-l <= 16) { for (int k = l; k < r; k++) test(k); return; }
      int k = (l+r)/2; float d = x[a] - p[k].x[a]; test(k);
      self(self, d < 0 ? l : k+1, d < 0 ? k : r, (a+1)%3);
      if (d*d < best) self(self, d < 0 ? k+1 : l, d < 0 ? r : k, (a+1)%3);
    };
    find(find, 0, n, 1);
  } });
}

API void e_skin(int n, int nb, const float *v, const float *nn, const float *w, const float *A, const float *t, float *p, float *q) {
  for (int i = 0; i < n; i++) {
    float m[9] = {}, o[3] = {}; for (int b = 0; b < nb; b++) { const float k = w[i * nb + b]; if (k == 0) continue; for (int j = 0; j < 9; j++) m[j] += k * A[9 * b + j]; for (int j = 0; j < 3; j++) o[j] += k * t[3 * b + j]; }
    for (int j = 0; j < 3; j++) p[3 * i + j] = m[3 * j] * v[3 * i] + m[3 * j + 1] * v[3 * i + 1] + m[3 * j + 2] * v[3 * i + 2] + o[j];
    if (nn) { float r[3], l = 1e-18f; for (int j = 0; j < 3; j++) r[j] = m[3 * j] * nn[3 * i] + m[3 * j + 1] * nn[3 * i + 1] + m[3 * j + 2] * nn[3 * i + 2], l += r[j] * r[j]; l = 1 / sqrtf(l); for (int j = 0; j < 3; j++) q[3 * i + j] = r[j] * l; }
  }
}

// lays a control panel (colour and coverage, 0..255) over the picture
API void e_blend(uint8_t *img, int w, int h, const uint8_t *q, int qw, int qh, int x0, int y0) {
  auto row = [&](int y) { if (y + y0 < 0 || y + y0 >= h) return; uint8_t *o = img + 4 * ((ptrdiff_t)(y + y0) * w + x0); const uint8_t *s = q + 4 * (size_t)y * qw; for (int x = std::max(0, -x0) * 4; x < std::min(qw, w - x0) * 4; x += 4) { const int a = s[x + 3]; for (int k = 0; k < 3; k++) o[x + k] = (uint8_t)((o[x + k] * (255 - a) + s[x + k] * a + 127) / 255); } };
  if (qw * qh < 200000) for (int y = 0; y < qh; y++) row(y); else par(qh, row);
}

// enlarges a finished picture to the size of the window (Catmull-Rom, sharper than what Windows does)
API void e_enlarge(const uint8_t *src, int w, int h, uint8_t *dst, int W, int H) {
  auto wt = [](float t, float *k) { k[0] = ((-.5f * t + 1) * t - .5f) * t; k[1] = (1.5f * t - 2.5f) * t * t + 1; k[2] = ((-1.5f * t + 2) * t + .5f) * t; k[3] = (.5f * t - .5f) * t * t; };
  std::vector<int> X(W * 4); std::vector<float> K(W * 4); for (int x = 0; x < W; x++) { float f = (x + .5f) * w / W - .5f; int i = (int)floorf(f); wt(f - i, &K[4 * x]); for (int k = 0; k < 4; k++) X[4 * x + k] = std::clamp(i - 1 + k, 0, w - 1); }
  par((H + 15) / 16, [&](int J) { std::vector<float4> row(w); for (int y = J * 16; y < std::min(J * 16 + 16, H); y++) {
    float f = (y + .5f) * h / H - .5f, k[4]; int i = (int)floorf(f); wt(f - i, k); const uint32_t *r[4]; for (int q = 0; q < 4; q++) r[q] = (const uint32_t *)src + (size_t)std::clamp(i - 1 + q, 0, h - 1) * w;
    for (int x = 0; x < w; x++) { __m128 s = _mm_setzero_ps(); for (int q = 0; q < 4; q++) s = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)r[q][x]))), _mm_set1_ps(k[q]), s); memcpy(&row[x], &s, 16); }
    uint32_t *o = (uint32_t *)dst + (size_t)y * W; for (int x = 0; x < W; x++) { __m128 s = _mm_setzero_ps(); for (int q = 0; q < 4; q++) s = _mm_fmadd_ps(_mm_loadu_ps((const float *)&row[X[4 * x + q]]), _mm_set1_ps(K[4 * x + q]), s); __m128i v = _mm_cvtps_epi32(s); v = _mm_packus_epi16(_mm_packs_epi32(v, v), v); o[x] = (uint32_t)_mm_cvtsi128_si32(v) | 0xff000000u; }
  } });
}

// long hair: guide strands that remember how they were combed (g: rest shape in head coordinates), held at the scalp, pulled by weight, wind and the turning of the head
API void h_step(const float *wind, int m, int n, float *x, float *v, const float *g, const float *R0, const float *T0, const float *R1, const float *T1, const float *sk, const float *b, float h, int sub) {
  const float DT = h * sub; auto old3 = [&](const float *R, const float *T, float3 q) { return F3(T[0] + R[0] * q.x + R[1] * q.y + R[2] * q.z, T[1] + R[3] * q.x + R[4] * q.y + R[5] * q.z, T[2] + R[6] * q.x + R[7] * q.y + R[8] * q.z); }; const float3 C = F3(sk[0], sk[1], sk[2]), S = F3(sk[3], sk[4], sk[5]);
  for (int s = 0; s < sub; s++) {
    const float u = (s + 1.f) / sub; float3 r[3], T; for (int k = 0; k < 3; k++) r[k] = F3(mix(R0[3 * k], R1[3 * k], u), mix(R0[3 * k + 1], R1[3 * k + 1], u), mix(R0[3 * k + 2], R1[3 * k + 2], u)); T = F3(mix(T0[0], T1[0], u), mix(T0[1], T1[1], u), mix(T0[2], T1[2], u));
    auto out = [&](float3 q) { return F3(dot(r[0], q), dot(r[1], q), dot(r[2], q)); }; auto in = [&](float3 q) { return r[0] * q.x + r[1] * q.y + r[2] * q.z; };
    const float3 grav = F3(0, -9.81f, 0) - out(F3(0, -9.81f, 0)), W = F3(wind[0], wind[1], wind[2]);
    for (int i = 0; i < m; i++) { float3 prev = F3(0), gp = F3(0), kick = F3(0); float len = 0; for (int j = 1; j < n; j++) { const float *e = g + 3 * (i * n + j); len += length(F3(e[0] - e[-3], e[1] - e[-2], e[2] - e[-1])); } const float stiff = clamp(::powf(.20f / max(len, .01f), 1.5f), 1.f, 9.f);      // a short hair is a stiff beam
      for (int j = 0; j < n; j++) {
      const int a = i * n + j; const float3 G = F3(g[3 * a], g[3 * a + 1], g[3 * a + 2]), old = F3(x[3 * a], x[3 * a + 1], x[3 * a + 2]), goal = T + out(G); float3 V = F3(v[3 * a], v[3 * a + 1], v[3 * a + 2]), X;
      if (j == 0) X = goal; else {
        const float t = (float)j / (n - 1), w = (11.f + 56.f * (1 - t) * (1 - t) * (1 - t)) * stiff; const float c = 2.f * w; const float3 vg = (old3(R1, T1, G) - old3(R0, T0, G)) / DT;      // hair rubs on hair: it is damped against the head, not against the room
        V += h * (grav + 1.5f * (W - V)); V = (V + h * w * w * (goal - old) + h * c * vg) / (1 + h * c + h * h * w * w); X = old + h * V;
        float3 q = in(X - T), e = (q - C) / S; const float3 eg = (G - C) / S; const float l = length(e), lm = min(length(eg), 1.07f); if (l < lm) X = T + out(C + e * (lm / (l + 1e-9f)) * S);
        for (int k = 0; k < 2; k++) { const float3 d = X - F3(b[4 * k], b[4 * k + 1], b[4 * k + 2]); X += d * max(0.f, b[4 * k + 3] / (length(d) + 1e-9f) - 1); }
        const float3 d = X - prev, Y = prev + d * (length(G - gp) / (length(d) + 1e-9f)); kick = Y - X; X = Y;
        if (j > 1) for (int k = 0; k < 3; k++) v[3 * (a - 1) + k] -= .9f * kick[k] / h; }                                          // what pulls the lower piece in pulls the upper one out: keeps the energy honest
      V = clamp((X - old) / h, F3(-30), F3(30)); prev = X; gp = G; for (int k = 0; k < 3; k++) x[3 * a + k] = X[k], v[3 * a + k] = V[k];
    } }
  }
}

// pony tail: inextensible strands with cohesion; b: three spheres (centre, radius) for head, neck, back
API void t_step(const float *wind, int m, int n, float *x, float *v, const float *seg, const float *p0, const float *p1, const float *d0, const float *d1, const float *b, float h, int sub) {
  std::vector<float3> X(m * n), V(m * n), O(m * n); for (int i = 0; i < m * n; i++) X[i] = F3(x[3 * i], x[3 * i + 1], x[3 * i + 2]), V[i] = F3(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
  auto L = [](const float *a, const float *b, int i, float u) { return F3(a[3 * i], a[3 * i + 1], a[3 * i + 2]) * (1 - u) + F3(b[3 * i], b[3 * i + 1], b[3 * i + 2]) * u; };
  for (int s = 0; s < sub; s++) {
    float u = (s + 1.f) / sub; O = X;
    for (int j = 0; j < n; j++) { float3 a = F3(0); for (int i = 0; i < m; i++) a += V[i * n + j]; a /= m; for (int i = 0; i < m; i++) { float3 &w = V[i * n + j]; w += h * (F3(0, -9.81f, 0) + 2.4f * (F3(wind[0], wind[1], wind[2]) - w) + 14.f * (a - w)); X[i * n + j] += h * w; } }
    for (int i = 0; i < m; i++) { float3 p = L(p0, p1, i, u); X[i * n] = p; X[i * n + 1] = p + L(d0, d1, i, u) * seg[i]; }
    for (int j = 0; j < n; j++) { float3 a = F3(0); for (int i = 0; i < m; i++) a += X[i * n + j]; a /= m; float R = .021f * (.4f + .85f * j / (n - 1)); for (int i = 0; i < m; i++) { float3 q = X[i * n + j] - a; X[i * n + j] -= q * (max(0.f, 1 - R / (length(q) + 1e-9f)) * .35f); } }
    for (int i = 0; i < m; i++) for (int j = 2; j < n; j++) { float3 &p = X[i * n + j]; for (int k = 0; k < 3; k++) { float3 q = p - F3(b[4 * k], b[4 * k + 1], b[4 * k + 2]); p += q * max(0.f, b[4 * k + 3] / (length(q) + 1e-9f) - 1); } }
    // a bundle of hair is springy: a bend spreads over its whole length instead of folding at one point
    const float kb = 1 - expf(-h * 220.f); std::vector<float3> D(m * n, F3(0));
    for (int r = 0; r < 4; r++) for (int i = 0; i < m; i++) { float3 *q = &X[i * n]; for (int j = 1; j < n - 1; j++) { float3 e = q[j] - (q[j - 1] + q[j + 1]) * .5f; float s = kb * (1.f - .55f * j / n); if (j > 1) q[j] -= e * (.5f * s); if (j > 2) q[j - 1] += e * (.25f * s); q[j + 1] += e * ((j > 1 ? .5f : 1.f) * s); } }
    for (int i = 0; i < m; i++) for (int j = 2; j < n; j++) { float3 a = X[i * n + j - 1], q = X[i * n + j] - a, z = a + q * (seg[i] / (length(q) + 1e-9f)); D[i * n + j] = z - X[i * n + j]; X[i * n + j] = z; }
    for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) { float3 u = (X[i * n + j] - O[i * n + j]) / h; if (j > 1 && j < n - 1) u -= D[i * n + j + 1] * (.85f / h); V[i * n + j] = clamp(u * (1 / (1 + 1.2f * h)), F3(-25), F3(25)); }
  }
  for (int i = 0; i < m * n; i++) for (int k = 0; k < 3; k++) x[3 * i + k] = X[i][k], v[3 * i + k] = V[i][k];
}

// several substeps with linearly moving collision cones; `infl` thickens single cones
API void c_run(Cloth *c, const float *tg, const float *a, const float *b, const float *infl, int nc, double dt, int sub, float thick, int it, float mu, const float *wind, float ks, float kb, float damp, float rho) {
  if (sub < 1 || dt <= 0) return;
  c->rho = rho; c->wind0 = F3(wind[0], wind[1], wind[2]); c->thick0 = thick; c->it0 = it;
  c->mu0 = mu; c->ks0 = ks; c->kb0 = kb; c->damp0 = damp;
  // The elastic solve has its own clock. Sample the moving boundaries on that clock,
  // so splitting a call (slow frame, shutter, etc.) cannot change the number of sweeps per second.
  constexpr double h = 1./Cloth::hz;
  c->goal.resize(3*c->n); c->caps.resize(8*nc);
  if (c->last.size() != 8*nc) {
    c->last.resize(8*nc);
    for (int i = 0; i < 8*nc; i++) c->last[i] = a[i] + infl[i];
  }
  double end = c->pending + dt;
  for (double t = h - c->pending; t <= dt + 1e-8; t += h) {
    float u = min(1.f, t / dt);
    for (int i = 0; i < 8*nc; i++) c->caps[i] = mix(a[i], b[i], u) + infl[i];
    for (int i = 0; i < 3*c->n; i++) c->goal[i] = mix(c->input[i], tg[i], u);
    c->step(c->goal.data(), nullptr, c->caps.data(), nc, h, thick, it, mu, c->wind0, ks, kb, damp);
    c->last = c->caps; end -= h;
  }
  c->pending = end < 1e-8 ? 0 : end;
  if (c->pending) for (int i = 0; i < 8*nc; i++) c->caps[i] = b[i] + infl[i];
  c->input.assign(tg, tg + 3*c->n);
}
API void c_wet(Cloth *c, const float *w, const float *r) { c->wet.assign(w, w + c->n); c->rel.assign(r, r + c->n); }
API void c_part(Cloth *c, const int *body, int nc, const int *limb) { c->body.assign(body, body + c->n); c->limb.assign(limb, limb + nc); c->limb.resize((nc + 7) / 8 * 8); }
API void c_leash(Cloth *c, const float *l) { c->leash.assign(l, l + c->n); }

// the net: 97 x 9 knots of twine below a steel cable, in both directions coupled to the ball (p, bv); returns the impulse of the touch
API double n_step(double *x, double *v, const double *f0, const double *m, const double *w, const double *lh, const double *lv, const double *kh, const double *X, const double *wind, double h, int sub, double *p, double *bv, double *side, double R, double M, double post) {
  const int NX = 97, NY = 9; static thread_local double f[97 * 9 * 3]; double hit = 0;
  for (int s = 0; s < sub; s++) {
    for (int i = 0; i < NX * NY; i++) for (int k = 0; k < 3; k++) f[3 * i + k] = f0[3 * i + k] - m[i] * 1.6 * (v[3 * i + k] - wind[k] * 1.3);      // the twine catches the wind
    auto pull = [&](int a, int b, double rest, double k, double extra) { const double dx = x[3 * b] - x[3 * a], dy = x[3 * b + 1] - x[3 * a + 1], dz = x[3 * b + 2] - x[3 * a + 2], l = sqrt(dx * dx + dy * dy + dz * dz), t = ((l > rest ? l - rest : 0) * k + extra) / l; f[3 * a] += t * dx; f[3 * a + 1] += t * dy; f[3 * a + 2] += t * dz; f[3 * b] -= t * dx; f[3 * b + 1] -= t * dy; f[3 * b + 2] -= t * dz; };
    for (int i = 0; i < NX - 1; i++) for (int j = 0; j < NY; j++) pull(i * NY + j, (i + 1) * NY + j, lh[i * NY + j], kh[i * NY + j], j == NY - 1 ? 420. : 0.);      // steel cable: 420 N of standing tension
    for (int i = 0; i < NX; i++) for (int j = 0; j < NY - 1; j++) pull(i * NY + j, i * NY + j + 1, lv[i * (NY - 1) + j], 900., 0.);
    if (fabs(p[2]) < .8 && fabs(p[0]) < post - .1) {
      const int i = (int)((p[0] + post) / (2 * post) * (NX - 1)); const double a = (p[0] - X[i]) / (X[1] - X[0]); double c[9][3], cv[9][3], fb[3] = {0, 0, 0}; bool on = false; int at[4]; double wt[4]; int nw = 0;
      for (int j = 0; j < NY; j++) for (int k = 0; k < 3; k++) { const int A = 3 * (i * NY + j) + k, B = A + 3 * NY; c[j][k] = x[A] * (1 - a) + x[B] * a; cv[j][k] = v[A] * (1 - a) + v[B] * a; }
      const double *top = c[NY - 1];
      if (p[1] < top[1] && *side != 0) {
        int j = 0; while (j < NY - 2 && c[j + 1][1] < p[1]) j++;
        const double b = std::clamp((p[1] - c[j][1]) / (c[j + 1][1] - c[j][1]), 0., 1.), qz = c[j][2] * (1 - b) + c[j + 1][2] * b, pen = R - *side * (p[2] - qz);
        if (pen > 0) {
          double rv[3]; for (int k = 0; k < 3; k++) rv[k] = bv[k] - (cv[j][k] * (1 - b) + cv[j + 1][k] * b); const double fn = std::max(0., 2600 * pen - 1.6 * *side * rv[2]);
          fb[0] = -.35 * rv[0]; fb[1] = -.35 * rv[1]; fb[2] = *side * fn; on = true; nw = 4; at[0] = i * NY + j; at[1] = at[0] + NY; at[2] = at[0] + 1; at[3] = at[1] + 1; wt[0] = (1 - a) * (1 - b); wt[1] = a * (1 - b); wt[2] = (1 - a) * b; wt[3] = a * b;
        }
      } else {
        double d[3] = {0, p[1] - top[1], p[2] - top[2]}; const double l = sqrt(d[1] * d[1] + d[2] * d[2]), pen = R + .022 - l;
        if (pen > 0) {
          double rv[3], rd = 0; for (int k = 0; k < 3; k++) d[k] /= l, rv[k] = bv[k] - cv[NY - 1][k], rd += rv[k] * d[k];
          for (int k = 0; k < 3; k++) fb[k] = d[k] * std::max(0., 26000 * pen - 6. * rd) - .25 * (rv[k] - d[k] * rd);
          on = true; nw = 2; at[0] = i * NY + NY - 1; at[1] = at[0] + NY; wt[0] = 1 - a; wt[1] = a;
        }
        *side = copysign(1., p[2] - top[2]);
      }
      if (on) { hit += sqrt(fb[0] * fb[0] + fb[1] * fb[1] + fb[2] * fb[2]) * h; for (int k = 0; k < 3; k++) { bv[k] += fb[k] / M * h; for (int q = 0; q < nw; q++) f[3 * at[q] + k] -= fb[k] * wt[q]; } }
    } else *side = copysign(1., p[2]);
    for (int i = 0; i < NX * NY; i++) for (int k = 0; k < 3; k++) { v[3 * i + k] += f[3 * i + k] * w[i] * h; x[3 * i + k] += v[3 * i + k] * h; }
    for (int k = 0; k < 3; k++) p[k] += bv[k] * h;
  }
  return hit;
}
