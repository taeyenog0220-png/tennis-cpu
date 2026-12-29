// Ray tree: binned SAH build, 8 children per node, 8 triangles or 8 capsules per test (AVX2).
// Boxes and primitives are stored at shutter open plus their change until shutter close, so a ray sees the moment it belongs to.
#pragma once
#include "vec.h"
namespace e {
struct Hit { float t, u, v; int prim; int geo; int at; };              // at: place of the triangle in the tree
struct alignas(32) Node { float b[6][8]; float d[6][8]; int child[8]; int moving, pad[7]; };
struct alignas(32) Tri8 { float v[9][8]; float d[9][8]; int id[8]; int glass[8]; };              // v0, edge 1, edge 2
struct alignas(32) Cap8 { float v[7][8]; float d[7][8]; int id[8]; int glass[8]; };              // a, b - a, radius
struct Leaf { int tri, ntri, cap, ncap; int moving; };
template <class T> struct Buf {                                                              // aligned, grows, never shrinks
  T *p = nullptr; size_t cap = 0; void need(size_t n) { if (n > cap) { free(); cap = n + n / 4 + 16; p = (T *)_mm_malloc(cap * sizeof(T), 64); } } void free() { if (p) _mm_free(p); p = nullptr; cap = 0; }
  T &operator[](size_t i) { return p[i]; } const T &operator[](size_t i) const { return p[i]; } ~Buf() { free(); }
};
struct Mesh { const float *v0, *v1; int nt; const int *tri; int nc; const float *a0, *b0, *a1, *b1, *r; const int *flags; };

struct Bvh {
  Buf<Node> node; Buf<Tri8> tri; Buf<Cap8> cap; Buf<Leaf> leaf; int nn = 0; float4 lo, hi;
  struct N2 { __m128 lo, hi, lo1, hi1; int l, r, s, n; };
  Buf<__m128> bl, bh, bl1, bh1; std::vector<int> ord; Buf<N2> n2; std::atomic<int> c2{0};
  static float area(__m128 l, __m128 h) { float4 d = _mm_max_ps(_mm_sub_ps(h, l), _mm_setzero_ps()); return d.x * d.y + d.y * d.z + d.z * d.x; }

  bool split(int s, int n, int &mid) {                          // returns false when a leaf is cheaper
    constexpr int B = 16; __m128 L = _mm_set1_ps(1e30f), H = _mm_set1_ps(-1e30f), A = L, Z = H; const __m128 half = _mm_set1_ps(.25f);
    auto cen = [&](int i) { return _mm_mul_ps(_mm_add_ps(_mm_add_ps(bl[i], bh[i]), _mm_add_ps(bl1[i], bh1[i])), half); };
    for (int k = s; k < s + n; k++) { int i = ord[k]; __m128 c = cen(i); L = _mm_min_ps(L, c); H = _mm_max_ps(H, c); A = _mm_min_ps(A, _mm_mul_ps(_mm_add_ps(bl[i], bl1[i]), _mm_set1_ps(.5f))); Z = _mm_max_ps(Z, _mm_mul_ps(_mm_add_ps(bh[i], bh1[i]), _mm_set1_ps(.5f))); }
    float4 ext = _mm_sub_ps(H, L), org = L; float best = 1e30f; int ba = -1, bb = 0; float par = area(A, Z) + 1e-20f;
    if (max(ext.x, max(ext.y, ext.z)) > 1e-9f) {
      __m128 kk = _mm_div_ps(_mm_set1_ps(B * .9999f), _mm_max_ps(ext, _mm_set1_ps(1e-9f))); __m128 bL[3][B], bH[3][B]; int cn[3][B] = {};
      for (auto &a : bL) for (auto &q : a) q = _mm_set1_ps(1e30f); for (auto &a : bH) for (auto &q : a) q = _mm_set1_ps(-1e30f);
      for (int k = s; k < s + n; k++) {
        int i = ord[k]; int4 b = (int4)_mm_cvttps_epi32(_mm_mul_ps(_mm_sub_ps(cen(i), L), kk)); __m128 l = _mm_mul_ps(_mm_add_ps(bl[i], bl1[i]), _mm_set1_ps(.5f)), h = _mm_mul_ps(_mm_add_ps(bh[i], bh1[i]), _mm_set1_ps(.5f));
        for (int a = 0; a < 3; a++) { int q = b[a]; cn[a][q]++; bL[a][q] = _mm_min_ps(bL[a][q], l); bH[a][q] = _mm_max_ps(bH[a][q], h); }
      }
      auto cost = [](int m) { return (float)((m + 7) >> 3) + m * .06f; };
      for (int a = 0; a < 3; a++) {
        if (ext[a] <= 1e-9f) continue; float ra[B]; int rn[B]; __m128 l = _mm_set1_ps(1e30f), h = _mm_set1_ps(-1e30f); int m = 0;
        for (int q = B - 1; q > 0; q--) { l = _mm_min_ps(l, bL[a][q]); h = _mm_max_ps(h, bH[a][q]); m += cn[a][q]; ra[q] = area(l, h); rn[q] = m; }
        l = _mm_set1_ps(1e30f), h = _mm_set1_ps(-1e30f); m = 0;
        for (int q = 0; q < B - 1; q++) { l = _mm_min_ps(l, bL[a][q]); h = _mm_max_ps(h, bH[a][q]); m += cn[a][q]; if (!m || !rn[q + 1]) continue; float c = area(l, h) * cost(m) + ra[q + 1] * cost(rn[q + 1]); if (c < best) best = c, ba = a, bb = q; }
      }
      best = best / par + .55f; if (n <= 8 && best >= cost(n)) return false;
      if (ba >= 0) { float o = org[ba], k1 = ((float4)kk)[ba]; mid = (int)(std::partition(ord.begin() + s, ord.begin() + s + n, [&](int i) { return (int)((((float4)cen(i))[ba] - o) * k1) <= bb; }) - ord.begin()); if (mid > s && mid < s + n) return true; }
    }
    if (n <= 8) return false; mid = s + n / 2; return true;
  }
  void box(N2 &q) { __m128 a = _mm_set1_ps(1e30f), b = _mm_set1_ps(-1e30f), c = a, d = b; for (int k = q.s; k < q.s + q.n; k++) { int i = ord[k]; a = _mm_min_ps(a, bl[i]); b = _mm_max_ps(b, bh[i]); c = _mm_min_ps(c, bl1[i]); d = _mm_max_ps(d, bh1[i]); } q.lo = a; q.hi = b; q.lo1 = c; q.hi1 = d; }
  void rec(int id, int s, int n) {
    N2 &q = n2[id]; q.s = s; q.n = n; q.l = -1; int mid; if (n == 1 || !split(s, n, mid)) { box(q); return; }
    int c = c2.fetch_add(2); q.l = c; q.r = c + 1; rec(c, s, mid - s); rec(c + 1, mid, s + n - mid); up(q);
  }
  void up(N2 &q) { N2 &a = n2[q.l], &b = n2[q.r]; q.lo = _mm_min_ps(a.lo, b.lo); q.hi = _mm_max_ps(a.hi, b.hi); q.lo1 = _mm_min_ps(a.lo1, b.lo1); q.hi1 = _mm_max_ps(a.hi1, b.hi1); }

  void build(const Mesh &M) {
    int n = M.nt + M.nc; nn = 0; if (!n) return; bl.need(n); bh.need(n); bl1.need(n); bh1.need(n); ord.resize(n); n2.need(2 * n + 2);
    auto L3 = [](const float *p) { return _mm_setr_ps(p[0], p[1], p[2], 0); };
    par((n + 8191) / 8192, [&](int j) {
      for (int i = j * 8192; i < std::min(n, (j + 1) * 8192); i++) {
        ord[i] = i; bool mv = M.flags[i] & 2; __m128 pad = _mm_set1_ps(mv ? 4e-6f : 1e-6f);
        if (i < M.nt) {
          const int *t = M.tri + 3 * i;
          auto f = [&](const float *v, __m128 &l, __m128 &h) { __m128 a = L3(v + 3 * t[0]), b = L3(v + 3 * t[1]), c = L3(v + 3 * t[2]); l = _mm_sub_ps(_mm_min_ps(a, _mm_min_ps(b, c)), pad); h = _mm_add_ps(_mm_max_ps(a, _mm_max_ps(b, c)), pad); };
          f(M.v0, bl[i], bh[i]); if (mv) f(M.v1, bl1[i], bh1[i]); else bl1[i] = bl[i], bh1[i] = bh[i];
        } else {
          int c = i - M.nt; __m128 r = _mm_add_ps(_mm_set1_ps(M.r[c]), pad);
          auto f = [&](const float *p, const float *q, __m128 &l, __m128 &h) { __m128 a = L3(p + 3 * c), b = L3(q + 3 * c); l = _mm_sub_ps(_mm_min_ps(a, b), r); h = _mm_add_ps(_mm_max_ps(a, b), r); };
          f(M.a0, M.b0, bl[i], bh[i]); if (mv) f(M.a1, M.b1, bl1[i], bh1[i]); else bl1[i] = bl[i], bh1[i] = bh[i];
        }
      }
    });
    struct Job { int id, s, n; }; std::vector<Job> todo{{0, 0, n}}, jobs; std::vector<int> tops; c2 = 1; int lim = std::max(2048, n / 48);
    while (!todo.empty()) {                                       // large ranges here, the subtrees below in parallel
      Job j = todo.back(); todo.pop_back(); int mid; if (j.n <= lim || !split(j.s, j.n, mid)) { jobs.push_back(j); continue; }
      int c = c2.fetch_add(2); N2 &q = n2[j.id]; q.s = j.s; q.n = j.n; q.l = c; q.r = c + 1; tops.push_back(j.id); todo.push_back({c, j.s, mid - j.s}); todo.push_back({c + 1, mid, j.s + j.n - mid});
    }
    std::sort(jobs.begin(), jobs.end(), [](const Job &a, const Job &b) { return a.n > b.n; });
    par((int)jobs.size(), [&](int j) { rec(jobs[j].id, jobs[j].s, jobs[j].n); });
    for (int i = (int)tops.size() - 1; i >= 0; i--) up(n2[tops[i]]);
    lo = _mm_min_ps(n2[0].lo, n2[0].lo1); hi = _mm_max_ps(n2[0].hi, n2[0].hi1);
    // collapse to 8 children
    std::vector<int> src; src.reserve(c2 / 4 + 16); std::vector<int> lf; std::vector<std::array<int, 8>> ch; src.push_back(0);
    for (size_t k = 0; k < src.size(); k++) {
      std::array<int, 8> c; c.fill(-1); int m = 0; int r = src[k]; if (n2[r].l < 0) c[m++] = r; else c[m++] = n2[r].l, c[m++] = n2[r].r;
      while (m < 8) { int w = -1; float wa = -1; for (int i = 0; i < m; i++) if (n2[c[i]].l >= 0) { float a = area(n2[c[i]].lo, n2[c[i]].hi); if (a > wa) wa = a, w = i; } if (w < 0) break; int q = c[w]; c[w] = n2[q].l; c[m++] = n2[q].r; }
      for (int i = 0; i < m; i++) if (n2[c[i]].l >= 0) { src.push_back(c[i]); } ch.push_back(c);
    }
    nn = (int)src.size(); node.need(nn); std::vector<int> firstInner(nn), firstLeaf(nn); int a = 1, b = 0, pt = 0, pc = 0;
    for (int k = 0; k < nn; k++) { firstInner[k] = a; firstLeaf[k] = b; for (int c : ch[k]) if (c >= 0) { if (n2[c].l >= 0) a++; else b++, lf.push_back(c); } }
    leaf.need(b + 1); nleaf = b;
    for (int i = 0; i < b; i++) { N2 &q = n2[lf[i]]; int t = 0; for (int k = q.s; k < q.s + q.n; k++) t += ord[k] < M.nt; int c = q.n - t; leaf[i] = {pt, (t + 7) / 8, pc, (c + 7) / 8, 0}; pt += (t + 7) / 8; pc += (c + 7) / 8; }
    tri.need(pt + 1); cap.need(pc + 1);
    par((b + 255) / 256, [&](int j) {
      for (int i = j * 256; i < std::min(b, (j + 1) * 256); i++) {
        N2 &q = n2[lf[i]]; Leaf &l = leaf[i]; int t = 0, c = 0;
        for (int k = 0; k < l.ntri; k++) { memset(&tri[l.tri + k], 0, sizeof(Tri8)); for (int m = 0; m < 8; m++) tri[l.tri + k].id[m] = -1; }
        for (int k = 0; k < l.ncap; k++) { Cap8 &C = cap[l.cap + k]; memset(&C, 0, sizeof(Cap8)); for (int m = 0; m < 8; m++) C.id[m] = -1, C.v[1][m] = 1e8f; }
        for (int k = q.s; k < q.s + q.n; k++) {
          int g = ord[k]; bool mv = M.flags[g] & 2; l.moving |= mv;
          if (g < M.nt) {
            Tri8 &T = tri[l.tri + t / 8]; int m = t++ % 8; const int *w = M.tri + 3 * g; const float *A = M.v0, *Z = mv ? M.v1 : M.v0;
            for (int x = 0; x < 3; x++) {
              float p = A[3 * w[0] + x], e1 = A[3 * w[1] + x] - p, e2 = A[3 * w[2] + x] - p, P = Z[3 * w[0] + x], E1 = Z[3 * w[1] + x] - P, E2 = Z[3 * w[2] + x] - P;
              T.v[x][m] = p; T.v[3 + x][m] = e1; T.v[6 + x][m] = e2; T.d[x][m] = P - p; T.d[3 + x][m] = E1 - e1; T.d[6 + x][m] = E2 - e2;
            }
            T.id[m] = g; T.glass[m] = M.flags[g] & 1 ? -1 : 0;
          } else {
            Cap8 &C = cap[l.cap + c / 8]; int m = c++ % 8; int w = g - M.nt;
            for (int x = 0; x < 3; x++) { float p = M.a0[3 * w + x], s = M.b0[3 * w + x] - p, P = mv ? M.a1[3 * w + x] : p, S = mv ? M.b1[3 * w + x] - P : s; C.v[x][m] = p; C.v[3 + x][m] = s; C.d[x][m] = P - p; C.d[3 + x][m] = S - s; }
            C.v[6][m] = M.r[w]; C.id[m] = g; C.glass[m] = M.flags[g] & 1 ? -1 : 0;
          }
        }
      }
    });
    par((nn + 255) / 256, [&](int j) {
      for (int k = j * 256; k < std::min(nn, (j + 1) * 256); k++) {
        Node &N = node[k]; N.moving = 0; int in = firstInner[k], le = firstLeaf[k];
        for (int i = 0; i < 8; i++) {
          int c = ch[k][i]; if (c < 0) { for (int x = 0; x < 3; x++) N.b[2 * x][i] = 1e30f, N.b[2 * x + 1][i] = -1e30f, N.d[2 * x][i] = N.d[2 * x + 1][i] = 0; N.child[i] = 0; continue; }
          N2 &q = n2[c]; float4 l = q.lo, h = q.hi, l1 = q.lo1, h1 = q.hi1;
          for (int x = 0; x < 3; x++) { N.b[2 * x][i] = l[x]; N.b[2 * x + 1][i] = h[x]; N.d[2 * x][i] = l1[x] - l[x]; N.d[2 * x + 1][i] = h1[x] - h[x]; if (l1[x] != l[x] || h1[x] != h[x]) N.moving = 1; }
          N.child[i] = q.l >= 0 ? in++ : ~(le++);
        }
      }
    });
  }

  // same tree, new positions: for meshes that only bend
  std::vector<std::array<float4, 4>> lb;
  void refit(const Mesh &M) {
    int b = nleaf; lb.resize(b);
    par((b + 127) / 128, [&](int j) {
      for (int i = j * 128; i < std::min(b, (j + 1) * 128); i++) {
        Leaf &l = leaf[i]; float4 L = F4(1e30f), H = F4(-1e30f), L1 = L, H1 = H; l.moving = 1; auto grow = [](float4 &a, float4 &b, const float *p, float r) { float4 q = F4(p[0], p[1], p[2], 0); a = _mm_min_ps(a, q - r); b = _mm_max_ps(b, q + r); };
        for (int k = 0; k < l.ntri; k++) { Tri8 &T = tri[l.tri + k]; for (int m = 0; m < 8; m++) if (T.id[m] >= 0) {
          const int *w = M.tri + 3 * T.id[m]; for (int q = 0; q < 3; q++) grow(L, H, M.v0 + 3 * w[q], 4e-6f), grow(L1, H1, M.v1 + 3 * w[q], 4e-6f);
          for (int x = 0; x < 3; x++) { float p = M.v0[3 * w[0] + x], e1 = M.v0[3 * w[1] + x] - p, e2 = M.v0[3 * w[2] + x] - p, P = M.v1[3 * w[0] + x]; T.v[x][m] = p; T.v[3 + x][m] = e1; T.v[6 + x][m] = e2; T.d[x][m] = P - p; T.d[3 + x][m] = M.v1[3 * w[1] + x] - P - e1; T.d[6 + x][m] = M.v1[3 * w[2] + x] - P - e2; } } }
        for (int k = 0; k < l.ncap; k++) { Cap8 &C = cap[l.cap + k]; for (int m = 0; m < 8; m++) if (C.id[m] >= 0) {
          int w = C.id[m] - M.nt; float r = M.r[w] + 4e-6f; grow(L, H, M.a0 + 3 * w, r); grow(L, H, M.b0 + 3 * w, r); grow(L1, H1, M.a1 + 3 * w, r); grow(L1, H1, M.b1 + 3 * w, r);
          for (int x = 0; x < 3; x++) { float p = M.a0[3 * w + x], s = M.b0[3 * w + x] - p, P = M.a1[3 * w + x]; C.v[x][m] = p; C.v[3 + x][m] = s; C.d[x][m] = P - p; C.d[3 + x][m] = M.b1[3 * w + x] - P - s; } } }
        lb[i] = {L, H, L1, H1};
      }
    });
    nbx.resize(nn);
    for (int k = nn - 1; k >= 0; k--) {
      Node &N = node[k]; N.moving = 1; std::array<float4, 4> U{F4(1e30f), F4(-1e30f), F4(1e30f), F4(-1e30f)};
      for (int i = 0; i < 8; i++) { if (N.b[0][i] > N.b[1][i]) continue; const auto &q = N.child[i] >= 0 ? nbx[N.child[i]] : lb[~N.child[i]]; for (int x = 0; x < 3; x++) { N.b[2 * x][i] = q[0][x]; N.b[2 * x + 1][i] = q[1][x]; N.d[2 * x][i] = q[2][x] - q[0][x]; N.d[2 * x + 1][i] = q[3][x] - q[1][x]; } U[0] = _mm_min_ps(U[0], q[0]); U[1] = _mm_max_ps(U[1], q[1]); U[2] = _mm_min_ps(U[2], q[2]); U[3] = _mm_max_ps(U[3], q[3]); }
      nbx[k] = U;
    }
  }
  std::vector<std::array<float4, 4>> nbx; int nleaf = 0;

  // nearest hit (or any hit) closer than h.t ; prim ids start at 0
  template <bool ANY> __attribute__((noinline)) bool trace(float3 o, float3 d, float time, Hit &h) const {
    if (!nn) return false;
    float r[3]; for (int i = 0; i < 3; i++) r[i] = 1.f / (fabs(d[i]) > 1e-9f ? d[i] : 1e-9f);
    const __m256 ox = _mm256_set1_ps(o.x), oy = _mm256_set1_ps(o.y), oz = _mm256_set1_ps(o.z), rx = _mm256_set1_ps(r[0]), ry = _mm256_set1_ps(r[1]), rz = _mm256_set1_ps(r[2]), T = _mm256_set1_ps(time), Z = _mm256_setzero_ps();
    const int sx = r[0] < 0, sy = r[1] < 0, sz = r[2] < 0; bool hit = false; __m256 tm = _mm256_set1_ps(h.t); struct E { int c; float t; } st[256]; int sp = 0; int cur = 0;
    for (;;) {
      if (cur >= 0) {
        const Node &N = node[cur]; __m256 a, b, c, x, y, z;
#define B_(i) _mm256_load_ps(N.b[i])
#define D_(i) _mm256_fmadd_ps(_mm256_load_ps(N.d[i]), T, _mm256_load_ps(N.b[i]))
        if (N.moving) a = D_(sx), x = D_(1 - sx), b = D_(2 + sy), y = D_(3 - sy), c = D_(4 + sz), z = D_(5 - sz); else a = B_(sx), x = B_(1 - sx), b = B_(2 + sy), y = B_(3 - sy), c = B_(4 + sz), z = B_(5 - sz);
        a = _mm256_mul_ps(_mm256_sub_ps(a, ox), rx); b = _mm256_mul_ps(_mm256_sub_ps(b, oy), ry); c = _mm256_mul_ps(_mm256_sub_ps(c, oz), rz);
        x = _mm256_mul_ps(_mm256_sub_ps(x, ox), rx); y = _mm256_mul_ps(_mm256_sub_ps(y, oy), ry); z = _mm256_mul_ps(_mm256_sub_ps(z, oz), rz);
        __m256 n = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, Z)), f = _mm256_min_ps(_mm256_min_ps(x, y), _mm256_min_ps(z, tm));
        int m = _mm256_movemask_ps(_mm256_cmp_ps(n, _mm256_mul_ps(f, _mm256_set1_ps(1.0000004f)), _CMP_LE_OQ));
        if (m) {
          alignas(32) float t[8]; _mm256_store_ps(t, n); int i = __builtin_ctz(m); m &= m - 1;
          if (!m) { cur = N.child[i]; continue; }
          int j = __builtin_ctz(m); m &= m - 1; int s0 = sp; if (t[i] < t[j]) std::swap(i, j); st[sp++] = {N.child[i], t[i]}; st[sp++] = {N.child[j], t[j]};
          while (m) { i = __builtin_ctz(m); m &= m - 1; int k = sp++; float q = t[i]; while (k > s0 && st[k - 1].t < q) st[k] = st[k - 1], k--; st[k] = {N.child[i], q}; }
          cur = st[--sp].c; continue;
        }
      } else {
        const Leaf &l = leaf[~cur]; const __m256 dx = _mm256_set1_ps(d.x), dy = _mm256_set1_ps(d.y), dz = _mm256_set1_ps(d.z), eps = _mm256_set1_ps(1e-5f), one = _mm256_set1_ps(1.f);
#define X3(a1, a2, b1, b2) _mm256_fmsub_ps(a1, b2, _mm256_mul_ps(a2, b1))
#define DOT(a, b, c, x, y, z) _mm256_fmadd_ps(a, x, _mm256_fmadd_ps(b, y, _mm256_mul_ps(c, z)))
        for (int k = l.tri; k < l.tri + l.ntri; k++) {
          const Tri8 &P = tri[k]; __m256 v[9]; if (l.moving) for (int i = 0; i < 9; i++) v[i] = _mm256_fmadd_ps(_mm256_load_ps(P.d[i]), T, _mm256_load_ps(P.v[i])); else for (int i = 0; i < 9; i++) v[i] = _mm256_load_ps(P.v[i]);
          __m256 px = X3(dy, dz, v[7], v[8]), py = X3(dz, dx, v[8], v[6]), pz = X3(dx, dy, v[6], v[7]), det = DOT(v[3], v[4], v[5], px, py, pz), iv = _mm256_div_ps(one, det);
          __m256 qx = _mm256_sub_ps(ox, v[0]), qy = _mm256_sub_ps(oy, v[1]), qz = _mm256_sub_ps(oz, v[2]), u = _mm256_mul_ps(DOT(qx, qy, qz, px, py, pz), iv);
          __m256 cx = X3(qy, qz, v[4], v[5]), cy = X3(qz, qx, v[5], v[3]), cz = X3(qx, qy, v[3], v[4]), w = _mm256_mul_ps(DOT(dx, dy, dz, cx, cy, cz), iv), t = _mm256_mul_ps(DOT(v[6], v[7], v[8], cx, cy, cz), iv);
          __m256 ok = _mm256_and_ps(_mm256_cmp_ps(u, Z, _CMP_GE_OQ), _mm256_cmp_ps(w, Z, _CMP_GE_OQ)); ok = _mm256_and_ps(ok, _mm256_cmp_ps(_mm256_add_ps(u, w), one, _CMP_LE_OQ)); ok = _mm256_and_ps(ok, _mm256_and_ps(_mm256_cmp_ps(t, eps, _CMP_GT_OQ), _mm256_cmp_ps(t, tm, _CMP_LT_OQ)));
          ok = _mm256_and_ps(ok, _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), det), _mm256_set1_ps(1e-14f), _CMP_GE_OQ)); if (ANY) ok = _mm256_andnot_ps(_mm256_load_ps((const float *)P.glass), ok);
          int m = _mm256_movemask_ps(ok); if (!m) continue; if (ANY) return true;
          alignas(32) float tt[8], uu[8], ww[8]; _mm256_store_ps(tt, t); _mm256_store_ps(uu, u); _mm256_store_ps(ww, w);
          while (m) { int i = __builtin_ctz(m); m &= m - 1; if (tt[i] < h.t) h.t = tt[i], h.u = uu[i], h.v = ww[i], h.prim = P.id[i], h.at = k * 8 + i, hit = true; } tm = _mm256_set1_ps(h.t);
        }
        for (int k = l.cap; k < l.cap + l.ncap; k++) {
          const Cap8 &P = cap[k]; __m256 v[7]; if (l.moving) for (int i = 0; i < 6; i++) v[i] = _mm256_fmadd_ps(_mm256_load_ps(P.d[i]), T, _mm256_load_ps(P.v[i])); else for (int i = 0; i < 6; i++) v[i] = _mm256_load_ps(P.v[i]); v[6] = _mm256_load_ps(P.v[6]);
          __m256 ax = _mm256_sub_ps(ox, v[0]), ay = _mm256_sub_ps(oy, v[1]), az = _mm256_sub_ps(oz, v[2]), bb = DOT(v[3], v[4], v[5], v[3], v[4], v[5]), bd = DOT(v[3], v[4], v[5], dx, dy, dz), bo = DOT(v[3], v[4], v[5], ax, ay, az), od = DOT(dx, dy, dz, ax, ay, az), rr = _mm256_mul_ps(v[6], v[6]);
          // work relative to the point of the ray nearest to a: keeps hair-thin capsules exact in single precision
          __m256 mx = _mm256_fnmadd_ps(od, dx, ax), my = _mm256_fnmadd_ps(od, dy, ay), mz = _mm256_fnmadd_ps(od, dz, az), mo = DOT(v[3], v[4], v[5], mx, my, mz), mm = DOT(mx, my, mz, mx, my, mz);
          __m256 A = _mm256_fnmadd_ps(bd, bd, bb), B = _mm256_sub_ps(Z, _mm256_mul_ps(mo, bd)), C = _mm256_sub_ps(_mm256_mul_ps(bb, _mm256_sub_ps(mm, rr)), _mm256_mul_ps(mo, mo)), H = _mm256_fnmadd_ps(A, C, _mm256_mul_ps(B, B));
          __m256 sph = _mm256_cmp_ps(bb, _mm256_set1_ps(1e-12f), _CMP_LT_OQ), t = _mm256_div_ps(_mm256_sub_ps(_mm256_sub_ps(Z, B), _mm256_sqrt_ps(_mm256_max_ps(H, Z))), _mm256_max_ps(A, _mm256_set1_ps(1e-20f)));
          __m256 y = _mm256_fmadd_ps(t, bd, mo), side = _mm256_andnot_ps(sph, _mm256_and_ps(_mm256_cmp_ps(y, Z, _CMP_GT_OQ), _mm256_cmp_ps(y, bb, _CMP_LT_OQ)));
          __m256 far = _mm256_andnot_ps(sph, _mm256_cmp_ps(y, bb, _CMP_GE_OQ)), k1 = _mm256_and_ps(far, one), ex = _mm256_fnmadd_ps(k1, v[3], ax), ey = _mm256_fnmadd_ps(k1, v[4], ay), ez = _mm256_fnmadd_ps(k1, v[5], az), kk = DOT(dx, dy, dz, ex, ey, ez);
          __m256 fx = _mm256_fnmadd_ps(kk, dx, ex), fy = _mm256_fnmadd_ps(kk, dy, ey), fz = _mm256_fnmadd_ps(kk, dz, ez), hs = _mm256_sub_ps(rr, DOT(fx, fy, fz, fx, fy, fz)), sq = _mm256_sqrt_ps(_mm256_max_ps(hs, Z)), ts = _mm256_sub_ps(_mm256_sub_ps(Z, kk), sq);
          ts = _mm256_blendv_ps(ts, _mm256_sub_ps(sq, kk), _mm256_and_ps(sph, _mm256_cmp_ps(ts, eps, _CMP_LE_OQ)));
          __m256 body = _mm256_or_ps(sph, _mm256_cmp_ps(H, Z, _CMP_GE_OQ)), okc = _mm256_or_ps(side, _mm256_cmp_ps(hs, Z, _CMP_GT_OQ)); t = _mm256_blendv_ps(ts, _mm256_sub_ps(t, od), side);
          __m256 ok = _mm256_and_ps(_mm256_and_ps(body, okc), _mm256_and_ps(_mm256_cmp_ps(t, eps, _CMP_GT_OQ), _mm256_cmp_ps(t, tm, _CMP_LT_OQ))); if (ANY) ok = _mm256_andnot_ps(_mm256_load_ps((const float *)P.glass), ok);
          int m = _mm256_movemask_ps(ok); if (!m) continue; alignas(32) float tt[8], uu[8]; _mm256_store_ps(tt, t); _mm256_store_ps(uu, _mm256_blendv_ps(k1, _mm256_div_ps(y, _mm256_max_ps(bb, _mm256_set1_ps(1e-20f))), side));
          while (m) { int i = __builtin_ctz(m); m &= m - 1; if (P.id[i] < 0) continue; if (ANY) return true; if (tt[i] < h.t) h.t = tt[i], h.u = uu[i], h.v = 0, h.prim = P.id[i], hit = true; } tm = _mm256_set1_ps(h.t);
        }
      }
      do { if (!sp) return hit; --sp; } while (st[sp].t > h.t); cur = st[sp].c;
    }
  }
};
}
