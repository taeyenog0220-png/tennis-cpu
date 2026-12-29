// Damped XPBD knit. Metres, kilograms, seconds. Each link is visited once per sweep.
#pragma once
#include "vec.h"
namespace e {
struct Cloth {
  static constexpr double hz = 90;
  struct Link { int i, j; float l, memory, lambda, old; };
  int n;
  std::vector<int> tri;
  std::vector<float> pin, wet, rel, leash, area, im, gap, limit;
  std::vector<unsigned char> body, limb;
  std::vector<float3> x, v, p, nn, target, next, delta, normal, anchor, tension;
  std::vector<Link> edge, bend;
  float rho = 1.204f;
  double pending = 0;
  std::vector<float> input, goal, caps, last;
  float thick0, mu0, ks0, kb0, damp0;
  float3 wind0;
  int it0;
  Cloth(int n, int K, const int *a, const float *r, int, const int *, int nt, const int *t, const float *pn)
      : n(n), tri(t, t + 3 * nt), pin(pn, pn + n), area(n), im(n), gap(n), limit(n), x(n), v(n), p(n), nn(n), target(n), next(n), delta(n), normal(n), anchor(n), tension(n) {
    for (int i = 0; i < n; i++) for (int k = i * K; k < (i + 1) * K && a[k] >= 0; k++) {
      if (a[k] <= i || fabs(r[k]) < 1e-7f) continue;
      float l = fabs(r[k]);
      (r[k] > 0 ? edge : bend).push_back({i, a[k], l, l, 0, l});
    }
  }
  void reset(const float *z) {
    for (int i = 0; i < n; i++) {
      x[i] = target[i] = F3(z[3*i], z[3*i+1], z[3*i+2]);
      v[i] = F3(0); gap[i] = .012f;
    }
    pending = 0; last.clear(); input.assign(z, z + 3*n);
    for (auto &b : bend) b.memory = b.l;
  }
  void normals() {
    std::fill(nn.begin(), nn.end(), F3(0));
    for (int k = 0; k < (int)tri.size(); k += 3) {
      int a = tri[k], b = tri[k+1], c = tri[k+2];
      float3 f = cross(x[b] - x[a], x[c] - x[a]);
      nn[a] += f; nn[b] += f; nn[c] += f;
    }
    for (int i = 0; i < n; i++) nn[i] = normalize(nn[i]);
  }
  struct alignas(32) C8 { float a[3][8], ba[3][8], ib[8], r[8], dr[8]; };
  std::vector<C8> cc;
  void cones(const float *c1, int nc) {
    int m8 = (nc + 7) / 8; cc.resize(m8);
    for (int k = 0; k < m8 * 8; k++) {
      const float *c = c1 + 8 * std::min(k, nc - 1); C8 &q = cc[k / 8]; int j = k % 8; float d2 = 1e-12f;
      for (int x = 0; x < 3; x++) { q.a[x][j] = c[x]; q.ba[x][j] = c[4 + x] - c[x]; d2 += q.ba[x][j] * q.ba[x][j]; }
      q.ib[j] = 1 / d2; q.r[j] = k < nc ? c[3] : -10.f; q.dr[j] = k < nc ? c[7] - c[3] : 0.f;
    }
  }
  // Linearise the union near the predicted point.
  float contact(int i, float3 z, float3 &g) {
    float d = .08f; g = F3(0);
    for (int b = 0; b < (int)cc.size(); b++) {
      const C8 &Q = cc[b];
      __m256 px = _mm256_sub_ps(_mm256_set1_ps(z.x), _mm256_load_ps(Q.a[0])), py = _mm256_sub_ps(_mm256_set1_ps(z.y), _mm256_load_ps(Q.a[1])), pz = _mm256_sub_ps(_mm256_set1_ps(z.z), _mm256_load_ps(Q.a[2]));
      __m256 bx = _mm256_load_ps(Q.ba[0]), by = _mm256_load_ps(Q.ba[1]), bz = _mm256_load_ps(Q.ba[2]);
      __m256 h = _mm256_mul_ps(_mm256_fmadd_ps(px, bx, _mm256_fmadd_ps(py, by, _mm256_mul_ps(pz, bz))), _mm256_load_ps(Q.ib));
      h = _mm256_min_ps(_mm256_max_ps(h, _mm256_setzero_ps()), _mm256_set1_ps(1));
      px = _mm256_fnmadd_ps(h, bx, px); py = _mm256_fnmadd_ps(h, by, py); pz = _mm256_fnmadd_ps(h, bz, pz);
      __m256 l = _mm256_sqrt_ps(_mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_mul_ps(pz, pz))));
      __m256 dk = _mm256_sub_ps(l, _mm256_fmadd_ps(h, _mm256_load_ps(Q.dr), _mm256_load_ps(Q.r)));
      int m = _mm256_movemask_ps(_mm256_cmp_ps(dk, _mm256_set1_ps(d + .022f), _CMP_LT_OQ)); if (!m) continue;
      alignas(32) float D[8], X[3][8], H[8];
      _mm256_store_ps(D, dk); _mm256_store_ps(X[0], px); _mm256_store_ps(X[1], py); _mm256_store_ps(X[2], pz); _mm256_store_ps(H, h);
      while (m) {
        int j = __builtin_ctz(m); m &= m - 1;
        if (D[j] >= d + .022f || (!body.empty() && body[i] && limb[b*8+j])) continue;
        float3 dir = normalize(F3(X[0][j], X[1][j], X[2][j]));
        if (H[j] > 0 && H[j] < 1) dir = normalize(dir - F3(Q.ba[0][j], Q.ba[1][j], Q.ba[2][j]) * (Q.dr[j] * Q.ib[j]));
        // Opposed normals cancel inside a closed joint. Renormalising them causes chatter.
        float w = clamp(.5f + (d - D[j]) * (.5f / .022f), 0.f, 1.f);
        d = mix(d, D[j], w) - .022f * w * (1 - w); g = mix(g, dir, w);
      }
    }
    return d;
  }
  void solve(Link &e, float alpha, float rate, bool first) {
    int i = e.i, j = e.j;
    float3 r = p[j] - p[i]; float l = sqrt(dot(r, r) + 1e-18f);
    if (first) { e.lambda = 0; e.old = length(x[j] - x[i]); }
    float dl = (l - e.memory + rate * (l - e.old) - alpha * e.lambda) / ((im[i] + im[j]) * (1 + rate) + alpha);
    e.lambda += dl;
    r *= dl / l; p[i] += im[i] * r; p[j] -= im[j] * r;
  }
  void step(const float *tg, const float *, const float *c1, int nc, float dt, float thick, int it, float mu, float3 wind, float ks, float kb, float damp) {
    normals(); cones(c1, nc);
    float h2 = dt * dt, loss = -600.f * logf(max(damp, 1e-6f));
    for (int i = 0; i < n; i++) {
      float3 t = F3(tg[3*i], tg[3*i+1], tg[3*i+2]);
      next[i] = t; delta[i] = next[i] - target[i];
      float3 skin = delta[i] / dt;
      float w = wet.empty() ? 0 : wet[i], st = smoothstep(.22f, .75f, w);
      float mass = (.150f + .230f * w) * area[i];
      im[i] = 1 / mass;
      float th = wet.empty() ? thick : mix(max(thick, rel[i] + .0050f), max(.003f, rel[i] + .0042f), st);
      // Pressure normal to a porous sheet gives both drag and lift. Implicit drag cannot reverse the flow.
      float exposed = smoothstep(0, .065f, gap[i]);
      float3 air = mix(skin, wind, .25f + .75f * exposed), flow = air - v[i], N = nn[i];
      float vn = dot(N, flow), k = .5f * rho * area[i] / mass * dt;
      float dn = k * 1.12f * fabs(vn), ds = k * .045f * length(flow);
      float3 vel = v[i] + N * (vn * dn / (1 + dn)) + (flow - N * vn) * (ds / (1 + ds));
      // Squeeze-film loss and fibre friction act in the moving frame, never against world translation.
      float drag = loss + 30.f + 60.f * (1 - exposed) + 25.f * st;
      vel = skin + (vel - skin + F3(0, -9.81f * dt, 0)) / (1 + drag * dt);
      float3 z = x[i] + dt * vel;
      float spring = pin[i] * 22000.f;
      tension[i] = F3(0);
      z = mix(z, next[i], h2 * spring / (1 + h2 * spring));
      float3 g; float d = contact(i, z, g);
      gap[i] = d;
      if (st > 0 && d > th && d < th + .010f + .008f * st && dot(vel - skin, g) < 1.6f) {
        float a = 2500.f * st * h2;
        z -= g * ((d - th) * a / (1 + a)); d = th + (d - th) / (1 + a);
      }
      normal[i] = g; anchor[i] = z + (th - d) * g;
      p[i] = z; limit[i] = mu + .20f * st;
    }
    float alpha = 1 / (max(ks, 1e-8f) * 1100.f * h2);
    for (int k = 0; k < it; k++) {
      if (!k && kb > 0) for (auto &e : bend) {
        // Dry bending friction: a fold takes a set only outside a small elastic band.
        float l = length(x[e.j] - x[e.i]), a = .04f * e.l;
        float yield = l - e.memory;
        e.memory += (yield - clamp(yield, -a, a)) * (dt / (.045f + dt));
        e.memory = clamp(e.memory, .83f * e.l, 1.04f * e.l);
        solve(e, 1 / (kb * 14.f * h2), .006f / dt, true);
      }

      for (int i = 0; i < n; i++) {
        // Compliant seam reach. Accumulate the impulse so extra sweeps do not stiffen it.
        if (!leash.empty()) {
          float3 y = p[i] - tension[i], r = y - next[i];
          float l = length(r), a = 18000.f * h2;
          tension[i] = l > leash[i] ? -r * ((1 - leash[i] / l) * a / (1 + a)) : F3(0);
          p[i] = y + tension[i];
        }
        float3 g = normal[i]; float push = dot(anchor[i] - p[i], g);
        if (push > 0) {
          float3 r = p[i] - x[i] - delta[i], slip = r - g * dot(r, g);
          float l = length(slip), f = limit[i] * push;
          // Skin yields under opposing contacts (armpit, inner thigh).
          float a = h2 / (h2 + .000035f);
          p[i] += a * (push * g - slip * (l <= f ? 1.f : .78f * f / l));
        }
      }
      for (auto &e : edge) solve(e, alpha, .0007f / dt, k == 0);
    }
    // The second contact pass is only needed where a deep fold has moved off its plane.
    for (int i = 0; i < n; i++) {
      float d = dot(anchor[i] - p[i], normal[i]);
      if (d > .008f) {
        float3 g; float gap1 = contact(i, p[i], g);
        if (gap1 < 0) p[i] -= g * (gap1 * smoothstep(.008f, .021f, d));
      }
    }
    // Yarn lock-up. Only stretched links need extra sweeps.
    // Length and contact are solved in turn until both hold: yarn cannot be drawn out to let the cloth pass, nor the cloth pass to spare the yarn.
    for (int k = 0; k < 24; k++) {
      float worst = 0;
      for (auto &e : edge) {
        int i = e.i, j = e.j; float3 r = p[j] - p[i]; float s = dot(r, r), l = e.l * 1.035f;
        if (s > l*l) {
          float q = sqrt(s); worst = max(worst, q / e.l);
          r *= (1 - l / q) / (im[i] + im[j]);
          p[i] += im[i] * r; p[j] -= im[j] * r;
        }
      }
      if (k >= 3 && worst < 1.08f) break;
      for (int i = 0; i < n; i++) {
        float d = dot(anchor[i] - p[i], normal[i]), g2 = dot(normal[i], normal[i]);
        if (d > 0 && g2 > .3f && pin[i] < .5f) p[i] += normal[i] * (.7f * d / g2);           // in a closed armpit the two sides cancel: there the yarn decides
      }
    }
    for (int i = 0; i < n; i++) {
      float3 z = p[i];
      // Static micro-slip threshold exceeds sliding friction. Free panels have no skin friction.
      float3 r = z - (x[i] + delta[i]);
      float slip = length(r), load = h2 * (1 - smoothstep(.026f, .065f, gap[i]));
      z -= r * (slip <= 6.8f * load ? 1.f : (6.8f - 3.6f * smoothstep(6.8f * load, 16.f * load + 1e-12f, slip)) * load / (slip + 1e-12f));
      // A compressed lining dissipates relative motion from constraint impulses too.
      // Otherwise a trapped fold can bounce between opposing contact planes indefinitely.
      float opposed = max(0.f, 1 - dot(normal[i], normal[i]));
      float squeeze = (60.f + 160.f * opposed) * dt * (1 - smoothstep(-.010f, .004f, gap[i]));
      z = mix(z, x[i] + delta[i], squeeze / (1 + squeeze));
      z.y = max(.004f, z.y);
      v[i] = (z - x[i]) / dt; x[i] = z;
    }
    // Bending-rate loss. Exchange equal and opposite viscous impulses across neighbouring panels.
    for (auto &e : edge) {
      int i = e.i, j = e.j;
      float3 a = (v[j] - v[i]) * (.32f * dt / ((.003f + dt) * (im[i] + im[j])));
      v[i] += a * im[i]; v[j] -= a * im[j];
    }
    std::swap(target, next);
  }
};
}
