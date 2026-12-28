// The sky follows from the air: sunlight scattered by molecules and haze along the line of sight through a round atmosphere (so noon is blue, a low sun red
// and dusk violet without being told), ozone, clouds marched through their own density, stars, and hills that fade into the same air.
#pragma once
#include "shade.h"
namespace e {
struct Atmos {                                // filled by world.py
  float sun[3], cover;                        // direction towards the sun; share of the sky under cloud
  float solar[3], tau;                        // sunlight above the air; optical thickness of the clouds
  float ray[3], air;                          // molecular scattering depth at sea level; pressure / sea level
  float o3[3], aer;                           // ozone depth; haze depth at 550 nm
  float acol[3], drift;                       // colour of the haze depth; how far the clouds have moved, km
  float aalb[3], ground;                      // share of light the haze passes on (dust swallows blue); reflectance of the land
  float dir[2], night, fog;                   // wind direction; light of the night sky; extinction near the ground, 1/m
};
struct SkyMap { int W = 0, H = 0; std::vector<float4> p; Atmos A; float3 beam, high, amb, hz[64];        // high: the beam above the haze, where the clouds are
  float sunT = 1; bool ok = false; };
inline SkyMap skymap;

struct Clear { static constexpr int W = 128, H = 64; std::vector<float4> p; };
constexpr float RE = 6371.f, RT = 6451.f;      // km
inline float shell(float r, float c, float R) { float d = R * R - r * r * (1 - c * c); return -r * c + sqrt(max(d, 0.f)); }     // way out of the sphere R from radius r, c = cosine to the vertical
inline float3 through(const Atmos &A, float r, float c) {      // what the air lets pass from height r - RE towards the sun
  if (c < 0 && r * sqrt(1 - c * c) < RE) { float g = r * sqrt(1 - c * c) - RE; if (g < -6) return F3(0); }
  const int N = 10; float L = shell(r, c, RT), t0 = 0; float3 od = F3(0);
  for (int i = 0; i < N; i++) { float t1 = L * (i + 1) * (i + 1) / (N * N), t = .5f * (t0 + t1), q = sqrt(r * r + t * t + 2 * r * t * c), h = max(q - RE, 0.f), dt = t1 - t0; t0 = t1;
    od += (F3(A.ray[0], A.ray[1], A.ray[2]) * (A.air * exp(-h / 8.f) / 8.f) + F3(A.acol[0], A.acol[1], A.acol[2]) * (A.aer * exp(-h / 1.3f) / 1.3f) + F3(A.o3[0], A.o3[1], A.o3[2]) * (max(0.f, 1 - fabs(h - 25.f) / 15.f) / 15.f)) * dt; }
  float low = c < 0 ? smoothstep(-6.f, 1.f, r * sqrt(1 - c * c) - RE) : 1.f; return F3(exp(-od.x), exp(-od.y), exp(-od.z)) * low;
}
inline float3 clear_ray(const Atmos &A, float y, float cs) {   // y: height of the view direction, cs: cosine to the sun
  const int N = 18; const float sy = A.sun[1]; float L = shell(RE + .002f, y, RT), t0 = 0; float3 T = F3(1), S = F3(0); const float g = .76f, pr = .0596831f * (1 + cs * cs), pm = .0795775f * (1 - g * g) / pow(1 + g * g - 2 * g * cs, 1.5f);
  const float3 br = F3(A.ray[0], A.ray[1], A.ray[2]) * (A.air / 8.f), bm = F3(A.acol[0], A.acol[1], A.acol[2]) * (A.aer / 1.3f), wa = F3(A.aalb[0], A.aalb[1], A.aalb[2]), oz = F3(A.o3[0], A.o3[1], A.o3[2]) / 15.f;
  for (int i = 0; i < N; i++) {
    float t1 = L * (i + 1.f) * (i + 1.f) / (N * N), t = .5f * (t0 + t1), dt = t1 - t0, r = sqrt(RE * RE + t * t + 2 * RE * t * y), h = max(r - RE, 0.f); t0 = t1;
    float c = clamp((RE * sy + t * cs) / r, -1.f, 1.f), dr = exp(-h / 8.f), dm = exp(-h / 1.3f); float3 R = br * dr, M = bm * dm, ext = R + M + oz * max(0.f, 1 - fabs(h - 25.f) / 15.f), I = through(A, r, c);
    float3 st = F3(exp(-ext.x * dt), exp(-ext.y * dt), exp(-ext.z * dt)); float3 tv = through(A, r, max(c, .15f)); float up = smoothstep(-.18f, .20f, c);
    // light scattered more than once comes from all sides: share of the beam that the air around has already spread
    float3 ms = (R + M * wa) * tv * ((.11f + .10f * A.ground) * up * (1 - exp(-3.2f * (A.ray[1] * A.air + A.aer)))) * .62f;
    float3 s = (R * pr + M * wa * pm) * I + ms; S += T * s * (F3(1) - st) / (ext + 1e-7f); T *= st;
  }
  return S * F3(A.solar[0], A.solar[1], A.solar[2]);
}
inline float3 clear_at(const Clear &K, const Atmos &A, float3 d) {
  float y = max(d.y, 0.f), v = sqrt(y) * Clear::H - .5f, a = atan2(d.x, d.z) - atan2(A.sun[0], A.sun[2]); a = fabs(a - 2 * PI * floor(a / (2 * PI) + .5f)) / PI; float u = sqrt(a) * (Clear::W - 1);      // finer near the sun
  int i = std::clamp((int)u, 0, Clear::W - 2), j = std::clamp((int)max(v, 0.f), 0, Clear::H - 2); float fu = clamp(u - i, 0.f, 1.f), fv = clamp(v - j, 0.f, 1.f); const float4 *p = &K.p[j * Clear::W + i]; return mix(mix(p[0], p[1], fu), mix(p[Clear::W], p[Clear::W + 1], fu), fv).xyz;
}
inline float billow(float3 p, int o) { float s = 0, a = .5f; for (int i = 0; i < o; i++) { s += a * fabs(2 * noise3(p) - 1); p = p * 2.13f + 5.3f; a *= .52f; } return s; }     // round heads with sharp creases between them
inline float2 driven(const Atmos &A, float x, float z) { return F2(x - A.drift * A.dir[0], z - A.drift * A.dir[1]); }
inline float cloud(const Atmos &A, float3 q, int o = 3) {       // q in km; density 0..1. Warm air rises in cells: a flat base where its damp condenses, heads that grow higher the stronger the cell. The field drifts with the wind; cover shifts the threshold
  const float c = A.cover, top = .46f + 1.0f * c, h = (q.y - 1.05f) / top; if (h < 0 || h > 1.1f) return 0; float2 w = driven(A, q.x, q.z); q.x = w.x + .34f * (noise3(F3(w.x * 1.3f, q.y * 2.6f, w.y * 1.3f)) - .5f) * h; q.z = w.y + .34f * (noise3(F3(w.x * 1.3f + 9, q.y * 2.6f, w.y * 1.3f)) - .5f) * h;
  const float f = fbm(F3(q.x * .30f + 3.1f, 0, q.z * .30f + 8.2f), 2) * .55f + fbm(F3(q.x * 1.05f + 1.7f, 4, q.z * 1.05f), 3) * .60f, th = .64f - .36f * c - .55f * c * c * c * c, s = clamp((f - th) * 17.f, 0.f, 1.f); if (s <= 0) return 0;
  const float dome = sqrt(s * (2 - s)) * clamp(.10f + 1.45f * noise3(F3(q.x * .55f + 7, 9, q.z * .55f)) + 2.f * (f - th), .28f, 1.f) * (1 - .1f * c) - h - .30f; if (dome < -.42f) return 0; const float d = dome + .66f * billow(F3(q.x * 2.4f, q.y * 2.6f, q.z * 2.4f), o); return clamp(d * 7.f, 0.f, 1.f) * smoothstep(0.f, .05f, h);
}
// a closed layer is not a lid: it is thicker here and thinner there, and light finds the thin places. Mean about 1
inline float layer(const Atmos &A, float2 p) {
  p = driven(A, p.x, p.y); const float a = fbm(F3(p.x * .16f, 1, p.y * .16f), 3), x = p.x + 2.2f * a, z = p.y - 1.8f * a; auto f = [&](float X, float Z) { return .62f * fbm(F3(X * .42f, 2, Z * .42f), 5) + .38f * (1 - billow(F3(X * .60f, 5, Z * .60f), 4)) * .62f; }; const float b = f(x, z), g = f(x + .22f, z + .15f);
  const float q = 3.0f * (a - .44f) + 2.6f * (b - .42f) + 3.4f * (b - g); return exp(.52f * q / sqrt(1 + q * q));
}
inline float cirrus(const Atmos &A, float3 d) {                 // ice crystals nine kilometres up, combed out by the wind: optical depth
  if (d.y < .03f || A.cover < .01f) return 0; const float2 p = driven(A, d.x / d.y * 9.f, d.z / d.y * 9.f); const float u = p.x * A.dir[0] + p.y * A.dir[1], v = p.y * A.dir[0] - p.x * A.dir[1], w = fbm(F3(u * .05f, 6, v * .08f), 3);
  const float f = fbm(F3(u * .055f + 2 * w, 7, v * .30f + 3 * w), 5), m = smoothstep(.36f, .60f, fbm(F3(u * .035f + 9, 8, v * .045f), 3)); return .55f * smoothstep(.36f, .78f, f) * m * smoothstep(0.f, .12f, A.cover) * smoothstep(.03f, .16f, d.y);
}
inline float cloud_shade(const Atmos &A, float3 p) {            // sunlight that reaches a place on the ground (km) through the clouds
  if (A.cover <= 0 || A.sun[1] < .02f) return 1; float3 s = F3(A.sun[0], A.sun[1], A.sun[2]); float t0 = 1.05f / s.y, t1 = min((1.55f + 1.1f * A.cover) / s.y, 60.f), od = 0; const int N = 24; for (int i = 0; i < N; i++) od += cloud(A, p + s * (t0 + (t1 - t0) * (i + .5f) / N), 2);
  return exp(-od * (t1 - t0) / N * A.tau * .55f);
}
inline float3 land(const Atmos &A, const Clear &K, float3 d, float3 c) {     // hills and roofs far away, seen through the same air
  float an = atan2(d.x, d.z), hl = .030f + .050f * fbm(F3(an * 3.f, 1, 0), 4), hn = .018f + .030f * fbm(F3(an * 9.f + 5, 2, 0), 4) + .0035f * fbm(F3(an * 90.f, 7, 1), 3);
  float3 hz = c; const float far_ = exp(-(A.fog + 4e-5f) * 9000.f), nr = exp(-(A.fog + 2e-5f) * 2500.f); float3 sunny = (skymap.amb + skymap.beam * (.62f * max(A.sun[1], .05f) * skymap.sunT)) / PI * (.72f + .56f * fbm(F3(an * 60.f, d.y * 420.f, 3), 4));
  c = mix(c, mix(hz, sunny * mix(F3(.060f, .088f, .048f), F3(.7f), smoothstep(.3f, .8f, A.ground)), far_), smoothstep(hl + .0015f, hl - .0015f, d.y)); return mix(c, mix(hz, sunny * mix(F3(.048f, .070f, .034f), F3(.55f), smoothstep(.3f, .8f, A.ground)), nr), smoothstep(hn + .001f, hn - .001f, d.y));
}
inline float3 wood(const Atmos &A, float3 d, float3 c) {       // the edge of a wood a hundred metres off: it ends the meadow, and only thick mist or snow swallows it
  const float an = atan2(d.x, d.z), top = .026f + .030f * fbm(F3(an * 14.f + 3, 4, 0), 3) + .016f * fbm(F3(an * 60.f, 5, 1), 3), T = exp(-(A.fog + 2e-5f) * 130.f), leaf = fbm(F3(an * 110.f, d.y * 190.f, 9), 3), lit_ = .45f + .75f * smoothstep(-.02f, top, d.y);
  const float3 l = (skymap.amb + skymap.beam * (.40f * max(A.sun[1], .05f) * skymap.sunT)) / PI * (.35f + 1.1f * leaf) * lit_ * mix(F3(.034f, .052f, .021f), F3(.42f), .8f * smoothstep(.3f, .8f, A.ground)); return mix(c, mix(c, l, T), smoothstep(top + .002f, top - .002f, d.y));
}
inline float3 skyray(const Atmos &A, const Clear &K, float3 d, int j) {
  const float3 sun = F3(A.sun[0], A.sun[1], A.sun[2]); float3 c = clear_at(K, A, d); const float y = max(d.y, .0195f), cs = dot(d, sun);
  float3 deep = F3(.22f, .32f, .62f) * A.night; c += deep * (.6f + .8f * (1 - y));
  if (A.sun[1] < .02f) { float3 q = d * 260.f; float3 k = F3(floor(q.x), floor(q.y), floor(q.z)); uint h = hash((int)k.x * 73856093 ^ (int)k.y * 19349663 ^ (int)k.z * 83492791); if ((h & 1023) < 5) { float3 z = q - k - .5f; float b = ((h >> 10) & 255) / 255.f; c += F3(.9f, .95f, 1.f) * (smoothstep(.30f, .05f, length(z)) * b * b * b * .35f * smoothstep(.02f, -.18f, A.sun[1]) * smoothstep(0.f, .25f, d.y)); } }
  if (const float ci = cirrus(A, d) * (1 - smoothstep(.75f, 1.f, A.cover)); ci > .003f) { const float g = .72f, ph = .0796f * (1 - g * g) / pow(1 + g * g - 2 * g * cs, 1.5f), a = 1 - exp(-ci); c = c * (1 - .7f * a) + (skymap.high * min(ph + .10f, .9f) + skymap.amb * (.8f / PI)) * a; }
  if (A.cover > .01f) {
    float t0 = 1.05f / y, t1 = min((1.55f + 1.1f * A.cover) / y, 60.f);
    if (t0 < 55) { const float full_ = smoothstep(.80f, 1.f, A.cover);
      const int N = full_ > .99f ? 1 : 84; float dt = (t1 - t0) / N, T = 1, t = t0 + dt * .5f, g = .70f, ph = .0796f * (1 - g * g) / pow(1 + g * g - 2 * g * cs, 1.5f), tm = 0, wm = 0; float3 L = F3(0);
      const float3 S = skymap.high * .85f, amb = skymap.amb / PI; const float k = A.tau * .55f, thick = 1 / (1 + .105f * A.tau * (.4f + .6f * A.cover)); const float full = smoothstep(.80f, 1.f, A.cover); const float3 under = (skymap.high * max(sun.y, 0.f) + skymap.amb) * (thick / PI * (1 + 2 * y) / 3 * 1.3f * (full > 0 ? mix(1.f, layer(A, F2(d.x, d.z) * t0), full * smoothstep(.02f, .16f, d.y)) : 1.f));
      for (int i = 0; i < N && T > .02f; i++, t += dt) {
        float3 q = d * t; float r = cloud(A, q); if (r <= .002f) continue; float od = 0, s = .07f; if (sun.y > -.05f) for (int m = 0; m < 5; m++) { od += cloud(A, q + sun * s, m < 2 ? 3 : 1) * s; s *= 1.9f; }
        float e = 1 - exp(-r * dt * k), h = min((q.y - 1.05f) / (.46f + 1.0f * A.cover), 1.f); float3 l = S * ((ph * exp(-od * k) + .230f * exp(-od * k * .15f) * (.55f + .45f * h)) * (1 - .55f * exp(-r * 4.f)) * (1 - .9f * smoothstep(.75f, 1.f, A.cover))) + mix(amb * (.45f + .7f * h), under, smoothstep(.45f, 1.f, A.cover) * .85f + .15f); L += l * (T * e); tm += t * T * e; wm += T * e; T *= 1 - e;
      }
      float a = 1 - T; L += F3(.95f, .72f, .52f) * (A.night * 1.2f * a); if (wm > 0) { float f = exp(-tm / wm * (1 / 40.f + A.fog * 350.f)); L = L * f + mix(c, under, full) * (a * (1 - f)); } c = mix(c, under, full); c = mix(c, c * (1 - a) + L, .35f + .65f * smoothstep(0.f, .05f, d.y));
    }
  }
  return wood(A, d, land(A, K, d, c));
}
void make_sky(const Atmos &A, int W, int H) {
  Clear K; K.p.resize(Clear::W * Clear::H); const float3 s = F3(A.sun[0], A.sun[1], A.sun[2]); const float sr = sqrt(max(0.f, 1 - s.y * s.y));
  par(Clear::H, [&](int j) { float y = (j + .5f) / Clear::H; y *= y; float r = sqrt(max(0.f, 1 - y * y)); for (int i = 0; i < Clear::W; i++) { float a = (float)i / (Clear::W - 1); a *= a * PI; K.p[j * Clear::W + i] = F4(clear_ray(A, y, clamp(y * s.y + r * sr * cos(a), -1.f, 1.f)), 1); } });
  SkyMap &M = skymap; M.A = A; M.beam = through(A, RE + .002f, s.y) * F3(A.solar[0], A.solar[1], A.solar[2]) * smoothstep(-.014f, .006f, s.y); M.high = through(A, RE + 2.2f, s.y) * F3(A.solar[0], A.solar[1], A.solar[2]) * smoothstep(-.040f, -.015f, s.y); float3 am = F3(0); for (int k = 0; k < 256; k++) { float u = (k + .5f) / 256, a = k * 2.399963f, y = sqrt(1 - u), r = sqrt(u); am += clear_at(K, A, F3(r * cos(a), y, r * sin(a))); } M.amb = am * (PI / 256) + F3(.22f, .32f, .62f) * (A.night * 2.5f);
  float v = 0; for (int k = 0; k < 9; k++) v += cloud_shade(A, F3((k % 3 - 1) * .4f, 0, (k / 3 - 1) * .4f)); M.sunT = v / 9;
  static std::vector<float4> q; q.resize(W * H); par(H, [&](int j) { float v = (j + .5f) / H, y = v * sqrt(v), r = sqrt(max(0.f, 1 - y * y)); for (int i = 0; i < W; i++) { float a = ((i + .5f) / W * 2 - 1) * PI; q[j * W + i] = F4(skyray(A, K, F3(sin(a) * r, y, cos(a) * r), j * W + i), 1); } });
  // the march takes finite steps: neighbours that differ by less than a step's worth agree on their mean, edges stay
  static std::vector<float4> q2; q2.resize(W * H); par(H, [&](int j) { for (int i = 0; i < W; i++) { const float4 c = q[j * W + i]; float4 s = c * 4.f; float ws = 4, l = c.x + c.y + c.z + 1e-6f; for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) if (a || b) { const float4 z = q[std::clamp(j + b, 0, H - 1) * W + (i + a + W) % W]; const float e = (z.x + z.y + z.z - l) / l, w = (a && b ? 1.f : 2.f) * exp(-e * e * 60.f); s += z * w; ws += w; } q2[j * W + i] = s / ws; } }); std::swap(q, q2);
  std::swap(M.p, q); M.W = W; M.H = H; M.ok = true;
  for (int k = 0; k < 64; k++) { float3 c = F3(0); float a = (k + .5f) / 64 * 2 * PI - PI; for (int m = 0; m < 6; m++) { float y = .02f + .015f * m; int j = (int)(pow(y, .6666667f) * H); c += M.p[j * W + (int)((a / (2 * PI) + .5f) * W) % W].xyz; } M.hz[k] = c / 6.f; }
}
inline float3 horizon(float3 d) { float x = (atan2(d.x, d.z) / (2 * PI) + .5f) * 64 - .5f; if (x < 0) x += 64; int i = (int)x; return mix(skymap.hz[i % 64], skymap.hz[(i + 1) % 64], x - i); }     // light that haze sends from a direction
inline float3 skymap_amb() { return F3(skymap.amb[0], skymap.amb[1], skymap.amb[2]); }
inline float3 sky(float3 d) {
  if (!skymap.ok) return F3(.5f); const int W = skymap.W, H = skymap.H; float y = pow(clamp(d.y, 0.f, 1.f), .6666667f) * H - .5f, x = (atan2(d.x, d.z) / (2 * PI) + .5f) * W - .5f; x = x < 0 ? x + W : x; int i = (int)x, j = (int)max(y, 0.f); float a = x - i, b = clamp(y - j, 0.f, 1.f); j = std::min(j, H - 1);
  const int i1 = (i + 1) % W, j1 = std::min(j + 1, H - 1); i %= W; const float4 *p = skymap.p.data(); return mix(mix(p[j * W + i], p[j * W + i1], a), mix(p[j1 * W + i], p[j1 * W + i1], a), b).xyz;
}
}
