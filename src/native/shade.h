// Materials: every colour, pattern and bump is a formula. Surfaces, BSDF and sky.
#pragma once
#include "bvh.h"
namespace e {
struct Cam {                // camera + frame constants
  float4 eye0, eye1;        // xyz, w: eye0.w = tan(fov/2), eye1.w = lens radius
  float4 at0, at1;          // look-at points at shutter open / close ; at0.w = focus dist open, at1.w = close
  float4 up;
  float4 fog;               // rgb colour, w = density
  float4 sky0, sky1;        // horizon / zenith radiance ; sky0.w = city glow
  float4 wave;              // x0, z0, size, amplitude scale (0 = no wave field)
  float4 wet;               // x: wetness, y: puddle level, z: time
  int4 dim;                 // w, h, seed, nlights
};
struct Light { float4 c, u, v, e; };          // centre, half-axis u, half-axis v, radiance ; c.w = area
struct Mat { float4 col, p; };                // col.rgb, col.w = type ; p: rough, f0/ior, metal/translucency, extra
struct Geo { Bvh bvh; std::vector<int4> I; std::vector<float4> VN, VR; };
struct Scene { Geo g[2]; Mat M[64]; Light L[8]; float3 LN[8]; Cam C[1]; std::vector<float> wave; const float *W; int wn; float4 BR[3]; int nl; int skip = 0; bool nolamp = false; };      // skip: material the camera looks through (net, drawn separately in the game)

inline float noise3(float3 p) {              // value noise, the eight corner hashes at once
  float3 f = F3(floor(p.x), floor(p.y), floor(p.z)); int x = (int)f.x, y = (int)f.y, z = (int)f.z; f = p - f; f = f * f * (3 - 2 * f);
  const int X = 73856093, Y = 19349663, Z = 83492791; unsigned x0 = (unsigned)x * X, x1 = x0 + X, y0 = (unsigned)y * Y, y1 = y0 + Y, z0 = (unsigned)z * Z, z1 = z0 + Z;
  __m256i h = _mm256_setr_epi32(x0 ^ y0 ^ z0, x1 ^ y0 ^ z0, x0 ^ y1 ^ z0, x1 ^ y1 ^ z0, x0 ^ y0 ^ z1, x1 ^ y0 ^ z1, x0 ^ y1 ^ z1, x1 ^ y1 ^ z1);
  h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 16)); h = _mm256_mullo_epi32(h, _mm256_set1_epi32(0x7feb352d)); h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 15));
  h = _mm256_mullo_epi32(h, _mm256_set1_epi32((int)0x846ca68bu)); h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 16)); __m256 v = _mm256_cvtepi32_ps(_mm256_and_si256(h, _mm256_set1_epi32(0xffffff)));
  __m128 a = _mm256_castps256_ps128(v), b = _mm256_extractf128_ps(v, 1); a = _mm_fmadd_ps(_mm_sub_ps(b, a), _mm_set1_ps(f.z), a);
  float4 q = a; float l = q.x + (q.y - q.x) * f.x, r = q.z + (q.w - q.z) * f.x; return (l + (r - l) * f.y) * (1.f / 16777215.f);
}
inline float fbm(float3 p, int o) { float s = 0, a = .5f; for (int i = 0; i < o; i++) { s += a * noise3(p); p = p * 2.03f + 7.1f; a *= .5f; } return s; }
inline void basis(float3 n, float3 *t, float3 *b) { float s = n.z >= 0 ? 1.f : -1.f, a = -1 / (s + n.z), c = n.x * n.y * a; *t = F3(1 + s * n.x * n.x * a, s * c, -s * n.x); *b = F3(c, s + n.y * n.y * a, -n.y); }

struct Surf { float3 fib = 0;  float3 sp = 0, p, n, ng, col; float rough, f0, metal, trans, coat; int type; float3 em; float3 cn; float crough; float3 r; float lvl; };
enum { T_DIFF = 0, T_SKIN = 1, T_CLOTH = 2, T_PLASTIC = 3, T_GLASS = 4, T_EMIT = 5, T_METAL = 6, T_BALL = 7, T_GROUND = 8, T_HAIR = 9, T_LIGHT = 10, T_LED = 11, T_FACE = 12, T_EYE = 13, T_SHOE = 14, T_SEAT = 15, T_CONC = 16, T_LEAF = 17, T_SCREEN = 18 };

// drops sitting on a surface: jittered grid of caps. cover 0..1 = share of the cells that hold one; dn = tilt of the water surface
inline float beads(float3 r, float3 n, float cell, float cover, float3 *dn) {
  float3 p = r * (1 / cell), b = F3(floor(p.x - .5f), floor(p.y - .5f), floor(p.z - .5f)); float m = 0;
  for (int k = 0; k < 8; k++) {
    float3 c = b + F3(k & 1, (k >> 1) & 1, k >> 2); uint h = hash((int)c.x * 73856093 ^ (int)c.y * 19349663 ^ (int)c.z * 83492791); if ((h & 0xffff) > cover * 65535) continue; uint g = hash(h);
    float R = .20f + .30f * ((h >> 16) & 255) / 255.f; float3 d = p - (c + .5f + (F3(g & 255, (g >> 8) & 255, (g >> 16) & 255) / 255.f - .5f) * .55f); float z = dot(d, n), q = R * R - z * z; if (q <= 0) continue; d = d - n * z; q = sqrt(dot(d, d) / q); if (q >= 1) continue;
    float a = smoothstep(1.f, .88f, q); if (a > m) m = a, *dn = d * (1 / R) * (1.15f * q);
  }
  return m;
}
// water on skin or paint: w = amount of the film from the sweat model. Beads first, then a closed film with trickles running down
inline void water(Surf *s, float3 r, float w, float t, float scale) {
  if (w < .03f || t > 14) return; float near = 1 - smoothstep(2.2f, 6.f, t), film = smoothstep(.25f, 1.f, w); float3 dn = F3(0), d2 = F3(0); float a = 0, b = 0, v = 0;
  if (near > 0) {
    a = beads(r, s->ng, .0021f * scale, clamp(w * 1.1f, 0.f, .62f), &dn); b = beads(r + 3.3f, s->ng, .0056f * scale, clamp((w - .22f) * .60f, 0.f, .34f), &d2); if (b > a) a = b, dn = d2;
    if (w > .45f) { float3 q = F3(r.x * 46, r.y * 7.5f, r.z * 46); q.x += .35f * noise3(F3(r.x * 9, r.y * 150, r.z * 9)); float k = noise3(q) - .5f, e = .030f * smoothstep(.45f, 1.1f, w); v = smoothstep(e, e * .35f, fabs(k)); if (v > a) { float gx = noise3(q + F3(.12f, 0, 0)) - .5f - k, gz = noise3(q + F3(0, 0, .12f)) - .5f - k; float3 g = F3(gx, 0, gz); g = g - s->ng * dot(g, s->ng); a = v; dn = g * (k > 0 ? 1.f : -1.f) * (7.f * fabs(k) / (e * .12f + 1e-4f) * .02f + 3.f); } }
    a *= near;
  }
  s->cn = normalize(s->n + dn * a); s->coat = clamp(max(a, film * .42f), 0.f, 1.f); s->crough = mix(.31f, .055f, a); s->col *= 1 - .10f * film - .06f * a;
}

// state of a surface outdoors: water stands in the hollows (lvl: height of the spot, C->wet.y: level of the water), damp paint darkens, snow and dust lie on what
// faces up. C->wet: damp, level, time, mm of snow. C->sky0: rain mm/h, wind, its direction. C->sky1: dust, snowfall, ice
inline float2 rings(float x, float z, float t, float rain) {      // circles that rain drops draw on standing water
  float2 g = F2(0, 0); if (rain <= 0) return g; const float c = .09f; const float rate = min(rain / 9.f, 3.f);
  for (int l = 0; l < 2; l++) { float X = x / c + l * 17.3f, Z = z / c + l * 9.1f; int a = (int)floor(X - .5f), b = (int)floor(Z - .5f); for (int k = 0; k < 4; k++) { int i = a + (k & 1), j = b + (k >> 1); float ph = (hash(i * 73856093 ^ j * 19349663 ^ l * 971) & 0xffff) / 65536.f, T = t * rate * 1.3f + ph, n = floor(T); uint h = hash(i * 73856093 ^ j * 83492791 ^ (int)n * 19349663 ^ l); float u = (T - n) / (rate * 1.3f); if (u > .45f) continue; float dx = (X - i - .5f - ((h & 255) / 255.f - .5f) * .5f) * c, dz = (Z - j - .5f - (((h >> 8) & 255) / 255.f - .5f) * .5f) * c, r = sqrt(dx * dx + dz * dz) + 1e-5f, w = r - u * .23f; if (fabs(w) > .014f) continue; float s = sin(w * 450.f) * exp(-w * w * 20000.f) * (1 - u / .45f) * .30f; g += F2(dx, dz) * (s / r); } }
  return g;
}
// the year of a leaf: 0 bud green, 1 deep green, 2 autumn colours, 3 fallen. c: its autumn colour, u: 0..1, every leaf has its own pace. false: not on the tree
inline bool foliage(float year, float u, float3 *c) {
  if (year < 0) return true; float y = year + (u - .5f) * .7f; if (y > 3) y = year > 3.2f ? year : 2.99f; const float k = (c->x + c->y) / .75f; float3 bud = F3(.17f, .29f, .045f) * k, deep = F3(.055f, .125f, .026f) * k, a = *c;
  *c = y < 1 ? mix(bud, deep, max(y, 0.f)) : y < 2 ? mix(deep, a, smoothstep(1.35f, 1.95f, y)) : y > 3.5f ? bud : a * .85f; return !(y > 2.45f && y < 3.75f - .44f * u);
}
inline void weather(const Cam *C, Surf *s, float court) {
  const float wet = C->wet.x, up = clamp(s->ng.y, 0.f, 1.f), lvl = s->lvl, flat = smoothstep(.90f, .99f, up);
  const float film = smoothstep(C->wet.y, C->wet.y - .035f, lvl) * wet * flat, damp = wet * (.55f + .45f * smoothstep(C->wet.y + .17f, C->wet.y - .03f, lvl)) * (.45f + .55f * up);
  if (court > 0 && lvl > .985f) { s->col *= 1 - .3f * wet; court = 0; s->coat = 0; s->rough = 1; } else {      // soil and grass drink the water
  const bool porous = court > 0 || s->type == T_CONC || s->type == T_DIFF || s->type == T_CLOTH || s->type == T_SCREEN; s->col *= 1 - (porous ? .42f : .10f) * max(film, damp * .8f);
  if (court > 0) { s->coat = max(max(film, damp), .46f); s->crough = mix(mix(.40f, .30f, damp), .012f, film); } else if (wet > 0) { float k = max(film, damp * (porous ? .45f : .85f)); s->coat = max(s->coat, k); s->crough = mix(mix(.30f, .12f, damp), .03f, film); }
  if (film > 0) { const float far_ = length(s->p - C->eye0.xyz), foot = far_ * 2 * C->eye0.w / max(C->dim.y, 1.f) * far_ / max(C->eye0.y - s->p.y, .1f * far_), see = 1 - smoothstep(.0015f, .0065f, foot); float2 g = rings(s->p.x, s->p.z, C->wet.z, C->sky0.x) * see; if (court > 0) s->crough = max(s->crough, film * .19f * (1 - see) * min(1.f, sqrt(C->sky0.x * .08f)));      // rings too small to see from here make the mirror dull
    const float w = .0030f + .0022f * C->sky0.y; g += F2(noise3(F3(s->p.x * 9 - C->wet.z * C->sky0.z, C->wet.z * 1.5f, s->p.z * 9 - C->wet.z * C->sky0.w)) - .5f, noise3(F3(s->p.x * 9 + 40, C->wet.z * 1.5f, s->p.z * 9)) - .5f) * w; s->cn = normalize(s->cn + F3(-g.x, 0, -g.y) * film); }
  }
  if (C->sky1.x > 0) { float k = C->sky1.x * .50f * (1 - wet) * (.25f + .75f * up) * smoothstep(.75f, .25f, lvl + .25f * noise3(s->p * 3.f)); s->col = mix(s->col, F3(.44f, .32f, .19f), k); s->coat *= 1 - k; s->rough = mix(s->rough, .95f, k); }
  const float mm = C->wet.w * smoothstep(.25f, .80f, up); if (mm > .02f) { float n = fbm(F3(s->p.x * 1.4f, s->p.y, s->p.z * 1.4f), 4) * .8f + min(lvl, 1.f) * .4f, k = smoothstep(0.f, 1.f, mm / (.5f + 7.f * n * n)); s->col = mix(s->col, F3(.84f, .87f, .91f), k); s->coat *= 1 - k; s->rough = mix(s->rough, .95f, k); s->metal *= 1 - k; s->trans *= 1 - k; if (k > 0) { float b = noise3(s->p * 14.f); s->n = normalize(mix(s->n, normalize(F3(0, 1, 0) + (F3(noise3(s->p * 14.f + F3(.3f, 0, 0)), b, noise3(s->p * 14.f + F3(0, 0, .3f))) - b) * .9f), k)); } }
}

inline float ln(float x, float c, float hw, float s) { return smoothstep(hw + s, hw - s, fabs(x - c)); }
float court_lines(float x, float z, float s) {
  float ax = fabs(x), az = fabs(z), l = 0;
  if (az < 11.885f) { l = fmax(l, ln(ax, 5.46f, .025f, s)); l = fmax(l, ln(ax, 4.09f, .025f, s)); }
  if (ax < 5.485f) l = fmax(l, ln(az, 11.835f, .05f, s));
  if (ax < 4.115f) l = fmax(l, ln(az, 6.375f, .025f, s));
  if (az < 6.4f) l = fmax(l, ln(ax, 0, .025f, s));
  if (ax < .025f + s && az > 11.785f - s && az < 11.885f - .1f) l = fmax(l, 1.f);
  return l;
}

inline float puddle(float x, float z) { return fbm(F3(x * .42f + 11.3f, 4.2f, z * .42f + 3.1f), 4) + .05f * fbm(F3(x * 3.1f, 1, z * 3.1f), 3); }      // height of the slab, arbitrary units
// what play leaves on the paint: scuffs of rubber soles, felt marks of the ball. Most of them where the players stand. -> x: darkening by rubber, y: lightening by felt and wear
inline float2 traces(float x, float z, float dist) {
  float2 o = F2(0, 0); const float az = fabs(z); if (dist > 9 || fabs(x) > 9 || az > 17.5f) return o; const float see = 1 - smoothstep(4.f, 9.f, dist);      // from the stands they are only the worn paint, not dots
 
  for (int l = 0; l < 2; l++) { const float c = l ? .62f : .34f, X = x / c + l * 31.7f, Z = z / c + l * 17.9f; const int a = (int)floor(X - .5f), b = (int)floor(Z - .5f);
    for (int k = 0; k < 4; k++) { const int i = a + (k & 1), j = b + (k >> 1); const uint h = hash(i * 73856093 ^ j * 19349663 ^ (l * 977 + 5)), g = hash(h); const float busy = .10f + .62f * exp(-(az - 12.4f) * (az - 12.4f) * .55f) * exp(-x * x * .045f) + .16f * exp(-(az - 7.5f) * (az - 7.5f) * .12f); if ((h & 1023) > busy * 1023) continue;
      const float th = ((h >> 10) & 255) / 255.f * 6.2832f, dx = (X - i - .5f - (((h >> 18) & 63) / 63.f - .5f) * .5f) * c, dz = (Z - j - .5f - ((h >> 24) / 255.f - .5f) * .5f) * c; const bool felt = (g & 7) < 3; const float L = felt ? .034f + .03f * ((g >> 3) & 63) / 63.f : .05f + .13f * ((g >> 3) & 63) / 63.f, w = felt ? .024f : .008f + .016f * ((g >> 9) & 63) / 63.f;
      const float u = (dx * cos(th) + dz * sin(th)) / L, bow = u * u * L * .25f * (((g >> 15) & 63) / 63.f - .5f), v = (dz * cos(th) - dx * sin(th) + bow) / w, q = u * u + v * v; if (q > 1) continue;
      const float grit = .45f + .75f * noise3(F3(x * 150.f, 4, z * 150.f)), m = (1 - q) * (1 - q) * grit * see * (.4f + .6f * ((g >> 21) & 63) / 63.f); if (felt) o.y = max(o.y, m); else o.x = max(o.x, m * (.55f + .45f * cos(v * 6.f))); } }
  return o;
}
void ground(float3 p, const Cam *C, const float *W, int wn, Surf *s, float dist) {
  float x = p.x, z = p.z;
  float sm = .003f + dist * .0006f;
  float in = (1 - smoothstep(5.485f - sm, 5.485f + sm, fabs(x))) * (1 - smoothstep(11.885f - sm, 11.885f + sm, fabs(z)));
  float3 blue = F3(.048f, .128f, .290f), out = F3(.040f, .108f, .092f);
  float g = fbm(F3(x * 1.7f, 0, z * 1.7f), 4);
  const float fa = 1 - smoothstep(1.0f, 3.2f, dist), fb = 1 - smoothstep(2.5f, 8.f, dist), fc = 1 - smoothstep(9.f, 30.f, dist);     // a grain smaller than a pixel is seen as its mean, not as a dot
  float gr = .5f + (fa > 0 ? (noise3(F3(x * 420, 0, z * 420)) - .5f) * .5f * fa : 0.f) + (fb > 0 ? (noise3(F3(x * 170, 3, z * 170)) - .5f) * .5f * fb : 0.f) + (fc > 0 ? (noise3(F3(x * 38, 6, z * 38)) - .5f) * .16f * fc : 0.f);      // sand in the acrylic paint, streaks of the squeegee
  float3 c = mix(out, blue, in) * (.82f + .36f * g) * (.80f + .40f * gr);
  float l = court_lines(x, z, sm);
  float wear = smoothstep(.25f, .45f, fbm(F3(x * 5.f, 9, z * 5.f), 4));
  c = mix(c, F3(.74f, .75f, .74f) * (.86f + .28f * gr), l * (.75f + .25f * wear));
  if (fabs(x) < 9.4f && fabs(z) < 18.2f) {
    const float2 tr = traces(x, z, dist); const float base = exp(-(fabs(z) - 12.3f) * (fabs(z) - 12.3f) * .9f) * exp(-x * x * .05f), sq = fbm(F3(x * .35f, 12, z * 2.6f), 4) - .47f;
    c *= 1 + .30f * sq; c = mix(c, c * 1.18f + F3(.012f), base * smoothstep(.36f, .62f, fbm(F3(x * 2.2f, 13, z * 2.2f), 4)) * .7f);          // the squeegee's lanes; paint worn pale behind the baseline
    c *= 1 - .52f * tr.x; c = mix(c, F3(.34f, .40f, .20f), .30f * tr.y);
    const float cr = fabs(fabs(x) - 6.9f - .02f * noise3(F3(1, 2, z * .7f))), jt = min(cr, fabs(fabs(z) - .0f) + 9.f * step(fabs(x), 5.6f)); if (dist < 30) c *= 1 - .45f * smoothstep(.0035f + dist * .0006f, .0010f, jt) * (1 - smoothstep(12.f, 30.f, dist)); }                     // construction joint of the slab
  float ed = max(fabs(x) - 9.4f, fabs(z) - 18.2f);
  if (ed > 0) c = mix(c, F3(.035f, .037f, .04f) * (.6f + .8f * g), smoothstep(0, .02f, ed));
  const float gz = max(fabs(x) - 21.f, fabs(z) - 28.f) + 1.5f * g; if (gz > 0) c = mix(F3(.066f, .068f, .032f), F3(.036f, .056f, .019f), smoothstep(.15f, .75f, .6f * fbm(F3(x * .8f, 5, z * .8f), 3) + .5f * fbm(F3(x * .06f, 8, z * .06f), 3))) * mix(.6f + .8f * gr, 1.f, smoothstep(30.f, 60.f, dist));
  // water film: puddles where the slab is low, damp elsewhere
  float lvl = gz > 0 ? 1.f : min(puddle(x, z), .97f);
  float3 n = F3(0, 1, 0);
  float e = .0022f; float amp = .0007f * fa;
  float b0 = noise3(F3(x * 420, 0, z * 420)), bx = noise3(F3((x + e) * 420, 0, z * 420)), bz = noise3(F3(x * 420, 0, (z + e) * 420));
  s->n = normalize(F3((b0 - bx) * amp / e, 1, (b0 - bz) * amp / e));
  // coat (water) normal: capillary ripples from the wave simulation + faint wind ripple
  float2 gw = 0;
  if (C->wave.w > 0) {
    float fx = (x - C->wave.x) / C->wave.z * wn - .5f, fz = (z - C->wave.y) / C->wave.z * wn - .5f;
    int ix = (int)floor(fx), iz = (int)floor(fz);
    if (ix > 0 && iz > 0 && ix < wn - 2 && iz < wn - 2) {
      fx -= ix; fz -= iz; float k = wn / C->wave.z * C->wave.w;
#define HW(i,j) W[(iz + (j)) * wn + ix + (i)]
      float2 g00 = F2(HW(1,0) - HW(-1,0), HW(0,1) - HW(0,-1)), g10 = F2(HW(2,0) - HW(0,0), HW(1,1) - HW(1,-1));
      float2 g01 = F2(HW(1,1) - HW(-1,1), HW(0,2) - HW(0,0)), g11 = F2(HW(2,1) - HW(0,1), HW(1,2) - HW(1,0));
      gw = mix(mix(g00, g10, fx), mix(g01, g11, fx), fz) * .5f * k;
    }
  }
  s->col = c; s->type = T_GROUND; s->rough = .8f; s->f0 = .02f; s->lvl = lvl; const float pud = smoothstep(C->wet.y, C->wet.y - .035f, lvl) * C->wet.x; s->cn = normalize(mix(s->n, F3(-gw.x, 1, -gw.y), pud)); weather(C, s, 1.f);
}

float3 face_paint(float3 r, float3 c, float male, float *rough, float open);

// skin.py: photographs of skin (sRGB, 4th channel = relief) with all their smaller versions, and where on the body every element lies
struct Page { std::vector<std::vector<uint8_t>> mip; std::vector<int> n; std::vector<float> pos; int pn = 0; };
static Page PAGE[4]; static float LIN[256];
inline float4 page_at(const Page &P, int l, float u, float v) {
  const int n = P.n[l]; const uint8_t *q = P.mip[l].data(); const float x = u * n - .5f, y = v * n - .5f; const int i = clamp((int)floor(x), 0, n - 2), j = clamp((int)floor(y), 0, n - 2); const float a = clamp(x - i, 0.f, 1.f), b = clamp(y - j, 0.f, 1.f);
  const uint8_t *p0 = q + 4 * ((size_t)j * n + i), *p1 = p0 + 4 * n; float o[4]; for (int k = 0; k < 4; k++) { auto f = [&](int z) { return k < 3 ? LIN[z] : z / 255.f; }; o[k] = (f(p0[k]) * (1 - a) + f(p0[k + 4]) * a) * (1 - b) + (f(p1[k]) * (1 - a) + f(p1[k + 4]) * a) * b; }
  return F4(o[0], o[1], o[2], o[3]);
}
inline float3 page_pos(const Page &P, float u, float v) {
  const int n = P.pn; const float x = u * n - .5f, y = v * n - .5f; const int i = clamp((int)floor(x), 0, n - 2), j = clamp((int)floor(y), 0, n - 2); const float a = clamp(x - i, 0.f, 1.f), b = clamp(y - j, 0.f, 1.f); auto g = [&](int J, int I) { const float *p = &P.pos[3 * ((size_t)J * n + I)]; return F3(p[0], p[1], p[2]); };
  return (g(j, i) * (1 - a) + g(j, i + 1) * a) * (1 - b) + (g(j + 1, i) * (1 - a) + g(j + 1, i + 1) * a) * b;
}
// colour at r = (u, v, page); r becomes the place on the body in metres, the relief tilts the normal. pix: size of a picture element of the image there
inline float3 page_skin(Surf *s, float3 *r, float pix, float slope) {
  const float r0z = r->z; const int k = clamp((int)(r0z + .5f), 0, 3); const Page &P = PAGE[k]; if (P.n.empty()) { *r = F3(0, 1, 0); return F3(.5f, .3f, .2f); }
  const float z = k > 1 ? 2.f : 1.f, u = clamp(r->x * z, 0.f, 1.f), v = clamp(r->y * z, 0.f, 1.f), e = 1.f / P.pn; const float3 p = page_pos(P, u, v), du = (page_pos(P, u + e, v) - p) * (float)P.pn, dv = (page_pos(P, u, v + e) - p) * (float)P.pn; *r = p;
  const float lu = length(du), lv = length(dv), size = max(sqrtf(lu * lv), .05f), L = log2f(max(pix * P.n[0] / size, 1e-3f)); const int top = (int)P.n.size() - 1; const float f = clamp(L, 0.f, (float)top); const int l = min((int)f, top - 1); const float4 a = page_at(P, l, u, v), b = page_at(P, l + 1, u, v); const float w = f - l;
  if (slope > 0 && L < 2.5f && lu < 8 && lv < 8 && lu > .02f && lv > .02f) {
    const float h = 1.f / P.n[l], c = a.w; const float hu = page_at(P, l, u + h, v).w - c, hv = page_at(P, l, u, v + h).w - c; const float3 tu = du / lu, tv = dv / lv; float3 n0 = cross(tu, tv); const float q = length(n0); if (q > .1f) { n0 = n0 / q; float3 g = tu * (hu * P.n[l] / lu) + tv * (hv * P.n[l] / lv); n0 = n0 * (r0z - k > .1f ? 1.f : -1.f); g = g * (.00055f * slope * (1 - smoothstep(1.2f, 2.5f, L)));      // 0.55 mm between the darkest and the brightest
      const float3 ax = cross(n0, s->ng); const float cs = dot(n0, s->ng); g = g + cross(ax, g) + cross(ax, cross(ax, g)) / max(1 + cs, .05f); g -= s->ng * dot(g, s->ng); const float gl = length(g); if (gl > .6f) g = g * (.6f / gl); s->n = normalize(s->n - g); } }
  return F3(a.x + (b.x - a.x) * w, a.y + (b.y - a.y) * w, a.z + (b.z - a.z) * w);
}

// The smooth normal of a mesh turned to the side that is seen. Near an outline it can look away although the triangle itself faces the eye: it is then bent just into view (to flip it would light the edge from inside, a black rim)
inline float3 seen(const Geo &g, const Hit &h, float3 n, float3 d, float time) {
  const Tri8 &P = g.bvh.tri[h.at >> 3]; const int i = h.at & 7; float e[6]; for (int k = 0; k < 6; k++) e[k] = P.v[k + 3][i] + P.d[k + 3][i] * time;
  const float3 f = cross(F3(e[0], e[1], e[2]), F3(e[3], e[4], e[5])); if ((dot(f, d) > 0) == (dot(f, n) > 0)) n = -n;
  const float c = dot(n, d); return c > -.03f ? normalize(n - d * (c + .03f)) : n;
}

// Where the smooth surface lies that the flat triangle stands for (Hanika 2021). A shadow ray that starts there does not run into the next facet when the light only grazes the skin
inline float3 smooth_place(const Geo &g, const Hit &h, const float4 *VN, int4 ix, float3 p, float side, float time) {
  const Tri8 &P = g.bvh.tri[h.at >> 3]; const int i = h.at & 7; float e[9]; for (int k = 0; k < 9; k++) e[k] = P.v[k][i] + P.d[k][i] * time;
  const float3 a = F3(e[0], e[1], e[2]), v[3] = {a, a + F3(e[3], e[4], e[5]), a + F3(e[6], e[7], e[8])}; const float w[3] = {1 - h.u - h.v, h.u, h.v}; const int q[3] = {ix.x, ix.y, ix.z}; float3 o = p;
  for (int k = 0; k < 3; k++) { const float3 n = VN[q[k]].xyz * side; const float l = min(dot(p - v[k], n), 0.f) / max(dot(n, n), 1e-6f); o -= n * (w[k] * l); } return o;
}

void shade(const Scene &SC, float3 o, float3 d, Hit h, float time, Surf *s) {
  const Cam *C = SC.C; const Mat *M = SC.M;
  s->p = s->sp = o + d * h.t; s->fib = F3(0); s->lvl = 1; s->em = 0; s->metal = 0; s->trans = 0; s->coat = 0; s->crough = .2f;
  if (h.prim == -2) {
    s->ng = F3(0, 1, 0); ground(s->p, C, SC.W, SC.wn, s, h.t); return;
  }
  const int4 *I = SC.g[h.geo].I.data(); const float4 *VN = SC.g[h.geo].VN.data(), *VR = SC.g[h.geo].VR.data(); int4 ix = I[h.prim]; int mi = ix.w & 255; float3 r; float attr = 0, wet = 0;
  if (ix.z < 0) {                                       // capsule: ix.x, ix.y index VR entries holding the end points
    float4 a0 = VN[ix.x], b0 = VN[ix.y], a1 = VR[ix.x], b1 = VR[ix.y];    // VN = open position, VR = close position
    float3 a = mix(a0.xyz, a1.xyz, time), b = mix(b0.xyz, b1.xyz, time);
    float3 q = mix(a, b, h.u); s->n = s->ng = normalize(s->p - q);
    r = F3(h.u, a0.w, b0.w); if ((int)M[mi].col.w == T_HAIR) s->fib = normalize(b - a);
    if (mi == 7 || (ix.w & 256)) r = s->n;              // spheres keep their local frame in ball_rot (see ball())
  } else {
    float w = 1 - h.u - h.v;
    float3 n = VN[ix.x].xyz * w + VN[ix.y].xyz * h.u + VN[ix.z].xyz * h.v;
    r = VR[ix.x].xyz * w + VR[ix.y].xyz * h.u + VR[ix.z].xyz * h.v;
    s->n = normalize(n); if ((int)M[mi].col.w != T_GLASS) { const float3 n0 = s->n; s->n = seen(SC.g[h.geo], h, s->n, d, time); s->sp = smooth_place(SC.g[h.geo], h, VN, ix, s->p, dot(n0, s->n) < 0 ? -1.f : 1.f, time); } s->ng = s->n; attr = VR[ix.x].w * w + VR[ix.y].w * h.u + VR[ix.z].w * h.v; wet = VN[ix.x].w * w + VN[ix.y].w * h.u + VN[ix.z].w * h.v;
  }
  s->r = ix.z < 0 ? F3(0) : r;
  Mat m = M[mi]; int ty = (int)m.col.w;
  s->type = ty; s->col = m.col.xyz; s->rough = m.p.x; s->f0 = m.p.y; s->metal = ty == T_METAL ? 1 : 0; s->trans = m.p.z; s->cn = s->n;
  if (ty == T_GLASS) return;
  const float pix = h.t * 2 * SC.C->eye0.w / max(SC.C->dim.y, 1.f), g1 = 1 - smoothstep(.22f, .60f, pix * 1150.f), g2 = 1 - smoothstep(.22f, .60f, pix * 1700.f), g3 = 1 - smoothstep(.22f, .60f, pix * 210.f);      // a pattern finer than the picture can show is seen as its mean, not as specks or rings
  if (ix.z < 0 && dot(s->n, d) > 0) { s->n = -s->n; s->ng = s->n; } s->cn = s->n;
  if (ty == T_CLOTH) {
    const float ht = pix / .00088f, near = (1 - smoothstep(1.3f, 4.5f, ht)) * g1; wet = clamp(wet, 0.f, 1.f);
    float ua = fabs(s->ng.x) > fabs(s->ng.z) ? r.z : r.x, cu = ua * 1050.f, cf = cu - floor(cu) - .5f, cv = r.y * 1250.f + fabs(cf) * 1.3f; cv = cv - floor(cv) - .5f;        // jersey: columns of V stitches
    float wv = (1 - 2.4f * fabs(cv)) * (1 - 1.5f * fabs(fabs(cf) - .25f) * 2);
    s->col *= 1 + (.34f * wv - .10f) * near * (1 - .5f * wet);
    float wr = fbm(F3(r.x * 24.f, r.y * 13.f, r.z * 24.f), 3);     // fine creases below the resolution of the cloth mesh
    float3 q2 = F3(r.x * 24.f, r.y * 13.f, r.z * 24.f);
    float3 g = F3(0); if (h.t < 22) g = (F3(fbm(q2 + F3(.35f, 0, 0), 3), fbm(q2 + F3(0, .35f, 0), 3), fbm(q2 + F3(0, 0, .35f), 3)) - wr) * (1 - smoothstep(16.f, 22.f, h.t));
    float3 tu = fabs(s->ng.x) > fabs(s->ng.z) ? F3(0, 0, 1) : F3(1, 0, 0); s->n = normalize(s->n + g * mix(.10f, .06f, wet) - near * (1 - .4f * wet) * (tu * (.55f * (cf > 0 ? cf - .25f : cf + .25f)) + F3(0, .50f * cv, 0)));
    if (wet > .01f) {                                                    // soaked fibres: light no longer leaves through air gaps, a film closes the weave
      float ed = clamp(wet * 1.5f - .30f + .9f * (fbm(r * 26.f, 3) - .45f), 0.f, 1.f); s->col *= F3(1) - .56f * ed * (F3(1) - s->col); s->rough = mix(s->rough, .62f, ed); s->coat = .16f * ed; s->crough = .46f; s->cn = s->n;
    }
    int k2 = (int)(m.p.y * 10 + .5f); s->f0 = .04f; const float fine = 1 - smoothstep(5.f, 11.f, h.t);          // seams thinner than a pixel fade out
    if (k2 > 0) {
      float hem = attr; const bool collar = hem > .9f; if (collar) hem -= 1; float3 base = s->col;
      auto band = [&](float v, float c, float hw) { const float w = max(pix * .75f, .0003f); return clamp((hw + w - fabs(v - c)) / (2 * w), 0.f, min(1.f, hw / w)); };      // share of the pixel that a sewn-on stripe covers
      if (k2 == 1) {                                                       // polo shirt: navy tipping at sleeves and collar, placket with two buttons, side and shoulder seams
        const float3 navy = F3(.016f, .026f, .062f); const bool body_ = fabs(r.x) < .19f, low = r.y < 1.05f;
        if (!low && (!body_ || collar)) base = mix(base, navy, min(1.f, band(hem, .0155f, .0020f) + band(hem, .0215f, .0010f)));
        if (!collar && r.z > .03f && r.y > 1.325f && r.y < 1.52f) { float e = min(fabs(fabs(r.x) - .0145f), fabs(r.y - 1.332f) + step(.0145f, fabs(r.x))); base *= 1 - .38f * fine * smoothstep(.0011f, .0004f, e); float by = r.y - 1.365f; by -= .055f * floor(by / .055f + .5f); if (r.y < 1.47f && r.x * r.x + by * by < 3.0e-5f) base = F3(.62f, .62f, .60f) * (.75f + .25f * smoothstep(1.2e-5f, .4e-5f, r.x * r.x + by * by)); }
        if (body_ && fabs(r.z + .004f) < .0010f && r.y < 1.24f) base *= 1 - .30f * fine;
      }
      if (k2 == 2) { if (r.y < .93f && fabs(r.x) > .10f) base = mix(base, F3(.70f, .71f, .73f), band(r.z, -.004f, .0050f)); }
      if (k2 == 3) { if (r.y > 1.0f) base = mix(base, F3(.74f, .75f, .77f), band(hem, .010f, .0016f)); }
      if (k2 == 4) {
        float az = fabs(r.x);
        float seam = min(fabs(r.z - .012f) + (az < .10f) * 1.f, (r.z > 0 ? fabs(r.x) : 1.f));               // side seam, fly
        float pk = r.z > .02f ? fabs((r.y - .865f) + (az - .095f) * 1.35f) + (az < .070f) * 1.f + (r.y < .80f) * 1.f : 1.f;     // slant pockets
        base *= 1 - .38f * smoothstep(.0022f, .0006f, min(seam, pk));
        if (fabs(hem - .027f) < .0012f && r.y < .80f) base *= .60f;                                          // turned-up cuff
        if (fabs(hem - .034f) < .0010f && r.y > .85f) base *= .60f;                                          // waistband
      }
      float st = min(fabs(hem - .0085f), fabs(hem - .0115f));                                                 // twin-needle hem
      if (k2 != 1 || hem > .0105f) base *= 1 - .30f * smoothstep(.0009f, .0003f, st) * near * (.6f + .4f * sin((r.x + r.y + r.z) * 2400.f));
      base *= .72f + .28f * smoothstep(0.f, .0030f, hem);
      s->col = base; 
    }
  } else if (ty == T_SKIN) {
    const float near = 1 - smoothstep(1.2f, 5.f, pix / .00088f); s->col = page_skin(s, &r, pix, near); s->r = r; const float f = fbm(r * 34.f, 4);
    float blush = min(attr, 1.f);
    if (attr > 1.6f) { s->col = s->col * F3(1.10f, 1.05f, 1.08f) + F3(.05f, .035f, .035f); s->rough = .22f; }            // nails
    else {
      s->col *= mix(F3(1), F3(1.01f, .90f, .89f), blush);
      s->rough += .10f * (f - .5f);
      float3 q = r * 1100.f; if (near * g1 > 0) { float b = noise3(q);
      s->n = normalize(s->n + .11f * near * g1 * (F3(noise3(q + F3(1, 0, 0)), noise3(q + F3(0, 1, 0)), noise3(q + F3(0, 0, 1))) - b)); }
    }
    if (mi == 0 && near > 0 && r.y < 1.6f && fabs(r.x) > .30f) {                 // veins over the forearm and the biceps
      float3 q = F3(r.x * 17 + r.y * 6, r.y * 11 - r.x * 9, r.z * 26); float k = noise3(q) - .5f, e = .045f, v = smoothstep(e, 0.f, fabs(k)) * smoothstep(.30f, .36f, fabs(r.x)); float3 g = F3(noise3(q + F3(.15f, 0, 0)) - .5f - k, noise3(q + F3(0, .15f, 0)) - .5f - k, noise3(q + F3(0, 0, .15f)) - .5f - k); g -= s->ng * dot(g, s->ng);
      s->n = normalize(s->n + g * (k > 0 ? 1.f : -1.f) * (v * near * 2.2f)); s->col *= mix(F3(1), F3(.90f, .95f, .97f), v * .8f); }
    if (attr < 1.6f && !(m.p.w > 0 && r.y < m.p.w)) water(s, r, wet, h.t, 1.f);
    if (m.p.w > 0 && r.y < m.p.w) {                                      // ribbed socks
      float a = atan2(r.x - sign(r.x) * .118f, r.z); s->col = F3(.76f, .77f, .79f) * (.86f + .14f * sin(a * 64)); s->type = T_CLOTH; s->rough = .9f; s->trans = .06f;
      if (m.p.w - r.y < .014f) s->col *= .93f;
    }
  } else if (ty == T_FACE) {
    const float3 spot = r; const bool inside = spot.y > .44f && spot.x < .14f; float near = 1 - smoothstep(1.0f, 4.f, pix / .00088f); s->type = T_SKIN; s->col = page_skin(s, &r, pix, inside ? 0.f : near); s->r = r;
    if (inside) { const bool tooth = spot.x < .035f; s->type = tooth ? T_PLASTIC : T_SKIN; s->rough = tooth ? .16f : .30f; s->f0 = .045f; r = F3(0, -.06f, .05f); wet = 0; s->col *= clamp(.25f + attr * 1.5f, .25f, 1.f); }
    else { const float3 c = s->col; const float lip = smoothstep(2.3f, 3.1f, c.x / max(c.y, .01f)) * smoothstep(.030f, .022f, fabs(r.x)) * smoothstep(.020f, .012f, fabs(r.y + .064f)), oil = exp(-(r.x * r.x) / 2.6e-4f) * smoothstep(-.06f, -.03f, r.y); s->rough = mix(mix(.50f, .40f, oil), .30f, lip); s->f0 = .028f; }
    if (near > 0 && !inside) {                                                      // pores, fine crossing lines, soft unevenness
      float3 q = r * 1700.f, d1 = F3(0); float b = noise3(q), T = fbm(r * 40.f, 2); float po = beads(r, s->ng, .00125f, .75f, &d1); s->n = normalize(s->n - d1 * (.30f * po * near * g2 * smoothstep(.30f, .55f, T)) + .20f * near * g2 * (F3(noise3(q + F3(1, 0, 0)), noise3(q + F3(0, 1, 0)), noise3(q + F3(0, 0, 1))) - b));
      float3 z = r * 210.f; float c = noise3(z); s->n = normalize(s->n + .10f * near * g3 * (F3(noise3(z + F3(.5f, 0, 0)), noise3(z + F3(0, .5f, 0)), noise3(z + F3(0, 0, .5f))) - c)); s->col *= 1 - .10f * po * near * g2; }
    water(s, r, wet, h.t, .8f);
  } else if (ty == T_EYE) {                                              // r: eyeball frame, +z = gaze
    float a = .0119f * length(normalize(r).xy), an = atan2(r.y, r.x); s->type = T_PLASTIC;
    float3 w = F3(.50f, .465f, .44f) * (1 - .38f * smoothstep(.006f, .0115f, a));
    float vein = smoothstep(.62f, .70f, fbm(F3(r.x * 700.f, r.y * 1500.f, 1), 3)) * smoothstep(.006f, .010f, a); w = mix(w, F3(.50f, .20f, .17f), vein * .35f);
    float fib = noise3(F3(an * 14.f, a * 500.f, 2)) * .7f + noise3(F3(an * 31.f, 3, 5)) * .5f;
    float3 ir = m.col.xyz * (.45f + 1.0f * fib) * (1 + .9f * smoothstep(.0048f, .0027f, a)); ir *= 1 - .80f * smoothstep(.0050f, .0063f, a);
    s->col = r.z > 0 ? mix(ir, w, smoothstep(.0061f, .0067f, a)) : w; if (r.z > 0) s->col *= smoothstep(.0021f, .0026f, a);
  } else if (ty == T_SHOE) {                                             // attr: 0 shoe, 2 laces, 3 lining. The parts are told apart by where a point lies, with the lines of anatomy.shoe_parts
    s->type = T_PLASTIC; const bool dark = m.p.w < 1.5f; const float near = (1 - smoothstep(1.6f, 6.f, h.t)) * g1; const float3 red = F3(.60f, .050f, .032f), white = F3(.74f, .74f, .72f);
    const float X = r.x - .003f, ax = fabs(X), lift = .0135f * pow(clamp((r.z - .125f) / .075f, 0.f, 1.f), 2.f) + .0050f * pow(clamp((-r.z - .050f) / .030f, 0.f, 1.f), 2.f), yy = r.y - lift, top = .0275f + .0045f * smoothstep(0.f, -.06f, r.z) + .0050f * smoothstep(.150f, .185f, r.z);
    if (attr > 2.5f) { s->col = dark ? F3(.30f, .035f, .028f) : F3(.50f, .51f, .53f); s->rough = .95f; s->type = T_CLOTH; }
    else if (attr > 1.f) { float br = sin((r.x + r.z * .6f) * 5200.f) * sin((r.x - r.z * .6f + r.y) * 5200.f); s->col = (dark ? F3(.70f, .70f, .69f) : F3(.80f, .81f, .82f)) * (1 - .22f * near * (br > 0)); s->rough = .85f; s->type = T_CLOTH; }      // flat braid
    else if (r.y < top - .0012f) {                                         // cup sole: foam wall, rubber outsole
      s->rough = .55f; s->col = dark ? white : F3(.72f, .73f, .72f); float gr = noise3(r * 900.f); s->col *= .95f + .08f * gr;
      if (yy > .0165f && yy < .0205f && (r.z < .045f || r.z > .150f)) s->col = dark ? red : F3(.10f, .13f, .22f);
      if (yy < .0055f) { s->col = dark ? F3(.50f, .042f, .028f) : F3(.40f, .27f, .17f); s->rough = .7f; }
      s->col *= 1 - .40f * smoothstep(.45f, .75f, fbm(r * 55.f, 3)) * smoothstep(.022f, .004f, yy);          // dust of the court
    } else {
      const float toe = r.z - .1545f + 7.f * (r.x - .005f) * (r.x - .005f), heel = min(-.034f - r.z + .55f * (r.y - .035f), .0790f - r.y), S = r.z + .80f * r.y; float q = (S - .0060f) / .0185f + .5f; q = q - floor(q) - .5f;
      const float bar = min(min(.0036f - fabs(q) * .0185f, min(S - .0415f, .1360f - S)), min(ax - .0230f, .0800f - r.y)), eye = min(.0052f - fabs(ax - .0195f), min(r.z - .0330f, min(.0980f - r.z, r.y - .050f)));
      const float cap = max(toe, heel), ov = max(cap, max(bar, eye)); float ez = (r.z - .0385f) / .0112f + .5f; ez = (ez - floor(ez) - .5f) * .0112f; const float er = sqrt((ax - .0195f) * (ax - .0195f) + ez * ez);
      const bool collar = r.y > .0720f && r.z < .035f && ov < 0;
      if (ov > 0) {                                                        // overlays: smooth welded film, rubber at the toe
        s->col = dark ? F3(.030f, .030f, .034f) : F3(.66f, .67f, .70f); s->rough = toe > 0 ? .48f : .30f; if (dark && bar > 0 && cap < 0 && eye < 0) s->col = red;
        const float st = fabs(ov - .0013f), dash = sin((r.x + r.y + r.z * 1.3f) * 2400.f); if (cap > 0 || eye > 0) s->col = mix(s->col, dark ? F3(.22f, .22f, .22f) : F3(.45f, .46f, .50f), near * smoothstep(.00035f, .00015f, st) * (dash > -.3f));      // seam of single stitches
        if (eye > 0 && er < .0016f) s->col *= .15f;
      } else if (collar) { s->rough = .9f; s->type = T_CLOTH; float w = sin(r.y * 3600) * sin((r.x + r.z) * 3600); s->col = (dark ? F3(.034f, .034f, .037f) : F3(.60f, .61f, .64f)) * (1 + .18f * w * near); if (r.z < -.050f && r.y > .080f) s->col = dark ? red : F3(.10f, .13f, .22f); }
      else {                                                               // engineered mesh: rows of small holes, a second yarn shows through
        float a = (r.z + .35f * r.x) / .0026f, b = (ax + r.y) / .0030f + .5f * (float)((int)floor(a) & 1); a = a - floor(a) - .5f; b = b - floor(b) - .5f; const float hole = smoothstep(.34f, .22f, sqrt(a * a + b * b)) * near, yarn = sin(r.z * 9000) * sin((ax + r.y) * 9000);
        s->col = (dark ? F3(.040f, .040f, .044f) : F3(.72f, .73f, .75f)) * (1 + .15f * yarn * near * near); s->col = mix(s->col, dark ? F3(.010f, .009f, .009f) : F3(.42f, .43f, .46f), hole); s->rough = .78f; s->type = T_CLOTH;
        const float3 u = normalize(F3(0, .2f, 1)); s->n = normalize(s->n + (u * a + normalize(cross(s->ng, u)) * b) * (hole * 1.1f)); }
    }
  } else if (ty == T_HAIR) {
    float k = m.p.w > 0 ? noise3(F3(atan2(r.x, r.z) * 60.f, r.y * 14.f, 2)) : r.y;
    s->col *= .72f + .56f * k;
    if (m.p.w > 0) s->n = normalize(s->n + .5f * (k - .5f) * normalize(cross(s->n, F3(0, 1, 0)) + 1e-4f));
  } else if (ty == T_PLASTIC || ty == T_DIFF) {
    if (m.p.w > 0 && m.p.w < 1.5f) s->col *= .8f + .4f * fbm(r * 24.f, 3);
    if (m.p.w > 2.5f) { float a = atan2(fabs(r.x), r.y - .45f); if (r.y > .3f && ((a > .55f && a < 1.15f) || (a > 2.1f && a < 2.45f))) s->col = F3(.60f, .018f, .020f); if (r.y < .20f && r.y > .10f) s->col = F3(.60f, .018f, .020f); }
  } else if (ty == T_SEAT) {                            // moulded polypropylene, bleached by years of sun, still wet from the rain. r: seat frame, attr: which seat
    s->type = T_PLASTIC; float3 q = r + attr * 37.f; float f = fbm(q * 7.f, 3), up = max(s->ng.y, 0.f), fade = clamp(.25f + .5f * attr + .5f * (f - .5f), 0.f, 1.f); s->col = mix(s->col, s->col * 1.35f + .035f, fade * (.4f + .6f * up));
    s->col *= 1 - .45f * smoothstep(.10f, .0f, r.y) * smoothstep(.55f, .35f, noise3(q * 60.f)) * up; float sc = noise3(F3(q.x * 40, q.y * 300, q.z * 40)); s->col += .05f * smoothstep(.86f, .95f, sc); s->rough = .30f + .12f * f; s->f0 = .045f;
    if (h.t < 14) { float3 g = q * 1400.f; float b = noise3(g), k = 1 - smoothstep(3.f, 9.f, h.t); s->n = normalize(s->n + .10f * k * (F3(noise3(g + F3(1, 0, 0)), noise3(g + F3(0, 1, 0)), noise3(g + F3(0, 0, 1))) - b)); }
    s->lvl = 1 - fbm(q * 11.f, 2) - .12f; float pool = smoothstep(.46f, .58f, fbm(q * 11.f, 2)) * smoothstep(.55f, .85f, up) * C->wet.x; float3 dn = F3(0); float bd = h.t < 9 ? beads(q, s->ng, .011f, .55f * (.35f + up) * C->wet.x, &dn) * (1 - smoothstep(6.f, 9.f, h.t)) : 0;
    s->coat = max(pool, bd); s->crough = .05f; s->cn = normalize(mix(s->n, s->ng, pool) + dn * bd);
  } else if (ty == T_CONC) {                            // cast concrete: form joints, pores, water stains, wet treads
    float f = fbm(r * 1.3f, 4), g = fbm(r * 19.f, 3), up = max(s->ng.y, 0.f); float jt = fabs((r.z + r.x) / 2.4f - floor((r.z + r.x) / 2.4f + .5f)) * 2.4f; s->col *= .62f + .55f * f + .30f * g; s->col *= 1 - .5f * smoothstep(.012f, .004f, jt); s->col *= 1 - .35f * smoothstep(.55f, .75f, fbm(F3(r.x * 5, r.y * .7f, r.z * 5), 3)) * (1 - up);
    if (h.t < 18) s->col *= 1 - .4f * smoothstep(.80f, .90f, noise3(r * 130.f)); s->lvl = 1 - fbm(F3(r.x * .9f, r.y * 2, r.z * .9f) + 7.f, 3); s->cn = s->ng; s->type = T_CONC; if (attr > .5f) s->col = F3(.55f, .36f, .035f) * (.7f + .5f * g);
  } else if (ty == T_LEAF) {                            // thin leaf: half of the light that enters leaves on the far side. attr: hue
    s->type = T_PLASTIC; float3 a = F3(.62f, .16f, .030f), b = F3(.70f, .36f, .045f), c = F3(.50f, .055f, .028f); s->col = attr < .5f ? mix(c, a, attr * 2) : mix(a, b, attr * 2 - 1); s->col *= .75f + .5f * noise3(r * 9.f); s->trans = 1.15f; foliage(C->sky1.w, attr, &s->col); if (C->sky1.w >= 0 && s->p.y < .06f && fabs(C->sky1.w - 2.5f) > .7f) s->col = F3(.040f, .108f, .092f), s->trans = 0; s->rough = .42f; s->f0 = .035f;
  } else if (ty == T_SCREEN) {                          // woven wind screen laced to the fence, sagging between the ties
    s->type = T_CLOTH; float u = r.x + r.z, pn = u / 2.4f, pf = fabs(pn - floor(pn + .5f)) * 2.4f; float3 q = F3(r.x * 1.1f, r.y * .55f, r.z * 1.1f); float b = fbm(q, 4); float3 g = F3(fbm(q + F3(.06f, 0, .06f), 4) - b, fbm(q + F3(0, .06f, 0), 4) - b, 0) * 1.5f; float3 tu = fabs(s->ng.x) > .5f ? F3(0, 0, 1) : F3(1, 0, 0);
    s->n = normalize(s->n + tu * g.x + F3(0, g.y, 0)); float wv = h.t < 7 ? sin(u * 1900) * sin(r.y * 1900) * (1 - smoothstep(2.f, 7.f, h.t)) : 0; s->col *= (.80f + .42f * b) * (1 + .25f * wv); s->col *= 1 - .5f * smoothstep(.030f, .022f, pf) * step(.018f, pf); s->col *= 1 - .4f * smoothstep(.9f, .2f, r.y + .5f * b);
    if (r.y > 2.86f && r.y < 2.93f && m.p.w > .5f) s->col = F3(.62f, .63f, .62f); s->rough = .85f; s->f0 = .04f;
  } else if (ty == T_LED) {                             // floodlight panel: grid of LED lenses
    float2 g = r.xy * F2(12, 7); float2 f = fabs(g - floor(g) - .5f);
    float k = smoothstep(.40f, .30f, length(f)); s->em = m.col.xyz * k * m.p.x; s->type = T_EMIT; s->col = .02f;
  }
  if (ty == T_EMIT) s->em = m.col.xyz * m.p.x;
  else if (h.geo == 0 && ty != T_GLASS) { if (s->lvl == 1 && s->ng.y > .5f) s->lvl = fbm(s->p * 1.7f, 2); weather(C, s, 0.f); }
}
float3 face_paint(float3 r, float3 c, float male, float *rough, float open) {       // r: head-local coordinates (m), +z = nose
  float ax = fabs(r.x); float f = fbm(r * 55.f, 4), f2 = fbm(r * 14.f + 5.f, 3);
  c *= F3(.90f + .20f * f, .84f + .26f * f, .82f + .28f * f) * (.92f + .16f * f2);
#define SPOT(X, Y, sx, sy) exp(-.5f * (((ax - (X)) / (sx)) * ((ax - (X)) / (sx)) + ((r.y - (Y)) / (sy)) * ((r.y - (Y)) / (sy))))
  float fr = smoothstep(.02f, .06f, r.z);
  float red = fr * (.75f * SPOT(.043f, -.024f, .016f, .015f) + .85f * SPOT(0.f, -.030f, .011f, .012f) + .35f * SPOT(0.f, -.098f, .016f, .010f)) + .7f * smoothstep(.068f, .076f, ax) * step(fabs(r.y), .045f);
  c *= mix(F3(1), F3(1.03f, .74f, .72f), red * .75f);
  float eye = fr * SPOT(.0318f, .0085f, .0165f, .0105f); c *= mix(F3(1), F3(.86f, .74f, .72f), eye * .6f); c *= 1 - .16f * fr * SPOT(.030f, -.0060f, .012f, .0050f);          // thin lid skin, shade under the eyes
  float cap = smoothstep(.60f, .72f, fbm(r * F3(260.f, 200.f, 260.f), 3)); c *= mix(F3(1), F3(1.03f, .80f, .78f), cap * .5f * fr * (SPOT(.040f, -.022f, .020f, .016f) + SPOT(.012f, -.034f, .010f, .008f)));
  *rough -= .07f * fr * (SPOT(0.f, .055f, .035f, .020f) + SPOT(0.f, -.025f, .010f, .020f));                                     // shine: forehead, nose
  if (r.z > .055f) {                                                                                                            // lips
    float u = ax / .0255f, up = -.0530f - .0068f * u * u - .0016f * exp(-(ax / .0028f) * (ax / .0028f)), lo = -.0728f + .0110f * u * u;
    float k = smoothstep(-.0009f, .0009f, up - r.y) * smoothstep(-.0009f, .0009f, r.y - lo) * smoothstep(1.05f, .92f, u);
    float fine = noise3(F3(r.x * 900.f, r.y * 160.f, 3));
    c = mix(c, c * (male > .5f ? F3(.86f, .62f, .60f) : F3(.98f, .54f, .55f)) * (.88f + .24f * fine), k * (male > .5f ? .85f : .95f)); *rough = mix(*rough, .40f, k);
    float line = smoothstep(.0011f, .0003f, fabs(r.y + .0618f)) * smoothstep(.026f, .021f, ax); c *= 1 - .55f * line;
    if (open > .03f) {                                                                                                          // between the parted lips: dark, the upper teeth catch some light
      const float my = -.0620f + .0014f * min(ax / .025f, 1.2f) * min(ax / .025f, 1.2f), e = r.y - my, in = smoothstep(.0013f, .0007f, fabs(e)) * smoothstep(.027f, .022f, ax) * smoothstep(.03f, .12f, open);
      const float tooth = smoothstep(.0001f, .0003f, e) * smoothstep(.021f, .016f, ax) * (1 - .35f * smoothstep(.0006f, .0002f, fabs(ax - .0085f * floor(ax / .0085f + .5f)))); c = mix(c, mix(F3(.035f, .010f, .010f), F3(.44f, .40f, .33f), tooth), in); *rough = mix(*rough, .25f, in); }
    c *= 1 - .75f * SPOT(.0063f, -.0400f, .0022f, .0022f) * step(r.y, -.034f);                                                   // nostrils
  }
  if (male > .5f) {                                                                                                             // shaved beard shadow
    float b = smoothstep(-.030f, -.052f, r.y + .35f * max(.045f - ax, 0.f) * step(ax, .045f) * 0.f) * smoothstep(-.125f, -.100f, r.y) * smoothstep(-.012f, .012f, r.z);
    b = max(b, smoothstep(.0f, -.03f, r.y) * smoothstep(.050f, .060f, ax) * smoothstep(-.012f, .010f, r.z) * smoothstep(-.125f, -.100f, r.y));
    b *= 1 - .8f * SPOT(0.f, -.0625f, .020f, .007f); float dot_ = noise3(r * 1500.f);
    c *= mix(F3(1), F3(.70f, .72f, .76f) * (.80f + .40f * dot_), b * .45f); { float3 dd; c *= 1 - .42f * b * beads(r, normalize(r), .0011f, .8f, &dd) * step(.45f, dot_); }
  } else { float fre = noise3(r * 520.f); c *= 1 - .20f * fr * smoothstep(.80f, .90f, fre) * (SPOT(.030f, -.022f, .022f, .012f) + SPOT(0.f, -.015f, .012f, .012f)); }
  return c;
}

// tennis-ball felt: seam curve on the unit sphere, r = local direction
void ball(float3 r, Surf *s, float dist) {
  // seam: the classic "tennis ball curve"  -> distance approximated by an implicit function
  float A = .44f; float a = .75f, b = .25f;
  float f = r.x * r.x - r.y * r.y, g = r.z;             // saddle field: zero set of f*k - g is a smooth seam-like closed curve
  float q = fabs(f * 1.18f - g * (1.f + .0f * g)) ;
  float3 gr = F3(2 * r.x * 1.18f, -2 * r.y * 1.18f, -1); gr -= r * dot(gr, r);
  float dd = q / (length(gr) + .05f);
  float seam = smoothstep(.075f, .045f, dd);
  float fz = fbm(r * 26.f, 3), fine = noise3(r * 160.f);
  float3 felt = F3(.66f, .80f, .055f) * (.70f + .35f * fz + .25f * fine);
  s->col = mix(felt, F3(.80f, .82f, .74f), seam);
  s->rough = .95f; s->f0 = .02f; s->trans = 0;
  if (dist < 6) { float k = .5f * (1 - seam) + .1f; float3 e = F3(noise3(r * 90.f), noise3(r * 90.f + 31), noise3(r * 90.f + 77)) - .5f; s->n = normalize(s->n + e * k); }
}

// ------------------------------------------------------------------------------------------ BSDF
inline float fresnel(float c, float f0) { float m = 1 - c, m2 = m * m; return f0 + (1 - f0) * m2 * m2 * m; }
inline float ggxD(float nh, float a) { float a2 = a * a, q = nh * nh * (a2 - 1) + 1; return a2 / (PI * q * q); }
inline float smithV(float nl, float nv, float a) { float a2 = a * a; return .5f / (nl * sqrt(nv * nv * (1 - a2) + a2) + nv * sqrt(nl * nl * (1 - a2) + a2) + 1e-6f); }

// lobes: diffuse (col) + spec (n = cn, crough, f0)
struct Lobe { float3 n, sn; float3 dif, f0; float a, ps, wrap; };
Lobe lobe(const Surf *s, float3 wo) {
  Lobe L; L.n = s->n; L.sn = s->n; L.wrap = 0; float a = s->rough;
  float f0 = s->f0, sw = 1;
  if (s->type == T_GROUND) { L.sn = s->cn; a = s->crough; f0 = .021f; sw = s->coat; }
  else if (s->coat > 0) { L.sn = s->cn; a = mix(a, s->crough, s->coat); f0 = mix(f0, .024f, s->coat); }
  if (s->type == T_SKIN) { L.wrap = .28f; }
  if (s->type == T_BALL) { L.wrap = .25f; }
  L.a = max(a * a, .0004f); if (dot(s->fib, s->fib) > .5f) { L.f0 = 0; L.dif = s->col; L.ps = 0; L.wrap = .35f; return L; }
  float nv = fabs(dot(L.sn, wo));
  if (s->metal > .5f) { L.f0 = s->col; L.dif = 0; L.ps = 1; return L; }
  L.f0 = F3(f0 * sw); L.dif = s->col * (1 - fresnel(nv, f0) * sw * .9f);
  float F = fresnel(nv, f0) * sw, lum = dot(L.dif, F3(.3f, .6f, .1f));
  if (s->type == T_CLOTH) F *= .3f + .7f * s->coat;
  L.ps = clamp(F / (F + lum + 1e-4f), .08f, .92f); if (F < 1e-4f) L.ps = 0;
  return L;
}
float3 bsdf_eval(const Lobe *L, const Surf *s, float3 wo, float3 wi, float *pdf) {
  float nl = dot(L->n, wi), snl = dot(L->sn, wi), snv = max(dot(L->sn, wo), 1e-3f);
  float3 f = 0; *pdf = 0;
  if (dot(s->fib, s->fib) > .5f) {      // a hair is a clear, tinted fibre (Marschner et al. 2003): R off its scales, TRT once round inside in its own colour, TT straight through against the light
    const float so = clamp(dot(wo, s->fib), -1.f, 1.f), si = clamp(dot(wi, s->fib), -1.f, 1.f), co = sqrt(max(1 - so * so, 1e-4f)), ci = sqrt(max(1 - si * si, 1e-4f)); const float3 po = (wo - s->fib * so) / co, pi = (wi - s->fib * si) / ci;
    const float cp = clamp(dot(po, pi), -1.f, 1.f), th = .5f * (asin(so) + asin(si)), cd = max(cos(.5f * (asin(so) - asin(si))), .2f), F = .046f + .954f * pow(1 - cd * sqrt(.5f + .5f * cp), 5.f); auto M = [&](float a, float b) { float q = (th - a) / b; return .39894f / b * exp(-.5f * q * q); };
    const float half = sqrt(.5f + .5f * cp), back = acos(-cp); const float3 c = s->col, c1 = F3(sqrt(c.x), sqrt(c.y), sqrt(c.z)); const float k = ci / (cd * cd);
    f = c * max((nl + L->wrap) / ((1 + L->wrap) * (1 + L->wrap)), 0.f) * (.62f / PI) + (F3(F * .25f * half * M(-.05f, .11f)) + c * (.34f * half * half * M(.08f, .19f)) + c1 * (.16f * exp(-back * back * 3.f) * M(.03f, .13f))) * k;
    *pdf = max(nl, 0.f) / PI; return f;
  }
  if (L->ps < 1) {
    float w = L->wrap, k = max((nl + w) / ((1 + w) * (1 + w)), 0.f);
    float3 c = L->dif;
    if (w > 0) c *= mix(F3(1), F3(1.25f, .62f, .5f), s->type == T_SKIN ? smoothstep(.35f, -.25f, nl) : 0.f);
    f += c * k / PI;
    if (s->type == T_CLOTH || s->type == T_BALL) { float3 h = normalize(wo + wi); float sh = 1 - fabs(dot(wi, h)); sh = sh * sh * sh * (1 - s->coat); f += s->col * .5f * sh * max(nl, 0.f) + .02f * sh * max(nl, 0.f); }
    if (s->trans > 0 && nl < 0) f += s->col * s->trans * -nl / PI;
    *pdf += (1 - L->ps) * max(nl, 0.f) / PI;
    if (s->trans > 0 && nl < 0) *pdf += 0;
  }
  if (L->ps > 0 && snl > 0) {
    float3 h = normalize(wo + wi); float nh = max(dot(L->sn, h), 0.f), vh = max(dot(wo, h), 1e-4f);
    float m = 1 - vh, m2 = m * m, fc = m2 * m2 * m;
    float cap = clamp(L->f0.y * 50.f, 0.f, 1.f);
    float3 F = L->f0 + (cap - L->f0) * fc; F = fmax(F, L->f0);
    float D = ggxD(nh, L->a);
    f += F * D * smithV(snl, snv, L->a) * snl;
    *pdf += L->ps * D * nh / (4 * vh);
  }
  return f;                                             // already multiplied by the cosine
}
float3 bsdf_sample(const Lobe *L, float3 wo, Rng *r) {
  float u = rnd(r), a = rnd(r), b = rnd(r) * 2 * PI; float3 t, k;
  if (u < L->ps) {
    float c = sqrt((1 - a) / (1 + (L->a * L->a - 1) * a)), s = sqrt(max(0.f, 1 - c * c));
    basis(L->sn, &t, &k); float3 h = t * (s * cos(b)) + k * (s * sin(b)) + L->sn * c;
    return 2 * dot(wo, h) * h - wo;
  }
  float s = sqrt(a); basis(L->n, &t, &k);
  return t * (s * cos(b)) + k * (s * sin(b)) + L->n * sqrt(1 - a);
}
}
