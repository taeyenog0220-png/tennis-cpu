// Small vector library: float2/3/4 with swizzles, the usual shader functions, and a thread pool.
#pragma once
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <array>
#include <algorithm>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
namespace e {
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float3 __attribute__((ext_vector_type(3)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef int int4 __attribute__((ext_vector_type(4)));
typedef uint32_t uint;
constexpr float PI = 3.14159265f, INF = 1e20f;

inline float2 F2(float x, float y) { return float2{x, y}; }
inline float3 F3(float x) { return float3{x, x, x}; }
inline float3 F3(float x, float y, float z) { return float3{x, y, z}; }
inline float4 F4(float x) { return float4{x, x, x, x}; }
inline float4 F4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline float4 F4(float3 a, float w) { return float4{a.x, a.y, a.z, w}; }

inline float sqrt(float x) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))); }
inline float fabs(float x) { return __builtin_fabsf(x); }
inline float floor(float x) { return __builtin_floorf(x); }
inline float min(float a, float b) { return a < b ? a : b; }
inline float max(float a, float b) { return a > b ? a : b; }
inline float fmin(float a, float b) { return a < b ? a : b; }
inline float fmax(float a, float b) { return a > b ? a : b; }
inline float clamp(float x, float a, float b) { return min(max(x, a), b); }
inline float sign(float x) { return x > 0 ? 1.f : x < 0 ? -1.f : 0.f; }
inline float step(float a, float x) { return x < a ? 0.f : 1.f; }
inline float smoothstep(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0.f, 1.f); return t * t * (3 - 2 * t); }
inline float sin(float x) { return ::sinf(x); }
inline float cos(float x) { return ::cosf(x); }
inline float tan(float x) { return ::tanf(x); }
inline float atan(float x) { return ::atanf(x); }
inline float atan2(float y, float x) { return ::atan2f(y, x); }
inline float exp(float x) {                                   // 2^i * polynomial, relative error 2e-7
  x = clamp(x, -87.f, 87.f); float k = __builtin_floorf(x * 1.44269504f + .5f); x -= k * .693359375f; x += k * 2.12194440e-4f;
  float p = 1.9875691500e-4f; p = p * x + 1.3981999507e-3f; p = p * x + 8.3334519073e-3f; p = p * x + 4.1665795894e-2f; p = p * x + 1.6666665459e-1f; p = p * x + 5.0000001201e-1f;
  p = p * x * x + x + 1; int i = ((int)k + 127) << 23; float s; memcpy(&s, &i, 4); return p * s;
}
inline __m256 vexp(__m256 x) {
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(87.f)); __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), 8);
  x = _mm256_fnmadd_ps(k, _mm256_set1_ps(.693147182f), x); __m256 p = _mm256_set1_ps(8.3334519e-3f);
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(4.16657959e-2f)); p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.66666655e-1f)); p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(.5f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.f)); p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.f));
  return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
}
inline float pow(float a, float b) { return ::powf(a, b); }
inline float3 min(float3 a, float3 b) { return float4(_mm_min_ps((__m128)a.xyzz, (__m128)b.xyzz)).xyz; }
inline float3 max(float3 a, float3 b) { return float4(_mm_max_ps((__m128)a.xyzz, (__m128)b.xyzz)).xyz; }
inline float3 fmin(float3 a, float3 b) { return min(a, b); }
inline float3 fmax(float3 a, float3 b) { return max(a, b); }
inline float3 clamp(float3 x, float3 a, float3 b) { return min(max(x, a), b); }
inline float2 floor(float2 a) { return F2(floor(a.x), floor(a.y)); }
inline float2 fabs(float2 a) { return F2(fabs(a.x), fabs(a.y)); }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline float2 mix(float2 a, float2 b, float t) { return a + (b - a) * t; }
inline float3 mix(float3 a, float3 b, float t) { return a + (b - a) * t; }
inline float4 mix(float4 a, float4 b, float t) { return a + (b - a) * t; }
inline float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
inline float dot(float3 a, float3 b) { float3 c = a * b; return c.x + c.y + c.z; }
inline float3 cross(float3 a, float3 b) { return a.yzx * b.zxy - a.zxy * b.yzx; }
inline float length(float2 a) { return sqrt(dot(a, a)); }
inline float length(float3 a) { return sqrt(dot(a, a)); }
inline float3 normalize(float3 a) { return a * (1.f / sqrt(dot(a, a) + 1e-30f)); }
inline int as_int(float x) { int i; memcpy(&i, &x, 4); return i; }

// ------------------------------------------------------------------------------------------ threads
#ifdef _WIN32
extern "C" __declspec(dllimport) void *__stdcall GetCurrentThread(); extern "C" __declspec(dllimport) int __stdcall SetThreadPriority(void *, int);
inline void humble() { SetThreadPriority(GetCurrentThread(), -2); }      // work in the background gives way to the picture
#else
inline void humble() {}
#endif
struct Pool {
  std::vector<std::thread> th; std::mutex m, one; std::condition_variable go, fin;
  const std::function<void(int)> *fn = nullptr; std::atomic<int> next{0}; int n = 0, busy = 0; std::atomic<uint64_t> gen{0}; bool quit = false, open = false; int size;
  explicit Pool(int k, bool low = false) : size(k) { for (int i = 1; i < k; i++) th.emplace_back([this, low] { if (low) humble(); loop(); }); }
  ~Pool() { { std::lock_guard<std::mutex> l(m); quit = true; } go.notify_all(); for (auto &t : th) t.join(); }
  void work() { int i; while ((i = next.fetch_add(1)) < n) (*fn)(i); }
  void loop() {
    uint64_t seen = 0; _mm_setcsr(_mm_getcsr() | 0x8040);
    for (;;) {
      for (int i = 0; i < 1500 && gen.load(std::memory_order_relaxed) == seen; i++) _mm_pause();      // stay awake between the stages of one picture
      { std::unique_lock<std::mutex> l(m); go.wait(l, [&] { return quit || gen != seen; }); if (quit) return; seen = gen; if (!open) continue; busy++; }                  // woke up after the work was done: nothing to wait for
      work();
      { std::lock_guard<std::mutex> l(m); if (!--busy) fin.notify_one(); }
    }
  }
  void run(int count, const std::function<void(int)> &f) {
    if (count <= 0) return; std::lock_guard<std::mutex> only(one); _mm_setcsr(_mm_getcsr() | 0x8040);
    if (count == 1 || th.empty()) { for (int i = 0; i < count; i++) f(i); return; }
    { std::lock_guard<std::mutex> l(m); fn = &f; n = count; next = 0; open = true; gen++; } go.notify_all(); work();
    std::unique_lock<std::mutex> l(m); open = false; fin.wait(l, [&] { return !busy; });
  }
};
inline Pool *pool = nullptr; inline thread_local Pool *mine = nullptr;       // a background job may bring its own few threads
inline void par(int n, const std::function<void(int)> &f) { if (mine) { mine->run(n, f); return; } if (!pool) pool = new Pool(std::max(1u, std::thread::hardware_concurrency())); pool->run(n, f); }

// ------------------------------------------------------------------------------------------ random numbers
inline uint rotl(uint x, int k) { return (x << k) | (x >> (32 - k)); }
inline uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
inline uint rev(uint x) { x = __builtin_bswap32(x); x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu); x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u); return ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u); }
inline uint lk(uint x, uint s) { x += s; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u; return x; }      // Laine-Karras: Owen scrambling on reversed bits
// the first dimensions of a path use an Owen-scrambled (0,2)-sequence, padded pairwise; far less noise than plain random numbers
struct Rng { uint a, b; uint seed, idx; int dim; float keep; };
inline float raw(Rng *r) { uint s0 = r->a, s1 = r->b, res = s0 * 0x9E3779BBu; s1 ^= s0; r->a = rotl(s0, 26) ^ s1 ^ (s1 << 9); r->b = rotl(s1, 13); return (res >> 8) * (1.0f / 16777216.0f); }
inline uint sobol1(uint i) { uint r = 0; for (uint v = 1u << 31; i; i >>= 1, v ^= v >> 1) if (i & 1) r ^= v; return r; }
inline float rnd(Rng *r) {
  if (r->dim >= 28) return raw(r);
  int d = r->dim++; if (d & 1) return r->keep;
  uint s = hash(r->seed + d * 0x9e3779b9u), i = rev(lk(rev(r->idx), s));                  // shuffled index, then the two scrambled coordinates
  uint x = rev(lk(i, hash(s ^ 0x51633e2du))), y = rev(lk(rev(sobol1(i)), hash(s ^ 0x68bc21ebu)));
  r->keep = (y >> 8) * (1.0f / 16777216.0f); return (x >> 8) * (1.0f / 16777216.0f);
}
}
