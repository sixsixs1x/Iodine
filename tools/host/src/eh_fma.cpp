#include <atomic>
#include <cstdint>
#include <cstring>

extern "C" double __real_fma(double, double, double);

namespace {

typedef double f64x2 __attribute__((vector_size(16)));

__attribute__((target("relaxed-simd"))) inline double relaxed_fma(double a, double b, double c) {
  const f64x2 va = {a, a}, vb = {b, b}, vc = {c, c};
  return __builtin_wasm_relaxed_madd_f64x2(va, vb, vc)[0];
}

inline uint64_t bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, 8);
  return u;
}
inline double from_bits(uint64_t u) {
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

inline bool fast_result_ok(double r) noexcept {
  const uint64_t e = (bits(r) >> 52) & 0x7FFu;
  return e >= 3u && e != 0x7FFu;
}

std::atomic<int> g_mode{0};
std::atomic<int> g_forced{0};

bool self_test() noexcept {
  const double eps30 = from_bits(0x3E10000000000000ull);
  const double d[][3] = {
      {1.0 + eps30, 1.0 - eps30, -1.0},
      {from_bits(0x3FF0000000000001ull), from_bits(0x3FF0000000000001ull), -1.0},
      {0.1, 10.0, -1.0},
      {from_bits(0x7FEFFFFFFFFFFFFFull), 2.0, -from_bits(0x7FEFFFFFFFFFFFFFull)},
      {3.0, 1.0 / 3.0, -1.0},
      {1e308, 1e308, -from_bits(0x7FF0000000000000ull)},
  };
  for (const auto& v : d) {
    const double r = relaxed_fma(v[0], v[1], v[2]);
    const double e = __real_fma(v[0], v[1], v[2]);
    if (bits(r) != bits(e)) return false;
  }
  uint64_t s = 0x9E3779B97F4A7C15ull;
  auto next = [&s]() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  };
  for (int i = 0; i < 4096; ++i) {
    const double a = from_bits(next() & 0xBFFFFFFFFFFFFFFFull);
    const double b = from_bits(next() & 0xBFFFFFFFFFFFFFFFull);
    const double c = from_bits(next() & 0xBFFFFFFFFFFFFFFFull);
    const double r = relaxed_fma(a, b, c);
    if (fast_result_ok(r) && bits(r) != bits(__real_fma(a, b, c))) return false;
  }
  return true;
}

inline int mode() noexcept {
  int m = g_mode.load(std::memory_order_relaxed);
  if (m != 0) return m;
  const int forced = g_forced.load(std::memory_order_relaxed);
  m = forced ? forced : (self_test() ? 1 : 2);
  g_mode.store(m, std::memory_order_relaxed);
  return m;
}

}

extern "C" double __wrap_fma(double a, double b, double c) {
  if (a == 0.0 || b == 0.0) {
    const double r = a * b + c;
    if (r == r) return r;
    return __real_fma(a, b, c);
  }
  int m = g_mode.load(std::memory_order_relaxed);
  if (__builtin_expect(m == 0, 0)) m = mode();
  if (__builtin_expect(m == 1, 1)) {
    const double r = relaxed_fma(a, b, c);
    if (fast_result_ok(r)) return r;
  }
  return __real_fma(a, b, c);
}

extern "C" int eh_fma_mode() { return mode(); }
extern "C" void eh_fma_force_mode_for_test(int m) {
  g_forced.store((m == 1 || m == 2) ? m : 0, std::memory_order_relaxed);
  g_mode.store(0, std::memory_order_relaxed);
}
extern "C" double eh_fma_raw_relaxed_for_test(double a, double b, double c) { return relaxed_fma(a, b, c); }
