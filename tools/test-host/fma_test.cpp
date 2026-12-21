#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <emscripten/emscripten.h>

extern "C" double __real_fma(double, double, double);
extern "C" int eh_fma_mode();
extern "C" void eh_fma_force_mode_for_test(int m);
extern "C" double eh_fma_raw_relaxed_for_test(double a, double b, double c);

static volatile double g_sink;
extern "C" EMSCRIPTEN_KEEPALIVE __attribute__((noinline)) double eh_test_routed_fma(double a, double b, double c) { return std::fma(a, b, c); }
extern "C" EMSCRIPTEN_KEEPALIVE __attribute__((noinline)) float eh_test_routed_fmaf(float a, float b, float c) { return std::fma(a, b, c); }

static uint64_t s = 0x2545F4914F6CDD1Dull;
static uint64_t next() {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}
static uint64_t bits(double d) { uint64_t u; std::memcpy(&u, &d, 8); return u; }
static uint32_t bitsf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static double dbl(uint64_t u) { double d; std::memcpy(&d, &u, 8); return d; }
static float flt(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static double rnd_normal(int emin, int emax) {
  const int e = emin + static_cast<int>(next() % static_cast<uint64_t>(emax - emin + 1));
  return dbl((next() & 0x800FFFFFFFFFFFFFull) | (static_cast<uint64_t>(e + 1023) << 52));
}
static double ulp(double x) { return std::nextafter(std::fabs(x), INFINITY) - std::fabs(x); }

struct Sec { const char* name; uint64_t n = 0, routedMism = 0, rawMism = 0; };
static void check(Sec& sc, double a, double b, double c) {
  const double r = __real_fma(a, b, c);
  const double w = eh_test_routed_fma(a, b, c);
  const double x = eh_fma_raw_relaxed_for_test(a, b, c);
  ++sc.n;
  if (bits(w) != bits(r)) {
    if (++sc.routedMism <= 5) std::printf("MISMATCH %s %016llx %016llx %016llx -> %016llx vs libc %016llx\n", sc.name,
      (unsigned long long)bits(a), (unsigned long long)bits(b), (unsigned long long)bits(c), (unsigned long long)bits(w), (unsigned long long)bits(r));
  }
  if (bits(x) != bits(r) && !(x != x && r != r)) ++sc.rawMism;
}

static double pick(int cls) {
  static const uint64_t specials[] = {0, 0x8000000000000000ull, 0x7FF0000000000000ull, 0xFFF0000000000000ull,
                                      0x7FF8000000000000ull, 0x7FF4000000000001ull, 0x0000000000000001ull,
                                      0x000FFFFFFFFFFFFFull, 0x0010000000000000ull, 0x7FEFFFFFFFFFFFFFull,
                                      0x3FF0000000000000ull, 0xBFF0000000000000ull};
  switch (cls) {
    case 0: return dbl(next());
    case 1: return std::ldexp(static_cast<double>(static_cast<int64_t>(next() >> 11)) / 9007199254740992.0, static_cast<int>(next() % 40) - 20);
    default: return dbl(specials[next() % (sizeof(specials) / sizeof(specials[0]))]);
  }
}

int main() {
  const int mode = eh_fma_mode();
  Sec random{"random"}, ties{"ties"}, nearTie{"near-tie"}, tiny{"tiny"}, cancel{"cancel"}, zeros{"zero-product"};
  auto cls = [](int c) { return c < 4 ? 0 : (c < 9 ? 1 : 2); };
  for (int i = 0; i < 4000000; ++i) {
    check(random, pick(cls(static_cast<int>(next() % 10))), pick(cls(static_cast<int>(next() % 10))), pick(cls(static_cast<int>(next() % 10))));
  }
  for (int i = 0; i < 1000000; ++i) {
    const double p = rnd_normal(-900, 900);
    const int k = static_cast<int>(next() % 40) - 20;
    const double half = ulp(p) / 2 * ((next() & 1) ? 1 : -1) * ((next() & 2) ? 3 : 1);
    check(ties, std::ldexp(p, k), std::ldexp(1.0, -k), half);
  }
  for (int i = 0; i < 2000000; ++i) {
    const double a = rnd_normal(-300, 300), b = rnd_normal(-300, 300);
    const double p = a * b;
    const double off = ulp(p) * (static_cast<double>(static_cast<int64_t>(next() % 9) - 4) / 2.0);
    check(nearTie, a, b, -(p + off) + ((next() & 1) ? ulp(p) * 0.5 : 0.0));
  }
  for (int i = 0; i < 2000000; ++i) {
    const int ea = -520 - static_cast<int>(next() % 40), eb = -1022 - ea + static_cast<int>(next() % 60) - 50;
    const double a = rnd_normal(ea, ea), b = rnd_normal(eb < -1022 ? -1022 : eb, eb < -1022 ? -1022 : eb);
    const double c = (next() & 1) ? dbl(next() & 0x800FFFFFFFFFFFFFull) : rnd_normal(-1022, -1015);
    check(tiny, a, b, c);
  }
  for (int i = 0; i < 1500000; ++i) {
    const double a = pick(1), b = pick(1);
    check(cancel, a, b, dbl(bits(-(a * b)) ^ (next() & 3)));
  }
  for (int i = 0; i < 1000000; ++i) {
    const double z = (next() & 1) ? -0.0 : 0.0;
    const double o = pick(cls(static_cast<int>(next() % 10)));
    const double c = (i % 5 == 0) ? ((next() & 1) ? -0.0 : 0.0) : pick(cls(static_cast<int>(next() % 10)));
    if (next() & 1) check(zeros, z, o, c); else check(zeros, o, z, c);
  }
  static volatile uint32_t fIn[3] = {0x1a000001u, 0x19fffffeu, 0x007fffffu};
  const float fr = eh_test_routed_fmaf(flt(fIn[0]), flt(fIn[1]), flt(fIn[2]));
  const uint32_t fmafBits = bitsf(fr);
  const bool fmafLibc = fmafBits == 0x00800000u;

  static double A[4096], B[4096], C[4096];
  for (int i = 0; i < 4096; ++i) { A[i] = pick(1); B[i] = pick(1); C[i] = pick(1); }
  auto bench = [&](double (*f)(double, double, double)) {
    double acc = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 500; ++k)
      for (int i = 0; i < 4096; ++i) acc += f(A[i], B[i], C[i]);
    g_sink = acc;
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (500.0 * 4096.0);
  };
  const double nsRouted = bench(eh_test_routed_fma);
  const double nsLibc = bench(__real_fma);
  eh_fma_force_mode_for_test(2);
  const int forcedMode = eh_fma_mode();
  Sec forced{"forced-libc"};
  for (int i = 0; i < 200000; ++i) check(forced, pick(0), pick(0), pick(0));

  std::printf("{\"mode\":%d,\"fmafBits\":\"%08x\",\"fmafLibcRegression\":%s,\"forcedLibcMode\":%d,\"sections\":{", mode, fmafBits,
              fmafLibc ? "true" : "false", forcedMode);
  const Sec* all[] = {&random, &ties, &nearTie, &tiny, &cancel, &zeros, &forced};
  for (int i = 0; i < 7; ++i) {
    std::printf("%s\"%s\":{\"cases\":%llu,\"routedMismatches\":%llu,\"rawRelaxedMismatches\":%llu}", i ? "," : "", all[i]->name,
                (unsigned long long)all[i]->n, (unsigned long long)all[i]->routedMism, (unsigned long long)all[i]->rawMism);
  }
  std::printf("},\"nsPerCallRouted\":%.2f,\"nsPerCallLibc\":%.2f}\n", nsRouted, nsLibc);
  uint64_t bad = 0;
  for (const Sec* sc : all) bad += sc->routedMism;
  return (bad || !fmafLibc) ? 1 : 0;
}
