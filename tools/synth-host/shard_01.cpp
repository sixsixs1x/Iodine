#include "eh_xenon_mem.hpp"

#include <csetjmp>
#include <cstdint>
#include <stdexcept>

extern "C" {
void eh_shard00_tail_loop(eh::EhPpcContext& __restrict ctx, uint8_t* phys_window);

void eh_shard01_tail_bounce(eh::EhPpcContext& __restrict ctx, uint8_t* phys_window) {
  if (ctx.ctr == 0u) {
    return;
  }
  ctx.r3 = (ctx.r3 ^ 0x9E3779B9u) + (ctx.ctr << 3);
  ctx.ctr--;
  [[clang::musttail]] return eh_shard00_tail_loop(ctx, phys_window);
}

static void eh_throw_helper(uint32_t code) {
  throw std::runtime_error(code == 42u ? "eh_ok_42" : "eh_unexpected");
}

static void eh_longjmp_helper(jmp_buf& env, int val) {
  longjmp(env, val);
}

uint32_t eh_shard01_test_exceptions_and_sjlj() {
  uint32_t ok_mask = 0u;
  try {
    eh_throw_helper(42u);
  } catch (const std::runtime_error& e) {
    if (e.what() && e.what()[0] == 'e' && e.what()[6] == '4') {
      ok_mask |= 1u;
    }
  }

  jmp_buf env;
  volatile int jumped = setjmp(env);
  if (jumped == 0) {
    eh_longjmp_helper(env, 77);
  } else if (jumped == 77) {
    ok_mask |= 2u;
  }
  return ok_mask;
}
}
