#include <eh_kernel.hpp>
#include <eh_xma_decoder.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace eh {
alignas(64) std::atomic<uint8_t> g_phys_dirty_4k[kPhysPageCount]{};

uint64_t xma_error_status_sets(uint32_t reason) noexcept;
uint32_t xma_take_active_contexts() noexcept;
uint32_t xma_peek_active_contexts() noexcept;
void xma_publish_guest_memory(uint8_t* membase, uint32_t context_array_va) noexcept;
}

extern "C" {
static int g_ff_dummy_handle = 1;
static uint32_t g_ff_decode_calls = 0;

void* eh_ff_xma_create(int , int ) { return &g_ff_dummy_handle; }
void eh_ff_xma_flush(void* ) {}
void eh_ff_xma_destroy(void* ) {}
int eh_ff_xma_decode_frame(void* , const uint8_t* , int ,
                           int , float* out_ch0, float* out_ch1) {
  ++g_ff_decode_calls;
  for (int i = 0; i < 512; ++i) {
    out_ch0[i] = 0.25f;
    if (out_ch1) out_ch1[i] = -0.25f;
  }
  return 512;
}
}

namespace {

void write_be32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[3] = static_cast<uint8_t>(v & 0xFFu);
}

void write_bits_be(uint8_t* buf, uint32_t bit_off, uint32_t count, uint32_t val) {
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t pos = bit_off + i;
    const uint32_t bit = (val >> (count - 1u - i)) & 1u;
    if (bit) {
      buf[pos >> 3] |= static_cast<uint8_t>(1u << (7u - (pos & 7u)));
    } else {
      buf[pos >> 3] &= static_cast<uint8_t>(~(1u << (7u - (pos & 7u))));
    }
  }
}

uint32_t make_xma2_hdr(uint32_t frame_count, uint32_t first_off_bits, uint32_t skip = 0u) {
  return ((frame_count & 0x3Fu) << 26) | ((first_off_bits & 0x7FFFu) << 11) | (1u << 8) | (skip & 0xFFu);
}

void setup_context(uint8_t* base, uint32_t cva, uint32_t in0_phys, uint32_t in1_phys,
                   uint32_t out_phys, uint32_t in0_pkts, uint32_t in1_pkts, uint32_t in0_valid,
                   uint32_t in1_valid, uint32_t read_off_bits, uint32_t cur_buf = 0u) {
  std::memset(eh::guest_ptr(base, cva), 0, 64u);
  const uint32_t out_blocks = 16u;
  const uint32_t d0 = (in0_pkts & 0xFFFu) | ((in0_valid & 1u) << 20) | ((in1_valid & 1u) << 21) |
                      ((out_blocks & 0x1Fu) << 22);
  const uint32_t d1 = (in1_pkts & 0xFFFu) | (1u << 20)  |
                      (3u << 27)  | (1u << 31) ;
  const uint32_t d2 = read_off_bits & 0x03FFFFFFu;
  const uint32_t d4 = (cur_buf & 1u) << 31;
  eh::g_st32(base, cva + 0u, d0);
  eh::g_st32(base, cva + 4u, d1);
  eh::g_st32(base, cva + 8u, d2);
  eh::g_st32(base, cva + 16u, d4);
  eh::g_st32(base, cva + 20u, in0_phys);
  eh::g_st32(base, cva + 24u, in1_phys);
  eh::g_st32(base, cva + 28u, out_phys);
  eh::g_st32(base, cva + 36u, 0u);
}

}

int main() {
  uint8_t* const base = nullptr;

  const uint32_t ctx_array_va = eh::kPhysBase + 0x01000u;
  const uint32_t in0_phys = 0x04000u;
  const uint32_t in1_phys = 0x08000u;
  const uint32_t out_phys = 0x10000u;
  std::memset(eh::guest_ptr(base, ctx_array_va), 0, 0x40000u);

  eh::xma_publish_guest_memory(base, ctx_array_va);
  auto engine_ptr = std::make_unique<eh::EhXmaEngine>();
  eh::EhXmaEngine& engine = *engine_ptr;

  bool all_ok = true;
  auto check = [&](const char* name, bool cond) {
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) all_ok = false;
  };

  {
    uint8_t* p0 = eh::guest_ptr(base, eh::kGuestPhysStart | in0_phys);
    uint8_t* p1 = eh::guest_ptr(base, eh::kGuestPhysStart | in1_phys);
    std::memset(p0, 0, 2048u);
    std::memset(p1, 0, 2048u);
    write_be32(p0, make_xma2_hdr(2u, 15568u, 0u));
    write_bits_be(p0, 15600u, 15u, 400u);
    write_bits_be(p0, 15600u + 400u - 1u, 1u, 1u);
    write_bits_be(p0, 16000u, 15u, 800u);
    write_be32(p1, make_xma2_hdr(0u, 0x7FFFu, 0u));
    write_bits_be(p1, 32u + 416u, 15u, 0x7FFFu);

    setup_context(base, ctx_array_va, in0_phys, in1_phys, out_phys, 1u, 1u, 1u, 1u, 15600u, 0u);
    engine.kick_context(base, ctx_array_va, 0u);

    const uint32_t d0 = eh::g_ld32(base, ctx_array_va + 0u);
    const uint32_t d2 = eh::g_ld32(base, ctx_array_va + 8u);
    const uint32_t in0_v = (d0 >> 20) & 1u;
    const uint32_t in1_v = (d0 >> 21) & 1u;
    const uint32_t wr_off = (d0 >> 27) & 0x1Fu;
    const uint32_t err_st = (d2 >> 26) & 0x1Fu;

    check("case1_frames_decoded==2", engine.frames_decoded() == 2u);
    check("case1_error_status==0", err_st == 0u);
    check("case1_xmaErrNextPacket==0", eh::xma_error_status_sets(3u) == 0u);
    check("case1_both_buffers_retired", in0_v == 0u && in1_v == 0u);
    check("case1_output_written", wr_off > 0u);
    check("case1_peek_active_non_destructive",
          eh::xma_peek_active_contexts() == 1u && eh::xma_peek_active_contexts() == 1u);
    check("case1_take_active_resets",
          eh::xma_take_active_contexts() == 1u && eh::xma_peek_active_contexts() == 0u);
  }

  {
    engine.reset_context(1u);
    uint8_t* p0 = eh::guest_ptr(base, eh::kGuestPhysStart | in0_phys);
    uint8_t* p1 = eh::guest_ptr(base, eh::kGuestPhysStart | in1_phys);
    std::memset(p0, 0, 2048u);
    std::memset(p1, 0, 2048u);
    write_be32(p0, make_xma2_hdr(1u, 15968u, 0u));
    write_bits_be(p0, 16000u, 15u, 800u);
    write_be32(p1, make_xma2_hdr(1u, 416u, 0u));
    write_bits_be(p1, 448u, 15u, 256u);
    write_bits_be(p1, 448u + 256u, 15u, 0x7FFFu);

    const uint64_t before_dec = engine.frames_decoded();
    setup_context(base, ctx_array_va + 64u, in0_phys, in1_phys, out_phys, 1u, 1u, 1u, 1u, 16000u, 0u);
    engine.kick_context(base, ctx_array_va, 1u);

    const uint32_t d0 = eh::g_ld32(base, ctx_array_va + 64u + 0u);
    const uint32_t d2 = eh::g_ld32(base, ctx_array_va + 64u + 8u);
    const uint32_t err_st = (d2 >> 26) & 0x1Fu;
    check("case2_decoded_both_frames", engine.frames_decoded() - before_dec == 2u);
    check("case2_error_status==0", err_st == 0u);
    check("case2_xmaErrNextPacket==0", eh::xma_error_status_sets(3u) == 0u);
    check("case2_both_buffers_retired", (((d0 >> 20) & 3u) == 0u));
  }

  {
    engine.reset_context(2u);
    uint8_t* p0 = eh::guest_ptr(base, eh::kGuestPhysStart | in0_phys);
    std::memset(p0, 0, 2048u);
    write_be32(p0, make_xma2_hdr(1u, 0u, 0u));
    write_bits_be(p0, 32u, 15u, 256u);
    write_bits_be(p0, 32u + 256u, 15u, 0x7FFFu);

    setup_context(base, ctx_array_va + 128u, in0_phys, 0u , out_phys, 1u, 1u, 1u, 1u, 32u, 0u);
    engine.kick_context(base, ctx_array_va, 2u);

    const uint32_t d2 = eh::g_ld32(base, ctx_array_va + 128u + 8u);
    const uint32_t err_st = (d2 >> 26) & 0x1Fu;
    check("case3_malformed_sets_err4", err_st == 4u && eh::xma_error_status_sets(3u) == 1u);

    engine.reset_context(2u);
    const uint32_t d2_after = eh::g_ld32(base, ctx_array_va + 128u + 8u);
    check("case3_reset_clears_error_status", ((d2_after >> 26) & 0x3Fu) == 0u);
  }

  std::printf("{\"pass\":%s,\"framesDecoded\":%llu,\"xmaErrNextPacket\":%llu}\n",
              all_ok ? "true" : "false",
              static_cast<unsigned long long>(engine.frames_decoded()),
              static_cast<unsigned long long>(eh::xma_error_status_sets(3u)));
  return all_ok ? 0 : 1;
}
