#include "eh_xma_decoder.hpp"
#include "eh_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" {
void* eh_ff_xma_create(int sample_rate, int channels);
void eh_ff_xma_flush(void* handle);
void eh_ff_xma_destroy(void* handle);
int eh_ff_xma_decode_frame(void* handle,
                           const uint8_t* frame_bytes,
                           int bit_offset,
                           int frame_bits,
                           float* out_ch0,
                           float* out_ch1);
}

namespace eh {
namespace {

constexpr uint32_t kBytesPerPacket = 2048u;
constexpr uint32_t kBitsPerPacket = kBytesPerPacket * 8u;
constexpr uint32_t kBytesPerPacketHeader = 4u;
constexpr uint32_t kBitsPerPacketHeader = 32u;
constexpr uint32_t kBytesPerPacketData = kBytesPerPacket - kBytesPerPacketHeader;
constexpr uint32_t kBitsPerPacketData = kBytesPerPacketData * 8u;
constexpr uint32_t kBitsPerFrameHeader = 15u;
constexpr uint32_t kMaxFrameSizeBits = 0x4000u - kBitsPerPacketHeader;
constexpr uint32_t kMaxFrameLenSentinel = 0x7FFFu;
constexpr uint32_t kSamplesPerFrame = 512u;
constexpr uint32_t kBytesPerSample = 2u;
constexpr uint32_t kBytesPerFrameChannel = kSamplesPerFrame * kBytesPerSample;
constexpr uint32_t kOutputBytesPerBlock = 256u;
constexpr uint32_t kDecoderStartPadding = 192u;
constexpr uint32_t kMaxAssembledPackets = 4u;

constexpr int kSampleRates[4] = {24000, 32000, 44100, 48000};

struct XmaContextFields {
  uint32_t in0_packets;
  uint32_t loop_count;
  uint32_t in0_valid;
  uint32_t in1_valid;
  uint32_t out_block_count;
  uint32_t out_write_offset;
  uint32_t in1_packets;
  uint32_t loop_subframe_end;
  uint32_t loop_subframe_skip;
  uint32_t subframe_decode_count;
  uint32_t out_padding;
  uint32_t sample_rate_id;
  uint32_t is_stereo;
  uint32_t out_valid;
  uint32_t in_read_offset;
  uint32_t error_status;
  uint32_t error_set;
  uint32_t loop_start;
  uint32_t loop_end;
  uint32_t current_buffer;
  uint32_t in0_ptr;
  uint32_t in1_ptr;
  uint32_t out_ptr;
  uint32_t out_read_offset;

  uint32_t raw_d0, raw_d1, raw_d2, raw_d4, raw_d9;

  void load(uint8_t* base, uint32_t cva) noexcept {
    raw_d0 = g_ld32(base, cva + 0u);
    raw_d1 = g_ld32(base, cva + 4u);
    raw_d2 = g_ld32(base, cva + 8u);
    uint32_t d3 = g_ld32(base, cva + 12u);
    raw_d4 = g_ld32(base, cva + 16u);
    in0_ptr = g_ld32(base, cva + 20u);
    in1_ptr = g_ld32(base, cva + 24u);
    out_ptr = g_ld32(base, cva + 28u);
    raw_d9 = g_ld32(base, cva + 36u);

    in0_packets = raw_d0 & 0xFFFu;
    loop_count = (raw_d0 >> 12) & 0xFFu;
    in0_valid = (raw_d0 >> 20) & 1u;
    in1_valid = (raw_d0 >> 21) & 1u;
    out_block_count = (raw_d0 >> 22) & 0x1Fu;
    out_write_offset = (raw_d0 >> 27) & 0x1Fu;

    in1_packets = raw_d1 & 0xFFFu;
    loop_subframe_end = (raw_d1 >> 12) & 0x3u;
    loop_subframe_skip = (raw_d1 >> 17) & 0x7u;
    subframe_decode_count = (raw_d1 >> 20) & 0xFu;
    out_padding = (raw_d1 >> 24) & 0x7u;
    sample_rate_id = (raw_d1 >> 27) & 0x3u;
    is_stereo = (raw_d1 >> 29) & 1u;
    out_valid = (raw_d1 >> 31) & 1u;

    in_read_offset = raw_d2 & 0x03FFFFFFu;
    error_status = (raw_d2 >> 26) & 0x1Fu;
    error_set = (raw_d2 >> 31) & 1u;

    loop_start = d3 & 0x03FFFFFFu;
    loop_end = raw_d4 & 0x03FFFFFFu;
    current_buffer = (raw_d4 >> 31) & 1u;

    out_read_offset = raw_d9 & 0x1Fu;
  }

  void store_merged(uint8_t* base, uint32_t cva, const XmaContextFields& initial) const noexcept {
    uint32_t fd0 = g_ld32(base, cva + 0u);
    uint32_t fd1 = g_ld32(base, cva + 4u);
    uint32_t fd2 = g_ld32(base, cva + 8u);
    uint32_t fd4 = g_ld32(base, cva + 16u);

    fd0 = (fd0 & ~0x000FF000u) | ((loop_count & 0xFFu) << 12);
    fd0 = (fd0 & ~0xF8000000u) | ((out_write_offset & 0x1Fu) << 27);
    if (initial.in0_valid && !in0_valid) fd0 &= ~(1u << 20);
    if (initial.in1_valid && !in1_valid) fd0 &= ~(1u << 21);

    if (initial.out_valid && !out_valid) fd1 &= ~(1u << 31);

    fd2 = (fd2 & ~0x7FFFFFFFu) | (in_read_offset & 0x03FFFFFFu) | ((error_status & 0x1Fu) << 26);
    fd4 = (fd4 & ~0x80000000u) | ((current_buffer & 1u) << 31);

    g_st32(base, cva + 0u, fd0);
    g_st32(base, cva + 4u, fd1);
    g_st32(base, cva + 8u, fd2);
    g_st32(base, cva + 16u, fd4);
  }

  bool is_buf_valid(uint32_t idx) const noexcept { return idx == 0u ? (in0_valid != 0u) : (in1_valid != 0u); }
  uint32_t buf_ptr(uint32_t idx) const noexcept { return idx == 0u ? in0_ptr : in1_ptr; }
  uint32_t buf_packets(uint32_t idx) const noexcept { return idx == 0u ? in0_packets : in1_packets; }
  bool any_in_valid() const noexcept { return (in0_valid | in1_valid) != 0u; }
  bool is_consume_only() const noexcept { return (in0_packets | in1_packets) == 0u; }
};

inline uint32_t read_be32_raw(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline uint32_t peek_bits_be(const uint8_t* buf, uint32_t bit_off, uint32_t count) noexcept {
  uint32_t val = 0u;
  for (uint32_t i = 0u; i < count; ++i) {
    const uint32_t pos = bit_off + i;
    val = (val << 1) | ((buf[pos >> 3] >> (7u - (pos & 7u))) & 1u);
  }
  return val;
}

inline uint32_t packet_first_frame_offset(const uint8_t* pkt) noexcept {
  const uint32_t h = read_be32_raw(pkt);
  return ((h >> 11) & 0x7FFFu) + kBitsPerPacketHeader;
}

inline uint8_t packet_frame_count(const uint8_t* pkt) noexcept {
  return static_cast<uint8_t>((read_be32_raw(pkt) >> 26) & 0x3Fu);
}

inline uint8_t packet_skip_count(const uint8_t* pkt) noexcept {
  return static_cast<uint8_t>(read_be32_raw(pkt) & 0xFFu);
}

inline bool packet_is_xma2(const uint8_t* pkt) noexcept {
  return ((read_be32_raw(pkt) >> 8) & 0x7u) == 1u;
}

struct ResolvedPacket {
  uint32_t buf_idx = 0u;
  uint32_t pkt_idx = 0u;
  bool valid = false;
  bool buf_invalid = false;
  bool both_exhausted = false;
};

ResolvedPacket resolve_packet(const XmaContextFields& d, uint32_t start_buf,
                              uint32_t logical_pkt, uint32_t cur_pkt_count) noexcept {
  ResolvedPacket r;
  r.buf_idx = start_buf;
  r.pkt_idx = logical_pkt;
  if (logical_pkt >= cur_pkt_count) {
    r.buf_idx ^= 1u;
    r.pkt_idx -= cur_pkt_count;
  }
  if (!d.is_buf_valid(r.buf_idx)) {
    r.buf_invalid = true;
    return r;
  }
  if (d.buf_ptr(r.buf_idx) == 0u || r.pkt_idx >= d.buf_packets(r.buf_idx)) {
    return r;
  }
  r.valid = true;
  return r;
}

const uint8_t* get_packet_ptr(uint8_t* membase, const XmaContextFields& d,
                              const ResolvedPacket& rp) noexcept {
  if (!rp.valid) return nullptr;
  const uint32_t phys = (d.buf_ptr(rp.buf_idx) + rp.pkt_idx * kBytesPerPacket) & 0x1FFFFFFFu;
  return guest_ptr(membase, kGuestPhysStart | phys);
}

void swap_input_buffer(XmaContextFields& d) noexcept {
  if (d.current_buffer == 0u) {
    d.in0_valid = 0u;
  } else {
    d.in1_valid = 0u;
  }
  d.current_buffer ^= 1u;
  d.in_read_offset = kBitsPerPacketHeader;
}

struct PacketFrameScan {
  uint8_t frame_count = 0;
  uint8_t cur_frame = 0;
  uint32_t cur_frame_size = 0;
  uint32_t cur_frame_offset = 0;

  bool is_last() const noexcept { return frame_count == 0 || cur_frame >= frame_count - 1; }
};

PacketFrameScan scan_packet_frames(const uint8_t* pkt, uint32_t frame_offset) noexcept {
  PacketFrameScan info;
  info.cur_frame_offset = frame_offset;
  const uint32_t first_off = packet_first_frame_offset(pkt);
  uint32_t off = first_off;
  bool resolved = false;

  auto consider = [&](uint32_t pos, uint32_t sz) {
    if (!resolved && pos >= frame_offset) {
      resolved = true;
      info.cur_frame_offset = pos;
    }
    if (pos == frame_offset) {
      info.cur_frame = info.frame_count;
      info.cur_frame_size = sz;
    }
  };

  if (frame_offset < first_off) {
    info.cur_frame = 0;
    info.cur_frame_size = first_off - frame_offset;
    resolved = true;
  }

  while (off < kBitsPerPacket) {
    const uint32_t rem = kBitsPerPacket - off;
    if (rem < kBitsPerFrameHeader) {
      if (rem > 0) {
        consider(off, 0u);
        info.frame_count++;
      }
      break;
    }
    const uint32_t fsz = peek_bits_be(pkt, off, kBitsPerFrameHeader);
    if (fsz == 0u || fsz == kMaxFrameLenSentinel) break;
    consider(off, fsz);
    info.frame_count++;
    if (fsz > rem) break;
    const uint32_t more = peek_bits_be(pkt, off + fsz - 1u, 1u);
    off += fsz;
    if (more == 0u) break;
  }

  if (packet_is_xma2(pkt)) {
    const uint8_t x2cnt = packet_frame_count(pkt);
    if (x2cnt > info.frame_count) {
      if (info.cur_frame_size == 0u) info.cur_frame = info.frame_count;
      info.frame_count = x2cnt;
    }
  }
  return info;
}

uint32_t find_next_packet_offset(uint8_t* membase, const XmaContextFields& d,
                                 uint32_t start_logical_pkt, uint32_t cur_pkt_count,
                                 ResolvedPacket& out_rp) noexcept {
  auto scan_buf = [&](uint32_t buf_idx, uint32_t first_pkt, uint32_t& found_pkt) -> uint32_t {
    const uint32_t cnt = d.buf_packets(buf_idx);
    const uint32_t base_phys = d.buf_ptr(buf_idx);
    for (uint32_t p = first_pkt; p < cnt; ++p) {
      const uint8_t* pkt = guest_ptr(membase, kGuestPhysStart | ((base_phys + p * kBytesPerPacket) & 0x1FFFFFFFu));
      const uint32_t foff = packet_first_frame_offset(pkt);
      if (foff <= kMaxFrameSizeBits + kBitsPerPacketHeader) {
        found_pkt = p;
        return p * kBitsPerPacket + foff;
      }
    }
    return 0u;
  };

  out_rp = resolve_packet(d, d.current_buffer, start_logical_pkt, cur_pkt_count);
  if (!out_rp.valid) return kBitsPerPacketHeader;

  uint32_t found_pkt = out_rp.pkt_idx;
  uint32_t off = scan_buf(out_rp.buf_idx, out_rp.pkt_idx, found_pkt);
  if (off != 0u) {
    out_rp.pkt_idx = found_pkt;
    return off;
  }

  if (out_rp.buf_idx == d.current_buffer) {
    out_rp = resolve_packet(d, d.current_buffer, cur_pkt_count, cur_pkt_count);
    if (!out_rp.valid) return kBitsPerPacketHeader;
    off = scan_buf(out_rp.buf_idx, out_rp.pkt_idx, found_pkt);
    if (off != 0u) {
      out_rp.pkt_idx = found_pkt;
      return off;
    }
    out_rp.valid = false;
    out_rp.both_exhausted = true;
    return kBitsPerPacketHeader;
  }
  out_rp.valid = false;
  out_rp.both_exhausted = true;
  return kBitsPerPacketHeader;
}

bool assemble_payload(uint8_t* membase, const XmaContextFields& d,
                      uint32_t first_logical_pkt, uint32_t cur_pkt_count,
                      uint32_t frame_off_in_pkt, uint32_t bits_needed,
                      uint8_t* dst, uint32_t dst_cap, uint32_t& out_valid_bits) noexcept {
  if (frame_off_in_pkt < kBitsPerPacketHeader || frame_off_in_pkt >= kBitsPerPacket || bits_needed == 0u) {
    return false;
  }
  const uint32_t payload_bit_off = frame_off_in_pkt - kBitsPerPacketHeader;
  const uint32_t total_bits = payload_bit_off + bits_needed;
  const uint32_t pkt_cnt = (total_bits + kBitsPerPacketData - 1u) / kBitsPerPacketData;
  if (pkt_cnt == 0u || pkt_cnt > kMaxAssembledPackets || pkt_cnt * kBytesPerPacketData > dst_cap) {
    return false;
  }
  for (uint32_t i = 0u; i < pkt_cnt; ++i) {
    const ResolvedPacket rp = resolve_packet(d, d.current_buffer, first_logical_pkt + i, cur_pkt_count);
    const uint8_t* pkt = get_packet_ptr(membase, d, rp);
    if (!pkt) return false;
    std::memcpy(dst + i * kBytesPerPacketData, pkt + kBytesPerPacketHeader, kBytesPerPacketData);
  }
  out_valid_bits = pkt_cnt * kBitsPerPacketData;
  return true;
}

void float_planar_to_be_s16(const float* ch0, const float* ch1, bool stereo, uint8_t* out_bytes) noexcept {
  constexpr float kScale = 32767.0f;
  uint32_t pos = 0u;
  for (uint32_t i = 0u; i < kSamplesPerFrame; ++i) {
    const uint32_t nch = stereo ? 2u : 1u;
    for (uint32_t c = 0u; c < nch; ++c) {
      const float v = (c == 0u ? ch0[i] : ch1[i]) * kScale;
      int32_t s32 = -32768;
      if (std::fabs(v) < 2147483648.0f) {
        s32 = static_cast<int32_t>(std::lrintf(v));
      }
      const int16_t s16 = static_cast<int16_t>(std::clamp<int32_t>(s32, -32768, 32767));
      const uint16_t u16 = static_cast<uint16_t>(s16);
      out_bytes[pos++] = static_cast<uint8_t>(u16 >> 8);
      out_bytes[pos++] = static_cast<uint8_t>(u16 & 0xFFu);
    }
  }
}

void write_output_ring(uint8_t* membase, const XmaContextFields& d,
                       uint32_t& wr_block, const uint8_t* src, uint32_t num_blocks) noexcept {
  const uint32_t cap = d.out_block_count;
  const uint32_t base_phys = d.out_ptr;
  for (uint32_t i = 0u; i < num_blocks; ++i) {
    const uint32_t dst_phys = (base_phys + wr_block * kOutputBytesPerBlock) & 0x1FFFFFFFu;
    std::memcpy(guest_ptr(membase, kGuestPhysStart | dst_phys), src + i * kOutputBytesPerBlock,
                kOutputBytesPerBlock);
    wr_block = (wr_block + 1u) % cap;
  }
}

}

enum : uint32_t { kXmaErrNoPacket = 0, kXmaErrFrameSize, kXmaErrAssemble, kXmaErrNextPacket, kXmaErrOffsetRange, kXmaErrReasonCount };
static std::array<std::atomic<uint64_t>, kXmaErrReasonCount> g_xma_err_sets{};
static std::atomic<uint64_t> g_xma_kicks_output_full{0};
static std::atomic<uint64_t> g_xma_kicks_starved{0};
static std::atomic<uint64_t> g_xma_loop_wraps{0};
static std::atomic<uint64_t> g_xma_decoder_creates{0};
static std::array<std::atomic<uint32_t>, EhXmaEngine::kContextCount / 32u> g_xma_active_bitmap{};

uint64_t xma_error_status_sets(uint32_t reason) noexcept {
  return reason < kXmaErrReasonCount ? g_xma_err_sets[reason].load(std::memory_order_relaxed) : 0u;
}
uint64_t xma_kicks_output_full() noexcept { return g_xma_kicks_output_full.load(std::memory_order_relaxed); }
uint64_t xma_kicks_starved() noexcept { return g_xma_kicks_starved.load(std::memory_order_relaxed); }
uint64_t xma_loop_wraps() noexcept { return g_xma_loop_wraps.load(std::memory_order_relaxed); }
uint64_t xma_decoder_creates() noexcept { return g_xma_decoder_creates.load(std::memory_order_relaxed); }
uint32_t xma_take_active_contexts() noexcept {
  uint32_t n = 0;
  for (auto& w : g_xma_active_bitmap) n += static_cast<uint32_t>(__builtin_popcount(w.exchange(0u, std::memory_order_relaxed)));
  return n;
}
uint32_t xma_peek_active_contexts() noexcept {
  uint32_t n = 0;
  for (const auto& w : g_xma_active_bitmap) n += static_cast<uint32_t>(__builtin_popcount(w.load(std::memory_order_relaxed)));
  return n;
}

static std::atomic<uint8_t*> g_xma_membase{nullptr};
static std::atomic<uint32_t> g_xma_ctx_array_va{0};

void xma_publish_guest_memory(uint8_t* membase, uint32_t context_array_va) noexcept {
  g_xma_membase.store(membase, std::memory_order_relaxed);
  g_xma_ctx_array_va.store(context_array_va, std::memory_order_release);
}

EhXmaEngine::~EhXmaEngine() {
  for (auto& c : ctxs_) {
    std::lock_guard<std::mutex> lk(c.mu);
    if (c.ff_handle) {
      eh_ff_xma_destroy(c.ff_handle);
      c.ff_handle = nullptr;
    }
  }
}

void EhXmaEngine::reset_context(uint32_t cid) noexcept {
  if (cid >= kContextCount) return;
  auto& c = ctxs_[cid];
  std::lock_guard<std::mutex> lk(c.mu);
  const uint32_t arr = g_xma_ctx_array_va.load(std::memory_order_acquire);
  uint8_t* const mb = g_xma_membase.load(std::memory_order_relaxed);
  if (arr) {
    const uint32_t cva = arr + cid * 64u;
    uint32_t d0 = g_ld32(mb, cva + 0u);
    uint32_t d1 = g_ld32(mb, cva + 4u);
    uint32_t d2 = g_ld32(mb, cva + 8u);
    uint32_t d9 = g_ld32(mb, cva + 36u);
    d0 &= ~((1u << 20) | (1u << 21));
    d0 &= ~(0x1Fu << 27);
    d1 &= ~(1u << 31);
    d2 = (d2 & ~0x7FFFFFFFu) | kBitsPerPacketHeader;
    d9 &= ~0x1Fu;
    g_st32(mb, cva + 0u, d0);
    g_st32(mb, cva + 4u, d1);
    g_st32(mb, cva + 8u, d2);
    g_st32(mb, cva + 36u, d9);
  }
  if (c.ff_handle) {
    eh_ff_xma_destroy(c.ff_handle);
    c.ff_handle = nullptr;
    c.sample_rate = 0;
    c.channels = 0;
  }
  c.remaining_subframes = 0;
  c.loop_output_limit = 0;
  c.pending_output_limit = 0;
  c.pending_start_skip = 0;
  c.carry_valid = false;
  c.loop_start_skip_pending = false;
}

void EhXmaEngine::lock_context(uint32_t cid) noexcept {
  if (cid >= kContextCount) return;
  std::lock_guard<std::mutex> lk(ctxs_[cid].mu);
}

void EhXmaEngine::kick_context(uint8_t* membase, uint32_t context_array_va, uint32_t cid) noexcept {
  if (cid >= kContextCount || context_array_va == 0u) return;
  auto& st = ctxs_[cid];
  std::lock_guard<std::mutex> lk(st.mu);

  const uint32_t cva = context_array_va + cid * 64u;
  XmaContextFields d{};
  d.load(membase, cva);
  const XmaContextFields initial = d;

  if (!d.out_valid || d.out_ptr == 0u || d.out_block_count == 0u || d.out_block_count > 31u) {
    return;
  }

  uint32_t wr = d.out_write_offset % d.out_block_count;
  const uint32_t rd = d.out_read_offset % d.out_block_count;
  int32_t free_blocks =
      (rd > wr) ? static_cast<int32_t>(rd - wr - 1u)
                : static_cast<int32_t>(d.out_block_count - wr + rd - 1u);
  if (free_blocks < 0) free_blocks = 0;

  auto consume_subframes = [&]() {
    if (st.remaining_subframes == 0 || free_blocks <= 0) return;
    const uint8_t total_sf = static_cast<uint8_t>(4u << d.is_stereo);
    if (st.loop_output_limit > 0) {
      const uint8_t consumed = total_sf - st.remaining_subframes;
      if (consumed >= st.loop_output_limit) {
        const int32_t pad = std::min<int32_t>(static_cast<int32_t>(d.out_padding), free_blocks);
        free_blocks -= pad;
        st.remaining_subframes = 0;
        st.loop_output_limit = 0;
        return;
      }
    }
    const uint8_t sdc = static_cast<uint8_t>(std::max<uint32_t>(1u, d.subframe_decode_count));
    uint8_t to_write = std::min<uint8_t>(st.remaining_subframes, sdc);
    if (to_write > static_cast<uint8_t>(free_blocks)) {
      to_write = static_cast<uint8_t>(free_blocks);
    }
    if (st.loop_output_limit > 0) {
      const uint8_t consumed = total_sf - st.remaining_subframes;
      const uint8_t rem_lim = static_cast<uint8_t>(st.loop_output_limit - consumed);
      if (to_write > rem_lim) to_write = rem_lim;
    }
    if (to_write == 0) return;
    const uint8_t read_sf_off = total_sf - st.remaining_subframes;
    write_output_ring(membase, d, wr, st.raw_frame.data() + read_sf_off * kOutputBytesPerBlock,
                      to_write);
    st.remaining_subframes -= to_write;
    free_blocks -= to_write;
    if (st.remaining_subframes == 0) {
      const int32_t pad = std::min<int32_t>(static_cast<int32_t>(d.out_padding), free_blocks);
      free_blocks -= pad;
    }
  };

  if (d.is_consume_only()) {
    if (st.remaining_subframes > 0) {
      consume_subframes();
      d.out_write_offset = wr;
      d.store_merged(membase, cva, initial);
    }
    return;
  }

  const int32_t min_blocks =
      static_cast<int32_t>(std::max<uint32_t>(1u, d.subframe_decode_count) + d.out_padding);
  if (free_blocks < min_blocks) {
    g_xma_kicks_output_full.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (st.remaining_subframes == 0 && !d.any_in_valid()) {
    g_xma_kicks_starved.fetch_add(1, std::memory_order_relaxed);
  } else {
    g_xma_active_bitmap[cid >> 5].fetch_or(1u << (cid & 31u), std::memory_order_relaxed);
  }

  uint8_t assembled[kMaxAssembledPackets * kBytesPerPacketData];
  float pcm_l[kSamplesPerFrame];
  float pcm_r[kSamplesPerFrame];

  for (uint32_t iter = 0u; iter < 32u && free_blocks >= min_blocks; ++iter) {
    const uint32_t prev_off = d.in_read_offset;
    const uint32_t prev_wr = wr;
    const uint32_t prev_buf = d.current_buffer;
    const uint32_t prev_v0 = d.in0_valid;
    const uint32_t prev_v1 = d.in1_valid;
    const uint8_t prev_rem = st.remaining_subframes;

    if (st.remaining_subframes == 0 && d.any_in_valid()) {
      if (!d.is_buf_valid(d.current_buffer)) {
        swap_input_buffer(d);
      }
      if (d.is_buf_valid(d.current_buffer)) {
        if (d.in_read_offset < kBitsPerPacketHeader) {
          d.in_read_offset = kBitsPerPacketHeader;
        }
        const uint32_t cur_pkt_cnt = d.buf_packets(d.current_buffer);
        const uint32_t cur_size_bits = cur_pkt_cnt * kBitsPerPacket;

        bool is_loop_end = false;
        if (d.loop_count > 0u) {
          const uint32_t le = std::max<uint32_t>(kBitsPerPacketHeader, d.loop_end);
          is_loop_end = (d.in_read_offset == le);
        }

        if (d.in_read_offset >= cur_size_bits) {
          const uint32_t lpkt = d.in_read_offset / kBitsPerPacket;
          const ResolvedPacket rp = resolve_packet(d, d.current_buffer, lpkt, cur_pkt_cnt);
          if (rp.valid && rp.buf_idx != d.current_buffer) {
            const uint32_t rel = d.in_read_offset % kBitsPerPacket;
            swap_input_buffer(d);
            d.in_read_offset = rp.pkt_idx * kBitsPerPacket + std::max<uint32_t>(kBitsPerPacketHeader, rel);
          } else if (rp.buf_invalid) {
            swap_input_buffer(d);
          } else {
            d.error_status = 4u;
            g_xma_err_sets[kXmaErrOffsetRange].fetch_add(1, std::memory_order_relaxed);
          }
        } else {
          const uint32_t pkt_idx = d.in_read_offset / kBitsPerPacket;
          const ResolvedPacket cur_rp = resolve_packet(d, d.current_buffer, pkt_idx, cur_pkt_cnt);
          const uint8_t* pkt = get_packet_ptr(membase, d, cur_rp);
          if (!pkt) {
            d.error_status = 4u;
            g_xma_err_sets[kXmaErrNoPacket].fetch_add(1, std::memory_order_relaxed);
          } else {
            const uint32_t first_off = packet_first_frame_offset(pkt);
            uint32_t rel_off = d.in_read_offset % kBitsPerPacket;
            if (rel_off < first_off) {
              rel_off = first_off;
              d.in_read_offset = pkt_idx * kBitsPerPacket + rel_off;
            }
            const uint8_t skip_cnt = packet_skip_count(pkt);
            if (skip_cnt == 0xFFu) {
              ResolvedPacket next_rp;
              const uint32_t next_off = find_next_packet_offset(membase, d, pkt_idx + 1u, cur_pkt_cnt, next_rp);
              if (next_rp.valid && next_rp.buf_idx != d.current_buffer) {
                swap_input_buffer(d);
              } else if (!next_rp.valid) {
                if (next_rp.both_exhausted) {
                  swap_input_buffer(d);
                  swap_input_buffer(d);
                } else if (next_rp.buf_invalid) {
                  swap_input_buffer(d);
                } else {
                  d.error_status = 4u;
                  g_xma_err_sets[kXmaErrNextPacket].fetch_add(1, std::memory_order_relaxed);
                }
              }
              d.in_read_offset = next_off;
            } else {
              PacketFrameScan scan = scan_packet_frames(pkt, rel_off);
              if (st.loop_start_skip_pending && scan.cur_frame_offset != rel_off) {
                rel_off = scan.cur_frame_offset;
                d.in_read_offset = pkt_idx * kBitsPerPacket + rel_off;
                scan = scan_packet_frames(pkt, rel_off);
              }
              const uint32_t next_pkt_idx = pkt_idx + static_cast<uint32_t>(skip_cnt) + 1u;

              if (scan.cur_frame_size == 0u) {
                uint32_t vbits = 0u;
                if (assemble_payload(membase, d, pkt_idx, cur_pkt_cnt, rel_off,
                                     kBitsPerFrameHeader, assembled, sizeof(assembled), vbits)) {
                  scan.cur_frame_size = peek_bits_be(assembled, rel_off - kBitsPerPacketHeader,
                                                     kBitsPerFrameHeader);
                }
              }

              if (scan.cur_frame_size < kBitsPerFrameHeader ||
                  scan.cur_frame_size == kMaxFrameLenSentinel ||
                  scan.cur_frame_size > kMaxFrameSizeBits) {
                d.error_status = 4u;
                g_xma_err_sets[kXmaErrFrameSize].fetch_add(1, std::memory_order_relaxed);
              } else {
                uint32_t vbits = 0u;
                if (!assemble_payload(membase, d, pkt_idx, cur_pkt_cnt, rel_off,
                                      scan.cur_frame_size, assembled, sizeof(assembled), vbits)) {
                  d.error_status = 4u;
                  g_xma_err_sets[kXmaErrAssemble].fetch_add(1, std::memory_order_relaxed);
                } else {
                  const int sr = kSampleRates[d.sample_rate_id & 3u];
                  const int ch = d.is_stereo ? 2 : 1;
                  if (!st.ff_handle || st.sample_rate != sr || st.channels != ch) {
                    if (st.ff_handle) eh_ff_xma_destroy(st.ff_handle);
                    st.ff_handle = eh_ff_xma_create(sr, ch);
                    g_xma_decoder_creates.fetch_add(1, std::memory_order_relaxed);
                    st.sample_rate = sr;
                    st.channels = ch;
                    st.carry_valid = false;
                  }

                  const uint32_t bit_start = rel_off - kBitsPerPacketHeader;
                  const uint8_t* frame_ptr = assembled + (bit_start >> 3);
                  const int bit_off = static_cast<int>(bit_start & 7u);
                  int got = 0;
                  if (st.ff_handle) {
                    got = eh_ff_xma_decode_frame(st.ff_handle, frame_ptr, bit_off,
                                                 static_cast<int>(scan.cur_frame_size), pcm_l, pcm_r);
                  }
                  if (got == static_cast<int>(kSamplesPerFrame)) {
                    frames_decoded_.fetch_add(1, std::memory_order_relaxed);
                    float_planar_to_be_s16(pcm_l, pcm_r, d.is_stereo != 0u, st.decoded_frame.data());

                    const size_t pad_bytes = (kDecoderStartPadding * kBytesPerSample) << d.is_stereo;
                    const size_t carry_bytes = (kBytesPerFrameChannel << d.is_stereo) - pad_bytes;

                    const uint8_t dec_out_lim =
                        is_loop_end ? static_cast<uint8_t>((d.loop_subframe_end + 1u) << d.is_stereo) : 0u;
                    const uint8_t dec_start_skip =
                        st.loop_start_skip_pending ? static_cast<uint8_t>(d.loop_subframe_skip << d.is_stereo) : 0u;
                    st.loop_start_skip_pending = false;

                    if (st.carry_valid) {
                      std::memcpy(st.raw_frame.data(), st.carry_frame.data(), carry_bytes);
                      std::memcpy(st.raw_frame.data() + carry_bytes, st.decoded_frame.data(), pad_bytes);
                      st.remaining_subframes = static_cast<uint8_t>(4u << d.is_stereo);
                      st.loop_output_limit = st.pending_output_limit;
                      st.remaining_subframes -= std::min(st.pending_start_skip, st.remaining_subframes);
                    }
                    std::memcpy(st.carry_frame.data(), st.decoded_frame.data() + pad_bytes, carry_bytes);
                    st.carry_valid = true;
                    st.pending_output_limit = dec_out_lim;
                    st.pending_start_skip = dec_start_skip;
                  } else {
                    decode_errors_.fetch_add(1, std::memory_order_relaxed);
                    st.carry_valid = false;
                  }

                  if (is_loop_end) {
                    g_xma_loop_wraps.fetch_add(1, std::memory_order_relaxed);
                    if (d.loop_count != 255u) {
                      d.loop_count--;
                    }
                    d.in_read_offset = std::max<uint32_t>(kBitsPerPacketHeader, d.loop_start);
                    st.loop_start_skip_pending = true;
                  } else if (!scan.is_last()) {
                    const uint32_t next_rel = (d.in_read_offset + scan.cur_frame_size) % kBitsPerPacket;
                    d.in_read_offset = pkt_idx * kBitsPerPacket + next_rel;
                  } else {
                    ResolvedPacket next_rp;
                    const uint32_t next_off =
                        find_next_packet_offset(membase, d, next_pkt_idx, cur_pkt_cnt, next_rp);
                    if (next_rp.valid && next_rp.buf_idx != d.current_buffer) {
                      swap_input_buffer(d);
                    } else if (!next_rp.valid) {
                      if (next_rp.both_exhausted) {
                        swap_input_buffer(d);
                        swap_input_buffer(d);
                      } else if (next_rp.buf_invalid) {
                        swap_input_buffer(d);
                      } else {
                        d.error_status = 4u;
                        g_xma_err_sets[kXmaErrNextPacket].fetch_add(1, std::memory_order_relaxed);
                      }
                    }
                    d.in_read_offset = next_off;
                  }
                }
              }
            }
          }
        }
      }
    }

    consume_subframes();

    const bool progress = (d.in_read_offset != prev_off) || (wr != prev_wr) ||
                          (st.remaining_subframes != prev_rem) || (d.current_buffer != prev_buf) ||
                          (d.in0_valid != prev_v0) || (d.in1_valid != prev_v1);
    if (!progress) break;
    if ((!d.any_in_valid() || d.error_status == 4u) && st.remaining_subframes == 0) break;
  }

  d.out_write_offset = wr;
  d.store_merged(membase, cva, initial);
}

}
