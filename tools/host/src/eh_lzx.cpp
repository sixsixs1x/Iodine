// SPDX-License-Identifier: LGPL-2.1-only
// Based on the LZX decoder in libmspack, (C) 2003-2023 Stuart Caie. Modified for Iodine in 2026. See NOTICE.
#include <eh_lzx.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace eh {

namespace {

constexpr uint32_t kLzxFrameSize = 32768u;
constexpr uint32_t kPreTreeNumSyms = 20u;
constexpr uint32_t kLenTreeNumSyms = 249u;
constexpr uint32_t kAlignedTreeNumSyms = 8u;
constexpr uint32_t kMaxHuffBits = 16u;

constexpr uint8_t kExtraBits[51] = {
    0,  0,  0,  0,  1,  1,  2,  2,  3,  3,  4,  4,  5,  5,  6,  6,  7,
    7,  8,  8,  9,  9,  10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15,
    16, 16, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
};

constexpr uint32_t kPositionBase[51] = {
    0,       1,       2,       3,       4,       6,       8,       12,      16,      24,
    32,      48,      64,      96,      128,     192,     256,     384,     512,     768,
    1024,    1536,    2048,    3072,    4096,    6144,    8192,    12288,   16384,   24576,
    32768,   49152,   65536,   98304,   131072,  196608,  262144,  393216,  524288,  655360,
    786432,  917504,  1048576, 1179648, 1310720, 1441792, 1572864, 1703936, 1835008, 1966080,
    2097152,
};

struct BitReader {
  const uint8_t* ptr = nullptr;
  const uint8_t* end = nullptr;
  uint64_t bitbuf = 0;
  int bits_left = 0;

  void init(const uint8_t* data, size_t len) noexcept {
    ptr = data;
    end = data + len;
    bitbuf = 0;
    bits_left = 0;
  }

  inline void ensure(int n) noexcept {
    while (bits_left < n) {
      uint32_t w = 0;
      if (ptr + 2 <= end) {
        w = static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8);
        ptr += 2;
      } else if (ptr < end) {
        w = static_cast<uint32_t>(ptr[0]);
        ptr += 1;
      }
      bitbuf |= static_cast<uint64_t>(w) << (48 - bits_left);
      bits_left += 16;
    }
  }

  inline uint32_t peek(int n) noexcept {
    if (n == 0) return 0;
    ensure(n);
    return static_cast<uint32_t>(bitbuf >> (64 - n));
  }

  inline void remove(int n) noexcept {
    bitbuf <<= n;
    bits_left -= n;
  }

  inline uint32_t read(int n) noexcept {
    if (n == 0) return 0;
    ensure(n);
    uint32_t v = static_cast<uint32_t>(bitbuf >> (64 - n));
    bitbuf <<= n;
    bits_left -= n;
    return v;
  }

  inline void align_to_16() noexcept {
    int rem = bits_left & 15;
    if (rem != 0) {
      remove(rem);
    }
  }

  inline void rewind_unused_words() noexcept {
    while (bits_left >= 16) {
      ptr -= 2;
      bits_left -= 16;
    }
    bitbuf = 0;
    bits_left = 0;
  }

  inline uint32_t read_raw_u32_le() noexcept {
    if (ptr + 4 > end) return 0;
    uint32_t v = static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8) |
                 (static_cast<uint32_t>(ptr[2]) << 16) | (static_cast<uint32_t>(ptr[3]) << 24);
    ptr += 4;
    return v;
  }
};

bool build_huff_table(uint32_t num_syms, uint32_t table_bits, const uint8_t* lens,
                      uint16_t* table, uint16_t* left, uint16_t* right) noexcept {
  const uint32_t table_mask = 1u << table_bits;
  uint32_t pos = 0;
  uint32_t bit_mask = table_mask >> 1;
  uint32_t next_sym = num_syms;

  for (uint32_t bit_num = 1; bit_num <= table_bits; ++bit_num) {
    for (uint32_t sym = 0; sym < num_syms; ++sym) {
      if (lens[sym] != bit_num) continue;
      uint32_t leaf = pos;
      pos += bit_mask;
      if (pos > table_mask) return false;
      for (uint32_t fill = bit_mask; fill > 0; --fill) {
        table[leaf++] = static_cast<uint16_t>(sym);
      }
    }
    bit_mask >>= 1;
  }

  if (pos == table_mask) return true;

  for (uint32_t i = pos; i < table_mask; ++i) {
    table[i] = 0xFFFFu;
  }

  pos <<= 16;
  const uint32_t full_mask = table_mask << 16;
  bit_mask = 1u << 15;

  for (uint32_t bit_num = table_bits + 1; bit_num <= kMaxHuffBits; ++bit_num) {
    for (uint32_t sym = 0; sym < num_syms; ++sym) {
      if (lens[sym] != bit_num) continue;
      uint32_t idx = pos >> 16;
      if (table[idx] == 0xFFFFu) {
        left[next_sym] = 0xFFFFu;
        right[next_sym] = 0xFFFFu;
        table[idx] = static_cast<uint16_t>(next_sym++);
      }
      uint32_t node = table[idx];
      const uint32_t extra = bit_num - table_bits;
      for (uint32_t fill = 0; fill < extra; ++fill) {
        const bool bit = ((pos >> (15 - fill)) & 1u) != 0;
        uint16_t& slot = bit ? right[node] : left[node];
        if (fill + 1 == extra) {
          slot = static_cast<uint16_t>(sym);
        } else {
          if (slot == 0xFFFFu) {
            left[next_sym] = 0xFFFFu;
            right[next_sym] = 0xFFFFu;
            slot = static_cast<uint16_t>(next_sym++);
          }
          node = slot;
        }
      }
      pos += bit_mask;
      if (pos > full_mask) return false;
    }
    bit_mask >>= 1;
  }

  if (pos == full_mask) return true;

  for (uint32_t sym = 0; sym < num_syms; ++sym) {
    if (lens[sym] != 0) return false;
  }
  return true;
}

inline uint32_t decode_huff(BitReader& br, uint32_t table_bits, uint32_t num_syms,
                            const uint8_t* lens, const uint16_t* table, const uint16_t* left,
                            const uint16_t* right) noexcept {
  br.ensure(kMaxHuffBits);
  uint32_t sym = table[br.peek(static_cast<int>(table_bits))];
  if (sym >= num_syms) {
    uint32_t i = 1u << (64 - table_bits - 1);
    uint64_t bits = br.bitbuf;
    uint32_t shift = 63 - table_bits;
    while (sym >= num_syms) {
      sym = ((bits >> shift) & 1u) ? right[sym] : left[sym];
      if (shift == 0) break;
      --shift;
    }
    (void)i;
  }
  br.remove(lens[sym]);
  return sym;
}

bool read_lengths(BitReader& br, uint8_t* lens, uint32_t first, uint32_t last) noexcept {
  uint8_t pre_lens[kPreTreeNumSyms];
  for (uint32_t i = 0; i < kPreTreeNumSyms; ++i) {
    pre_lens[i] = static_cast<uint8_t>(br.read(4));
  }
  uint16_t pre_table[1 << 6]{};
  uint16_t pre_left[2 * (1 << 6)]{};
  uint16_t pre_right[2 * (1 << 6)]{};
  if (!build_huff_table(kPreTreeNumSyms, 6, pre_lens, pre_table, pre_left, pre_right)) {
    return false;
  }

  for (uint32_t x = first; x < last;) {
    uint32_t z = decode_huff(br, 6, kPreTreeNumSyms, pre_lens, pre_table, pre_left, pre_right);
    if (z == 17) {
      uint32_t y = br.read(4) + 4;
      while (y-- && x < last) lens[x++] = 0;
    } else if (z == 18) {
      uint32_t y = br.read(5) + 20;
      while (y-- && x < last) lens[x++] = 0;
    } else if (z == 19) {
      uint32_t y = br.read(1) + 4;
      z = decode_huff(br, 6, kPreTreeNumSyms, pre_lens, pre_table, pre_left, pre_right);
      int val = static_cast<int>(lens[x]) - static_cast<int>(z);
      if (val < 0) val += 17;
      while (y-- && x < last) lens[x++] = static_cast<uint8_t>(val);
    } else {
      int val = static_cast<int>(lens[x]) - static_cast<int>(z);
      if (val < 0) val += 17;
      lens[x++] = static_cast<uint8_t>(val);
    }
  }
  return true;
}

void undo_e8_translation(uint8_t* data, size_t size, int32_t filesize, uint32_t cur_pos) noexcept {
  if (size <= 10 || filesize <= 0) return;
  const size_t limit = size - 10;
  for (size_t i = 0; i < limit;) {
    if (data[i++] != 0xE8) continue;
    int32_t abs_off = static_cast<int32_t>(
        static_cast<uint32_t>(data[i]) | (static_cast<uint32_t>(data[i + 1]) << 8) |
        (static_cast<uint32_t>(data[i + 2]) << 16) | (static_cast<uint32_t>(data[i + 3]) << 24));
    int32_t cur = static_cast<int32_t>(cur_pos + i - 1);
    if (abs_off >= -cur && abs_off < filesize) {
      int32_t rel = (abs_off >= 0) ? (abs_off - cur) : (abs_off + filesize);
      data[i + 0] = static_cast<uint8_t>(rel & 0xFF);
      data[i + 1] = static_cast<uint8_t>((rel >> 8) & 0xFF);
      data[i + 2] = static_cast<uint8_t>((rel >> 16) & 0xFF);
      data[i + 3] = static_cast<uint8_t>((rel >> 24) & 0xFF);
    }
    i += 4;
  }
}

}

EhLzxStream::~EhLzxStream() {
  std::free(window);
  window = nullptr;
}

bool EhLzxStream::init(uint32_t win_size, const void* preload_window, size_t preload_len) {
  std::free(window);
  window = nullptr;

  uint32_t bits = 0;
  while ((1u << bits) < win_size && bits < 22) ++bits;
  if (bits < 15 || bits > 21 || (1u << bits) != win_size) return false;

  window_bits = bits;
  window_size = win_size;
  if (bits == 21) num_pos_slots = 50;
  else if (bits == 20) num_pos_slots = 42;
  else num_pos_slots = bits * 2;

  window = static_cast<uint8_t*>(std::calloc(1, window_size));
  if (!window) return false;

  reset();

  if (preload_window && preload_len > 0) {
    const size_t copy_len = std::min(preload_len, static_cast<size_t>(window_size));
    const size_t pad = window_size - copy_len;
    std::memcpy(window + pad, preload_window, copy_len);
  }
  return true;
}

void EhLzxStream::reset() {
  window_pos = 0;
  r0 = 1;
  r1 = 1;
  r2 = 1;
  block_type = 0;
  block_remaining = 0;
  header_read = false;
  intel_started = false;
  intel_filesize = 0;
  frames_decoded = 0;
  std::memset(main_lens, 0, sizeof(main_lens));
  std::memset(len_lens, 0, sizeof(len_lens));
  std::memset(aligned_lens, 0, sizeof(aligned_lens));
}

int EhLzxStream::decompress_chunk(const void* src, size_t src_len, void* dest, size_t dest_len) {
  BitReader br;
  br.init(static_cast<const uint8_t*>(src), src_len);

  auto* out = static_cast<uint8_t*>(dest);
  size_t out_pos = 0;
  const uint32_t num_main = 256u + (num_pos_slots << 3);

  if (!header_read) {
    uint32_t intel_flag = br.read(1);
    if (intel_flag) {
      uint32_t hi = br.read(16);
      uint32_t lo = br.read(16);
      intel_filesize = static_cast<int32_t>((hi << 16) | lo);
    } else {
      intel_filesize = 0;
    }
    header_read = true;
  }

  while (out_pos < dest_len) {
    const uint32_t frame_rem = static_cast<uint32_t>(std::min<size_t>(kLzxFrameSize, dest_len - out_pos));
    uint32_t frame_done = 0;
    const uint32_t frame_start_win = window_pos;

    while (frame_done < frame_rem) {
      if (block_remaining == 0) {
        if (block_type == 3 && (block_remaining & 1u)) {
        }
        block_type = br.read(3);
        uint32_t b_hi = br.read(16);
        uint32_t b_lo = br.read(8);
        block_remaining = (b_hi << 8) | b_lo;
        if (block_remaining == 0) return 2;

        if (block_type == 2) {
          for (uint32_t i = 0; i < kAlignedTreeNumSyms; ++i) {
            aligned_lens[i] = static_cast<uint8_t>(br.read(3));
          }
          if (!build_huff_table(kAlignedTreeNumSyms, 7, aligned_lens, aligned_table, aligned_left,
                                aligned_right)) {
            return 3;
          }
        }

        if (block_type == 1 || block_type == 2) {
          if (!read_lengths(br, main_lens, 0, 256)) return 4;
          if (!read_lengths(br, main_lens, 256, num_main)) return 5;
          if (!build_huff_table(num_main, 12, main_lens, main_table, main_left, main_right)) {
            return 6;
          }
          if (main_lens[0xE8] != 0) intel_started = true;

          if (!read_lengths(br, len_lens, 0, kLenTreeNumSyms)) return 7;
          if (!build_huff_table(kLenTreeNumSyms, 12, len_lens, len_table, len_left, len_right)) {
            return 8;
          }
        } else if (block_type == 3) {
          intel_started = true;
          br.ensure(16);
          if (br.bits_left > 16) br.ptr -= 2;
          br.bitbuf = 0;
          br.bits_left = 0;
          r0 = br.read_raw_u32_le();
          r1 = br.read_raw_u32_le();
          r2 = br.read_raw_u32_le();
        } else {
          return 9;
        }
      }

      uint32_t this_run = std::min(block_remaining, frame_rem - frame_done);
      if (block_type == 3) {
        const bool pad_odd = (block_remaining == this_run) && (block_remaining & 1u);
        for (uint32_t i = 0; i < this_run; ++i) {
          uint8_t b = (br.ptr < br.end) ? *br.ptr++ : 0;
          window[window_pos] = b;
          window_pos = (window_pos + 1u) & (window_size - 1u);
        }
        block_remaining -= this_run;
        frame_done += this_run;
        if (pad_odd && br.ptr < br.end) {
          br.ptr += 1;
        }
      } else {
        uint32_t run_left = this_run;
        while (run_left > 0) {
          uint32_t main_el =
              decode_huff(br, 12, num_main, main_lens, main_table, main_left, main_right);
          if (main_el < 256) {
            window[window_pos] = static_cast<uint8_t>(main_el);
            window_pos = (window_pos + 1u) & (window_size - 1u);
            --run_left;
            --block_remaining;
            ++frame_done;
          } else {
            main_el -= 256;
            uint32_t match_len = main_el & 7u;
            if (match_len == 7u) {
              match_len += decode_huff(br, 12, kLenTreeNumSyms, len_lens, len_table, len_left,
                                       len_right);
            }
            match_len += 2u;

            uint32_t match_off = main_el >> 3;
            if (match_off > 2u) {
              uint32_t extra = kExtraBits[match_off];
              if (block_type == 2 && extra >= 3u) {
                uint32_t verbatim = (extra > 3u) ? (br.read(static_cast<int>(extra - 3u)) << 3) : 0u;
                uint32_t aligned = decode_huff(br, 7, kAlignedTreeNumSyms, aligned_lens,
                                               aligned_table, aligned_left, aligned_right);
                match_off = kPositionBase[match_off] - 2u + verbatim + aligned;
              } else {
                uint32_t verbatim = extra ? br.read(static_cast<int>(extra)) : 0u;
                match_off = kPositionBase[match_off] - 2u + verbatim;
              }
              r2 = r1;
              r1 = r0;
              r0 = match_off;
            } else if (match_off == 0u) {
              match_off = r0;
            } else if (match_off == 1u) {
              match_off = r1;
              r1 = r0;
              r0 = match_off;
            } else {
              match_off = r2;
              r2 = r0;
              r0 = match_off;
            }

            if (match_len > run_left) return 10;

            uint32_t copy_src = (window_pos - match_off) & (window_size - 1u);
            for (uint32_t i = 0; i < match_len; ++i) {
              uint8_t b = window[copy_src];
              copy_src = (copy_src + 1u) & (window_size - 1u);
              window[window_pos] = b;
              window_pos = (window_pos + 1u) & (window_size - 1u);
            }
            run_left -= match_len;
            block_remaining -= match_len;
            frame_done += match_len;
          }
        }
      }
    }

    if (frame_start_win + frame_rem <= window_size) {
      std::memcpy(out + out_pos, window + frame_start_win, frame_rem);
    } else {
      uint32_t first_part = window_size - frame_start_win;
      std::memcpy(out + out_pos, window + frame_start_win, first_part);
      std::memcpy(out + out_pos + first_part, window, frame_rem - first_part);
    }

    if (intel_filesize != 0 && intel_started && frames_decoded < 32768u) {
      undo_e8_translation(out + out_pos, frame_rem, intel_filesize, frames_decoded * kLzxFrameSize);
    }
    ++frames_decoded;
    out_pos += frame_rem;

    if (out_pos < dest_len && block_type != 3) {
      br.align_to_16();
    }
  }

  return 0;
}

int EhLzxStream::decompress(const void* src, size_t src_len, void* dest, size_t dest_len) {
  return decompress_chunk(src, src_len, dest, dest_len);
}

int eh_lzx_decompress(const void* src, size_t src_len, void* dest, size_t dest_len,
                      uint32_t window_size, const void* window_data, size_t window_data_len) {
  EhLzxStream s;
  if (!s.init(window_size, window_data, window_data_len)) return 1;
  return s.decompress(src, src_len, dest, dest_len);
}

}
