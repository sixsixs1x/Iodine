// SPDX-License-Identifier: LGPL-2.1-only
// Based on the LZX decoder in libmspack, (C) 2003-2023 Stuart Caie. Modified for Iodine in 2026. See NOTICE.
#pragma once

#include <cstddef>
#include <cstdint>

namespace eh {

struct EhLzxStream {
  uint8_t* window = nullptr;
  uint32_t window_size = 0;
  uint32_t window_pos = 0;
  uint32_t window_bits = 15;
  uint32_t num_pos_slots = 30;
  uint32_t r0 = 1, r1 = 1, r2 = 1;
  uint32_t block_type = 0;
  uint32_t block_remaining = 0;
  bool header_read = false;
  bool intel_started = false;
  int32_t intel_filesize = 0;
  uint32_t frames_decoded = 0;

  uint8_t main_lens[256 + 50 * 8]{};
  uint8_t len_lens[249]{};
  uint8_t aligned_lens[8]{};

  uint16_t main_table[1 << 12]{};
  uint16_t main_left[2 * (256 + 50 * 8)]{};
  uint16_t main_right[2 * (256 + 50 * 8)]{};

  uint16_t len_table[1 << 12]{};
  uint16_t len_left[2 * 249]{};
  uint16_t len_right[2 * 249]{};

  uint16_t aligned_table[1 << 7]{};
  uint16_t aligned_left[2 * 8]{};
  uint16_t aligned_right[2 * 8]{};

  EhLzxStream() = default;
  ~EhLzxStream();
  EhLzxStream(const EhLzxStream&) = delete;
  EhLzxStream& operator=(const EhLzxStream&) = delete;

  bool init(uint32_t win_size, const void* preload_window = nullptr, size_t preload_len = 0);
  void reset();
  int decompress(const void* src, size_t src_len, void* dest, size_t dest_len);
  int decompress_chunk(const void* src, size_t src_len, void* dest, size_t dest_len);
};

int eh_lzx_decompress(const void* src, size_t src_len, void* dest, size_t dest_len,
                      uint32_t window_size, const void* window_data = nullptr,
                      size_t window_data_len = 0);

}
