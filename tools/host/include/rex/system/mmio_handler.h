#pragma once
#include <cstdint>

namespace rex::runtime {

class MMIOHandler {
 public:
  static MMIOHandler* global_handler() noexcept;
  bool CheckLoad(uint32_t addr, uint32_t* out_value) noexcept;
  bool CheckStore(uint32_t addr, uint32_t value) noexcept;
};

}
