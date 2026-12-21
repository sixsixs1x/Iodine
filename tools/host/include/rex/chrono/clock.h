#pragma once
#include <cstdint>

namespace rex::chrono {
class Clock {
 public:
  static uint64_t QueryGuestTickCount() noexcept;
  static uint64_t QueryGuestSystemTime() noexcept;
  static uint64_t QueryHostUptimeMillis() noexcept;
};
}
