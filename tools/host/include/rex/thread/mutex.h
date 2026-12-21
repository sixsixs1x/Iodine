#pragma once
#include <cstdint>
#include <mutex>

namespace rex::thread {

class global_critical_region {
 public:
  static std::recursive_mutex& mutex() noexcept;
  static uint32_t GuestCheck() noexcept;
  static void GuestEnter() noexcept;
  static void GuestEnterReservation() noexcept;
  static void GuestLeave() noexcept;
};

}
