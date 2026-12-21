#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace eh {

struct EhXexTlsInfo {
  uint32_t slot_count = 0;
  uint32_t raw_data_address = 0;
  uint32_t data_size = 0;
  uint32_t raw_data_size = 0;
};

struct EhXexVarImport {
  std::string library;
  uint16_t ordinal = 0;
  uint32_t slot_guest_addr = 0;
};

struct EhXexSection {
  char name[9]{};
  uint32_t guest_addr = 0;
  uint32_t virtual_size = 0;
  uint32_t flags = 0;
};

struct EhLoadedXex {
  uint32_t base_address = 0;
  uint32_t image_size = 0;
  uint32_t entry_point = 0;
  uint32_t default_stack_size = 0x40000;
  uint32_t title_id = 0;
  uint32_t media_id = 0;
  uint32_t version = 0;
  uint32_t page_count = 0;
  uint32_t pages_verified = 0;
  bool pages_ok = false;
  EhXexTlsInfo tls{};
  std::vector<uint8_t> patched_header;
  std::vector<EhXexVarImport> var_imports;
  std::vector<EhXexSection> pe_sections;
  std::unordered_map<uint32_t, uint32_t> exports_by_ordinal;
  std::unordered_map<std::string, uint32_t> exports_by_name;
  uint8_t image_sha256[32]{};
};

int eh_load_xex2_with_patch(const uint8_t* base_xex, size_t base_len, const uint8_t* patch_xexp,
                            size_t patch_len, const uint8_t retail_key[16],
                            uint8_t* guest_mem_base, std::vector<uint8_t>* out_image,
                            EhLoadedXex* out_info);

bool eh_xex_find_opt_header(const std::vector<uint8_t>& header, uint32_t key, uint32_t* out_val);

uint64_t eh_compute_folded_hash(const uint8_t* guest_mem_base, uint32_t base_addr,
                                const uint8_t* alt_image, size_t alt_size,
                                const void* folded_ranges_ptr);

}
