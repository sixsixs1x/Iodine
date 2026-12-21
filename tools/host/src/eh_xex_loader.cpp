#include <eh_lzx.hpp>
#include <eh_xex_loader.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "crypto/TinySHA1.hpp"
#include "crypto/rijndael-alg-fst.c"
#include "crypto/rijndael-alg-fst.h"
#include "crypto/sha256.h"

namespace eh {

namespace {

inline uint16_t rd_be16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}
inline uint32_t rd_be32(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}
inline uint16_t rd_le16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}
inline uint32_t rd_le32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void aes_cbc_decrypt(const uint8_t key[16], const uint8_t* in, size_t len, uint8_t* out) noexcept {
  uint32_t rk[4 * (MAXNR + 1)];
  uint8_t iv[16]{};
  int nr = rijndaelKeySetupDec(rk, key, 128);
  for (size_t n = 0; n + 16 <= len; n += 16) {
    uint8_t ct[16];
    std::memcpy(ct, in + n, 16);
    rijndaelDecrypt(rk, nr, ct, out + n);
    for (int i = 0; i < 16; ++i) {
      out[n + i] ^= iv[i];
      iv[i] = ct[i];
    }
  }
}

void sha1_bytes(const void* data, size_t len, uint8_t out[20]) noexcept {
  sha1::SHA1 s;
  s.processBytes(data, len);
  s.finalize(out);
}

bool find_opt_in_buf(const uint8_t* hdr, size_t hdr_len, uint32_t key, uint32_t* out_val) noexcept {
  if (hdr_len < 24 || std::memcmp(hdr, "XEX2", 4) != 0) return false;
  uint32_t header_size = rd_be32(hdr + 8);
  uint32_t count = rd_be32(hdr + 20);
  if (header_size > hdr_len || 24u + count * 8u > header_size) return false;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t k = rd_be32(hdr + 24 + i * 8);
    if (k == key) {
      *out_val = rd_be32(hdr + 28 + i * 8);
      return true;
    }
  }
  return false;
}

int apply_lzxdelta_records(const uint8_t* patch_bytes, size_t patch_len, uint32_t window_size,
                           uint8_t* dest, size_t dest_cap) {
  const uint8_t* p = patch_bytes;
  const uint8_t* end = patch_bytes + patch_len;
  while (p + 12 <= end) {
    uint32_t old_addr = rd_be32(p + 0);
    uint32_t new_addr = rd_be32(p + 4);
    uint16_t uncomp_len = rd_be16(p + 8);
    uint16_t comp_len = rd_be16(p + 10);
    if (old_addr == 0 && new_addr == 0 && uncomp_len == 0 && comp_len == 0) break;

    if (static_cast<size_t>(new_addr) + uncomp_len > dest_cap) return 21;

    if (comp_len == 0) {
      std::memset(dest + new_addr, 0, uncomp_len);
      p += 12;
    } else if (comp_len == 1) {
      if (static_cast<size_t>(old_addr) + uncomp_len > dest_cap) return 22;
      std::memmove(dest + new_addr, dest + old_addr, uncomp_len);
      p += 12;
    } else {
      if (p + 12 + comp_len > end) return 23;
      if (static_cast<size_t>(old_addr) + uncomp_len > dest_cap) return 24;
      std::vector<uint8_t> old_copy(dest + old_addr, dest + old_addr + uncomp_len);
      int rc = eh_lzx_decompress(p + 12, comp_len, dest + new_addr, uncomp_len, window_size,
                                 old_copy.data(), old_copy.size());
      if (rc != 0) return 100 + rc;
      p += 12 + comp_len;
    }
  }
  return 0;
}

void parse_pe_sections(const uint8_t* image, size_t image_size, uint32_t base_addr,
                       std::vector<EhXexSection>& out) {
  out.clear();
  if (image_size < 64 || rd_le16(image) != 0x5A4Du) return;
  uint32_t lfanew = rd_le32(image + 0x3C);
  if (lfanew + 24 > image_size || rd_le32(image + lfanew) != 0x00004550u) return;
  uint16_t num_sec = rd_le16(image + lfanew + 6);
  uint16_t opt_size = rd_le16(image + lfanew + 20);
  size_t sec_off = lfanew + 24 + opt_size;
  for (uint16_t i = 0; i < num_sec && sec_off + 40 <= image_size; ++i, sec_off += 40) {
    EhXexSection s{};
    std::memcpy(s.name, image + sec_off, 8);
    s.name[8] = '\0';
    s.virtual_size = rd_le32(image + sec_off + 8);
    s.guest_addr = base_addr + rd_le32(image + sec_off + 12);
    s.flags = rd_le32(image + sec_off + 36);
    out.push_back(s);
  }
}

void parse_var_imports(const std::vector<uint8_t>& hdr, const uint8_t* image, uint32_t base_addr,
                       uint32_t image_size, std::vector<EhXexVarImport>& out) {
  out.clear();
  uint32_t imp_off = 0;
  if (!find_opt_in_buf(hdr.data(), hdr.size(), 0x000103FFu, &imp_off)) return;
  if (imp_off + 12 > hdr.size()) return;
  uint32_t string_table_size = rd_be32(hdr.data() + imp_off + 4);
  uint32_t lib_count = rd_be32(hdr.data() + imp_off + 8);
  const uint8_t* str_base = hdr.data() + imp_off + 12;
  std::vector<std::string> lib_names;
  {
    size_t pos = 0;
    while (pos < string_table_size && lib_names.size() < lib_count) {
      size_t start = pos;
      while (pos < string_table_size && str_base[pos] != 0) ++pos;
      lib_names.emplace_back(reinterpret_cast<const char*>(str_base + start), pos - start);
      while (pos < string_table_size && str_base[pos] == 0) ++pos;
    }
  }

  size_t lib_off = imp_off + 12 + string_table_size;
  for (uint32_t li = 0; li < lib_count && lib_off + 40 <= hdr.size(); ++li) {
    uint32_t rec_size = rd_be32(hdr.data() + lib_off + 0);
    uint16_t name_idx = rd_be16(hdr.data() + lib_off + 36);
    uint16_t count = rd_be16(hdr.data() + lib_off + 38);
    std::string lib_name = (name_idx < lib_names.size()) ? lib_names[name_idx] : "";
    const uint8_t* table = hdr.data() + lib_off + 40;
    for (uint16_t i = 0; i < count && lib_off + 40 + (i + 1) * 4 <= hdr.size(); ++i) {
      uint32_t guest_addr = rd_be32(table + i * 4);
      if (guest_addr < base_addr || guest_addr + 4 > base_addr + image_size) continue;
      uint32_t val = rd_be32(image + (guest_addr - base_addr));
      uint8_t rtype = static_cast<uint8_t>((val >> 24) & 0xFF);
      uint16_t ordinal = static_cast<uint16_t>(val & 0xFFFF);
      if (rtype == 0) {
        out.push_back({lib_name, ordinal, guest_addr});
      }
    }
    lib_off += rec_size;
  }
}

void verify_xex_pages(const std::vector<uint8_t>& hdr, const uint8_t* image, size_t image_size,
                      EhLoadedXex* info) {
  uint32_t sec_off = rd_be32(hdr.data() + 16);
  if (sec_off + 0x184 > hdr.size()) {
    info->pages_ok = false;
    return;
  }
  uint32_t flags = rd_be32(hdr.data() + sec_off + 0x10C);
  uint32_t page_sz = (flags & 0x10000000u) ? 0x1000u : 0x10000u;
  uint32_t count = rd_be32(hdr.data() + sec_off + 0x180);
  if (sec_off + 0x184 + count * 24u > hdr.size()) {
    info->pages_ok = false;
    return;
  }
  uint8_t expected[20];
  std::memcpy(expected, hdr.data() + sec_off + 0x114, 20);
  size_t off = 0;
  uint32_t ok = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint8_t* desc = hdr.data() + sec_off + 0x184 + i * 24u;
    uint32_t sz = (rd_be32(desc) >> 4) * page_sz;
    if (off + sz <= image_size) {
      sha1::SHA1 s;
      s.processBytes(image + off, sz);
      s.processBytes(desc, 24);
      uint8_t got[20];
      s.finalize(got);
      if (std::memcmp(got, expected, 20) == 0) ++ok;
    }
    std::memcpy(expected, desc + 4, 20);
    off += sz;
  }
  info->page_count = count;
  info->pages_verified = ok;
  info->pages_ok = (ok == count && off == image_size);
}

}

bool eh_xex_find_opt_header(const std::vector<uint8_t>& header, uint32_t key, uint32_t* out_val) {
  return find_opt_in_buf(header.data(), header.size(), key, out_val);
}

int eh_load_xex2_with_patch(const uint8_t* base_xex, size_t base_len, const uint8_t* patch_xexp,
                            size_t patch_len, const uint8_t retail_key[16],
                            uint8_t* guest_mem_base, std::vector<uint8_t>* out_image,
                            EhLoadedXex* out_info) {
  if (!base_xex || base_len < 24 || std::memcmp(base_xex, "XEX2", 4) != 0) return 1;
  uint32_t base_hdr_size = rd_be32(base_xex + 8);
  uint32_t base_sec_off = rd_be32(base_xex + 16);
  if (base_hdr_size > base_len || base_sec_off + 0x184 > base_hdr_size) return 2;

  std::vector<uint8_t> hdr(base_xex, base_xex + base_hdr_size);
  uint32_t image_size = rd_be32(hdr.data() + base_sec_off + 0x04);
  uint32_t load_addr = rd_be32(hdr.data() + base_sec_off + 0x110);

  uint8_t session_key[16];
  aes_cbc_decrypt(retail_key, hdr.data() + base_sec_off + 0x150, 16, session_key);

  uint32_t ffi_off = 0;
  if (!find_opt_in_buf(hdr.data(), hdr.size(), 0x000003FFu, &ffi_off)) return 3;
  uint16_t enc_type = rd_be16(hdr.data() + ffi_off + 4);
  uint16_t comp_type = rd_be16(hdr.data() + ffi_off + 6);

  const uint8_t* exe_src = base_xex + base_hdr_size;
  const size_t exe_len = base_len - base_hdr_size;

  std::vector<uint8_t> img(image_size, 0);

  if (comp_type == 2) {
    std::vector<uint8_t> dec;
    const uint8_t* blk_in = exe_src;
    if (enc_type == 1) {
      dec.resize(exe_len);
      aes_cbc_decrypt(session_key, exe_src, exe_len, dec.data());
      blk_in = dec.data();
    } else if (enc_type != 0) {
      return 4;
    }

    uint32_t win_size = rd_be32(hdr.data() + ffi_off + 8);
    uint32_t cur_blk_size = rd_be32(hdr.data() + ffi_off + 12);
    uint8_t cur_blk_hash[20];
    std::memcpy(cur_blk_hash, hdr.data() + ffi_off + 16, 20);

    std::vector<uint8_t> lzx_stream;
    lzx_stream.reserve(exe_len);
    const uint8_t* p = blk_in;
    const uint8_t* end = blk_in + exe_len;
    while (cur_blk_size != 0) {
      if (p + cur_blk_size > end) return 5;
      uint8_t got_hash[20];
      sha1_bytes(p, cur_blk_size, got_hash);
      if (std::memcmp(got_hash, cur_blk_hash, 20) != 0) return 6;
      const uint8_t* pnext = p + cur_blk_size;
      uint32_t next_blk_size = rd_be32(p);
      uint8_t next_blk_hash[20];
      std::memcpy(next_blk_hash, p + 4, 20);
      p += 24;
      while (p + 2 <= pnext) {
        uint16_t chunk_sz = rd_be16(p);
        p += 2;
        if (chunk_sz == 0) break;
        if (p + chunk_sz > pnext) return 7;
        lzx_stream.insert(lzx_stream.end(), p, p + chunk_sz);
        p += chunk_sz;
      }
      p = pnext;
      cur_blk_size = next_blk_size;
      std::memcpy(cur_blk_hash, next_blk_hash, 20);
    }

    int lzx_rc = eh_lzx_decompress(lzx_stream.data(), lzx_stream.size(), img.data(), img.size(),
                                   win_size);
    if (lzx_rc != 0) return 200 + lzx_rc;
  } else if (comp_type == 1) {
    uint32_t info_size = rd_be32(hdr.data() + ffi_off);
    uint32_t blk_count = (info_size - 8) / 8;
    const uint8_t* p = exe_src;
    size_t dst_off = 0;
    uint32_t rk[4 * (MAXNR + 1)];
    uint8_t iv[16]{};
    int nr = rijndaelKeySetupDec(rk, session_key, 128);
    for (uint32_t n = 0; n < blk_count; ++n) {
      uint32_t dsz = rd_be32(hdr.data() + ffi_off + 8 + n * 8);
      uint32_t zsz = rd_be32(hdr.data() + ffi_off + 12 + n * 8);
      if (dst_off + dsz > img.size()) return 8;
      if (enc_type == 0) {
        std::memcpy(img.data() + dst_off, p, dsz);
      } else {
        for (size_t m = 0; m + 16 <= dsz; m += 16) {
          uint8_t ct[16];
          std::memcpy(ct, p + m, 16);
          rijndaelDecrypt(rk, nr, ct, img.data() + dst_off + m);
          for (int i = 0; i < 16; ++i) {
            img[dst_off + m + i] ^= iv[i];
            iv[i] = ct[i];
          }
        }
      }
      p += dsz;
      dst_off += dsz + zsz;
    }
  } else if (comp_type == 0) {
    size_t copy_len = std::min(exe_len, img.size());
    if (enc_type == 0) {
      std::memcpy(img.data(), exe_src, copy_len);
    } else {
      aes_cbc_decrypt(session_key, exe_src, copy_len, img.data());
    }
  } else {
    return 9;
  }

  if (patch_xexp && patch_len >= 24) {
    if (std::memcmp(patch_xexp, "XEX2", 4) != 0) return 30;
    uint32_t phdr_size = rd_be32(patch_xexp + 8);
    uint32_t psec_off = rd_be32(patch_xexp + 16);
    if (phdr_size > patch_len || psec_off + 0x184 > phdr_size) return 31;

    uint32_t pdesc_off = 0;
    uint32_t pffi_off = 0;
    if (!find_opt_in_buf(patch_xexp, phdr_size, 0x000005FFu, &pdesc_off)) return 32;
    if (!find_opt_in_buf(patch_xexp, phdr_size, 0x000003FFu, &pffi_off)) return 33;

    const uint8_t* pd = patch_xexp + pdesc_off;
    uint32_t pd_size = rd_be32(pd + 0);
    uint32_t hdr_target_size = rd_be32(pd + 48);
    uint32_t hdr_src_off = rd_be32(pd + 52);
    uint32_t hdr_src_size = rd_be32(pd + 56);
    uint32_t hdr_dst_off = rd_be32(pd + 60);
    uint32_t img_src_off = rd_be32(pd + 64);
    uint32_t img_src_size = rd_be32(pd + 68);
    uint32_t img_dst_off = rd_be32(pd + 72);

    size_t work_hdr_size = std::max<size_t>(hdr.size(), hdr_target_size);
    if (hdr_dst_off + hdr_src_size > work_hdr_size) work_hdr_size = hdr_dst_off + hdr_src_size;
    hdr.resize(work_hdr_size, 0);
    if (hdr_src_off != 0) {
      std::memmove(hdr.data() + hdr_dst_off, hdr.data() + hdr_src_off, hdr_src_size);
    }
    if (hdr_target_size < hdr.size()) {
      std::memset(hdr.data() + hdr_target_size, 0, hdr.size() - hdr_target_size);
    }

    uint32_t pwin_size = rd_be32(patch_xexp + pffi_off + 8);
    if (pd_size < 76 + 12) return 34;
    int hrc = apply_lzxdelta_records(pd + 76, pd_size - 76, pwin_size, hdr.data(), hdr.size());
    if (hrc != 0) return 300 + hrc;
    hdr.resize(hdr_target_size);

    uint32_t new_sec_off = rd_be32(hdr.data() + 16);
    uint32_t new_image_size = rd_be32(hdr.data() + new_sec_off + 0x04);
    uint32_t new_load_addr = rd_be32(hdr.data() + new_sec_off + 0x110);
    if (new_load_addr != load_addr) return 35;

    uint8_t orig_session_key[16];
    std::memcpy(orig_session_key, session_key, 16);
    aes_cbc_decrypt(retail_key, hdr.data() + new_sec_off + 0x150, 16, session_key);
    uint8_t patch_session_key[16];
    aes_cbc_decrypt(session_key, patch_xexp + psec_off + 0x150, 16, patch_session_key);

    uint8_t test_key[16];
    aes_cbc_decrypt(session_key, pd + 32, 16, test_key);
    if (std::memcmp(test_key, orig_session_key, 16) != 0) return 36;

    const size_t pdata_len = patch_len - phdr_size;
    std::vector<uint8_t> pdec;
    const uint8_t* pbuf = patch_xexp + phdr_size;
    uint16_t penc_type = rd_be16(patch_xexp + pffi_off + 4);
    if (penc_type == 1) {
      pdec.resize(pdata_len);
      aes_cbc_decrypt(patch_session_key, pbuf, pdata_len, pdec.data());
      pbuf = pdec.data();
    } else if (penc_type != 0) {
      return 37;
    }

    size_t orig_img_size = img.size();
    if (new_image_size > img.size()) img.resize(new_image_size, 0);
    if (img_src_off != 0) {
      std::memmove(img.data() + img_dst_off, img.data() + img_src_off, img_src_size);
    }
    uint32_t img_target_end = img_dst_off + img_src_size;
    if (img_target_end < orig_img_size) {
      std::memset(img.data() + img_target_end, 0, orig_img_size - img_target_end);
    }

    uint32_t cur_blk_size = rd_be32(patch_xexp + pffi_off + 12);
    uint8_t cur_blk_hash[20];
    std::memcpy(cur_blk_hash, patch_xexp + pffi_off + 16, 20);
    const uint8_t* p = pbuf;
    const uint8_t* pend = pbuf + pdata_len;
    while (cur_blk_size != 0) {
      if (p + cur_blk_size > pend) return 38;
      uint8_t got_hash[20];
      sha1_bytes(p, cur_blk_size, got_hash);
      if (std::memcmp(got_hash, cur_blk_hash, 20) != 0) return 39;
      uint32_t next_blk_size = rd_be32(p);
      uint8_t next_blk_hash[20];
      std::memcpy(next_blk_hash, p + 4, 20);
      int irc = apply_lzxdelta_records(p + 24, cur_blk_size - 24, pwin_size, img.data(), img.size());
      if (irc != 0) return 400 + irc;
      p += cur_blk_size;
      cur_blk_size = next_blk_size;
      std::memcpy(cur_blk_hash, next_blk_hash, 20);
    }
    img.resize(new_image_size);
    image_size = new_image_size;
  }

  EhLoadedXex info{};
  info.base_address = load_addr;
  info.image_size = image_size;
  find_opt_in_buf(hdr.data(), hdr.size(), 0x00010100u, &info.entry_point);
  uint32_t stack_sz = 0;
  if (find_opt_in_buf(hdr.data(), hdr.size(), 0x00020200u, &stack_sz) && stack_sz != 0) {
    info.default_stack_size = stack_sz;
  }
  uint32_t exec_off = 0;
  if (find_opt_in_buf(hdr.data(), hdr.size(), 0x00040006u, &exec_off) && exec_off + 24 <= hdr.size()) {
    info.media_id = rd_be32(hdr.data() + exec_off + 0);
    info.version = rd_be32(hdr.data() + exec_off + 4);
    info.title_id = rd_be32(hdr.data() + exec_off + 12);
  }
  uint32_t tls_off = 0;
  if (find_opt_in_buf(hdr.data(), hdr.size(), 0x00020104u, &tls_off) && tls_off + 16 <= hdr.size()) {
    info.tls.slot_count = rd_be32(hdr.data() + tls_off + 0);
    info.tls.raw_data_address = rd_be32(hdr.data() + tls_off + 4);
    info.tls.data_size = rd_be32(hdr.data() + tls_off + 8);
    info.tls.raw_data_size = rd_be32(hdr.data() + tls_off + 12);
  }

  sha256::SHA256 sha;
  sha.add(img.data(), img.size());
  sha.getHash(info.image_sha256);

  verify_xex_pages(hdr, img.data(), img.size(), &info);
  parse_pe_sections(img.data(), img.size(), load_addr, info.pe_sections);
  uint32_t res_off = 0;
  if (find_opt_in_buf(hdr.data(), hdr.size(), 0x000002FFu, &res_off) && res_off + 4 <= hdr.size()) {
    uint32_t res_total = rd_be32(hdr.data() + res_off);
    if (res_total >= 4 && res_off + res_total <= hdr.size()) {
      uint32_t count = (res_total - 4u) / 16u;
      for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* e = hdr.data() + res_off + 4u + i * 16u;
        EhXexSection s{};
        std::memcpy(s.name, e, 8);
        s.name[8] = '\0';
        s.guest_addr = rd_be32(e + 8);
        s.virtual_size = rd_be32(e + 12);
        info.pe_sections.push_back(s);
      }
    }
  }
  parse_var_imports(hdr, img.data(), load_addr, image_size, info.var_imports);

  {
    uint32_t final_sec_off = rd_be32(hdr.data() + 16);
    if (final_sec_off + 0x164 <= hdr.size()) {
      uint32_t exp_va = rd_be32(hdr.data() + final_sec_off + 0x160);
      if (exp_va >= load_addr && exp_va - load_addr + 0x2C <= img.size()) {
        const uint8_t* et = img.data() + (exp_va - load_addr);
        uint32_t img_base_hi = rd_be32(et + 0x20) << 16;
        uint32_t count = rd_be32(et + 0x24);
        uint32_t ord_base = rd_be32(et + 0x28);
        if (exp_va - load_addr + 0x2C + count * 4u <= img.size()) {
          for (uint32_t i = 0; i < count; ++i) {
            uint32_t off = rd_be32(et + 0x2C + i * 4u);
            if (off != 0) {
              info.exports_by_ordinal[ord_base + i] = img_base_hi + off;
            }
          }
        }
      }
    }
    uint32_t pe_exp_off = 0;
    if (find_opt_in_buf(hdr.data(), hdr.size(), 0x00E10402u, &pe_exp_off) &&
        pe_exp_off + 8 <= hdr.size()) {
      uint32_t dir_rva = rd_be32(hdr.data() + pe_exp_off + 0);
      if (dir_rva + 40 <= img.size()) {
        const uint8_t* e = img.data() + dir_rva;
        uint32_t ord_base = rd_le32(e + 16);
        uint32_t num_funcs = rd_le32(e + 20);
        uint32_t num_names = rd_le32(e + 24);
        uint32_t rva_funcs = rd_le32(e + 28);
        uint32_t rva_names = rd_le32(e + 32);
        uint32_t rva_ords = rd_le32(e + 36);
        auto get_ptr = [&](uint32_t rel) -> const uint8_t* {
          if (dir_rva + rel < img.size()) return img.data() + dir_rva + rel;
          if (rel < img.size()) return img.data() + rel;
          return nullptr;
        };
        const uint8_t* fn_tbl = get_ptr(rva_funcs);
        const uint8_t* nm_tbl = get_ptr(rva_names);
        const uint8_t* or_tbl = get_ptr(rva_ords);
        if (fn_tbl) {
          for (uint32_t i = 0; i < num_funcs; ++i) {
            uint32_t fn_rva = rd_le32(fn_tbl + i * 4u);
            if (fn_rva && info.exports_by_ordinal.find(ord_base + i) == info.exports_by_ordinal.end()) {
              info.exports_by_ordinal[ord_base + i] = load_addr + fn_rva;
            }
          }
        }
        if (fn_tbl && nm_tbl && or_tbl) {
          for (uint32_t i = 0; i < num_names; ++i) {
            uint32_t nm_rel = rd_le32(nm_tbl + i * 4u);
            uint16_t ord_idx = rd_le16(or_tbl + i * 2u);
            const char* nm = reinterpret_cast<const char*>(get_ptr(nm_rel));
            if (nm && ord_idx < num_funcs) {
              uint32_t fn_rva = rd_le32(fn_tbl + ord_idx * 4u);
              if (fn_rva) info.exports_by_name[nm] = load_addr + fn_rva;
            }
          }
        }
      }
    }
  }

  info.patched_header = std::move(hdr);

  if (out_image) {
    *out_image = std::move(img);
  } else {
    std::memcpy(reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(guest_mem_base) + load_addr),
                img.data(), img.size());
  }
  if (out_info) *out_info = std::move(info);
  return 0;
}

uint64_t eh_compute_folded_hash(const uint8_t* guest_mem_base, uint32_t base_addr,
                                const uint8_t* alt_image, size_t alt_size,
                                const void* folded_ranges_ptr) {
  struct Range {
    uint32_t guest;
    uint32_t size;
  };
  const auto* ranges = static_cast<const Range*>(folded_ranges_ptr);
  uint64_t hash = 0xCBF29CE484222325ull;
  for (size_t i = 0; ranges[i].size != 0; ++i) {
    const uint8_t* src = nullptr;
    if (alt_image && ranges[i].guest >= base_addr &&
        ranges[i].guest - base_addr + ranges[i].size <= alt_size) {
      src = alt_image + (ranges[i].guest - base_addr);
    } else if (!alt_image) {
      src = reinterpret_cast<const uint8_t*>(
          reinterpret_cast<uintptr_t>(guest_mem_base) + ranges[i].guest);
    }
    if (!src) return 0;
    for (uint32_t j = 0; j < ranges[i].size; ++j) {
      hash ^= src[j];
      hash *= 0x100000001B3ull;
    }
  }
  return hash;
}

}
