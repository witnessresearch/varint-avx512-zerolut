// fuzz_guardpage.cpp
// Brutal Zero-Trust Safety & Differential Fuzz Torture Harness
//   1. Exact upstream google/protobuf edge cases, malformed/overlong (>5B u32
//      wire truncation, >10B rejection, truncated streams, empty buffers)
//   2. Exhaustive 65,536 (2^16) continuation-bit mask test (16B & 80B) x 4 types
//      placed directly against a PROT_NONE mmap guard page
//   3. N differential decode + encode fuzz cases on PROT_NONE guard pages

#include "avx512_varint_zerolut.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct GuardBuffer {
  uint8_t* base = nullptr;
  size_t page_sz = 0;
  size_t rw_bytes = 0;

  explicit GuardBuffer(size_t num_rw_pages = 4) {
    page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    rw_bytes = num_rw_pages * page_sz;
    void* p = mmap(nullptr, rw_bytes + page_sz, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      std::perror("mmap");
      std::exit(1);
    }
    if (mprotect(static_cast<uint8_t*>(p) + rw_bytes, page_sz, PROT_NONE) != 0) {
      std::perror("mprotect");
      std::exit(1);
    }
    base = static_cast<uint8_t*>(p);
  }

  ~GuardBuffer() {
    if (base) munmap(base, rw_bytes + page_sz);
  }

  uint8_t* end_aligned(size_t len) const { return base + rw_bytes - len; }
};

template <typename T, bool FusedZigZag>
static bool ref_decode_all(const uint8_t* data, size_t len,
                           std::vector<T>& out) {
  out.clear();
  const char* p = reinterpret_cast<const char*>(data);
  const char* end = p + len;
  while (p < end) {
    if constexpr (sizeof(T) == 4) {
      uint32_t v = 0;
      if (!avx512_varint::scalar::decode_one_u32<FusedZigZag>(p, end, v))
        return false;
      out.push_back(static_cast<T>(v));
    } else {
      uint64_t v = 0;
      if (!avx512_varint::scalar::decode_one_u64<FusedZigZag>(p, end, v))
        return false;
      out.push_back(static_cast<T>(v));
    }
  }
  return true;
}

static void check_decode_all4(const GuardBuffer& gb, const uint8_t* data,
                              size_t len, const char* tag) {
  uint8_t* gptr = gb.end_aligned(len);
  if (len > 0) std::memcpy(gptr, data, len);
  const char* cp = reinterpret_cast<const char*>(gptr);
  const char* ce = cp + len;

  std::vector<uint32_t> ref_u32, got_u32(len + 64, 0);
  std::vector<int32_t> ref_s32, got_s32(len + 64, 0);
  std::vector<uint64_t> ref_u64, got_u64(len + 64, 0);
  std::vector<int64_t> ref_s64, got_s64(len + 64, 0);

  bool ok_r_u32 = ref_decode_all<uint32_t, false>(gptr, len, ref_u32);
  auto r_u32 = avx512_varint::decode_packed_varint32_avx512(cp, ce, got_u32.data());
  if (ok_r_u32 != r_u32.ok ||
      (ok_r_u32 && (r_u32.count != ref_u32.size() ||
                    (!ref_u32.empty() && std::memcmp(got_u32.data(), ref_u32.data(), ref_u32.size() * 4) != 0)))) {
    std::fprintf(stderr, "FAIL u32 [%s] len=%zu ok=(%d vs %d) cnt=(%zu vs %zu)\n",
                 tag, len, ok_r_u32, r_u32.ok, ref_u32.size(), r_u32.count);
    std::exit(1);
  }

  bool ok_r_s32 = ref_decode_all<int32_t, true>(gptr, len, ref_s32);
  auto r_s32 = avx512_varint::decode_packed_sint32_avx512(cp, ce, got_s32.data());
  if (ok_r_s32 != r_s32.ok ||
      (ok_r_s32 && (r_s32.count != ref_s32.size() ||
                    (!ref_s32.empty() && std::memcmp(got_s32.data(), ref_s32.data(), ref_s32.size() * 4) != 0)))) {
    std::fprintf(stderr, "FAIL s32 [%s] len=%zu\n", tag, len);
    std::exit(1);
  }

  bool ok_r_u64 = ref_decode_all<uint64_t, false>(gptr, len, ref_u64);
  auto r_u64 = avx512_varint::decode_packed_varint64_avx512(cp, ce, got_u64.data());
  if (ok_r_u64 != r_u64.ok ||
      (ok_r_u64 && (r_u64.count != ref_u64.size() ||
                    (!ref_u64.empty() && std::memcmp(got_u64.data(), ref_u64.data(), ref_u64.size() * 8) != 0)))) {
    std::fprintf(stderr, "FAIL u64 [%s] len=%zu ok=(%d vs %d) cnt=(%zu vs %zu)\n",
                 tag, len, ok_r_u64, r_u64.ok, ref_u64.size(), r_u64.count);
    std::exit(1);
  }

  bool ok_r_s64 = ref_decode_all<int64_t, true>(gptr, len, ref_s64);
  auto r_s64 = avx512_varint::decode_packed_sint64_avx512(cp, ce, got_s64.data());
  if (ok_r_s64 != r_s64.ok ||
      (ok_r_s64 && (r_s64.count != ref_s64.size() ||
                    (!ref_s64.empty() && std::memcmp(got_s64.data(), ref_s64.data(), ref_s64.size() * 8) != 0)))) {
    std::fprintf(stderr, "FAIL s64 [%s] len=%zu\n", tag, len);
    std::exit(1);
  }
}

static void check_encode_guard(const GuardBuffer& gb_in, const GuardBuffer& gb_out,
                               const std::vector<uint32_t>& u32s,
                               const std::vector<uint64_t>& u64s) {
  {
    std::vector<uint8_t> ref;
    ref.reserve(u32s.size() * 5);
    uint8_t tmp[16];
    for (uint32_t v : u32s) {
      uint8_t* e = avx512_varint::scalar::encode_one_u32(v, tmp);
      ref.insert(ref.end(), tmp, e);
    }
    uint8_t* in_p = gb_in.end_aligned(u32s.size() * 4);
    if (!u32s.empty()) std::memcpy(in_p, u32s.data(), u32s.size() * 4);
    uint8_t* out_p = gb_out.end_aligned(ref.size());
    uint8_t* end_p = avx512_varint::encode_packed_varint32_avx512(
        reinterpret_cast<const uint32_t*>(in_p), u32s.size(), out_p);
    if (static_cast<size_t>(end_p - out_p) != ref.size() ||
        (!ref.empty() && std::memcmp(out_p, ref.data(), ref.size()) != 0)) {
      std::fprintf(stderr, "FAIL enc u32 n=%zu\n", u32s.size());
      std::exit(1);
    }
  }
  {
    std::vector<uint8_t> ref;
    ref.reserve(u32s.size() * 5);
    uint8_t tmp[16];
    for (uint32_t uv : u32s) {
      int32_t sv = static_cast<int32_t>(uv);
      uint8_t* e = avx512_varint::scalar::encode_one_u32(
          avx512_varint::scalar::zigzag_encode32(sv), tmp);
      ref.insert(ref.end(), tmp, e);
    }
    uint8_t* in_p = gb_in.end_aligned(u32s.size() * 4);
    if (!u32s.empty()) std::memcpy(in_p, u32s.data(), u32s.size() * 4);
    uint8_t* out_p = gb_out.end_aligned(ref.size());
    uint8_t* end_p = avx512_varint::encode_packed_sint32_avx512(
        reinterpret_cast<const int32_t*>(in_p), u32s.size(), out_p);
    if (static_cast<size_t>(end_p - out_p) != ref.size() ||
        (!ref.empty() && std::memcmp(out_p, ref.data(), ref.size()) != 0)) {
      std::fprintf(stderr, "FAIL enc s32 n=%zu\n", u32s.size());
      std::exit(1);
    }
  }
  {
    std::vector<uint8_t> ref;
    ref.reserve(u64s.size() * 10);
    uint8_t tmp[16];
    for (uint64_t v : u64s) {
      uint8_t* e = avx512_varint::scalar::encode_one_u64(v, tmp);
      ref.insert(ref.end(), tmp, e);
    }
    uint8_t* in_p = gb_in.end_aligned(u64s.size() * 8);
    if (!u64s.empty()) std::memcpy(in_p, u64s.data(), u64s.size() * 8);
    uint8_t* out_p = gb_out.end_aligned(ref.size());
    uint8_t* end_p = avx512_varint::encode_packed_varint64_avx512(
        reinterpret_cast<const uint64_t*>(in_p), u64s.size(), out_p);
    if (static_cast<size_t>(end_p - out_p) != ref.size() ||
        (!ref.empty() && std::memcmp(out_p, ref.data(), ref.size()) != 0)) {
      std::fprintf(stderr, "FAIL enc u64 n=%zu\n", u64s.size());
      std::exit(1);
    }
  }
  {
    std::vector<uint8_t> ref;
    ref.reserve(u64s.size() * 10);
    uint8_t tmp[16];
    for (uint64_t uv : u64s) {
      int64_t sv = static_cast<int64_t>(uv);
      uint8_t* e = avx512_varint::scalar::encode_one_u64(
          avx512_varint::scalar::zigzag_encode64(sv), tmp);
      ref.insert(ref.end(), tmp, e);
    }
    uint8_t* in_p = gb_in.end_aligned(u64s.size() * 8);
    if (!u64s.empty()) std::memcpy(in_p, u64s.data(), u64s.size() * 8);
    uint8_t* out_p = gb_out.end_aligned(ref.size());
    uint8_t* end_p = avx512_varint::encode_packed_sint64_avx512(
        reinterpret_cast<const int64_t*>(in_p), u64s.size(), out_p);
    if (static_cast<size_t>(end_p - out_p) != ref.size() ||
        (!ref.empty() && std::memcmp(out_p, ref.data(), ref.size()) != 0)) {
      std::fprintf(stderr, "FAIL enc s64 n=%zu\n", u64s.size());
      std::exit(1);
    }
  }
}

int main(int argc, char** argv) {
  size_t fuzz_cases = (argc > 1) ? std::strtoull(argv[1], nullptr, 10) : 1000000;
  GuardBuffer gb_in(4), gb_out(4);

  std::printf("[1/4] Testing upstream Protobuf edge cases, malformed/overlong, & guard-page boundaries...\n");
  check_decode_all4(gb_in, nullptr, 0, "empty");
  { uint8_t b[1] = {0x80}; check_decode_all4(gb_in, b, 1, "trunc1"); }
  {
    uint8_t b[10] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01};
    check_decode_all4(gb_in, b, 10, "u64_max");
  }
  {
    uint8_t b[10] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F};
    check_decode_all4(gb_in, b, 10, "u64_noncanon10");
  }
  {
    uint8_t b[11] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01};
    check_decode_all4(gb_in, b, 11, "overlong11");
    std::vector<uint8_t> long_bad(80, 0x01);
    std::memcpy(long_bad.data() + 17, b, 11);
    check_decode_all4(gb_in, long_bad.data(), long_bad.size(), "overlong11_in_80B");
  }
  for (int vlen = 5; vlen <= 10; ++vlen) {
    std::vector<uint8_t> buf(80, 0x05);
    for (int j = 0; j < vlen - 1; ++j) buf[10 + j] = static_cast<uint8_t>(0x80 | (j + 1));
    buf[10 + vlen - 1] = 0x01;
    check_decode_all4(gb_in, buf.data(), buf.size(), "wire_trunc_u32");
  }
  {
    std::vector<uint32_t> e32 = {
        0, 1, 127, 128, 16383, 16384, (1u << 21) - 1, 1u << 21,
        (1u << 28) - 1, 1u << 28, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu,
        0, 42, 127, 128, 0xFFFFFFFFu, 1, 2, 3};
    std::vector<uint64_t> e64 = {
        0, 1, 127, 128, (1ull << 28) - 1, 1ull << 28, (1ull << 56) - 1,
        1ull << 56, (1ull << 63) - 1, 1ull << 63, 0xFFFFFFFFFFFFFFFFull,
        0, 1, 2, 3, 4, 5, 6, 7};
    check_encode_guard(gb_in, gb_out, {}, {});
    check_encode_guard(gb_in, gb_out, e32, e64);
  }
  std::printf("      PASS: All edge cases, malformed/overlong, and encoder boundaries.\n");

  std::printf("[2/4] Exhaustively testing all 65,536 (2^16) continuation-bit masks on PROT_NONE guard page...\n");
  for (uint32_t mask = 0; mask < 65536; ++mask) {
    uint8_t b16[16];
    uint8_t b80[80];
    for (int i = 0; i < 16; ++i) {
      uint8_t payload = static_cast<uint8_t>((i * 19 + 7) & 0x7F);
      b16[i] = static_cast<uint8_t>(payload | (((mask >> i) & 1u) ? 0x80u : 0x00u));
    }
    check_decode_all4(gb_in, b16, 16, "mask16");
    for (int k = 0; k < 5; ++k) std::memcpy(b80 + k * 16, b16, 16);
    check_decode_all4(gb_in, b80, 80, "mask80");
  }
  std::printf("      PASS: All 65,536 x 2 = 131,072 mask configurations x 4 types (u32/s32/u64/s64).\n");

  std::printf("[3/4] Running %zu differential fuzz cases (decode + encode) on PROT_NONE guard pages...\n",
              fuzz_cases);
  std::mt19937_64 rng(0xC0FFEE20261228ULL);
  std::vector<uint8_t> wire;
  std::vector<uint32_t> vals32;
  std::vector<uint64_t> vals64;
  wire.reserve(256);
  vals32.reserve(64);
  vals64.reserve(64);

  for (size_t tc = 0; tc < fuzz_cases; ++tc) {
    size_t mode = tc & 3u;
    if (mode == 0) {
      size_t n = rng() % 41;
      vals32.resize(n);
      wire.clear();
      uint8_t tmp[16];
      uint64_t p_all1 = rng() & 7u;
      for (size_t i = 0; i < n; ++i) {
        uint32_t v;
        if (p_all1 == 0) {
          v = static_cast<uint32_t>(rng() & 0x7Fu);
        } else {
          int shift = static_cast<int>((rng() % 5) * 7);
          v = static_cast<uint32_t>(rng()) >> (32 - std::min(32, shift + 7));
        }
        vals32[i] = v;
        uint8_t* e = avx512_varint::scalar::encode_one_u32(v, tmp);
        wire.insert(wire.end(), tmp, e);
      }
      check_decode_all4(gb_in, wire.data(), wire.size(), "fuzz_u32");
      vals64.assign(vals32.begin(), vals32.end());
      check_encode_guard(gb_in, gb_out, vals32, vals64);
    } else if (mode == 1) {
      size_t n = rng() % 33;
      vals64.resize(n);
      vals32.resize(n);
      wire.clear();
      uint8_t tmp[16];
      for (size_t i = 0; i < n; ++i) {
        int bits = 1 + static_cast<int>(rng() % 64);
        uint64_t mask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);
        uint64_t v = rng() & mask;
        vals64[i] = v;
        vals32[i] = static_cast<uint32_t>(v);
        uint8_t* e = avx512_varint::scalar::encode_one_u64(v, tmp);
        wire.insert(wire.end(), tmp, e);
      }
      check_decode_all4(gb_in, wire.data(), wire.size(), "fuzz_u64");
      check_encode_guard(gb_in, gb_out, vals32, vals64);
    } else {
      size_t len = rng() % 140;
      wire.resize(len);
      for (size_t i = 0; i < len; ++i) wire[i] = static_cast<uint8_t>(rng());
      check_decode_all4(gb_in, wire.data(), wire.size(), "fuzz_raw");
    }
  }
  std::printf("      PASS: %zu / %zu differential fuzz cases (0 mismatches, 0 SIGSEGVs).\n",
              fuzz_cases, fuzz_cases);
  std::printf("[4/4] ALL ZERO-TRUST SAFETY & DIFFERENTIAL FUZZ CHECKS PASSED!\n");
  return 0;
}
