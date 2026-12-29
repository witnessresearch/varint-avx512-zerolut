// bench_varint.cpp
// Honest, hardware-PMU-instrumented benchmark comparing:
//   1. Live upstream google/protobuf (bc086f01bc0c909ddc18254ac40f7a6047ba5eed)
//      production VarintParse/VarintParseSlow (decode) & UnsafeVarint (encode)
//   2. Daniel Lemire / MaskedVByte-style 12-bit LUT pshufb SIMD decoder (uint32)
//   3. Zero-LUT Branchless AVX-512BW/VBMI/VBMI2 codec (avx512_varint_zerolut.hpp)

#include "avx512_varint_zerolut.hpp"

#include <immintrin.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

struct PmuCounters {
  int fd_cycles = -1;
  int fd_insns = -1;
  int fd_brmiss = -1;
  int fd_l1dmiss = -1;

  static int open_ev(uint32_t type, uint64_t config) {
    struct perf_event_attr pe;
    std::memset(&pe, 0, sizeof(pe));
    pe.type = type;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    return static_cast<int>(syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0));
  }

  PmuCounters() {
    fd_cycles = open_ev(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES);
    fd_insns = open_ev(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS);
    fd_brmiss = open_ev(PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES);
    fd_l1dmiss = open_ev(
        PERF_TYPE_HW_CACHE,
        (PERF_COUNT_HW_CACHE_L1D) | (PERF_COUNT_HW_CACHE_OP_READ << 8) |
            (PERF_COUNT_HW_CACHE_RESULT_MISS << 16));
  }

  ~PmuCounters() {
    if (fd_cycles >= 0) close(fd_cycles);
    if (fd_insns >= 0) close(fd_insns);
    if (fd_brmiss >= 0) close(fd_brmiss);
    if (fd_l1dmiss >= 0) close(fd_l1dmiss);
  }

  void start() {
    int fds[4] = {fd_cycles, fd_insns, fd_brmiss, fd_l1dmiss};
    for (int fd : fds) {
      if (fd >= 0) {
        ioctl(fd, PERF_EVENT_IOC_RESET, 0);
        ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
      }
    }
  }

  struct Reading {
    uint64_t cycles = 0;
    uint64_t insns = 0;
    uint64_t brmiss = 0;
    uint64_t l1dmiss = 0;
  };

  Reading stop() {
    Reading r;
    auto read_one = [](int fd) -> uint64_t {
      if (fd < 0) return 0;
      ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
      uint64_t v = 0;
      if (read(fd, &v, sizeof(v)) != sizeof(v)) return 0;
      return v;
    };
    r.cycles = read_one(fd_cycles);
    r.insns = read_one(fd_insns);
    r.brmiss = read_one(fd_brmiss);
    r.l1dmiss = read_one(fd_l1dmiss);
    return r;
  }
};

namespace protobuf_upstream {

#define PB_PREDICT_TRUE(x) __builtin_expect(!!(x), 1)
#define PB_PREDICT_FALSE(x) __builtin_expect(!!(x), 0)

static __attribute__((noinline)) std::pair<const char*, uint32_t>
VarintParseSlow32(const char* p, uint32_t res) {
  for (uint32_t i = 1; i < 5; i++) {
    uint32_t byte = static_cast<uint8_t>(p[i]);
    res += (byte - 1) << (7 * i);
    if (PB_PREDICT_TRUE(byte < 128)) return {p + i + 1, res};
  }
  for (uint32_t i = 5; i < 10; i++) {
    uint32_t byte = static_cast<uint8_t>(p[i]);
    if (PB_PREDICT_TRUE(byte < 128)) return {p + i + 1, res};
  }
  return {nullptr, 0};
}

static __attribute__((noinline)) std::pair<const char*, uint64_t>
VarintParseSlow64(const char* p, uint32_t res32) {
  uint64_t res = res32;
  for (uint32_t i = 1; i < 10; i++) {
    uint64_t byte = static_cast<uint8_t>(p[i]);
    res += (byte - 1) << (7 * i);
    if (PB_PREDICT_TRUE(byte < 128)) return {p + i + 1, res};
  }
  return {nullptr, 0};
}

static inline const char* VarintParse32(const char* p, uint32_t* out) {
  auto ptr = reinterpret_cast<const uint8_t*>(p);
  uint32_t res = ptr[0];
  if (PB_PREDICT_TRUE(res < 128)) {
    *out = res;
    return p + 1;
  }
  auto r = VarintParseSlow32(p, res);
  *out = r.second;
  return r.first;
}

static inline const char* VarintParse64(const char* p, uint64_t* out) {
  auto ptr = reinterpret_cast<const uint8_t*>(p);
  uint32_t res = ptr[0];
  if (PB_PREDICT_TRUE(res < 128)) {
    *out = res;
    return p + 1;
  }
  auto r = VarintParseSlow64(p, res);
  *out = r.second;
  return r.first;
}

static __attribute__((noinline)) size_t DecodePackedU32(const uint8_t* src,
                                                        size_t len,
                                                        uint32_t* dst) {
  const char* p = reinterpret_cast<const char*>(src);
  const char* end = p + len;
  size_t count = 0;
  while (p < end) {
    uint32_t val = 0;
    p = VarintParse32(p, &val);
    if (PB_PREDICT_FALSE(!p)) return 0;
    dst[count++] = val;
  }
  return count;
}

static __attribute__((noinline)) size_t DecodePackedS32(const uint8_t* src,
                                                        size_t len,
                                                        int32_t* dst) {
  const char* p = reinterpret_cast<const char*>(src);
  const char* end = p + len;
  size_t count = 0;
  while (p < end) {
    uint32_t val = 0;
    p = VarintParse32(p, &val);
    if (PB_PREDICT_FALSE(!p)) return 0;
    dst[count++] = static_cast<int32_t>((val >> 1) ^ (~(val & 1u) + 1u));
  }
  return count;
}

static __attribute__((noinline)) size_t DecodePackedU64(const uint8_t* src,
                                                        size_t len,
                                                        uint64_t* dst) {
  const char* p = reinterpret_cast<const char*>(src);
  const char* end = p + len;
  size_t count = 0;
  while (p < end) {
    uint64_t val = 0;
    p = VarintParse64(p, &val);
    if (PB_PREDICT_FALSE(!p)) return 0;
    dst[count++] = val;
  }
  return count;
}

static __attribute__((noinline)) size_t DecodePackedS64(const uint8_t* src,
                                                        size_t len,
                                                        int64_t* dst) {
  const char* p = reinterpret_cast<const char*>(src);
  const char* end = p + len;
  size_t count = 0;
  while (p < end) {
    uint64_t val = 0;
    p = VarintParse64(p, &val);
    if (PB_PREDICT_FALSE(!p)) return 0;
    dst[count++] = static_cast<int64_t>((val >> 1) ^ (~(val & 1ull) + 1ull));
  }
  return count;
}

template <typename T>
static inline uint8_t* UnsafeVarint(T value, uint8_t* ptr) {
  while (PB_PREDICT_FALSE(value >= 0x80)) {
    *ptr = static_cast<uint8_t>(value | 0x80);
    value >>= 7;
    ++ptr;
  }
  *ptr++ = static_cast<uint8_t>(value);
  return ptr;
}

static __attribute__((noinline)) size_t EncodePackedU32(const uint32_t* src,
                                                        size_t count,
                                                        uint8_t* dst) {
  uint8_t* p = dst;
  for (size_t i = 0; i < count; ++i) p = UnsafeVarint<uint32_t>(src[i], p);
  return static_cast<size_t>(p - dst);
}

static __attribute__((noinline)) size_t EncodePackedS32(const int32_t* src,
                                                        size_t count,
                                                        uint8_t* dst) {
  uint8_t* p = dst;
  for (size_t i = 0; i < count; ++i) {
    uint32_t zz = (static_cast<uint32_t>(src[i]) << 1) ^
                  static_cast<uint32_t>(src[i] >> 31);
    p = UnsafeVarint<uint32_t>(zz, p);
  }
  return static_cast<size_t>(p - dst);
}

static __attribute__((noinline)) size_t EncodePackedU64(const uint64_t* src,
                                                        size_t count,
                                                        uint8_t* dst) {
  uint8_t* p = dst;
  for (size_t i = 0; i < count; ++i) p = UnsafeVarint<uint64_t>(src[i], p);
  return static_cast<size_t>(p - dst);
}

static __attribute__((noinline)) size_t EncodePackedS64(const int64_t* src,
                                                        size_t count,
                                                        uint8_t* dst) {
  uint8_t* p = dst;
  for (size_t i = 0; i < count; ++i) {
    uint64_t zz = (static_cast<uint64_t>(src[i]) << 1) ^
                  static_cast<uint64_t>(src[i] >> 63);
    p = UnsafeVarint<uint64_t>(zz, p);
  }
  return static_cast<size_t>(p - dst);
}

}  // namespace protobuf_upstream

namespace masked_vbyte_lut {

struct alignas(32) LutEntry {
  int8_t shuf[16];
  uint8_t consumed;
  uint8_t count;
  uint8_t pad[14];
};
static_assert(sizeof(LutEntry) == 32, "32B aligned -> 128 KB LUT");

static LutEntry g_lut[4096];
static bool g_lut_init = false;

static void init_lut() {
  if (g_lut_init) return;
  for (uint32_t mask = 0; mask < 4096; ++mask) {
    LutEntry& e = g_lut[mask];
    std::memset(e.shuf, -1, 16);
    uint8_t pos = 0, cnt = 0;
    while (cnt < 4 && pos < 12) {
      uint8_t len = 0;
      while (pos + len < 12 && ((mask >> (pos + len)) & 1u)) ++len;
      if (pos + len >= 12) break;
      ++len;
      if (len > 4) break;
      for (uint8_t b = 0; b < len; ++b) e.shuf[cnt * 4 + b] = static_cast<int8_t>(pos + b);
      pos += len;
      ++cnt;
    }
    e.consumed = pos;
    e.count = cnt;
  }
  g_lut_init = true;
}

static __attribute__((noinline)) size_t DecodePackedU32(const uint8_t* src,
                                                        size_t len,
                                                        uint32_t* dst) {
  const uint8_t* p = src;
  const uint8_t* end = src + len;
  uint32_t* out = dst;
  const __m128i mask_7f = _mm_set1_epi8(0x7F);
  const __m128i mask_lo7 = _mm_set1_epi32(0x0000007F);
  const __m128i mask_b1 = _mm_set1_epi32(0x00007F00);
  const __m128i mask_b2 = _mm_set1_epi32(0x007F0000);
  const __m128i mask_b3 = _mm_set1_epi32(0x7F000000);

  while (static_cast<size_t>(end - p) >= 16) {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    uint32_t full_mask = static_cast<uint32_t>(_mm_movemask_epi8(raw));
    if (full_mask == 0) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 0), _mm_cvtepu8_epi32(raw));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 4), _mm_cvtepu8_epi32(_mm_srli_si128(raw, 4)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 8), _mm_cvtepu8_epi32(_mm_srli_si128(raw, 8)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 12), _mm_cvtepu8_epi32(_mm_srli_si128(raw, 12)));
      p += 16;
      out += 16;
      continue;
    }
    const LutEntry& e = g_lut[full_mask & 0xFFFu];
    if (PB_PREDICT_FALSE(e.count == 0)) {
      uint32_t val = 0;
      const char* next = protobuf_upstream::VarintParse32(reinterpret_cast<const char*>(p), &val);
      if (!next) return 0;
      *out++ = val;
      p = reinterpret_cast<const uint8_t*>(next);
      continue;
    }
    __m128i shuf = _mm_load_si128(reinterpret_cast<const __m128i*>(e.shuf));
    __m128i v = _mm_and_si128(_mm_shuffle_epi8(raw, shuf), mask_7f);
    __m128i b0 = _mm_and_si128(v, mask_lo7);
    __m128i b1 = _mm_srli_epi32(_mm_and_si128(v, mask_b1), 1);
    __m128i b2 = _mm_srli_epi32(_mm_and_si128(v, mask_b2), 2);
    __m128i b3 = _mm_srli_epi32(_mm_and_si128(v, mask_b3), 3);
    __m128i res = _mm_or_si128(_mm_or_si128(b0, b1), _mm_or_si128(b2, b3));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), res);
    p += e.consumed;
    out += e.count;
  }
  while (p < end) {
    uint32_t val = 0;
    const char* next = protobuf_upstream::VarintParse32(reinterpret_cast<const char*>(p), &val);
    if (!next) return 0;
    *out++ = val;
    p = reinterpret_cast<const uint8_t*>(next);
  }
  return static_cast<size_t>(out - dst);
}

}  // namespace masked_vbyte_lut

static uint32_t gen_u32_with_len(std::mt19937_64& rng, int bytes) {
  switch (bytes) {
    case 1: return static_cast<uint32_t>(rng() & 0x7Fu);
    case 2: return 0x80u + static_cast<uint32_t>(rng() % (0x4000u - 0x80u));
    case 3: return 0x4000u + static_cast<uint32_t>(rng() % (0x200000u - 0x4000u));
    case 4: return 0x200000u + static_cast<uint32_t>(rng() % (0x10000000u - 0x200000u));
    default: return 0x10000000u + static_cast<uint32_t>(rng() % 0xF0000000u);
  }
}

static uint64_t gen_u64_with_len(std::mt19937_64& rng, int bytes) {
  if (bytes <= 4) return gen_u32_with_len(rng, bytes);
  if (bytes == 10) return (1ull << 63) | (rng() & ((1ull << 63) - 1));
  uint64_t lo = 1ull << (7 * (bytes - 1));
  uint64_t hi = (1ull << (7 * bytes)) - 1;
  return lo + (rng() % (hi - lo + 1));
}

static int sample_rpc_len(std::mt19937_64& rng) {
  uint64_t r = rng() % 100;
  if (r < 65) return 1;
  if (r < 85) return 2;
  if (r < 93) return 3;
  if (r < 98) return 4;
  return 5;
}

template <typename T>
static std::pair<std::vector<uint8_t>, std::vector<T>> make_dataset(
    const std::string& dist, size_t target_wire_bytes, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<uint8_t> wire;
  std::vector<T> vals;
  wire.reserve(target_wire_bytes + 16);
  vals.reserve(target_wire_bytes);
  while (wire.size() < target_wire_bytes) {
    uint64_t uval = 0;
    if (dist == "rpc") uval = gen_u32_with_len(rng, sample_rpc_len(rng));
    else if (dist == "all1b") uval = gen_u32_with_len(rng, 1);
    else if (dist == "unif1_5") uval = gen_u32_with_len(rng, 1 + static_cast<int>(rng() % 5));
    else if (dist == "unif1_10") uval = gen_u64_with_len(rng, 1 + static_cast<int>(rng() % 10));

    if constexpr (std::is_signed_v<T>) {
      using U = std::make_unsigned_t<T>;
      U uu = static_cast<U>(uval);
      vals.push_back(static_cast<T>((uu >> 1) ^ (~(uu & 1) + 1)));
    } else {
      vals.push_back(static_cast<T>(uval));
    }
    uint8_t tmp[16];
    uint8_t* end = protobuf_upstream::UnsafeVarint<uint64_t>(uval, tmp);
    wire.insert(wire.end(), tmp, end);
  }
  return {wire, vals};
}

static inline double thread_cpu_sec() {
  struct timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

struct BenchResult {
  std::string regime;
  size_t payload_bytes;
  std::string impl;
  size_t wire_bytes;
  size_t num_varints;
  double gb_per_sec;
  double m_varints_per_sec;
  double cycles_per_varint;
  double cycles_per_byte;
  double ipc;
  double brmiss_per_varint;
  double l1dmiss_per_kb;
  double cpu_ghz;
};

template <typename Fn>
static BenchResult run_bench(PmuCounters& pmu, const std::string& regime,
                             size_t payload_bytes, const std::string& impl,
                             size_t wire_bytes, size_t num_varints, Fn&& fn) {
  for (int i = 0; i < 8; ++i) fn();

  double t0 = thread_cpu_sec();
  size_t probe_iters = (payload_bytes <= 64)      ? 20000
                       : (payload_bytes <= 4096)  ? 1000
                       : (payload_bytes <= 65536) ? 100
                                                  : 10;
  for (size_t i = 0; i < probe_iters; ++i) fn();
  double probe_sec = thread_cpu_sec() - t0;
  size_t iters = static_cast<size_t>(std::max<double>(
      5.0, std::min<double>(2000000.0, probe_iters * (0.04 / std::max(probe_sec, 1e-6)))));

  pmu.start();
  double m0 = thread_cpu_sec();
  for (size_t i = 0; i < iters; ++i) fn();
  double sec = thread_cpu_sec() - m0;
  auto rd = pmu.stop();

  double total_bytes = static_cast<double>(wire_bytes) * static_cast<double>(iters);
  double total_varints = static_cast<double>(num_varints) * static_cast<double>(iters);

  BenchResult res;
  res.regime = regime;
  res.payload_bytes = payload_bytes;
  res.impl = impl;
  res.wire_bytes = wire_bytes;
  res.num_varints = num_varints;
  res.gb_per_sec = (total_bytes / 1e9) / sec;
  res.m_varints_per_sec = (total_varints / 1e6) / sec;
  res.cycles_per_varint = static_cast<double>(rd.cycles) / total_varints;
  res.cycles_per_byte = static_cast<double>(rd.cycles) / total_bytes;
  res.ipc = (rd.cycles > 0) ? (static_cast<double>(rd.insns) / static_cast<double>(rd.cycles)) : 0.0;
  res.brmiss_per_varint = static_cast<double>(rd.brmiss) / total_varints;
  res.l1dmiss_per_kb = static_cast<double>(rd.l1dmiss) / (total_bytes / 1024.0);
  res.cpu_ghz = (static_cast<double>(rd.cycles) / 1e9) / sec;
  return res;
}

static volatile uint64_t g_sink = 0;

int main() {
  masked_vbyte_lut::init_lut();
  PmuCounters pmu;
  const size_t sizes[4] = {64, 4096, 65536, 1048576};
  std::vector<BenchResult> results;

  std::printf("Running full PMU-instrumented benchmark suite (CLOCK_THREAD_CPUTIME_ID + perf_event_open)...\n");

  for (size_t sz : sizes) {
    struct Regime { const char* name; const char* dist; uint64_t seed; };
    Regime u32_decs[3] = {
        {"dec_rpc_u32", "rpc", 101 + sz},
        {"dec_all1b_u32", "all1b", 202 + sz},
        {"dec_unif1_5_u32", "unif1_5", 303 + sz},
    };
    for (auto& r : u32_decs) {
      auto [wire, vals] = make_dataset<uint32_t>(r.dist, sz, r.seed);
      std::vector<uint8_t> wire_pad = wire;
      wire_pad.resize(wire.size() + 16, 0);
      std::vector<uint32_t> out_pb(vals.size() + 32), out_mv(vals.size() + 32), out_avx(vals.size() + 32);
      const char* wp = reinterpret_cast<const char*>(wire.data());
      const char* we = wp + wire.size();

      size_t n_pb = protobuf_upstream::DecodePackedU32(wire_pad.data(), wire.size(), out_pb.data());
      size_t n_mv = masked_vbyte_lut::DecodePackedU32(wire_pad.data(), wire.size(), out_mv.data());
      auto n_avx = avx512_varint::decode_packed_varint32_avx512(wp, we, out_avx.data());
      if (n_pb != vals.size() || n_mv != vals.size() || !n_avx.ok || n_avx.count != vals.size() ||
          std::memcmp(out_pb.data(), vals.data(), vals.size() * 4) != 0 ||
          std::memcmp(out_mv.data(), vals.data(), vals.size() * 4) != 0 ||
          std::memcmp(out_avx.data(), vals.data(), vals.size() * 4) != 0) {
        std::fprintf(stderr, "MISMATCH %s sz=%zu\n", r.name, sz);
        return 1;
      }

      results.push_back(run_bench(pmu, r.name, sz, "protobuf_upstream", wire.size(), vals.size(), [&]() {
        g_sink += protobuf_upstream::DecodePackedU32(wire_pad.data(), wire.size(), out_pb.data());
      }));
      results.push_back(run_bench(pmu, r.name, sz, "masked_vbyte_lut", wire.size(), vals.size(), [&]() {
        g_sink += masked_vbyte_lut::DecodePackedU32(wire_pad.data(), wire.size(), out_mv.data());
      }));
      results.push_back(run_bench(pmu, r.name, sz, "avx512_zerolut", wire.size(), vals.size(), [&]() {
        g_sink += avx512_varint::decode_packed_varint32_avx512(wp, we, out_avx.data()).count;
      }));
    }

    {
      auto [wire, vals] = make_dataset<int32_t>("rpc", sz, 404 + sz);
      std::vector<uint8_t> wire_pad = wire;
      wire_pad.resize(wire.size() + 16, 0);
      std::vector<int32_t> out_pb(vals.size() + 32), out_avx(vals.size() + 32);
      const char* wp = reinterpret_cast<const char*>(wire.data());
      const char* we = wp + wire.size();
      if (protobuf_upstream::DecodePackedS32(wire_pad.data(), wire.size(), out_pb.data()) != vals.size() ||
          avx512_varint::decode_packed_sint32_avx512(wp, we, out_avx.data()).count != vals.size() ||
          std::memcmp(out_pb.data(), vals.data(), vals.size() * 4) != 0 ||
          std::memcmp(out_avx.data(), vals.data(), vals.size() * 4) != 0) {
        std::fprintf(stderr, "MISMATCH dec_zigzag_rpc_s32 sz=%zu\n", sz);
        return 1;
      }
      results.push_back(run_bench(pmu, "dec_zigzag_rpc_s32", sz, "protobuf_upstream", wire.size(), vals.size(), [&]() {
        g_sink += protobuf_upstream::DecodePackedS32(wire_pad.data(), wire.size(), out_pb.data());
      }));
      results.push_back(run_bench(pmu, "dec_zigzag_rpc_s32", sz, "avx512_zerolut", wire.size(), vals.size(), [&]() {
        g_sink += avx512_varint::decode_packed_sint32_avx512(wp, we, out_avx.data()).count;
      }));
    }

    Regime u64_decs[2] = {
        {"dec_rpc_u64", "rpc", 505 + sz},
        {"dec_unif1_10_u64", "unif1_10", 606 + sz},
    };
    for (auto& r : u64_decs) {
      auto [wire, vals] = make_dataset<uint64_t>(r.dist, sz, r.seed);
      std::vector<uint8_t> wire_pad = wire;
      wire_pad.resize(wire.size() + 16, 0);
      std::vector<uint64_t> out_pb(vals.size() + 32), out_avx(vals.size() + 32);
      const char* wp = reinterpret_cast<const char*>(wire.data());
      const char* we = wp + wire.size();
      if (protobuf_upstream::DecodePackedU64(wire_pad.data(), wire.size(), out_pb.data()) != vals.size() ||
          avx512_varint::decode_packed_varint64_avx512(wp, we, out_avx.data()).count != vals.size() ||
          std::memcmp(out_pb.data(), vals.data(), vals.size() * 8) != 0 ||
          std::memcmp(out_avx.data(), vals.data(), vals.size() * 8) != 0) {
        std::fprintf(stderr, "MISMATCH %s sz=%zu\n", r.name, sz);
        return 1;
      }
      results.push_back(run_bench(pmu, r.name, sz, "protobuf_upstream", wire.size(), vals.size(), [&]() {
        g_sink += protobuf_upstream::DecodePackedU64(wire_pad.data(), wire.size(), out_pb.data());
      }));
      results.push_back(run_bench(pmu, r.name, sz, "avx512_zerolut", wire.size(), vals.size(), [&]() {
        g_sink += avx512_varint::decode_packed_varint64_avx512(wp, we, out_avx.data()).count;
      }));
    }

    {
      auto [wire, vals] = make_dataset<int64_t>("unif1_10", sz, 707 + sz);
      std::vector<uint8_t> wire_pad = wire;
      wire_pad.resize(wire.size() + 16, 0);
      std::vector<int64_t> out_pb(vals.size() + 32), out_avx(vals.size() + 32);
      const char* wp = reinterpret_cast<const char*>(wire.data());
      const char* we = wp + wire.size();
      if (protobuf_upstream::DecodePackedS64(wire_pad.data(), wire.size(), out_pb.data()) != vals.size() ||
          avx512_varint::decode_packed_sint64_avx512(wp, we, out_avx.data()).count != vals.size() ||
          std::memcmp(out_pb.data(), vals.data(), vals.size() * 8) != 0 ||
          std::memcmp(out_avx.data(), vals.data(), vals.size() * 8) != 0) {
        std::fprintf(stderr, "MISMATCH dec_zigzag_unif_s64 sz=%zu\n", sz);
        return 1;
      }
      results.push_back(run_bench(pmu, "dec_zigzag_unif_s64", sz, "protobuf_upstream", wire.size(), vals.size(), [&]() {
        g_sink += protobuf_upstream::DecodePackedS64(wire_pad.data(), wire.size(), out_pb.data());
      }));
      results.push_back(run_bench(pmu, "dec_zigzag_unif_s64", sz, "avx512_zerolut", wire.size(), vals.size(), [&]() {
        g_sink += avx512_varint::decode_packed_sint64_avx512(wp, we, out_avx.data()).count;
      }));
    }

    Regime u32_encs[3] = {
        {"enc_rpc_u32", "rpc", 808 + sz},
        {"enc_all1b_u32", "all1b", 909 + sz},
        {"enc_unif1_5_u32", "unif1_5", 1010 + sz},
    };
    for (auto& r : u32_encs) {
      auto [wire, vals] = make_dataset<uint32_t>(r.dist, sz, r.seed);
      std::vector<uint8_t> out_pb(vals.size() * 5 + 64), out_avx(vals.size() * 5 + 64);
      if (protobuf_upstream::EncodePackedU32(vals.data(), vals.size(), out_pb.data()) != wire.size() ||
          static_cast<size_t>(avx512_varint::encode_packed_varint32_avx512(vals.data(), vals.size(), out_avx.data()) - out_avx.data()) != wire.size() ||
          std::memcmp(out_pb.data(), wire.data(), wire.size()) != 0 ||
          std::memcmp(out_avx.data(), wire.data(), wire.size()) != 0) {
        std::fprintf(stderr, "MISMATCH %s sz=%zu\n", r.name, sz);
        return 1;
      }
      results.push_back(run_bench(pmu, r.name, sz, "protobuf_upstream", wire.size(), vals.size(), [&]() {
        g_sink += protobuf_upstream::EncodePackedU32(vals.data(), vals.size(), out_pb.data());
      }));
      results.push_back(run_bench(pmu, r.name, sz, "avx512_zerolut", wire.size(), vals.size(), [&]() {
        g_sink += static_cast<size_t>(avx512_varint::encode_packed_varint32_avx512(vals.data(), vals.size(), out_avx.data()) - out_avx.data());
      }));
    }

    {
      auto [wire, vals] = make_dataset<int32_t>("rpc", sz, 1111 + sz);
      std::vector<uint8_t> out_pb(vals.size() * 5 + 64), out_avx(vals.size() * 5 + 64);
      if (protobuf_upstream::EncodePackedS32(vals.data(), vals.size(), out_pb.data()) != wire.size() ||
          static_cast<size_t>(avx512_varint::encode_packed_sint32_avx512(vals.data(), vals.size(), out_avx.data()) - out_avx.data()) != wire.size() ||
          std::memcmp(out_pb.data(), wire.data(), wire.size()) != 0 ||
          std::memcmp(out_avx.data(), wire.data(), wire.size()) != 0) {
        std::fprintf(stderr, "MISMATCH enc_zigzag_rpc_s32 sz=%zu\n", sz);
        return 1;
      }
      results.push_back(run_bench(pmu, "enc_zigzag_rpc_s32", sz, "protobuf_upstream", wire.size(), vals.size(), [&]() {
        g_sink += protobuf_upstream::EncodePackedS32(vals.data(), vals.size(), out_pb.data());
      }));
      results.push_back(run_bench(pmu, "enc_zigzag_rpc_s32", sz, "avx512_zerolut", wire.size(), vals.size(), [&]() {
        g_sink += static_cast<size_t>(avx512_varint::encode_packed_sint32_avx512(vals.data(), vals.size(), out_avx.data()) - out_avx.data());
      }));
    }

    Regime u64_encs[2] = {
        {"enc_rpc_u64", "rpc", 1212 + sz},
        {"enc_unif1_10_u64", "unif1_10", 1313 + sz},
    };
    for (auto& r : u64_encs) {
      auto [wire, vals] = make_dataset<uint64_t>(r.dist, sz, r.seed);
      std::vector<uint8_t> out_pb(vals.size() * 10 + 64), out_avx(vals.size() * 10 + 64);
      if (protobuf_upstream::EncodePackedU64(vals.data(), vals.size(), out_pb.data()) != wire.size() ||
          static_cast<size_t>(avx512_varint::encode_packed_varint64_avx512(vals.data(), vals.size(), out_avx.data()) - out_avx.data()) != wire.size() ||
          std::memcmp(out_pb.data(), wire.data(), wire.size()) != 0 ||
          std::memcmp(out_avx.data(), wire.data(), wire.size()) != 0) {
        std::fprintf(stderr, "MISMATCH %s sz=%zu\n", r.name, sz);
        return 1;
      }
      results.push_back(run_bench(pmu, r.name, sz, "protobuf_upstream", wire.size(), vals.size(), [&]() {
        g_sink += protobuf_upstream::EncodePackedU64(vals.data(), vals.size(), out_pb.data());
      }));
      results.push_back(run_bench(pmu, r.name, sz, "avx512_zerolut", wire.size(), vals.size(), [&]() {
        g_sink += static_cast<size_t>(avx512_varint::encode_packed_varint64_avx512(vals.data(), vals.size(), out_avx.data()) - out_avx.data());
      }));
    }

    {
      auto [wire, vals] = make_dataset<int64_t>("unif1_10", sz, 1414 + sz);
      std::vector<uint8_t> out_pb(vals.size() * 10 + 64), out_avx(vals.size() * 10 + 64);
      if (protobuf_upstream::EncodePackedS64(vals.data(), vals.size(), out_pb.data()) != wire.size() ||
          static_cast<size_t>(avx512_varint::encode_packed_sint64_avx512(vals.data(), vals.size(), out_avx.data()) - out_avx.data()) != wire.size() ||
          std::memcmp(out_pb.data(), wire.data(), wire.size()) != 0 ||
          std::memcmp(out_avx.data(), wire.data(), wire.size()) != 0) {
        std::fprintf(stderr, "MISMATCH enc_zigzag_unif_s64 sz=%zu\n", sz);
        return 1;
      }
      results.push_back(run_bench(pmu, "enc_zigzag_unif_s64", sz, "protobuf_upstream", wire.size(), vals.size(), [&]() {
        g_sink += protobuf_upstream::EncodePackedS64(vals.data(), vals.size(), out_pb.data());
      }));
      results.push_back(run_bench(pmu, "enc_zigzag_unif_s64", sz, "avx512_zerolut", wire.size(), vals.size(), [&]() {
        g_sink += static_cast<size_t>(avx512_varint::encode_packed_sint64_avx512(vals.data(), vals.size(), out_avx.data()) - out_avx.data());
      }));
    }
  }

  std::ofstream csv("bench_perf.csv");
  csv << "regime,payload_bytes,impl,wire_bytes,num_varints,gb_per_sec,m_varints_per_sec,cycles_per_varint,cycles_per_byte,ipc,brmiss_per_varint,l1dmiss_per_kb,cpu_ghz\n";
  for (const auto& r : results) {
    csv << r.regime << "," << r.payload_bytes << "," << r.impl << ","
        << r.wire_bytes << "," << r.num_varints << ","
        << r.gb_per_sec << "," << r.m_varints_per_sec << ","
        << r.cycles_per_varint << "," << r.cycles_per_byte << ","
        << r.ipc << "," << r.brmiss_per_varint << ","
        << r.l1dmiss_per_kb << "," << r.cpu_ghz << "\n";
  }
  csv.close();

  std::printf("\n%-20s %-18s %7s %8s %7s %6s %5s %8s %8s %5s\n",
              "Regime (64 KB)", "Impl", "GB/s", "Mvar/s", "cyc/var", "cyc/B", "IPC", "brm/var", "L1dm/KB", "GHz");
  for (const auto& r : results) {
    if (r.payload_bytes != 65536) continue;
    std::printf("%-20s %-18s %7.2f %8.1f %7.2f %6.2f %5.2f %8.4f %8.2f %5.2f\n",
                r.regime.c_str(), r.impl.c_str(), r.gb_per_sec, r.m_varints_per_sec,
                r.cycles_per_varint, r.cycles_per_byte, r.ipc,
                r.brmiss_per_varint, r.l1dmiss_per_kb, r.cpu_ghz);
  }
  return 0;
}
