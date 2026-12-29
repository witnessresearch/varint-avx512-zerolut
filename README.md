# Zero-LUT Branchless AVX-512 VBMI2 Packed Varint Codec

Zero-lookup-table (`0 B` L1d LUT footprint), branchless AVX-512BW/VBMI/VBMI2 packed `varint32` / `varint64` decoder & encoder (with fused single-pass ZigZag `sint32`/`sint64`) benchmarked directly against live upstream `google/protobuf` (`bc086f01`) and a 12-bit LUT MaskedVByte baseline.

## Hardware PMU Results (Sapphire Rapids Xeon 8481C, 64 KB Payload, `perf_event_open`)
| Regime (64 KB) | Implementation | GB/s (M var/s) | cyc/var (cyc/B) | br-miss/var | L1d-miss/KB | Speedup (cyc) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `dec_rpc_u32` (65/20/8/5/2%) | Upstream Protobuf | 0.27 (172.2) | 18.39 (11.59) | 0.6243 | 0.55 | 1.00× |
| `dec_rpc_u32` (65/20/8/5/2%) | MaskedVByte 12b LUT | 0.70 (441.8) | 7.53 (4.75) | 0.0065 | **112.61** | 2.44× |
| `dec_rpc_u32` (65/20/8/5/2%) | **AVX-512 Zero-LUT** | **3.49 (2,197.0)** | **1.36 (0.86)** | **0.0005** | **2.74** | **13.51×** |
| `dec_all1b_u32` (100% 1B) | Upstream / **AVX-512** | 3.27 / **12.17** | 1.01 / **0.28** | 0.0001 / **0.0000** | 9.68 / **3.19** | **3.61×** |
| `dec_unif1_5_u32` (1..5B) | Upstream / **AVX-512** | 0.42 / **3.88** | 24.55 / **2.49** | 0.7263 / **0.0020** | 0.71 / 3.01 | **9.87×** |
| `dec_rpc_u64` (RPC mix) | Upstream / **AVX-512** | 0.29 / **2.95** | 17.95 / **1.64** | 0.5838 / **0.0010** | 0.63 / 3.43 | **10.95×** |
| `dec_unif1_10_u64` (1..10B) | Upstream / **AVX-512** | 0.63 / **4.09** | 29.15 / **4.52** | 0.7075 / **0.0020** | 0.35 / 1.10 | **6.46×** |
| `enc_rpc_u32` (RPC mix) | Upstream / **AVX-512** | 0.30 / **3.24** | 16.87 / **1.72** | 0.6390 / **0.0001** | 3.97 / **0.55** | **9.82×** |
| `enc_unif1_5_u32` (1..5B) | Upstream / **AVX-512** | 0.48 / **5.44** | 21.45 / **1.67** | 0.7147 / **0.0001** | 2.58 / **0.41** | **12.83×** |

- **Why Zero-LUT wins:** MaskedVByte's 128 KiB LUT overflows Sapphire Rapids's 48 KiB L1d (`112.6` L1d misses/KB), whereas `avx512_varint_zerolut.hpp` uses `0 B` of LUT (**41× fewer L1d misses**) via `vpmovb2m` + `vpcompressb` + `vpermb` + zero-multiply 3-stage `vpternlogd/q` bit-collapse.
- **Verification:** Exhaustive all `2^16 = 65,536` continuation-bit masks (524,288 evaluations across `u32`/`s32`/`u64`/`s64`), **10,000,000** differential decode+encode fuzz cases staged directly against an `mmap` + `PROT_NONE` guard page (`0` mismatches, `0` SIGSEGVs), `200,000` ASan+UBSan cases, and `git apply --check` clean against `google/protobuf` (`bc086f01`).

## Reproduce
```bash
bash reproduce_v4.sh
```

---
**Witness Research** · https://witnessresearch.vercel.app · Founded by Aarav Shah
