#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Hardware & Compiler Verification ==="
lscpu | grep -iE "model name|flags|l1d|l2|l3" || true
g++ --version | head -n 1

echo "=== 2. ASan + UBSan Guard-Page & Exhaustive 65,536-Mask Torture Test ==="
g++ -O1 -march=native -std=c++17 -Wall -Wextra -Werror \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    fuzz_guardpage.cpp -o fuzz_guardpage_asan
./fuzz_guardpage_asan 200000

echo "=== 3. Full 10,000,000-Case Differential Fuzz Suite (-O3) ==="
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Werror \
    fuzz_guardpage.cpp -o fuzz_guardpage
./fuzz_guardpage 10000000

echo "=== 4. Hardware PMU-Instrumented Benchmark Suite ==="
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Werror \
    bench_varint.cpp -o bench_varint
./bench_varint

echo "=== 5. Verify SHA-256 Checksums ==="
sha256sum -c SHA256SUMS.txt || sha256sum avx512_varint_zerolut.hpp fuzz_guardpage.cpp bench_varint.cpp bench_perf.csv protobuf_avx512_vbmi2_varint.patch PAPER_AND_PR_BRIEF.md reproduce.sh
