#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${SCRIPT_DIR}/bin"

g++ -O3 -march=native -mtune=native -funroll-loops -fopenmp -std=c++17 \
    "${SCRIPT_DIR}/src/binner.cpp" \
    -o "${SCRIPT_DIR}/bin/binner_core" \
    -ldl -lm
