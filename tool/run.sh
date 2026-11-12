#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
    echo "Usage: $0 <contigs.fna> <depth.tsv> <bams_manifest|-> <out.tsv> [threads]" >&2
    exit 1
fi

CONTIGS="$1"
DEPTH="$2"
BAMS="$3"
OUT="$4"
THREADS="${5:-8}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${SCRIPT_DIR}/bin/binner_core"

if [ ! -x "${BIN}" ]; then
    "${SCRIPT_DIR}/build.sh"
fi

export OMP_NUM_THREADS="${THREADS}"
exec "${BIN}" "${CONTIGS}" "${DEPTH}" "${BAMS}" "${OUT}" "${THREADS}"
