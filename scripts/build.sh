#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
case "${1:-rattle}" in
    rattle)
        root=$(realpath "${RATTLE_ROOT:-../rattle}/rattle")
        rattle=${RATTLE_COMPILER:-$root/build/rattle}
        if [[ ! -x $rattle ]]; then
            printf 'Rattle compiler not found at %s; see README.md for building it.\n' "$rattle" >&2
            exit 1
        fi
        "$rattle" build --unproved "${RATTLE_OPT:--O3}" --crate-name rattle_gb \
            --output build/rattle-gb --library-crates core,os,access,heap,global,alloc,std \
            "core=$root/library/core/src/lib.rt" "os=$root/library/os/src/lib.rt,core" \
            "access=$root/library/access/src/lib.rt,core,os" \
            "heap=$root/library/heap/src/lib.rt,core,access,os" \
            "global=$root/library/global/src/lib.rt,core" \
            "alloc=$root/library/alloc/src/lib.rt,core,global" \
            "std=$root/library/std/src/lib.rt,core,access,alloc,global,heap,os" \
            "rattle_gb=src/main.rt,core,std"
        ;;
    rustc)
        mkdir -p build/rustc-src
        for source in src/*.rt; do
            name=${source##*/}
            sed '/^#!\[dialect(Rust)\]$/d' "$source" > "build/rustc-src/${name%.rt}.rs"
        done
        rustc --edition 2024 -C opt-level=3 build/rustc-src/main.rs -o build/rattle-gb-rustc
        ;;
    *) printf 'usage: %s [rattle|rustc]\n' "$0" >&2; exit 1 ;;
esac
