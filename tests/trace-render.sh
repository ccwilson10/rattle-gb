#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# == 0 )); then
    set -- build/{scrolltest,haltframe}.gb test-roms/{dmg-acid2,cpu_instrs,instr_timing,mem_timing}.gb \
        test-roms/mooneye/acceptance/{halt_ime0_ei,halt_ime0_nointr_timing,halt_ime1_timing}.gb \
        test-roms/mooneye/acceptance/timer/{tima_reload,tim00,tim01,tim10,tim11}.gb
fi
trace=build/trace-src
mkdir -p "$trace"
for unit in cart cpu machine ppu; do
    sed '/^#!\[dialect(Rust)\]$/d; /^pub struct /i #[derive(Clone, Hash)]' \
        "src/$unit.rt" > "$trace/$unit.rs"
done
rustc --edition 2024 -Awarnings -O tests/trace_render.rs -o build/trace-render
build/trace-render "$@"
