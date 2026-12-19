#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p test-roms
fetch() {
    local url=$1 out=$2
    curl --fail --silent --show-error --location --retry 2 "$url" -o "$out.partial"
    mv -- "$out.partial" "$out"
}
blargg=https://raw.githubusercontent.com/retrio/gb-test-roms/c240dd7d700e5c0b00a7bbba52b53e4ee67b5f15
for test in cpu_instrs instr_timing mem_timing; do
    fetch "$blargg/$test/$test.gb" "test-roms/$test.gb"
done
fetch https://github.com/mattcurrie/dmg-acid2/releases/download/v1.0/dmg-acid2.gb test-roms/dmg-acid2.gb
fetch https://raw.githubusercontent.com/mattcurrie/dmg-acid2/dc2295408f881637ff69f784d8d93f3d2db30181/img/reference-dmg.png test-roms/reference-dmg.png
mooneye=mts-20240926-1737-443f6e1
fetch "https://gekkio.fi/files/mooneye-test-suite/$mooneye/$mooneye.tar.xz" test-roms/mooneye.tar.xz
sha256sum -c <<'SUMS'
8c5e12f41e0ba5bbca796944f92ffe6de28809198682c4332e38d1b3cf56fcf2  test-roms/cpu_instrs.gb
464e14b7d42e7feea0b7ede42be7071dc88913f75b9ffa444299424b63d1dff1  test-roms/dmg-acid2.gb
646067b3d6c79fda810e9c3f1cb7c0efd5abb0a7ac06437c54e65720c15d9925  test-roms/instr_timing.gb
791cb418fd054b482a6ada5017e2405b96c2373a0f3914c6b23afeee76fa98ce  test-roms/mem_timing.gb
ca966d50895c7efef05838590d148c2cbfd7fba57dab986f25b35b4da71abb57  test-roms/reference-dmg.png
d9ab11a01351e0eb2dea485237027c4dd66c0528c707d21ff78604157b967837  test-roms/mooneye.tar.xz
SUMS
mkdir -p test-roms/mooneye
tar -xJf test-roms/mooneye.tar.xz -C test-roms/mooneye --strip-components=1
