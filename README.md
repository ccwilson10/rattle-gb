# Rattle GB

**Proof of concept.** A ROM-free emulator for the original monochrome Game Boy (DMG) on x86-64 Linux. The core is written in Rattle's Rust dialect (`src/*.rt`); the local frontend uses SDL2 and FFmpeg. The Rattle build is not yet verified.

## Build

Use x86-64 Linux with AVX2, Rustup, GCC, Bash and Python 3. Install the SDL2 runtime (on Ubuntu, `libsdl2-2.0-0`) for the window and FFmpeg with libx264 for clips and test-image comparison.

Rattle does not publish a compiler binary. Its [documented bootstrap](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle#building-from-source) takes about 4–6 hours on 12 cores with 32 GiB RAM. The following assumes this repo and the compiler checkout are siblings:

```sh
git clone https://github.com/anthropics/rattle ../rattle
git -C ../rattle checkout --detach 3237c1496bb7566637d2bacf51c67d8c984d4e56
(cd ../rattle/antt && rustup target add x86_64-unknown-linux-musl)
(cd ../rattle/rattle && ./bootstrap.sh)
bash scripts/build.sh
```

`scripts/build.sh` requests Rattle's `-O3` backend. Set `RATTLE_ROOT` if the compiler checkout is elsewhere.

## Play and record

```sh
python3 scripts/play.py "/path/to/your.gb"
python3 scripts/play.py "/path/to/your.gb" --record clip.mp4
```

Use arrows for the D-pad, **X** for A, **Z** for B, **Enter** for Start, and **Right Shift** for Select. Hold **Space** or launch with `--speed 0` to run uncapped instead of at hardware speed (~59.7 FPS). Press **Esc** or close the window to quit. Battery-backed RAM saves next to the ROM as `your.gb.sav` unless you pass `--no-save`.

Clips capture emulated frames rather than the desktop; they play back at hardware speed even if you hold Space. Set `--record-fps 240` for 4×-speed playback. Recording is silent and does not overwrite existing files. You supply your own cartridges; no commercial ROM or boot ROM is required or included.

## Test and benchmark

```sh
bash scripts/fetch-tests.sh               # downloads SHA-256-pinned fixtures into ignored test-roms/
python3 tests/verify.py --recording       # builds nothing; tests the existing Rattle binary
build/rattle-gb bench test-roms/dmg-acid2.gb 3000
```

The benchmark measures emulation plus scanline rendering, without window, pacing or encoder overhead. Uncapped FPS is `frames × 1,000,000 / us`.

**Current verification status:** the upstream compiler has not yet bootstrapped on the test machine. As a development comparison only, `bash scripts/build.sh rustc` generates Rust-compatible copies under `build/`; pass `--core build/rattle-gb-rustc` to the test runner. These are the comparison binary's results, not results from a Rattle executable:

| Check | Comparison binary |
| --- | --- |
| blargg `cpu_instrs`, `instr_timing`, `mem_timing` | Pass; serial verdicts |
| `dmg-acid2` | Pass; pixel-exact DMG reference |
| Selected Mooneye acceptance | 38/38: CPU 12, interrupts 4, timers 13, DMA 4, PPU 3, DMG-ABC initialization/I/O 2 |
| All Mooneye acceptance (`--survey`, includes other models) | 44/75 |
| SDL/FFmpeg capture via dummy video driver | Pass; 120 H.264 frames at 640×576 |

### Last-frame-only benchmark

This is a **rustc comparison**, not a Rattle compiler result. On an eight-vCPU Intel Xeon host, the v3 adapter and stock PyBoy 2.9.0 fast mode ran 40 interleaved timed trials plus 20 split-call controls (five per workload, backend and lane count). The table shows median emulated FPS:

| Local homebrew workload | Lanes / vCPUs | Rattle GB fused | PyBoy fast | Rattle GB split calls |
| --- | ---: | ---: | ---: | ---: |
| Scrolltest | 1 / 1 | 36,269 | 18,292 | 33,087 |
| Scrolltest | 64 / 8 | 116,558 | 59,760 | 117,145 |
| HALT until VBlank | 1 / 1 | 102,159 | 88,167 | 104,073 |
| HALT until VBlank | 64 / 8 | 246,794 | 184,400 | 189,378 |

Each no-input step advances eight frames, renders only the last, and returns a stack of two 80×72 grayscale observations. After untimed boot alignment, every checked WRAM byte and pixel matched PyBoy. The fused adapter advances and writes the observation in one native call; the split control uses separate advance and frame readback calls. HALT at 64 lanes was 1.34× PyBoy end-to-end, but approximately tied with split calls. Single-lane HALT ranges also overlapped. This does not measure isolated core speed or predict performance on commercial cartridges.

With the fixtures from `scripts/fetch-tests.sh` and Python packages NumPy, Gymnasium 1.4.0 and PyBoy 2.9.0 installed:

```sh
bash scripts/build.sh rl
python3 scripts/scrolltest.py
python3 scripts/scrolltest.py --halt
python3 tests/verify_rl.py
bash tests/trace-render.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/benchmark.py \
  --split-control --rom build/scrolltest.gb --rom build/haltframe.gb \
  --repeats 5 --single-frames 16384 --multi-frames 65536
```

Use `--verify-only` for PyBoy state and pixel checks without running the timed comparison. The differential test compares the batched and cycle-by-cycle bus paths at every frame boundary and checks pixels at every observation.

### Formal proof status

No emulator code is formally proved yet. The Rattle build currently uses `--unproved`; CPU instruction semantics and bus effects, memory-map bounds, panic freedom, and the timing and rendering shortcuts are not formally verified. The ROM tests and differential checks are empirical.

## Limits

ROM-only, MBC1, MBC2, MBC3 without RTC, and MBC5 cartridges are supported; rumble output, RTC, CGB/SGB features, serial link peers and audio synthesis are not. The DMG starts from a simulated post-boot state. The renderer is scanline-based rather than a dot-accurate pixel FIFO. The full Mooneye survey reports known failures in exact PPU, timer, boot, and CPU bus timing rather than treating them as passes. The automated verification suite uses no commercial cartridges.

## PPO training

This proof of concept builds a separate **rustc** shared library from the emulator core; it does not require the Rattle compiler. Independent Gymnasium lanes run in-process on native threads. Each action holds one button, then releases it, across eight frames by default. The policy sees the latest two grayscale frames at 80×72 and has about 2 MB of FP32 parameters.

```sh
python3 -m pip install 'gymnasium>=1.1,<2' 'torch>=2.6'
bash scripts/build.sh rl
bash scripts/fetch-tests.sh
python3 tests/verify_rl.py
python3 tests/verify_rl.py --bench 200
```

For Pokémon Red, set `ROM` to your own local cartridge file and keep it and any saves out of git. Use `--reward red` for English Red/Blue WRAM rewards (exploration, party levels and HP, events, and badges). Episodes finish when both the Brock event and Boulder Badge are set; time limits instead truncate. No Pokémon ROM, saves, or trained policy are supplied.

```sh
python3 scripts/train_ppo.py train "$ROM" --reward red --checkpoint "$HOME/red-ppo.pt"
python3 scripts/train_ppo.py record "$ROM" --reward red --checkpoint "$HOME/red-ppo.pt" --output "$HOME/red-ppo.mp4"
```

Training logs JSON progress and selects CUDA when available (`--device cpu` forces CPU). `--resume` reloads model and optimizer weights into a fresh rollout. To start after the intro, pass `--start-actions` with a local file of whitespace-separated button names (`noop`, directions, `a`, `b`, `select`, `start`); the environment snapshots the full machine after replaying them. `--battery-save` optionally imports cartridge SRAM without writing back, and `--reward-weights` takes a JSON object with overrides for `tile`, `route`, `level`, `hp`, `event`, `badge`, or `brock`. Use the same start and action settings when recording.
