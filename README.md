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

`scripts/build.sh` requests Rattle's `-O3` backend. Set `RATTLE_ROOT` if the compiler checkout is elsewhere. This proof of concept uses `--unproved`: Rattle checks no proofs, and the ROM tests do not constitute formal verification.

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

Over 3,000 uncapped frames on an Intel Xeon test machine, the comparison binary measured about **3,560 FPS** on dmg-acid2 and **3,120 FPS** on blargg cpu_instrs. There is no Rattle-compiled FPS measurement yet.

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
