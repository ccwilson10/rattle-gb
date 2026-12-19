import argparse
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter
from unittest.mock import patch
import warnings

warnings.filterwarnings("ignore", message="Using SDL2 binaries from pysdl2-dll")

import numpy as np
from pyboy import PyBoy

ROOT = Path(__file__).resolve().parent
from gb_env import CORE, OBS_SHAPE, GameBoyVectorEnv, _Lane, _library

ROM = ROOT.parent / "build/scrolltest.gb"
WARM = 256
PYBOY_BOOT_FRAMES = 64
SKIP = 8
CPUS = sorted(os.sched_getaffinity(0))
CTX = mp.get_context("fork")
START_WRAM = None


class SplitLane(_Lane):
    def step(self, action, skip, limit, capture, render_last):
        self.play(action, skip, capture, render_last)
        self.obs[1] = self.obs[0]
        self.core.rg_frame(self.handle, False, self.obs_data)
        reward, terminated, info = (
            self.reward.step(self.read_ram()) if self.reward is not None else (0.0, False, {})
        )
        self.age += 1
        self.total += reward
        truncated = self.age >= limit and not terminated
        if terminated or truncated:
            final_obs = self.obs.copy()
            final_info = dict(info, episode_return=self.total, episode_length=self.age)
            info = dict(self.reset(), final_obs=final_obs, final_info=final_info)
        return self.obs, reward, terminated, truncated, info


def rattle_call_mode(backend):
    return patch("gb_env._Lane", SplitLane) if backend == "rattle-split" else nullcontext()


def pyboy(fast, *, warmup=WARM + PYBOY_BOOT_FRAMES):
    p = PyBoy(ROM, window="null", sound_emulated=False, cgb=False, fast_mode=fast,
              title_status=False, log_level="ERROR",
              color_palette=(0xFFFFFF, 0xAAAAAA, 0x555555, 0x000000))
    p.set_emulation_speed(0)
    assert p.tick(warmup, True, False)
    return p


def native():
    lane = _Lane(_library(CORE), ROM.read_bytes(), b"", None)
    lane.advance(0, WARM)
    return lane


def native_wram(lane):
    ram = C.create_string_buffer(8192)
    lane.core.rg_ram(lane.handle, C.addressof(ram))
    return ram.raw


def pyboy_wram(p):
    return bytes(p.memory[0xc000:0xe000])


def verify():
    global START_WRAM
    expected_hashes, expected_wram = [], []
    starting_pixels = None
    schedule = (1, 1, 1, 1, 8, 17, 200)
    for backend, render_all in (("rattle", True), ("rattle", False), ("pyboy-standard", False),
                                ("pyboy-fast", True), ("pyboy-fast", False)):
        hashes, counter = [], []
        p = native() if backend == "rattle" else pyboy(backend.endswith("fast"), warmup=WARM)
        if backend == "rattle":
            if render_all:
                START_WRAM = native_wram(p)
            else:
                assert native_wram(p) == START_WRAM
        else:
            before = pyboy_wram(p)
            mismatches = [i for i, (a, b) in enumerate(zip(START_WRAM, before)) if a != b]
            assert (START_WRAM[0] - before[0]) % 256 == PYBOY_BOOT_FRAMES
            assert p.tick(PYBOY_BOOT_FRAMES, True, False)
            assert pyboy_wram(p) == START_WRAM
            mode = "all frames" if render_all else "last frame only"
            print(f"WRAM start {backend} ({mode}): before alignment {len(mismatches)}/8192 bytes differ "
                  f"(C000={START_WRAM[0]} vs {before[0]}); after +{PYBOY_BOOT_FRAMES} "
                  f"untimed PyBoy frames 8192/8192 bytes match "
                  f"(C000={START_WRAM[0]})", flush=True)
        screen = np.empty((144, 160), dtype=np.uint8)
        if backend == "rattle":
            p.core.rg_frame(p.handle, True, screen.ctypes.data)
        else:
            np.copyto(screen, p.screen.ndarray[:, :, 0])
        if starting_pixels is None:
            starting_pixels = screen.copy()
        else:
            np.testing.assert_array_equal(screen, starting_pixels)
        if backend != "rattle":
            print(f"Pixels at start {backend} ({mode}): 23040/23040 grayscale pixels match", flush=True)
        for i, skip in enumerate(schedule):
            if backend == "rattle":
                p.advance(0, skip, None if render_all else skip)
                ram = native_wram(p)
                if render_all:
                    expected_wram.append(ram)
                else:
                    assert ram == expected_wram[i]
                p.core.rg_frame(p.handle, True, screen.ctypes.data)
            else:
                if render_all:
                    for _ in range(skip):
                        assert p.tick(1, True, False)
                else:
                    assert p.tick(skip, True, False)
                ram = pyboy_wram(p)
                assert ram == expected_wram[i]
                assert p.memory[0xFF40] == 0x91
                np.copyto(screen, p.screen.ndarray[:, :, 0])
            counter.append(ram[0])
            hashes.append(sha256(screen.tobytes()).hexdigest())
            assert list(np.unique(screen)) == [0, 85, 170, 255]
        assert len(set(hashes[:4])) == 4
        assert all((b - a) % 256 == count for a, b, count in zip(counter, counter[1:], schedule[1:]))
        if backend == "rattle":
            if render_all:
                expected_hashes = hashes
            else:
                assert hashes == expected_hashes
                print(f"WRAM and frame pixels match Rattle render-all at all {len(schedule)} checkpoints", flush=True)
            p.core.rg_free(p.handle)
        else:
            assert hashes == expected_hashes
            print(f"WRAM after stepping {backend} ({mode}): 8192/8192 bytes and "
                  f"frame pixels match at all {len(schedule)} checkpoints "
                  f"through {sum(schedule)} frames (C000={counter[-1]})", flush=True)
            p.stop(save=False)


def join(processes):
    for p in processes:
        p.join(timeout=30)
        if p.exitcode != 0:
            raise RuntimeError(f"benchmark worker failed: {p.exitcode}")


def rl_lane(backend):
    p = pyboy(backend.endswith("fast"))
    assert pyboy_wram(p) == START_WRAM
    pixels = p.screen.ndarray[:, :, 0]
    obs = np.empty(OBS_SHAPE, dtype=np.uint8)
    acc = np.empty(OBS_SHAPE[1:], dtype=np.uint16)

    def observe():
        obs[1] = obs[0]
        np.add(pixels[::2, ::2], pixels[::2, 1::2], out=acc, dtype=np.uint16)
        acc[:] += pixels[1::2, ::2]
        acc[:] += pixels[1::2, 1::2]
        np.right_shift(acc, 2, out=obs[0], casting="unsafe")

    observe()
    obs[1] = obs[0]

    def step(output):
        assert p.tick(SKIP, True, False)
        observe()
        output[:] = obs

    return p, step


def verify_rl_stacks():
    p, step = rl_lane("pyboy-fast")
    try:
        target = np.empty(OBS_SHAPE, dtype=np.uint8)
        expected = []
        for _ in range(4):
            step(target)
            expected.append((target.copy(), pyboy_wram(p)))
        for backend in ("rattle", "rattle-split"):
            for lanes in (1, 64):
                with rattle_call_mode(backend), GameBoyVectorEnv(
                    ROM, lanes, workers=min(lanes, 8), warmup=WARM, frame_skip=SKIP, render_last=True
                ) as env:
                    env.reset()
                    assert all(native_wram(lane) == START_WRAM for lane in env._lanes)
                    actions = np.zeros(lanes, dtype=np.int64)
                    for stack, wram in expected:
                        actual, *_ = env.step(actions)
                        np.testing.assert_array_equal(actual, np.broadcast_to(stack, actual.shape))
                        assert all(native_wram(lane) == wram for lane in env._lanes)
                print(f"Final-frame RL check {ROM.name}, {backend}, {lanes} lanes: all lanes match "
                      f"PyBoy fast in four consecutive 2×72×80 stacks and 8192/8192 WRAM bytes", flush=True)
    finally:
        p.stop(save=False)


def rl_worker(backend, barrier, raw, lanes, i, workers, steps):
    output = np.frombuffer(raw, dtype=np.uint8).reshape((lanes, *OBS_SHAPE))
    targets = [output[j] for j in range(i, lanes, workers)]
    instances = [rl_lane(backend) for _ in targets]
    barrier.wait(timeout=30)
    for _ in range(steps):
        barrier.wait(timeout=30)
        for (_, step), target in zip(instances, targets):
            step(target)
        barrier.wait(timeout=30)
    for p, _ in instances:
        p.stop(save=False)


def rl(backend, lanes, total):
    steps = total // (lanes * SKIP)
    if backend in ("rattle", "rattle-split"):
        with rattle_call_mode(backend), GameBoyVectorEnv(
            ROM, lanes, workers=min(lanes, 8), frame_skip=SKIP,
            warmup=WARM, max_steps=steps+1, render_last=True
        ) as env:
            env.reset()
            assert all(native_wram(lane) == START_WRAM for lane in env._lanes)
            actions = np.zeros(lanes, dtype=np.int64)
            start = perf_counter()
            for _ in range(steps):
                observation, *_ = env.step(actions)
            finish = perf_counter()
    elif lanes == 1:
        p, step = rl_lane(backend)
        output = np.empty(OBS_SHAPE, dtype=np.uint8)
        start = perf_counter()
        for _ in range(steps):
            step(output)
        finish = perf_counter()
        p.stop(save=False)
    else:
        workers = min(lanes, 8)
        barrier = CTX.Barrier(workers + 1)
        raw = CTX.RawArray("B", lanes * int(np.prod(OBS_SHAPE)))
        output = np.frombuffer(raw, dtype=np.uint8).reshape((lanes, *OBS_SHAPE))
        processes = [CTX.Process(target=rl_worker,
                                 args=(backend, barrier, raw, lanes, i, workers, steps))
                     for i in range(workers)]
        for p in processes:
            p.start()
        barrier.wait(timeout=30)
        start = perf_counter()
        for _ in range(steps):
            barrier.wait(timeout=30)
            barrier.wait(timeout=30)
            observation = output.copy()
        finish = perf_counter()
        join(processes)
    return finish - start


def main():
    global ROM, START_WRAM
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=Path, action="append")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--single-frames", type=int, default=8192)
    parser.add_argument("--multi-frames", type=int, default=32768)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--split-control", action="store_true")
    args = parser.parse_args()
    roms = tuple(path.resolve() for path in (args.rom or [ROM]))
    for n, block in ((args.single_frames, SKIP), (args.multi_frames, 64 * SKIP)):
        assert n % block == 0
    print(f"versions: Python {platform.python_version()}, PyBoy {version('pyboy')}, "
          f"numpy {np.__version__}, Gymnasium {version('gymnasium')}, CPUs {CPUS}", flush=True)
    start_states = {}
    for ROM in roms:
        print(f"ROM {ROM.name} sha256={sha256(ROM.read_bytes()).hexdigest()}; "
              f"untimed frames: Rattle={WARM}, PyBoy={WARM + PYBOY_BOOT_FRAMES}; RL skip={SKIP}", flush=True)
        verify()
        verify_rl_stacks()
        start_states[ROM] = START_WRAM
    if args.verify_only:
        return
    if len(CPUS) < 8:
        parser.error("the benchmark requires at least eight available vCPUs; use --verify-only otherwise")
    engines = ("rattle", "pyboy-fast", "rattle-split") if args.split_control else ("rattle", "pyboy-fast")
    cases = [(engine, size) for engine in engines for size in (1, 64)]
    rows = {(rom, *case): [] for rom in roms for case in cases}
    rng = random.Random(129)
    for rep in range(1, args.repeats + 1):
        order = list(rows)
        rng.shuffle(order)
        for ROM, backend, lanes in order:
            START_WRAM = start_states[ROM]
            total = args.single_frames if lanes == 1 else args.multi_frames
            os.sched_setaffinity(0, CPUS[:1] if lanes == 1 else CPUS[:8])
            elapsed = rl(backend, lanes, total)
            fps = total / elapsed
            print(f"run {rep} {ROM.name:13} {backend:14} {lanes:2} lanes {total:5} frames "
                  f"{elapsed:7.3f} s {fps:8.1f} FPS", flush=True)
            rows[(ROM, backend, lanes)].append(fps)
    for (rom, backend, lanes), rates in rows.items():
        print(f"median {rom.name:13} {backend:14} {lanes:2} lanes {median(rates):8.1f} FPS "
              f"range [{min(rates):.1f}, {max(rates):.1f}]", flush=True)


if __name__ == "__main__":
    main()
