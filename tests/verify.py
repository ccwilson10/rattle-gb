#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
ROMS = ROOT / "test-roms"
ACCEPTANCE = ROMS / "mooneye/acceptance"
MOONEYE = {
    "CPU": (
        "bits/mem_oam", "bits/reg_f", "di_timing-GS", "ei_sequence", "ei_timing",
        "halt_ime0_ei", "halt_ime0_nointr_timing", "halt_ime1_timing", "halt_ime1_timing2-GS",
        "instr/daa", "pop_timing", "rapid_di_ei",
    ),
    "interrupts": ("if_ie_registers", "interrupts/ie_push", "intr_timing", "reti_intr_timing"),
    "timers": (
        "div_timing", "timer/div_write", "timer/tim00", "timer/tim00_div_trigger", "timer/tim01",
        "timer/tim01_div_trigger", "timer/tim10", "timer/tim10_div_trigger", "timer/tim11",
        "timer/tim11_div_trigger", "timer/tima_reload", "timer/tima_write_reloading",
        "timer/tma_write_reloading",
    ),
    "DMA": ("oam_dma/basic", "oam_dma/reg_read", "oam_dma/sources-GS", "oam_dma_timing"),
    "PPU": ("ppu/intr_1_2_timing-GS", "ppu/intr_2_0_timing", "ppu/stat_irq_blocking"),
    "DMG-ABC initialization / I/O": ("boot_regs-dmgABC", "bits/unused_hwio-GS"),
}


def invoke(*command):
    return subprocess.run(command, capture_output=True, timeout=60)


def write_fixture(path, code, battery=False):
    rom = bytearray((ROMS / "dmg-acid2.gb").read_bytes())
    rom[0x100:0x104] = bytes.fromhex("00 c3 50 01")
    rom[0x147] = 3 if battery else 0
    rom[0x149] = 2 if battery else 0
    rom[0x14D] = (-sum(rom[0x134:0x14D]) - 25) & 255
    program = bytes.fromhex(code)
    rom[0x150:0x150 + len(program)] = program
    path.write_bytes(rom)


def verify_review_cases(core, artifacts, recording):
    battery = artifacts / "battery.gb"
    # Enable MBC1 RAM, select upper bank 1 in advanced mode, and write/read the only bank.
    write_fixture(battery, "3e 0a ea 00 00 3e 01 ea 00 40 ea 00 60 3e 5a ea 00 a0 fa 00 a0 e0 01 3e 81 e0 02 18 fe",
                  battery=True)
    result = invoke(core, "serial", battery, "1")
    cases = [("MBC1 single RAM bank", result.returncode == 0 and result.stdout == b"\x5a", result)]

    save = artifacts / "battery.sav"
    old_save = bytes([0x11]) * 8192
    save.write_bytes(old_save)
    result = subprocess.run(
        ["bash", "-c", 'trap "" XFSZ; ulimit -f 1; exec "$@"', "save-limit", core, "stream", battery, save],
        input=b"\0", capture_output=True, timeout=60,
    )
    cases.append(("failed save preserves prior data", result.returncode == 1 and save.read_bytes() == old_save, result))

    path = artifacts / os.fsdecode(b"non-utf8-\xff.gb")
    write_fixture(path, "18 fe")
    result = invoke(core, "bench", path, "1")
    cases.append(("non-UTF-8 ROM path", result.returncode == 0, result))

    lcd = artifacts / "lcd-restart.gb"
    # Wait for VBlank, restart the LCD off-phase, and draw a black background.
    write_fixture(lcd, "f0 44 fe 90 20 fa af e0 40 3e 91 e0 40 3e 03 e0 47 18 fe")
    result = subprocess.run([core, "stream", lcd], input=b"\0\0", capture_output=True, timeout=60)
    pixels = 160 * 144
    cases.append(("LCD restart publishes whole frames",
                  result.returncode == 0 and result.stdout == bytes([255]) * pixels + bytes(pixels), result))

    if recording:
        interrupt_rom = artifacts / "interrupt.gb"
        write_fixture(interrupt_rom, "3e 0a ea 00 00 3e 5a ea 00 a0 18 fe", battery=True)
        clip = artifacts / "interrupt.mp4"
        process = subprocess.Popen(
            [sys.executable, ROOT / "scripts/play.py", interrupt_rom, "--core", core, "--record", clip],
            start_new_session=True, env=dict(os.environ, SDL_VIDEODRIVER="dummy"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 10
        while not clip.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        started = clip.exists() and process.poll() is None
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
        stdout, stderr = process.communicate(timeout=15)
        result = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
        interrupt_save = interrupt_rom.with_suffix(".gb.sav")
        cases.append(("terminal Ctrl+C saves battery RAM",
                      started and process.returncode == 0 and interrupt_save.exists()
                      and interrupt_save.read_bytes()[0] == 0x5A, result))
    failures = 0
    for name, passed, result in cases:
        failures += not passed
        detail = "" if passed else f" (exit {result.returncode}, {result.stderr.decode(errors='replace').strip()})"
        print(f"{'PASS' if passed else 'FAIL'}  {name}{detail}")
    return failures


def verify(core, survey, recording, artifacts):
    failures = verify_review_cases(core, artifacts, recording)
    non_rom = artifacts / "not-a-rom.gb"
    non_rom.write_bytes(bytes(0x8000))
    bad_checksum = artifacts / "bad-checksum.gb"
    dmg_acid = bytearray((ROMS / "dmg-acid2.gb").read_bytes())
    dmg_acid[0x14D] ^= 1
    bad_checksum.write_bytes(dmg_acid)
    for path, expected in ((non_rom, b"Nintendo logo mismatch"), (bad_checksum, b"checksum mismatch")):
        result = invoke(core, "bench", path, "1")
        passed = result.returncode == 1 and expected in result.stderr
        failures += not passed
        print(f"{'PASS' if passed else 'FAIL'}  invalid cartridge: {expected.decode()}")

    for name, expected in (
        ("cpu_instrs", b"Passed all tests"), ("instr_timing", b"Passed"), ("mem_timing", b"Passed all tests")
    ):
        result = invoke(core, "serial", ROMS / f"{name}.gb", "3800")
        passed = result.returncode == 0 and expected in result.stdout.splitlines()
        failures += not passed
        detail = " / ".join(line for line in result.stdout.decode(errors="replace").splitlines() if line)[-130:]
        print(f"{'PASS' if passed else 'FAIL'}  blargg/{name}: {detail or result.stderr.decode().strip()}")

    frame = artifacts / "acid2.gray"
    result = invoke(core, "frame", ROMS / "dmg-acid2.gb", "120", frame)
    reference = invoke(
        "ffmpeg", "-v", "error", "-i", ROMS / "reference-dmg.png", "-f", "rawvideo", "-pix_fmt", "gray", "-"
    )
    passed = (
        result.returncode == reference.returncode == 0
        and len(reference.stdout) == 160 * 144 and frame.read_bytes() == reference.stdout
    )
    failures += not passed
    print(f"{'PASS' if passed else 'FAIL'}  dmg-acid2: pixel comparison against the upstream DMG reference")

    groups = MOONEYE
    if survey:
        groups = {"all acceptance (includes other Game Boy models)": tuple(
            str(file.relative_to(ACCEPTANCE).with_suffix("")) for file in sorted(ACCEPTANCE.rglob("*.gb"))
        )}
    for group, names in groups.items():
        count = 0
        for name in names:
            result = invoke(core, "mooneye", ACCEPTANCE / f"{name}.gb", "180")
            if result.returncode or result.stdout.strip() != b"PASS":
                print(f"      FAIL {name}: {result.stderr.decode().strip() or 'missing PASS signature'}")
            else:
                count += 1
        failures += len(names) - count
        print(f"{'PASS' if count == len(names) else 'FAIL'}  Mooneye {group}: {count}/{len(names)}")

    if recording:
        clip = artifacts / "smoke.mp4"
        playback = [sys.executable, ROOT / "scripts/play.py", "--core", core, "--no-save", "--speed", "0"]
        env = dict(os.environ, SDL_VIDEODRIVER="dummy")
        result = subprocess.run(
            [*playback, ROMS / "dmg-acid2.gb", "--frames", "120", "--record", clip],
            env=env, capture_output=True, timeout=60,
        )
        probe = invoke(
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=codec_name,width,height,nb_frames", "-of", "json", clip,
        )
        expected = [{"codec_name": "h264", "width": 640, "height": 576, "nb_frames": "120"}]
        passed = result.returncode == probe.returncode == 0 and json.loads(probe.stdout)["streams"] == expected
        failures += not passed
        print(f"{'PASS' if passed else 'FAIL'}  SDL/FFmpeg: 120-frame H.264 clip at 640×576")
        if not passed:
            print((result.stderr + probe.stderr).decode(errors="replace").strip())
        clip_before = clip.read_bytes() if clip.exists() else None
        for path, target, expected in (
            (artifacts / "missing.gb", artifacts / "missing.mp4", b"cannot read ROM:"),
            (non_rom, artifacts / "invalid.mp4", b"Nintendo logo mismatch"),
            (ROMS / "dmg-acid2.gb", clip, b"clip already exists:"),
        ):
            result = subprocess.run(
                [*playback, path, "--frames", "2", "--record", target],
                env=env, capture_output=True, timeout=60,
            )
            lines = result.stderr.splitlines()
            passed = result.returncode == 1 and len(lines) == 1 and expected in lines[0]
            if target == clip:
                passed = passed and target.exists() and target.read_bytes() == clip_before
            else:
                passed = passed and not target.exists()
            failures += not passed
            print(f"{'PASS' if passed else 'FAIL'}  playback reports only: {expected.decode()}")
            if not passed:
                print(result.stderr.decode(errors="replace").strip())
    return failures


def main():
    parser = argparse.ArgumentParser(description="Verify the emulator against locally downloaded test ROMs")
    parser.add_argument("--core", type=Path, default=ROOT / "build/rattle-gb")
    parser.add_argument("--survey", action="store_true", help="run all Mooneye acceptance tests, including unsupported cases")
    parser.add_argument("--recording", action="store_true", help="also verify film recording through SDL's dummy driver")
    args = parser.parse_args()
    if not args.core.is_file():
        parser.error(f"build the emulator first: {args.core}")
    if not (ROMS / "dmg-acid2.gb").is_file() or not ACCEPTANCE.is_dir():
        parser.error("run bash scripts/fetch-tests.sh first")
    with tempfile.TemporaryDirectory(prefix="verify-", dir=args.core.resolve().parent) as folder:
        failures = verify(args.core.resolve(), args.survey, args.recording, Path(folder))
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
