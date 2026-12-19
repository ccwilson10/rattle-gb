# SPDX-License-Identifier: MIT
"""Build a ROM-only DMG test cartridge with an endlessly scrolling tile map."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--halt", action="store_true", help="run frame work and wait for a VBlank IRQ")
parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "build")
args = parser.parse_args()
image = bytearray(32768)
image[0x100:0x104] = bytes.fromhex("00 c3 50 01")
fixture = Path(__file__).resolve().parents[1] / "test-roms/dmg-acid2.gb"
image[0x104:0x134] = fixture.read_bytes()[0x104:0x134]
image[0x134:0x13E] = b"HALTFRAME " if args.halt else b"SCROLLTEST"
image[0x14D] = (-sum(image[0x134:0x14D]) - 25) & 255
code = bytearray()


def emit(hex_string):
    code.extend(bytes.fromhex(hex_string))


def branch(opcode, target):
    code.extend((opcode, (target - len(code) - 2) & 255))


emit("f3 31 fe ff")               # DI; LD SP,$FFFE
wait_vblank = len(code)
emit("f0 44 fe 90")                # Wait for VBlank before disabling the LCD.
branch(0x38, wait_vblank)
emit("af e0 40 e0 42 e0 43")
emit("21 00 80")                   # HL=$8000: four tile patterns.
tile_data = bytes.fromhex(
    "55 33 aa 66 55 cc aa 99 0f aa 87 55 c3 aa e1 55 "
    "ff 00 fe 01 fc 03 f8 07 f0 0f e0 1f c0 3f 80 7f "
    "00 ff 01 fe 03 fc 07 f8 0f f0 1f e0 3f c0 7f 80 "
    "11 88 22 44 44 22 88 11 88 11 44 22 22 44 11 88"
)
for byte in tile_data:
    code.extend((0x36, byte, 0x23))  # LD (HL),tile byte; INC HL.
emit("21 00 98 01 00 04")          # HL=$9800, BC=1024 background entries.
map_loop = len(code)
emit("7d e6 03 22 0b 78 b1")       # Map columns repeat the four tiles.
branch(0x20, map_loop)
emit("3e e4 e0 47 af ea 00 c0")
if args.halt:
    # VBlank interrupt: increment the frame counter, update SCX and wake the frame loop.
    handler = bytes.fromhex("f5 fa 00 c0 3c ea 00 c0 e0 43 3e 01 e0 80 f1 d9")
    image[0x40:0x40 + len(handler)] = handler
    emit("e0 0f e0 80 3e 01 ea ff ff 3e 91 e0 40 fb")
    frame = len(code)
    emit("76 f0 80 a7")
    branch(0x28, frame)
    emit("af e0 80 21 20 c0 06 40")
    work = len(code)
    emit("7e 80 07 22 05")         # Update 64 work-RAM bytes using ordinary ALU, load and store ops.
    branch(0x20, work)
    branch(0x18, frame)
else:
    emit("3e 91 e0 40")
    frame = len(code)
    emit("f0 44 fe 90")            # Wait until next VBlank.
    branch(0x38, frame)
    emit("fa 00 c0 3c ea 00 c0 e0 43")
    leave_vblank = len(code)
    emit("f0 44 fe 90")
    branch(0x30, leave_vblank)
    branch(0x18, frame)
image[0x150:0x150 + len(code)] = code
checksum = sum(image) & 65535
image[0x14E:0x150] = checksum.to_bytes(2, "big")
args.out_dir.mkdir(parents=True, exist_ok=True)
(args.out_dir / ("haltframe.gb" if args.halt else "scrolltest.gb")).write_bytes(image)
