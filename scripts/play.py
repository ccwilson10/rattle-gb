#!/usr/bin/env python3
import argparse
import ctypes as C
import ctypes.util
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 160, 144
PIXELS = WIDTH * HEIGHT
FPS = 4194304 / 70224
DISPLAY_INTERVAL = 1 / 60
VIDEO = 0x20
QUIT = 0x100
ACCELERATED = 0x02
INDEX8 = 0x13000801
RGB888 = 0x16161804
KEYS = (79, 80, 82, 81, 27, 29, 229, 40)  # right, left, up, down, X, Z, RShift, Enter


class PixelFormat(C.Structure):
    _fields_ = [("format", C.c_uint32), ("palette", C.c_void_p)]


class Surface(C.Structure):
    _fields_ = [
        ("flags", C.c_uint32), ("format", C.POINTER(PixelFormat)),
        ("width", C.c_int), ("height", C.c_int), ("pitch", C.c_int), ("pixels", C.c_void_p),
    ]


class Color(C.Structure):
    _fields_ = [(channel, C.c_uint8) for channel in ("r", "g", "b", "a")]


class Screen:
    def __init__(self, scale):
        library = ctypes.util.find_library("SDL2-2.0")
        if not library:
            raise RuntimeError("SDL2 runtime not found (install libsdl2-2.0-0)")
        self.sdl = C.CDLL(library)
        ptr, num, text = C.c_void_p, C.c_int, C.c_char_p
        for name, returns, args in (
            ("SDL_Init", num, [C.c_uint32]),
            ("SDL_Quit", None, []),
            ("SDL_GetError", text, []),
            ("SDL_CreateWindow", ptr, [text, num, num, num, num, C.c_uint32]),
            ("SDL_CreateRenderer", ptr, [ptr, num, C.c_uint32]),
            ("SDL_RenderSetLogicalSize", num, [ptr, num, num]),
            ("SDL_CreateTexture", ptr, [ptr, C.c_uint32, num, num, num]),
            ("SDL_CreateRGBSurfaceWithFormat", C.POINTER(Surface), [C.c_uint32, num, num, num, C.c_uint32]),
            ("SDL_SetPaletteColors", num, [ptr, C.POINTER(Color), num, num]),
            ("SDL_UpperBlit", num, [C.POINTER(Surface), ptr, C.POINTER(Surface), ptr]),
            ("SDL_FreeSurface", None, [C.POINTER(Surface)]),
            ("SDL_DestroyTexture", None, [ptr]),
            ("SDL_DestroyRenderer", None, [ptr]),
            ("SDL_DestroyWindow", None, [ptr]),
            ("SDL_PollEvent", num, [ptr]),
            ("SDL_GetKeyboardState", C.POINTER(C.c_uint8), [ptr]),
            ("SDL_UpdateTexture", num, [ptr, ptr, ptr, num]),
            ("SDL_RenderClear", num, [ptr]),
            ("SDL_RenderCopy", num, [ptr, ptr, ptr, ptr]),
            ("SDL_RenderPresent", None, [ptr]),
            ("SDL_SetWindowTitle", None, [ptr, text]),
        ):
            func = getattr(self.sdl, name)
            func.restype, func.argtypes = returns, args
        self.window = self.renderer = self.texture = self.gray = self.rgb = None
        self.check(self.sdl.SDL_Init(VIDEO) == 0)
        try:
            self.window = self.sdl.SDL_CreateWindow(
                b"Rattle GB", 0x2FFF0000, 0x2FFF0000, WIDTH * scale, HEIGHT * scale, 0x20
            )
            self.check(self.window)
            self.renderer = self.sdl.SDL_CreateRenderer(self.window, -1, ACCELERATED)
            if not self.renderer:
                self.renderer = self.sdl.SDL_CreateRenderer(self.window, -1, 0)
            self.check(self.renderer)
            self.check(self.sdl.SDL_RenderSetLogicalSize(self.renderer, WIDTH, HEIGHT) == 0)
            self.texture = self.sdl.SDL_CreateTexture(self.renderer, RGB888, 1, WIDTH, HEIGHT)
            self.check(self.texture)
            self.gray = self.sdl.SDL_CreateRGBSurfaceWithFormat(0, WIDTH, HEIGHT, 8, INDEX8)
            self.rgb = self.sdl.SDL_CreateRGBSurfaceWithFormat(0, WIDTH, HEIGHT, 32, RGB888)
            self.check(self.gray and self.rgb)
            palette = (Color * 256)(*(Color(value, value, value, 255) for value in range(256)))
            self.check(self.sdl.SDL_SetPaletteColors(self.gray.contents.format.contents.palette, palette, 0, 256) == 0)
        except Exception:
            self.close()
            raise
        self.event = (C.c_uint64 * 7)()

    def check(self, ok):
        if not ok:
            raise RuntimeError(self.sdl.SDL_GetError().decode(errors="replace"))

    def close(self):
        if self.gray:
            self.sdl.SDL_FreeSurface(self.gray)
        if self.rgb:
            self.sdl.SDL_FreeSurface(self.rgb)
        if self.texture:
            self.sdl.SDL_DestroyTexture(self.texture)
        if self.renderer:
            self.sdl.SDL_DestroyRenderer(self.renderer)
        if self.window:
            self.sdl.SDL_DestroyWindow(self.window)
        self.sdl.SDL_Quit()

    def input(self):
        while self.sdl.SDL_PollEvent(C.byref(self.event)):
            if self.event[0] & 0xFFFFFFFF == QUIT:
                return None
        keys = self.sdl.SDL_GetKeyboardState(None)
        if keys[41]:
            return None
        buttons = sum(bool(keys[key]) << bit for bit, key in enumerate(KEYS))
        return buttons, bool(keys[44])

    def draw(self, frame):
        C.memmove(self.gray.contents.pixels, frame, PIXELS)
        self.check(self.sdl.SDL_UpperBlit(self.gray, None, self.rgb, None) == 0)
        rgb = self.rgb.contents
        self.check(self.sdl.SDL_UpdateTexture(self.texture, None, rgb.pixels, rgb.pitch) == 0)
        self.check(self.sdl.SDL_RenderClear(self.renderer) == 0)
        self.check(self.sdl.SDL_RenderCopy(self.renderer, self.texture, None, None) == 0)
        self.sdl.SDL_RenderPresent(self.renderer)

    def title(self, title):
        self.sdl.SDL_SetWindowTitle(self.window, title.encode())


def run(args):
    if args.record and (args.record.exists() or args.record.is_symlink()):
        raise RuntimeError(f"clip already exists: {args.record}")
    interrupted = False

    def stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, stop)
    screen = Screen(args.scale)
    encoder = core = None
    pipe_closed = False
    try:
        command = [str(args.core.resolve()), "stream", str(args.rom.resolve())]
        if not args.no_save:
            save = args.rom.with_suffix(args.rom.suffix + ".sav").resolve()
            if save == args.rom.resolve():
                raise RuntimeError("the save path points at the ROM")
            command.append(str(save))
        core = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)
        deadline = stats_start = time.perf_counter()
        frames = stats_frames = 0
        buttons, turbo = 0, False
        next_present = deadline
        while not interrupted and (args.frames is None or frames < args.frames):
            fast = turbo or args.speed == 0 or args.speed > 1
            present = not fast or time.perf_counter() >= next_present
            if present:
                inputs = screen.input()
                if inputs is None:
                    break
                buttons, turbo = inputs
            core.stdin.write(bytes([buttons]))
            core.stdin.flush()
            frame = core.stdout.read(PIXELS)
            if len(frame) != PIXELS:
                pipe_closed = True
                break
            if present:
                draw_start = time.perf_counter()
                screen.draw(frame)
                draw_end = time.perf_counter()
                next_present = max(draw_start + DISPLAY_INTERVAL, draw_end + DISPLAY_INTERVAL / 2)
            if args.record and encoder is None:
                encoder = subprocess.Popen(
                    [
                        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
                        "-f", "rawvideo", "-pixel_format", "gray", "-video_size", "160x144",
                        "-framerate", args.record_fps, "-i", "pipe:0", "-vf", "scale=640:576:flags=neighbor",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.record.resolve()),
                    ],
                    stdin=subprocess.PIPE, start_new_session=True,
                )
            if encoder:
                encoder.stdin.write(frame)
            frames += 1
            stats_frames += 1
            now = time.perf_counter()
            if now - stats_start >= 1:
                recorded = " | REC" if encoder else ""
                screen.title(f"Rattle GB | {stats_frames / (now - stats_start):.0f} FPS{recorded}")
                stats_start, stats_frames = now, 0
            if args.speed > 0 and not turbo:
                interval = 1 / (FPS * args.speed)
                deadline = max(deadline + interval, now - interval)
                time.sleep(max(0, deadline - now))
            else:
                deadline = now
    except BrokenPipeError:
        pipe_closed = True
    finally:
        try:
            for child in (core, encoder):
                if child:
                    try:
                        child.stdin.close()
                    except BrokenPipeError:
                        pass
            core_status = core.wait() if core else 0
            encoder_status = encoder.wait() if encoder else 0
        finally:
            screen.close()
    if core_status or encoder_status:
        return 1
    if pipe_closed:
        raise RuntimeError("emulator or recorder stopped before the frame was complete")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Play and optionally record a local DMG cartridge")
    parser.add_argument("rom", type=Path)
    parser.add_argument("--core", type=Path, default=ROOT / "build/rattle-gb")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--speed", type=float, default=1, help="speed multiplier; 0 means uncapped")
    parser.add_argument("--record", type=Path, metavar="CLIP.mp4")
    parser.add_argument("--record-fps", default="262144/4389", help="output video frame rate")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--frames", type=int, help="stop after this many frames")
    args = parser.parse_args()
    if not 1 <= args.scale <= 12 or not 0 <= args.speed <= 100:
        parser.error("scale must be 1–12 and speed 0–100")
    if args.frames is not None and args.frames < 1:
        parser.error("frame count must be positive")
    try:
        return run(args)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as error:
        print(f"rattle-gb: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
