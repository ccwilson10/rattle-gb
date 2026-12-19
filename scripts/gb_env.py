import ctypes as C
import os
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space


ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "build/librattle_gb_rl.so"
FPS = 4194304 / 70224
ACTIONS = ("noop", "right", "left", "up", "down", "a", "b", "select", "start")
BUTTONS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
OBS_SHAPE = (2, 72, 80)


def _library(path):
    core = C.CDLL(str(Path(path).resolve()))
    ptr = C.c_void_p
    signatures = {
        "new": (ptr, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t, ptr),
        "step": (C.c_int32, ptr, C.c_uint8, C.c_uint32),
        "step_observed": (C.c_int32, ptr, C.c_uint8, C.c_uint32, C.c_uint32),
        "observe": (C.c_int32, ptr, C.c_uint8, C.c_uint32, C.c_bool, ptr),
        "frame": (None, ptr, C.c_bool, ptr),
        "ram": (None, ptr, ptr),
        "snapshot": (None, ptr),
        "reset": (None, ptr),
        "free": (None, ptr),
    }
    for name, (restype, *argtypes) in signatures.items():
        function = getattr(core, "rg_" + name)
        function.restype = restype
        function.argtypes = argtypes
    return core


@dataclass(frozen=True)
class RedWeights:
    tile: float = 0.02
    route: float = 1.0
    level: float = 0.25
    hp: float = 0.05
    event: float = 0.2
    badge: float = 8.0
    brock: float = 8.0


class RedReward:
    # English Red/Blue layout: pret/pokered ram/wram.asm and constants/{map,event}_constants.asm.
    BROCK_EVENT = 0x77
    ROUTE = (0x00, 0x0C, 0x01, 0x0D, 0x32, 0x33, 0x2F, 0x02, 0x36)
    STAGE = {map_id: i + 1 for i, map_id in enumerate(ROUTE)}

    def __init__(self, weights=RedWeights()):
        self.weights = weights

    def read(self, ram):
        def byte(addr):
            return int(ram[addr - 0xC000])

        def word(addr):
            return 256 * byte(addr) + byte(addr + 1)

        map_id, y, x = (byte(addr) for addr in (0xD35E, 0xD361, 0xD362))
        count = byte(0xD163)
        party = [
            (byte(addr + 33), word(addr + 1), word(addr + 34))
            for addr in (0xD16B + 44 * i for i in range(count if count <= 6 else 0))
        ]
        levels = sum(level for level, _, _ in party)
        hp = sum(min(hp, maximum) for _, hp, maximum in party) / max(1, sum(m for _, _, m in party))
        events = int.from_bytes(ram[0x1747:0x1887], "little")
        badges = byte(0xD356)
        brock = bool(events & (1 << self.BROCK_EVENT))
        stage = self.STAGE.get(map_id, 0)
        info = dict(map_id=map_id, route_stage=stage, party_levels=levels, hp=hp,
                    badges=badges.bit_count(), boulder_badge=bool(badges & 1), brock_defeated=brock)
        return (map_id, y, x), stage, max(0, levels - 5), hp, events, badges, brock, info

    def reset(self, ram):
        tile, self.stage, self.level, self.hp, self.events, self.badges, _, info = self.read(ram)
        self.tiles = {tile}
        return info

    def step(self, ram):
        tile, stage, level, hp, events, badges, brock, info = self.read(ram)
        new_events, new_badges = events & ~self.events, badges & ~self.badges
        brock_flag = 1 << self.BROCK_EVENT
        w = self.weights
        reward = (
            w.tile * (tile not in self.tiles)
            + w.route * max(0, stage - self.stage)
            + w.level * max(0, level - self.level)
            + w.hp * (hp - self.hp)
            + w.event * (new_events & ~brock_flag).bit_count()
            + w.badge * new_badges.bit_count()
            + w.brock * bool(new_events & brock_flag)
        )
        self.tiles.add(tile)
        self.stage, self.level, self.hp = max(stage, self.stage), max(level, self.level), hp
        self.events, self.badges = self.events | events, self.badges | badges
        return reward, brock and bool(badges & 1), info


class _Lane:
    def __init__(self, core, rom, save, reward):
        self.core, self.reward = core, reward
        self.obs = np.zeros(OBS_SHAPE, dtype=np.uint8)
        self.obs_data = self.obs.ctypes.data
        self.ram = np.zeros(0x2000, dtype=np.uint8) if reward is not None else None
        error = C.create_string_buffer(256)
        self.handle = core.rg_new(rom, len(rom), save, len(save), error)
        if self.handle is None:
            raise ValueError(error.value.decode())

    def advance(self, buttons, frames, until_observation=None):
        if frames:
            pc = (self.core.rg_step(self.handle, buttons, frames) if until_observation is None
                  else self.core.rg_step_observed(self.handle, buttons, frames, until_observation))
            if pc >= 0:
                raise RuntimeError(f"invalid opcode at {pc:04x}")

    def read_ram(self):
        self.core.rg_ram(self.handle, self.ram.ctypes.data)
        return self.ram

    def reset(self):
        self.core.rg_reset(self.handle)
        self.core.rg_frame(self.handle, False, self.obs_data)
        self.obs[1] = self.obs[0]
        self.age, self.total = 0, 0.0
        return self.reward.reset(self.read_ram()) if self.reward is not None else {}

    def step(self, action, skip, limit, capture, render_last):
        if capture is None:
            pc = self.core.rg_observe(self.handle, BUTTONS[action], skip, render_last, self.obs_data)
            if pc >= 0:
                raise RuntimeError(f"invalid opcode at {pc:04x}")
        else:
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

    def play(self, action, skip, capture=None, render_last=False):
        if capture is None:
            buttons = BUTTONS[action]
            if buttons == 0 or skip == 1:
                self.advance(buttons, skip, skip if render_last else None)
            else:
                self.advance(buttons, skip - 1, skip if render_last else None)
                self.advance(0, 1, 1 if render_last else None)
        else:
            frame = np.empty((144, 160), dtype=np.uint8)
            for i in range(skip):
                self.advance(BUTTONS[action] if i < max(1, skip - 1) else 0, 1)
                self.core.rg_frame(self.handle, True, frame.ctypes.data)
                capture(frame)


class GameBoyVectorEnv(VectorEnv):
    """Independent DMG lanes, two grayscale frames per observation, same-step reset."""

    metadata = {"render_modes": [], "autoreset_mode": AutoresetMode.SAME_STEP}
    render_mode = None

    def __init__(self, rom, num_envs=8, *, core=CORE, workers=None, frame_skip=8, max_steps=8192,
                 warmup=120, battery_save=None, start_actions=(), reward_factory=None, capture=None,
                 render_last=False):
        if min(num_envs, frame_skip, max_steps) < 1 or warmup < 0 or max(warmup, frame_skip) > 2**32 - 1:
            raise ValueError("invalid batch size, time limit, frame skip or warmup")
        if workers is not None and workers < 1:
            raise ValueError("workers must be positive")
        if capture is not None and num_envs != 1:
            raise ValueError("frame capture requires one lane")
        self.num_envs, self.frame_skip, self.max_steps = num_envs, frame_skip, max_steps
        self.capture = capture
        self.render_last = render_last
        self.single_action_space = gym.spaces.Discrete(len(ACTIONS))
        self.single_observation_space = gym.spaces.Box(0, 255, OBS_SHAPE, dtype=np.uint8)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self._lanes, self._pool, self._ready = [], None, False
        native = _library(core)
        rom = Path(rom).read_bytes()
        save = Path(battery_save).read_bytes() if battery_save is not None else b""
        self.workers = min(workers or len(os.sched_getaffinity(0)), num_envs)
        start_actions = tuple(ACTIONS.index(action) for action in start_actions)

        def prime(i):
            lane = self._lanes[i]
            lane.advance(0, warmup)
            for action in start_actions:
                lane.play(action, frame_skip)

        try:
            if self.workers > 1:
                self._pool = ThreadPoolExecutor(self.workers)
            for _ in range(num_envs):
                self._lanes.append(_Lane(native, rom, save, reward_factory() if reward_factory else None))
            self._map(prime)
            self.save_start()
        except BaseException:
            self.close()
            raise

    def _map(self, job):
        indices = range(self.num_envs)
        if self._pool is None:
            return [job(i) for i in indices]
        batches = [indices[i::self.workers] for i in range(self.workers)]
        futures = [self._pool.submit(lambda batch: [(i, job(i)) for i in batch], batch) for batch in batches]
        wait(futures)
        result = [None] * self.num_envs
        for future in futures:
            for i, value in future.result():
                result[i] = value
        return result

    def _require_open(self):
        if self.closed:
            raise RuntimeError("environment is closed")

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *_):
        self.close()

    def save_start(self):
        """Use each lane's current full emulator state as its new reset state."""
        self._require_open()
        for lane in self._lanes:
            lane.core.rg_snapshot(lane.handle)
        self._ready = False

    def reset(self, *, seed=None, options=None):
        self._require_open()
        super().reset(seed=seed)
        mask = np.ones(self.num_envs, dtype=bool)
        if options is not None and "reset_mask" in options:
            mask = np.asarray(options["reset_mask"])
            if mask.shape != (self.num_envs,) or mask.dtype != bool or not mask.any():
                raise ValueError("reset_mask must select at least one lane")
            if not self._ready and not mask.all():
                raise ValueError("reset all lanes before using a reset mask")
        infos = {}
        for i, info in enumerate(self._map(lambda i: self._lanes[i].reset() if mask[i] else {})):
            self._add_info(infos, info, i)
        self._ready = True
        return np.stack([lane.obs for lane in self._lanes]), infos

    def step(self, actions):
        self._require_open()
        if not self._ready:
            raise gym.error.ResetNeeded("reset the environment before stepping")
        actions = np.asarray(actions)
        if self.num_envs == 1 and actions.dtype.kind in "iu" and actions.shape == (1,):
            action = int(actions[0])
            if not 0 <= action < len(ACTIONS):
                raise ValueError("expected one discrete button action per lane")
            obs, reward, terminated, truncated, info = self._lanes[0].step(
                action, self.frame_skip, self.max_steps, self.capture, self.render_last)
            infos = {}
            self._add_info(infos, info, 0)
            return (obs[np.newaxis].copy(), np.asarray([reward], dtype=np.float32),
                    np.asarray([terminated]), np.asarray([truncated]), infos)
        if actions.dtype.kind not in "iu" or not self.action_space.contains(actions):
            raise ValueError("expected one discrete button action per lane")
        results = self._map(lambda i: self._lanes[i].step(
            actions[i], self.frame_skip, self.max_steps, self.capture, self.render_last))
        obs, rewards, terminated, truncated, lane_infos = zip(*results)
        infos = {}
        for i, info in enumerate(lane_infos):
            self._add_info(infos, info, i)
        return (np.stack(obs), np.asarray(rewards, dtype=np.float32), np.asarray(terminated),
                np.asarray(truncated), infos)

    def close_extras(self, **kwargs):
        if self._pool is not None:
            self._pool.shutdown()
        for lane in self._lanes:
            lane.core.rg_free(lane.handle)
        self._lanes.clear()
