#!/usr/bin/env python3
from pathlib import Path
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gb_env import ACTIONS, OBS_SHAPE, GameBoyVectorEnv
from verify import ROMS, write_fixture


ACID = ROMS / "dmg-acid2.gb"


class JoypadReward:
    def reset(self, ram):
        return {"pressed": int(ram[0])}

    def step(self, ram):
        return 0.0, False, self.reset(ram)


class VectorTest(unittest.TestCase):
    def test_independent_lanes_and_exact_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            rom = Path(directory) / "buttons.gb"
            # Select the d-pad, read JOYP, write its low bits to WRAM, and repeat.
            write_fixture(rom, "3e 20 e0 00 f0 00 e6 0f ea 00 c0 18 f7")
            with GameBoyVectorEnv(rom, 2, workers=2, frame_skip=1, max_steps=2,
                                  reward_factory=JoypadReward) as env:
                with self.assertRaises(gym.error.ResetNeeded):
                    env.step([0, 0])
                before, info = env.reset()
                self.assertTrue(env.observation_space.contains(before))
                np.testing.assert_array_equal(info["pressed"], [15, 15])
                _, _, term, trunc, info = env.step([ACTIONS.index("right"), ACTIONS.index("left")])
                self.assertFalse(term.any() or trunc.any())
                np.testing.assert_array_equal(info["pressed"], [14, 13])
                after, _, term, trunc, info = env.step([ACTIONS.index("up"), ACTIONS.index("down")])
                self.assertFalse(term.any())
                self.assertTrue(trunc.all())
                np.testing.assert_array_equal(info["final_info"]["pressed"], [11, 7])
                np.testing.assert_array_equal(info["final_info"]["episode_length"], [2, 2])
                np.testing.assert_array_equal(info["pressed"], [15, 15])
                np.testing.assert_array_equal(after, before)
                self.assertEqual(info["final_obs"][0].shape, OBS_SHAPE)

    def test_open_source_frame_capture_snapshot_and_parallel_equivalence(self):
        frames = []
        with GameBoyVectorEnv(ACID, 1, warmup=0, frame_skip=1,
                              capture=lambda frame: frames.append(frame.copy())) as solo:
            solo.reset()
            for _ in range(12):
                current, *_ = solo.step([0])
            solo.save_start()
            start, _ = solo.reset()
            np.testing.assert_array_equal(start[:, 0], current[:, 0])
            bucket = frames[-1].reshape(72, 2, 80, 2).mean(axis=(1, 3)).astype(np.uint8)
            np.testing.assert_array_equal(start[0, 0], bucket)
            self.assertGreater(np.unique(bucket).size, 1)
            first, *_ = solo.step([0])
            solo.reset()
            repeat, *_ = solo.step([0])
            np.testing.assert_array_equal(first, repeat)
        with GameBoyVectorEnv(ACID, 4, workers=1) as serial, GameBoyVectorEnv(ACID, 4, workers=2) as parallel:
            np.testing.assert_array_equal(serial.reset()[0], parallel.reset()[0])
            for actions in ([0, 1, 2, 3], [4, 3, 2, 1], [8, 7, 6, 5]):
                for one, two in zip(serial.step(actions)[:4], parallel.step(actions)[:4]):
                    np.testing.assert_array_equal(one, two)
            masked, _ = parallel.reset(options={"reset_mask": np.array([1, 0, 0, 1], dtype=bool)})
            self.assertTrue(parallel.observation_space.contains(masked))

    def test_render_last_preserves_observations_across_frame_skips(self):
        for skip in (1, 8, 17):
            with self.subTest(skip=skip), GameBoyVectorEnv(
                    ACID, 1, warmup=0, frame_skip=skip) as all_frames, GameBoyVectorEnv(
                    ACID, 1, warmup=0, frame_skip=skip, render_last=True) as last:
                np.testing.assert_array_equal(all_frames.reset()[0], last.reset()[0])
                for i in range(32):
                    actions = [i % len(ACTIONS)]
                    np.testing.assert_array_equal(all_frames.step(actions)[0], last.step(actions)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
