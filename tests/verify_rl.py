#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gb_env import ACTIONS, OBS_SHAPE, GameBoyVectorEnv, RedReward, RedWeights
from train_ppo import Policy, advantages, train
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

    def test_red_ram_brock_requires_both_flags_and_exploration_is_one_shot(self):
        ram = bytearray(0x2000)
        weights = RedWeights()
        reward = RedReward(weights)
        reward.reset(ram)
        ram[0x1361] = 4
        self.assertAlmostEqual(reward.step(ram)[0], weights.tile)
        self.assertEqual(reward.step(ram)[0], 0)
        ram[0x135E] = 0x33
        self.assertGreater(reward.step(ram)[0], weights.route)
        ram[0x1163], ram[0x118C] = 1, 6
        ram[0x116D], ram[0x118E] = 10, 20
        _, _, info = reward.step(ram)
        self.assertEqual(info["party_levels"], 6)
        self.assertEqual(info["hp"], 0.5)
        ram[0x1755] = 0x80
        event, won, info = reward.step(ram)
        self.assertEqual(event, weights.brock)
        self.assertFalse(won)
        self.assertTrue(info["brock_defeated"])
        ram[0x1356] = 1
        badge, won, info = reward.step(ram)
        self.assertEqual(badge, weights.badge)
        self.assertTrue(won)
        self.assertTrue(info["boulder_badge"])
        self.assertEqual(reward.step(ram)[0], 0)

    def test_gae_uses_truncation_value_but_does_not_cross_reset(self):
        t = torch.tensor
        actual = advantages(t([[1.], [2.], [3.]]), t([[0.], [1.], [1.]]),
                            t([[1.], [4.], [9.]]), t([[False], [False], [True]]),
                            t([[False], [True], [False]]), gamma=0.5, lam=1)
        torch.testing.assert_close(actual, t([[3.], [3.], [2.]]))

    def test_cpu_ppo_updates_and_checkpoint(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        policy = Policy()
        count = sum(p.numel() for p in policy.parameters())
        self.assertLess(abs(count * 4 - 2_000_000), 100_000)
        before = policy.critic.bias.detach().clone()
        with tempfile.TemporaryDirectory() as directory, GameBoyVectorEnv(ACID, 2, max_steps=2) as env:
            path = Path(directory) / "policy.pt"
            sibling = path.with_name(path.name + ".tmp")
            sibling.write_bytes(b"existing temporary file")
            args = SimpleNamespace(seed=0, rollout=4, updates=1, epochs=1, minibatch=4,
                                   save_every=1, checkpoint=path)
            optimizer = torch.optim.Adam(policy.parameters(), lr=2.5e-4)
            train(env, policy, optimizer, args, torch.device("cpu"))
            saved = torch.load(path, weights_only=True)
            self.assertEqual(sibling.read_bytes(), b"existing temporary file")
            self.assertEqual(saved["steps"], 8)
            self.assertTrue(torch.isfinite(saved["model"]["actor.weight"]).all())
            self.assertFalse(torch.equal(before, saved["model"]["critic.bias"]))


def benchmark(n_steps):
    for workers, sizes in ((1, (1, 4, 16)), (2, (4, 16))):
        for size in sizes:
            with GameBoyVectorEnv(ACID, size, workers=workers) as env:
                env.reset()
                actions = np.zeros(size, dtype=np.int64)
                start = time.perf_counter()
                for _ in range(n_steps):
                    env.step(actions)
                rate = size * n_steps / (time.perf_counter() - start)
                print(f"{size:2} lanes / {workers} worker(s): {rate:,.0f} env steps/s (8 frames/step)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=int, metavar="BATCH_STEPS")
    args = parser.parse_args()
    if args.bench:
        benchmark(args.bench)
    else:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
