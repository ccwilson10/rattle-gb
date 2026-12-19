#!/usr/bin/env python3
import argparse
from functools import partial
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from gb_env import ACTIONS, CORE, FPS, OBS_SHAPE, GameBoyVectorEnv, RedReward, RedWeights


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(OBS_SHAPE[0], 16, 8, stride=4), nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 5 * 6, 512), nn.ReLU(),
        )
        self.actor = nn.Linear(512, len(ACTIONS))
        self.critic = nn.Linear(512, 1)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, obs):
        hidden = self.encoder(obs.float() / 255)
        return Categorical(logits=self.actor(hidden)), self.critic(hidden).squeeze(-1)


def advantages(rewards, values, next_values, terminated, truncated, gamma=0.99, lam=0.95):
    result = torch.empty_like(rewards)
    trace = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * ~terminated[t] - values[t]
        trace = delta + gamma * lam * trace * ~(terminated[t] | truncated[t])
        result[t] = trace
    return result


class Progress:
    def __init__(self):
        self.best = {}
        self.returns = []

    def add(self, info):
        final = info.get("final_info", {})
        if "episode_return" in final:
            self.returns.extend(final["episode_return"][final["_episode_return"]].tolist())
        for values in (info, final):
            for key in ("route_stage", "party_levels", "badges", "brock_defeated"):
                if key in values:
                    take = values["_" + key]
                    maximum = values[key][take].max().item()
                    if key not in self.best or maximum > self.best[key]:
                        self.best[key] = maximum
                        if key == "route_stage":
                            self.best["farthest_route_map"] = int(values["map_id"][take][values[key][take].argmax()])


def train(env, model, optimizer, args, device, steps=0):
    obs, info = env.reset(seed=args.seed)
    progress = Progress()
    progress.add(info)
    shape = (args.rollout, env.num_envs)
    screens = torch.empty((*shape, *OBS_SHAPE), dtype=torch.uint8, device=device)
    actions = torch.empty(shape, dtype=torch.long, device=device)
    logp, values, rewards, next_values = [torch.empty(shape, device=device) for _ in range(4)]
    ended, timed_out = [torch.empty(shape, dtype=torch.bool, device=device) for _ in range(2)]
    batch = shape[0] * shape[1]
    initial_steps = steps
    start = time.perf_counter()
    for update in range(1, args.updates + 1):
        with torch.no_grad():
            next_values.zero_()
            for t in range(args.rollout):
                screens[t].copy_(torch.as_tensor(obs, device=device))
                policy, values[t] = model(screens[t])
                actions[t] = policy.sample()
                logp[t] = policy.log_prob(actions[t])
                obs, reward, term, trunc, info = env.step(actions[t].cpu().numpy())
                rewards[t] = torch.as_tensor(reward, device=device)
                ended[t] = torch.as_tensor(term, device=device)
                timed_out[t] = torch.as_tensor(trunc, device=device)
                progress.add(info)
                if trunc.any():
                    final_obs = np.stack(info["final_obs"][trunc])
                    next_values[t, timed_out[t]] = model(torch.as_tensor(final_obs, device=device))[1]
            continuing = ~(ended | timed_out)
            next_values[:-1] = torch.where(continuing[:-1], values[1:], next_values[:-1])
            last_values = model(torch.as_tensor(obs, device=device))[1]
            next_values[-1] = torch.where(continuing[-1], last_values, next_values[-1])

            adv = advantages(rewards, values, next_values, ended, timed_out).flatten()
            returns = adv + values.flatten()
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        flat_screens, flat_actions, flat_logp = screens.flatten(0, 1), actions.flatten(), logp.flatten()
        for _ in range(args.epochs):
            for indices in torch.randperm(batch, device=device).split(args.minibatch):
                policy, predicted = model(flat_screens[indices])
                ratio = (policy.log_prob(flat_actions[indices]) - flat_logp[indices]).exp()
                gain = ratio * adv[indices]
                clipped = ratio.clamp(0.8, 1.2) * adv[indices]
                actor = -torch.minimum(gain, clipped).mean()
                critic = 0.5 * (predicted - returns[indices]).square().mean()
                loss = actor + 0.5 * critic - 0.01 * policy.entropy().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        steps += batch
        print(json.dumps(dict(
            update=update, steps=steps, steps_per_second=round((steps - initial_steps) / (time.perf_counter() - start)),
            loss=round(loss.item(), 6), reward_per_step=round(rewards.mean().item(), 6),
            episodes=len(progress.returns),
            mean_return=round(float(np.mean(progress.returns)), 3) if progress.returns else None,
            **progress.best,
        )), flush=True)
        progress.returns.clear()
        if update % args.save_every == 0 or update == args.updates:
            temporary = tempfile.NamedTemporaryFile(dir=args.checkpoint.parent, suffix=".tmp", delete=False)
            path = Path(temporary.name)
            try:
                with temporary:
                    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), steps=steps), temporary)
                path.replace(args.checkpoint)
            finally:
                path.unlink(missing_ok=True)


def environment(args, *, capture=None):
    weights = RedWeights(**json.loads(args.reward_weights.read_text())) if args.reward_weights else RedWeights()
    reward = partial(RedReward, weights) if args.reward == "red" else None
    start = args.start_actions.read_text().split() if args.start_actions else ()
    return GameBoyVectorEnv(
        args.rom, args.envs, core=args.core, workers=args.workers, frame_skip=args.frame_skip,
        max_steps=args.episode_steps, warmup=args.warmup, battery_save=args.battery_save,
        start_actions=start, reward_factory=reward, capture=capture,
    )


def record(args, model, device):
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
        "-f", "rawvideo", "-pixel_format", "gray", "-video_size", "160x144",
        "-framerate", "262144/4389", "-i", "pipe:0", "-vf", "scale=640:576:flags=neighbor",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output.resolve()),
    ]
    limit = math.ceil(args.seconds * FPS)
    written = 0

    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        def capture(frame):
            nonlocal written
            if written < limit:
                encoder.stdin.write(frame.tobytes())
                written += 1

        progress = Progress()
        total = 0.0
        with environment(args, capture=capture) as env, torch.no_grad():
            obs, info = env.reset(seed=args.seed)
            progress.add(info)
            while written < limit:
                policy, _ = model(torch.as_tensor(obs, device=device))
                action = policy.probs.argmax(dim=-1) if args.greedy else policy.sample()
                obs, reward, term, trunc, info = env.step(action.cpu().numpy())
                progress.add(info)
                total += float(reward[0])
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg could not write the policy recording")
    print(json.dumps(dict(frames=written, return_sum=round(total, 3), **progress.best)))


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description="Train or record a small Game Boy PPO policy")
    commands = parser.add_subparsers(dest="mode", required=True)
    train_cmd = commands.add_parser("train")
    record_cmd = commands.add_parser("record")
    for command in (train_cmd, record_cmd):
        command.add_argument("rom", type=Path)
        command.add_argument("--core", type=Path, default=CORE)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--frame-skip", type=positive, default=8)
        command.add_argument("--episode-steps", type=positive, default=8192)
        command.add_argument("--warmup", type=int, default=120)
        command.add_argument("--battery-save", type=Path)
        command.add_argument("--start-actions", type=Path, help="text file of whitespace-separated button names")
        command.add_argument("--reward", choices=("none", "red"), default="none")
        command.add_argument("--reward-weights", type=Path, help="JSON overrides for Pokémon Red/Blue reward weights")
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--torch-threads", type=positive, default=1)
        command.add_argument("--seed", type=int, default=0)
    train_cmd.add_argument("--envs", type=positive, default=8)
    train_cmd.add_argument("--workers", type=positive)
    train_cmd.add_argument("--updates", type=positive, default=100)
    train_cmd.add_argument("--rollout", type=positive, default=128)
    train_cmd.add_argument("--epochs", type=positive, default=4)
    train_cmd.add_argument("--minibatch", type=positive, default=128)
    train_cmd.add_argument("--save-every", type=positive, default=10)
    train_cmd.add_argument("--resume", action="store_true")
    record_cmd.set_defaults(envs=1, workers=1)
    record_cmd.add_argument("--output", type=Path, required=True)
    record_cmd.add_argument("--seconds", type=float, default=10)
    record_cmd.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if args.mode == "record":
        if not math.isfinite(args.seconds) or args.seconds <= 0:
            parser.error("--seconds must be finite and positive")
        if args.output.exists() or args.output.is_symlink():
            parser.error("recording output already exists")
    elif not args.resume and (args.checkpoint.exists() or args.checkpoint.is_symlink()):
        parser.error("checkpoint already exists; use --resume or choose a new path")

    model = Policy().to(device)
    checkpoint = None
    if args.mode == "record" or args.resume:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
    if args.mode == "record":
        record(args, model.eval(), device)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-4, eps=1e-5)
        if checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        print(f"device={device} parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
        with environment(args) as env:
            train(env, model, optimizer, args, device, checkpoint["steps"] if checkpoint else 0)


if __name__ == "__main__":
    main()
