"""Train the SARSA agent in RegionSelectionEnv.

Run from the repository root (needs data/intel and outputs/baseline/best.pt):
    python train_sarsa.py --episodes 3000
Outputs go to outputs/sarsa/: training_log.csv, best.pt, last.pt, config.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import random_split

from classifier_adapter import build_samples, make_classify
from env import RegionSelectionEnv
from sarsa_agent import SarsaAgent, evaluate_policy


def split_train_val(samples, validation_fraction=0.15, seed=42):
    """Same 85 / 15 split (same seed) that Part 1 used for the classifier."""
    n_val = round(len(samples) * validation_fraction)
    gen = torch.Generator().manual_seed(seed)
    tr, va = random_split(range(len(samples)), [len(samples) - n_val, n_val], generator=gen)
    return list(tr.indices), list(va.indices)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/intel")
    p.add_argument("--checkpoint", default="outputs/baseline/best.pt")
    p.add_argument("--output-dir", default="outputs/sarsa")
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay-frac", type=float, default=0.7,
                   help="fraction of the episodes over which epsilon decays linearly")
    p.add_argument("--input-size", type=int, default=56)
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--termination", default="since_best",
                   choices=["max_steps", "no_improve", "since_best"])
    p.add_argument("--reward-mode", default="improvement",
                   choices=["improvement", "flip", "bonus"])
    p.add_argument("--move-frac", type=float, default=0.10)
    p.add_argument("--shrink-factor", type=float, default=0.85)
    p.add_argument("--min-frac", type=float, default=0.35)
    p.add_argument("--step-penalty", type=float, default=0.01)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-images", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    classify = make_classify(args.checkpoint)
    samples = build_samples(Path(args.data_dir) / "seg_train")
    train_idx, val_idx = split_train_val(samples)
    train_samples = [samples[i] for i in train_idx]
    val_rng = np.random.default_rng(args.seed)
    val_subset = val_rng.choice(val_idx, size=min(args.val_images, len(val_idx)), replace=False)
    print(f"{len(train_samples)} training images, {len(val_idx)} validation images "
          f"({len(val_subset)} used for periodic validation)")

    env_kwargs = dict(move_frac=args.move_frac, shrink_factor=args.shrink_factor,
                      min_frac=args.min_frac, max_steps=args.max_steps,
                      termination=args.termination, step_penalty=args.step_penalty,
                      reward_mode=args.reward_mode)
    train_env = RegionSelectionEnv(train_samples, classify, seed=args.seed, **env_kwargs)
    # validation env uses ALL labelled seg_train images so indices refer to `samples`
    val_env = RegionSelectionEnv(samples, classify, eval_mode=True, seed=args.seed, **env_kwargs)

    agent = SarsaAgent(lr=args.lr, gamma=args.gamma, input_size=args.input_size,
                       device=args.device, seed=args.seed)

    decay_eps = max(1, int(args.eps_decay_frac * args.episodes))

    def epsilon(ep):
        frac = min(1.0, ep / decay_eps)
        return args.eps_start + frac * (args.eps_end - args.eps_start)

    log_path = out / "training_log.csv"
    val_path = out / "validation_log.csv"
    best_val, total_steps, t0 = -1.0, 0, time.time()
    with open(log_path, "w", newline="") as f_log, open(val_path, "w", newline="") as f_val:
        log, vlog = csv.writer(f_log), csv.writer(f_val)
        log.writerow(["episode", "epsilon", "return", "steps", "final_correct",
                      "full_correct", "mean_loss", "total_steps", "seconds"])
        vlog.writerow(["episode", "val_accuracy", "val_baseline_accuracy", "val_f1",
                       "val_mean_return", "val_mean_steps", "total_steps", "seconds"])

        for ep in range(1, args.episodes + 1):
            eps = epsilon(ep)
            obs, info = train_env.reset()
            full_ok = int(info["pred"] == train_env.label)
            s = agent.prep(obs)
            a = agent.act(s, eps)
            ep_return, losses = 0.0, []
            while True:
                obs2, r, term, trunc, info = train_env.step(a)
                done = term or trunc
                s2 = agent.prep(obs2)
                a2 = agent.act(s2, eps)       # the action SARSA will really take next
                # terminal states bootstrap to 0; a time-limit truncation still bootstraps
                losses.append(agent.update(s, a, r, s2, a2, terminal=term))
                ep_return += r
                total_steps += 1
                if done:
                    break
                s, a = s2, a2
            log.writerow([ep, f"{eps:.4f}", f"{ep_return:.4f}", info["steps"],
                          int(info["correct"]), full_ok, f"{np.mean(losses):.6f}",
                          total_steps, f"{time.time() - t0:.1f}"])

            if ep % 50 == 0:
                f_log.flush()
                print(f"episode {ep:5d}  eps {eps:.2f}  return {ep_return:+.3f}  "
                      f"steps {info['steps']:2d}  ({time.time() - t0:.0f}s)")

            if ep % args.val_every == 0 or ep == args.episodes:
                res = evaluate_policy(val_env, lambda s_: agent.act(s_, 0.0), val_subset, agent.prep)
                acc = res["agent"]["accuracy"]
                vlog.writerow([ep, f"{acc:.4f}", f"{res['baseline']['accuracy']:.4f}",
                               f"{res['agent']['f1']:.4f}", f"{res['mean_return']:.4f}",
                               f"{res['mean_steps']:.2f}", total_steps, f"{time.time() - t0:.1f}"])
                f_val.flush()
                print(f"  >> validation @ {ep}: agent {acc:.4f} vs full image "
                      f"{res['baseline']['accuracy']:.4f}  (steps {res['mean_steps']:.1f})")
                if acc > best_val:
                    best_val = acc
                    agent.save(out / "best.pt", {"episode": ep, "val_accuracy": acc})

    agent.save(out / "last.pt", {"episode": args.episodes})
    print(f"Done in {time.time() - t0:.0f}s. Best validation accuracy {best_val:.4f}. "
          f"Saved to {out}/")


if __name__ == "__main__":
    main()
