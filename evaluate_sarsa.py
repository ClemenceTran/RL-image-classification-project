"""Evaluate a trained SARSA agent on the held-out test split (label-free).

    python evaluate_sarsa.py --agent outputs/sarsa/best.pt

Compares, on the same test images: the classifier on the full image (baseline),
a random-action agent, and the greedy SARSA agent. Prints accuracy, precision,
recall and F1 (macro) and saves outputs/sarsa/test_results.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from classifier_adapter import build_samples, make_classify
from env import RegionSelectionEnv
from sarsa_agent import ACTION_NAMES, SarsaAgent, evaluate_policy

CLASS_NAMES = ("buildings", "forest", "glacier", "mountain", "sea", "street")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="outputs/sarsa/best.pt")
    p.add_argument("--data-dir", default="data/intel")
    p.add_argument("--checkpoint", default="outputs/baseline/best.pt")
    p.add_argument("--output", default="outputs/sarsa/test_results.json")
    p.add_argument("--split", default="seg_test")
    p.add_argument("--limit", type=int, default=0, help="evaluate only the first N images (0 = all)")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--termination", default="since_best",
                   choices=["max_steps", "no_improve", "since_best"])
    p.add_argument("--reward-mode", default="improvement")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    classify = make_classify(args.checkpoint)
    samples = build_samples(Path(args.data_dir) / args.split)
    indices = list(range(len(samples)))
    if args.limit:
        indices = indices[:: max(1, len(samples) // args.limit)][: args.limit]
    print(f"{len(indices)} {args.split} images")

    env = RegionSelectionEnv(samples, classify, eval_mode=True, max_steps=args.max_steps,
                             termination=args.termination, reward_mode=args.reward_mode,
                             seed=args.seed)
    agent = SarsaAgent.load(args.agent, device=args.device)
    rng = np.random.default_rng(args.seed)

    greedy = evaluate_policy(env, lambda s: agent.act(s, 0.0), indices, agent.prep)
    random = evaluate_policy(env, lambda s: int(rng.integers(6)), indices, agent.prep)

    rows = [("Full image (baseline)", greedy["baseline"], None, None),
            ("Random actions", random["agent"], random["mean_return"], random["mean_steps"]),
            ("SARSA (greedy)", greedy["agent"], greedy["mean_return"], greedy["mean_steps"])]
    print(f"\n{'Method':24s} {'Acc':>7s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} {'Return':>8s} {'Steps':>6s}")
    for name, m, ret, st in rows:
        print(f"{name:24s} {m['accuracy']:7.4f} {m['precision']:7.4f} {m['recall']:7.4f} "
              f"{m['f1']:7.4f} {'' if ret is None else f'{ret:8.3f}':>8s} "
              f"{'' if st is None else f'{st:6.1f}':>6s}")
    print("\nPer-class accuracy (baseline -> SARSA):")
    for i, c in enumerate(CLASS_NAMES):
        print(f"  {c:10s} {greedy['baseline']['per_class']['accuracy'][i]:.4f} -> "
              f"{greedy['agent']['per_class']['accuracy'][i]:.4f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(
        {"args": vars(args), "sarsa": greedy, "random": random}, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
