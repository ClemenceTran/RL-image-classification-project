"""SARSA agent (Part 3): on-policy temporal-difference control with a small CNN.

The agent plays in RegionSelectionEnv (env.py). It sees only the current crop
(224x224x3 uint8), picks one of 6 actions (up, down, left, right, shrink,
select) and learns Q(s, a) with the one-step SARSA update:

    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * Q(s', a') - Q(s, a) ]

where a' is the action the epsilon-greedy policy really takes in s'.
With a neural network this is a semi-gradient step: the target
r + gamma * Q(s', a') is treated as a constant and the network is moved
towards it with a Huber loss.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

N_ACTIONS = 6
ACTION_NAMES = ("up", "down", "left", "right", "shrink", "select")


# --------------------------------------------------------------------------- #
# Network and agent
# --------------------------------------------------------------------------- #
class QNetwork(nn.Module):
    """Small CNN: image (3 x S x S, values in [0, 1]) -> 6 action values."""

    def __init__(self, input_size: int = 56, n_actions: int = N_ACTIONS):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 3, input_size, input_size)).shape[1]
        self.head = nn.Sequential(nn.Linear(n_flat, 128), nn.ReLU(), nn.Linear(128, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class SarsaAgent:
    def __init__(self, lr: float = 1e-4, gamma: float = 0.9, input_size: int = 56,
                 device: str = "cpu", seed: int = 0):
        self.gamma = gamma
        self.input_size = input_size
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.q = QNetwork(input_size).to(self.device)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)

    # observation (HxWx3 uint8) -> tensor (1, 3, S, S) in [0, 1]
    def prep(self, obs: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(obs)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="area")
        return x.to(self.device)

    @torch.no_grad()
    def q_values(self, s: torch.Tensor) -> torch.Tensor:
        return self.q(s)[0]

    def act(self, s: torch.Tensor, epsilon: float = 0.0) -> int:
        """Epsilon-greedy action (epsilon = 0 gives the greedy policy)."""
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return int(self.q_values(s).argmax().item())

    def update(self, s, a: int, r: float, s2, a2: int, terminal: bool) -> float:
        """One SARSA step on the transition (s, a, r, s', a'). Returns the loss."""
        with torch.no_grad():
            bootstrap = 0.0 if terminal else float(self.q(s2)[0, a2].item())
            target = torch.tensor(r + self.gamma * bootstrap, device=self.device)
        pred = self.q(s)[0, a]
        loss = F.smooth_l1_loss(pred, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        return float(loss.item())

    def save(self, path, extra: dict | None = None):
        torch.save({"model_state": self.q.state_dict(), "input_size": self.input_size,
                    "gamma": self.gamma, **(extra or {})}, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "SarsaAgent":
        ck = torch.load(path, map_location=device, weights_only=False)
        agent = cls(gamma=ck.get("gamma", 0.9), input_size=ck["input_size"], device=device)
        agent.q.load_state_dict(ck["model_state"])
        agent.q.eval()
        return agent


# --------------------------------------------------------------------------- #
# Metrics and evaluation
# --------------------------------------------------------------------------- #
def classification_metrics(y_true, y_pred, n_classes: int = 6) -> dict:
    """Accuracy and macro precision / recall / F1 (plus per-class values)."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "per_class": {"precision": precision.tolist(), "recall": recall.tolist(),
                      "f1": f1.tolist(), "accuracy": recall.tolist()},
        "confusion": cm.tolist(),
    }


def evaluate_policy(env, policy, indices, prep) -> dict:
    """Run one greedy / fixed policy on the given sample indices.

    `env` must be built with eval_mode=True so the label never guides the agent.
    `policy(s) -> action`, `prep(obs) -> s`. For every image we record the
    full-image prediction (the baseline) and the prediction on the crop the
    agent ends with, so both are compared on exactly the same images.
    """
    env.eval_mode = True
    y, base, final, returns, steps = [], [], [], [], []
    for i in indices:
        obs, info = env.reset(options={"index": int(i)})
        y.append(env.label)
        base.append(info["pred"])
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(policy(prep(obs)))
            total += r
            done = term or trunc
        final.append(info["pred"])
        returns.append(total)
        steps.append(info["steps"])
    return {
        "agent": classification_metrics(y, final),
        "baseline": classification_metrics(y, base),
        "mean_return": float(np.mean(returns)),
        "mean_steps": float(np.mean(steps)),
        "n_images": len(y),
    }
