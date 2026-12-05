"""Gymnasium environment: an RL agent moves a window over an image to pick the
most informative region for a frozen classifier.

Interface expected from Part 1:
    classify(crop: np.ndarray[H, W, 3] uint8) -> np.ndarray[6] (probabilities)

Actions:
    0 up, 1 down, 2 left, 3 right, 4 shrink, 5 select (stop)

Reward modes (reward_mode), used for TRAINING:
    "improvement" (default): move reward = change in true-class confidence;
        select reward = confidence of the selected (best) window minus the
        current confidence, so the total return is
        (best confidence found) - (full-image confidence) - step penalties.
        Staying on the full image earns about 0.
    "flip": like "improvement" for moves; on select, +bonus if the final
        prediction is correct but the full-image one was wrong, -bonus if it
        was right and is now wrong, 0 otherwise.
    "bonus": on select, +bonus if the final prediction is correct, else -bonus.

Evaluation mode (eval_mode=True), used for VALIDATION / TEST:
    The ground-truth label must not guide the agent. In this mode, the
    "best window" tracked by the environment and the termination rules
    ("no_improve", "since_best") use the classifier's own confidence (its
    highest probability) instead of the true-class probability. The label is
    only used afterwards, in info["correct"], to measure accuracy.
    Set it at construction (eval_mode=True) or later with env.eval_mode = True.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from PIL import Image

UP, DOWN, LEFT, RIGHT, SHRINK, SELECT = range(6)


class RegionSelectionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        samples,
        classify_fn,
        out_size: int = 224,
        move_frac: float = 0.10,
        shrink_factor: float = 0.85,
        min_frac: float = 0.35,
        max_steps: int = 20,
        termination: str = "max_steps",
        patience: int = 5,
        step_penalty: float = 0.01,
        select_bonus: float = 1.0,
        reward_mode: str = "improvement",
        eval_mode: bool = False,
        cache_images: bool = True,
        seed: int | None = None,
    ):
        super().__init__()
        if not samples:
            raise ValueError("No images found: check your data path (samples is empty).")
        assert termination in ("max_steps", "no_improve", "since_best")
        assert reward_mode in ("improvement", "flip", "bonus")
        self.samples = samples
        self.classify = classify_fn
        self.out_size = out_size
        self.move_frac = move_frac
        self.shrink_factor = shrink_factor
        self.min_frac = min_frac
        self.max_steps = max_steps
        self.termination = termination
        self.patience = patience
        self.step_penalty = step_penalty
        self.select_bonus = select_bonus
        self.reward_mode = reward_mode
        self.eval_mode = eval_mode
        self.cache_images = cache_images
        self._cache: dict[str, np.ndarray] = {}

        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(0, 255, (out_size, out_size, 3), np.uint8)
        self.rng = np.random.default_rng(seed)

    def _load(self, path: str) -> np.ndarray:
        if self.cache_images and path in self._cache:
            return self._cache[path]
        img = np.asarray(Image.open(path).convert("RGB"))
        if self.cache_images:
            self._cache[path] = img
        return img

    def _crop(self) -> np.ndarray:
        x, y, w, h = self.win
        crop = self.image[y:y + h, x:x + w]
        pil = Image.fromarray(crop).resize((self.out_size, self.out_size), Image.BILINEAR)
        return np.asarray(pil, dtype=np.uint8)

    def _evaluate(self, crop: np.ndarray):
        """Return (true-class confidence, predicted class, selection signal).

        The true-class confidence is used only for the reward and logging.
        The selection signal drives the best-window tracking and termination:
        the true-class confidence while training, the classifier's own
        highest probability in eval_mode (no label involved).
        """
        probs = np.asarray(self.classify(crop), dtype=np.float64)
        true_conf = float(probs[self.label])
        signal = float(probs.max()) if self.eval_mode else true_conf
        return true_conf, int(probs.argmax()), signal

    def _apply(self, action: int):
        H, W = self.image.shape[:2]
        x, y, w, h = self.win
        dx, dy = int(self.move_frac * W), int(self.move_frac * H)
        if action == UP:
            y -= dy
        elif action == DOWN:
            y += dy
        elif action == LEFT:
            x -= dx
        elif action == RIGHT:
            x += dx
        elif action == SHRINK:
            cx, cy = x + w / 2, y + h / 2
            w = max(int(w * self.shrink_factor), int(self.min_frac * W))
            h = max(int(h * self.shrink_factor), int(self.min_frac * H))
            x, y = int(cx - w / 2), int(cy - h / 2)
        x = int(np.clip(x, 0, W - w))
        y = int(np.clip(y, 0, H - h))
        self.win = (x, y, w, h)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        idx = (options or {}).get("index")
        if idx is None:
            idx = int(self.rng.integers(len(self.samples)))
        path, self.label = self.samples[idx]
        self.image = self._load(path)
        H, W = self.image.shape[:2]
        self.win = (0, 0, W, H)
        self.t = 0
        crop = self._crop()
        self.prev_conf, pred, sig = self._evaluate(crop)
        self.init_conf, self.init_pred = self.prev_conf, pred
        self.prev_sig = self.best_sig = sig
        self.best_win, self.best_t = self.win, 0
        self.no_improve = 0
        return crop, {"conf": self.prev_conf, "pred": pred, "window": self.win}

    def step(self, action: int):
        self.t += 1
        terminated = truncated = False
        reward = -self.step_penalty

        if action == SELECT:
            terminated = True
            self.win = self.best_win
            crop = self._crop()
            conf, pred, _ = self._evaluate(crop)
            if self.reward_mode == "improvement":
                reward += conf - self.prev_conf
            elif self.reward_mode == "flip":
                was_ok = self.init_pred == self.label
                now_ok = pred == self.label
                if now_ok and not was_ok:
                    reward += self.select_bonus
                elif was_ok and not now_ok:
                    reward -= self.select_bonus
            else:  # "bonus"
                reward += self.select_bonus if pred == self.label else -self.select_bonus
        else:
            self._apply(action)
            crop = self._crop()
            conf, pred, sig = self._evaluate(crop)
            reward += conf - self.prev_conf

            if sig > self.prev_sig:
                self.no_improve = 0
            else:
                self.no_improve += 1
            if sig > self.best_sig:
                self.best_sig, self.best_win, self.best_t = sig, self.win, self.t

            if self.termination == "no_improve" and self.no_improve >= self.patience:
                terminated = True
            elif self.termination == "since_best" and self.t - self.best_t >= self.patience:
                terminated = True
            self.prev_conf, self.prev_sig = conf, sig

        if self.t >= self.max_steps and not terminated:
            truncated = True

        info = {"conf": conf, "pred": pred, "correct": pred == self.label,
                "window": self.win, "best_window": self.best_win, "steps": self.t}
        return crop, reward, terminated, truncated, info
