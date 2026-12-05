"""Play 100 episodes with random actions, in training and in eval mode,
to check the environment runs end to end."""
import numpy as np

from classifier_adapter import make_classify, build_samples
from env import RegionSelectionEnv

classify = make_classify()
samples = build_samples("data/intel/seg_test")
N = 100

for eval_mode in (False, True):
    env = RegionSelectionEnv(samples, classify, termination="since_best",
                             eval_mode=eval_mode, seed=0)
    rng = np.random.default_rng(0)
    init_ok = final_ok = 0
    returns, steps = [], []
    for ep in range(N):
        obs, info = env.reset(seed=ep)
        init_ok += int(info["pred"] == env.label)
        total = 0.0
        while True:
            obs, r, term, trunc, info = env.step(int(rng.integers(6)))
            total += r
            if term or trunc:
                break
        final_ok += int(info["correct"])
        returns.append(total)
        steps.append(info["steps"])

    print(f"--- eval_mode={eval_mode} "
          f"({'label-free selection' if eval_mode else 'label-guided, training only'}) ---")
    print(f"full image correct : {init_ok}/{N}")
    print(f"final crop correct : {final_ok}/{N}")
    print(f"mean return        : {np.mean(returns):.3f}")
    print(f"mean steps         : {np.mean(steps):.1f}")
