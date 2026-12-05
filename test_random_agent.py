"""Play 100 episodes with random actions to check the environment runs end to end."""
import numpy as np

from classifier_adapter import make_classify, build_samples
from env import RegionSelectionEnv

classify = make_classify()
samples = build_samples("data/intel/seg_test")
env = RegionSelectionEnv(samples, classify, termination="since_best", seed=0)
rng = np.random.default_rng(0)

N = 100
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

print(f"full image correct : {init_ok}/{N}")
print(f"final crop correct : {final_ok}/{N}")
print(f"mean return        : {np.mean(returns):.3f}")
print(f"mean steps         : {np.mean(steps):.1f}")
