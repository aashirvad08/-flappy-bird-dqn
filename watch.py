"""Watch a trained checkpoint play, in a render window.

Kept separate from `agent.py --train` so you can watch a frozen snapshot
while training keeps writing runs/flappybirdv0.pt in the background.

    python watch.py                          # runs/flappybirdv0_best.pt
    python watch.py runs/flappybirdv0.pt     # any checkpoint
"""
import sys
import warnings
warnings.filterwarnings("ignore")

import gymnasium as gym
import flappy_bird_gymnasium
import torch
from dqn import DQN

CKPT = sys.argv[1] if len(sys.argv) > 1 else "runs/flappybirdv0_best.pt"

env = gym.make("FlappyBird-v0", render_mode="human", use_lidar=False)
policy = DQN(env.observation_space.shape[0], env.action_space.n)
policy.load_state_dict(torch.load(CKPT, map_location="cpu"))
policy.eval()
print(f"playing {CKPT} - Ctrl+C to stop")

best = 0
try:
    for episode in range(1, 1_000_000):
        state, _ = env.reset()
        state = torch.tensor(state, dtype=torch.float)
        done = False
        score = 0
        while not done:
            # greedy: no epsilon noise, unlike training
            with torch.no_grad():
                action = policy(state.unsqueeze(dim=0)).squeeze().argmax().item()
            state, _, done, truncated, info = env.step(action)
            state = torch.tensor(state, dtype=torch.float)
            score = info["score"]
            if truncated:
                break
        best = max(best, score)
        print(f"episode={episode} score={score} best={best}")
except KeyboardInterrupt:
    print(f"\nstopped. best score this session: {best}")
finally:
    env.close()
