# Flappy Bird — Play It, Watch a DQN Play It, Train Your Own

Two things live in this repo:

1. **A playable Flappy Bird** you control with the spacebar.
2. **A Deep Q-Network agent** that learned to play it from scratch. A trained
   checkpoint is included, so you can watch it fly through ~100 pipes without
   training anything yourself.

Everything runs locally on CPU. No GPU, no API key, no accounts.

---

## Setup (about 2 minutes)

Needs **Python 3.10+** (3.11 is what this was built on) and a desktop session —
the game opens a real window, so it will not work over plain SSH.

### With `uv` (recommended)

```bash
uv venv --python 3.11
uv pip install torch gymnasium "flappy-bird-gymnasium==0.4.0" pygame pyyaml
```

### With plain `pip`

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch gymnasium "flappy-bird-gymnasium==0.4.0" pygame pyyaml
```

> **Note:** a venv created by `uv venv` has no `pip` inside it, so you can run
> it directly (`.venv/bin/python watch.py`) but can't `pip install` into it. Use
> `uv pip install` to add packages, or build the venv with the plain-pip recipe.

Versions this was verified against:

| Package | Version |
| --- | --- |
| Python | 3.11.15 |
| torch | 2.13.0 |
| gymnasium | 1.3.0 |
| flappy-bird-gymnasium | 0.4.0 |
| pygame | 2.6.1 |
| PyYAML | 6.0.3 |

All commands below assume the venv is active (`source .venv/bin/activate`). If
you'd rather not activate it, prefix each command with `.venv/bin/` — e.g.
`.venv/bin/python watch.py`.

---

## 1. Play it yourself

```bash
python game_flappy_bird.py
```

Press **Space** to flap. Close the window to quit. On macOS you may need to
click the window (or its Dock icon) before it takes keyboard input.

The window renders the environment's 180 lidar rays over the game, which looks
busy. For a clean view, change the one line in `game_flappy_bird.py`:

```python
env = gym.make("FlappyBird-v0", render_mode="human", use_lidar=False)
```

## 2. Watch the trained AI play

```bash
python watch.py
```

This loads `runs/flappybirdv0_best.pt` — the best checkpoint from training — and
plays greedily (no random exploration). Score and running best print to the
terminal after each episode. **Ctrl+C** to stop.

Measured over 5 fixed-seed episodes on the included checkpoint:

```
ep 0  score 173
ep 1  score  47
ep 2  score  27
ep 3  score 119
ep 4  score 143
```

Roughly 100 pipes on average, with good runs going well past 150. Episodes are
long, so give each one a while.

To watch a different checkpoint, pass its path:

```bash
python watch.py runs/flappybirdv0.pt
```

## 3. Train your own

```bash
python agent.py flappybirdv0 --train
```

Trains headless (no window) and prints one line per episode:

```
episode=4577 score=51 reward=242.3 mean100_score=9.11 mean100_reward=45.8 epsilon=0.050
```

* `score` — pipes passed this episode
* `reward` — shaped env reward (+0.1 per step alive, +1 per pipe, −1 on death)
* `mean100_*` — rolling average over the last 100 episodes; this is the number
  that tells you whether learning is actually working
* `epsilon` — current exploration rate, decayed per env step

Checkpoints are saved to `runs/flappybirdv0.pt` whenever the agent sets a new
best score or a new best rolling-100 reward. Logs go to `runs/flappybirdv0.log`.

**This is slow.** The included checkpoint took ~32,000 episodes to reach a score
of 79. Expect the first pipe pass within a few hundred episodes and steady
improvement over hours. Stop with **Ctrl+C** whenever — the best checkpoint so
far is already on disk.

> ⚠️ Training overwrites `runs/flappybirdv0.pt`. It does **not** touch
> `runs/flappybirdv0_best.pt`, so the good checkpoint is safe — but back it up
> anyway if you care about it.

**Resuming from a trained policy** — `agent.py` looks for
`flappybirdv0_backup.pt` in the repo root and, if found, loads it and starts at
`epsilon_min` instead of re-running the full exploration schedule:

```bash
cp runs/flappybirdv0_best.pt flappybirdv0_backup.pt
python agent.py flappybirdv0 --train
```

### Evaluate with a window

```bash
python agent.py flappybirdv0
```

Same as `watch.py` but loads `runs/flappybirdv0.pt` and renders. `watch.py`
exists separately so you can watch a frozen snapshot while training keeps
running in another terminal.

---

## What's in here

| File | What it does |
| --- | --- |
| `game_flappy_bird.py` | Human-playable game, spacebar to flap |
| `watch.py` | Loads a checkpoint and renders it playing greedily |
| `agent.py` | Training loop, epsilon-greedy rollout, Double-DQN optimize step |
| `dqn.py` | The network: 12 → 512 → 2, one hidden ReLU layer |
| `experience_replay.py` | FIFO replay buffer with uniform sampling |
| `parameters.yaml` | Hyperparameters, keyed by run name (`flappybirdv0`) |
| `runs/` | Checkpoints (`.pt`) and best-score logs |

---

## How the agent works

The observation is **12 normalized features** (bird position and velocity, plus
the positions of the next few pipes) — not pixels, and not the 180-ray lidar the
env offers by default. The lidar path also applies a −0.5 penalty whenever a ray
is near an obstacle, which perversely punishes the bird for flying *through* a
gap, so `use_lidar=False` is set everywhere in the training code.

Two actions: `0` = do nothing, `1` = flap.

At each step the agent stores `(state, action, next_state, reward, terminated)`
in the replay buffer, samples a random mini-batch of 32, and takes one gradient
step. A separate **target network** supplies the bootstrap value and is synced
from the policy network every 10 env steps.

A few choices in here are deliberate and load-bearing — the comments in
`agent.py` explain each in more detail:

* **Double DQN.** The policy net picks the next action, the target net scores it.
  Plain DQN maxes over the target net's own estimates, compounding its
  overestimation bias; the policy stalled at the first pipe without this.
* **Biased exploration** (`explore_flap_prob: 0.11`). A flap sets `vel_y = -9`
  against `+1` gravity, so hovering needs a flap roughly 1 step in 9. Uniform
  random actions flap 50% of the time, which pins the bird to the ceiling and
  fills the buffer with trajectories that never reach a pipe.
* **MSE loss, not Huber.** With +0.1/step alive and `gamma=0.99`, targets run
  past 10 — far beyond SmoothL1's `delta=1`, where it degenerates to L1 and fits
  those magnitudes very slowly. Gradient clipping at norm 10 provides stability
  instead.
* **Fast target sync** (every 10 steps). This is what lets a pipe-pass reward
  bootstrap back across the ~50 steps that precede it. At 1000, the same credit
  assignment took roughly 100× longer to propagate.
* **CPU, not MPS/CUDA.** The net is tiny, so accelerator kernel-launch overhead
  costs more than the compute it saves — MPS measured ~2.4× *slower* than CPU
  here. Override with `FLAPPY_DEVICE=mps` or `FLAPPY_DEVICE=cuda` if you scale
  the network up.

### Hyperparameters

Edit `parameters.yaml`. To try a variant, copy the `flappybirdv0:` block, rename
it, and pass the new name: `python agent.py my_variant --train`. Checkpoints and
logs are named after the key, so runs won't clobber each other.

---

## Troubleshooting

**No window appears / it hangs.** The env needs a real display. This won't work
over plain SSH or in a container without X forwarding. For headless runs, set
`SDL_VIDEODRIVER=dummy` and skip rendering.

**Keyboard does nothing in the game.** On macOS the pygame window often opens
without focus — click the window or its Dock icon first.

**`ModuleNotFoundError: No module named 'flappy_bird_gymnasium'`.** The venv
isn't active. Either `source .venv/bin/activate` or prefix with `.venv/bin/`.

**`FileNotFoundError: runs/flappybirdv0_best.pt`.** You're not in the project
root. `cd` into this folder before running.

**Training seems stuck at score 0.** Normal for the first few hundred episodes —
the buffer has to fill to `min_replay_size: 1000` before any learning starts.
Watch `mean100_reward`; it should climb well before `score` does.

**`pip` fails inside the existing `.venv`.** That venv was created by `uv` and
has no `pip`. Use `uv pip install`, or recreate it with the plain-pip recipe
above.
