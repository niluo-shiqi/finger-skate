# Finger skate

A simulated robot hand that finger-skateboards. Level 3 (tricks) is the newest part; levels 1 and 2 are below.
What was tried, what broke and what it looked like: `JOURNAL.md`.

## Level 3: tricks (GPU)

One brain (`runs_gpu/merged2/last.pt`) does kickflip, heelflip, rail grind, ollie, shuvit, manual, nose manual and carving,
each landing 98.5% or better on 1024 fresh worlds, and skates an 8-trick park line it never trained on (75% of runs land all 8).

A second brain (`runs_gpu/felt1/last.pt`) does the same with limited vision (everything it sees is 40 ms late and noisy) plus fingertip touch: 97% on average, 54% of park runs land all 8.

It uses its own environment, `skate_gpu` (MuJoCo Warp + CUDA torch, see `requirements_gpu.txt`). The original `skate` environment is untouched.

```bash
# watch
skate_gpu\Scripts\python film.py --run merged2 --line "cruise:1 kickflip cruise:1 shuvit cruise:1 heelflip" --out videos/mine.mp4
skate_gpu\Scripts\python park_run.py --brain runs_gpu/merged2/last.pt --out videos/mypark.mp4
skate_gpu\Scripts\python film_all.py runs_gpu/merged2/last.pt videos/check kickflip grind     # clip + landing rate on 1024 worlds

# teach one trick (4096 worlds, about 2 s per iteration on the 4090)
skate_gpu\Scripts\python train_tricks.py --name mytrick --tricks ollie --iters 1000 --resume runs_gpu/merged2/last.pt

# put specialists into one brain
skate_gpu\Scripts\python merge_brains.py --out mybrain --base runs_gpu/merged2/last.pt --teach ollie=runs_gpu/mytrick/last.pt
```

How a new trick gets made: add it to `TRICKS` in `tricks_env.py` (how high, how much spin and flip) -> `search_demos.py <trick>`
finds rough examples by brute force -> `train_tricks.py --imitate 400` turns them into a skill -> `merge_brains.py`.

| file | what |
|---|---|
| `tricks_env.py` | the world, the senses, the reward, and the rules for "landed" |
| `train_tricks.py` | PPO on the GPU |
| `search_demos.py` | finds first examples of a trick |
| `merge_brains.py` | one student copies several specialists |
| `real_senses.py`, `bad_eyes.py` | late, noisy vision, honest fingertips, and training with them |
| `build_trick_scene.py`, `build_plaza.py` | make the practice floor and the park (obstacle list at the top) |
| `park_run.py` | skates the park (`--tune` finds takeoff points, `--trace` shows the path) |
| `film.py`, `film_all.py` | video |
| `experiments/` | grip tape, tail bounce, touch, and the detective work |

Honest fine print: the main brain sees the board's position perfectly, the hand floats on a strong virtual arm,
and the tail's bounce (35%) and the rail's slipperiness (friction 0.08) are guesses. Finger strength is capped at the real LEAP servos' 0.95 N m stall torque. In the park, a simple script steers and calls the tricks.

## Level 1: push

A hand on a floating wrist learns to push a fingerboard forward and ride along with it.
Two hands: the simple two-capsule-finger hand, or the LEAP hand from MuJoCo Menagerie.

## Run it

```bash
pip install -r requirements.txt

python finger_skate_env.py        # sanity check: random actions, prints each reward term
python watch.py --random          # look at the scene before training anything
python train.py                   # 5M steps, 16 envs (try --n-envs 24 on the 13900K)
tensorboard --logdir runs
python watch.py --run runs/push   # watch the trained policy
python watch.py --run runs/push --video push.mp4
```

On a Mac, use `mjpython watch.py` for the live viewer.

## LEAP hand

Put Menagerie's `leap_hand` folder (with its `assets`) in this folder, then:

```bash
python build_leap_scene.py                 # builds leap_scene.xml, leap_park_scene.xml, board/park at 1.5x
python finger_skate_env.py --hand leap     # sanity check
python watch.py --random --hand leap       # look at it
python train.py --hand leap --name leap_push
python watch.py --run runs/leap_push --latest
```

Index and middle are controlled (mcp, rot, pip, dip each). Ring finger and thumb are held in a loose fist.
The start pose and fist pose live at the top of `build_leap_scene.py` (INIT, HELD).

## Steering (level 2)

The trucks steer like real ones: lean the deck and the board curves toward the lean.
Each episode gets a random turn command (left or right circle of random tightness, or straight),
and the policy is rewarded for matching it while riding, without skidding the wheels.

```bash
python train.py --hand leap --task steer --name leap_steer
python watch.py --run runs/leap_steer --latest
```

Truck feel (looser/stiffer bushings, kingpin angle) is set at the top of `make_board.py`.

## Skatepark

```bash
python watch.py --random --park
python watch.py --run runs/leap_push --latest --park
```

## What's in here

- `finger_skate.xml`: the board (deck, kicked tail and nose, slippery sphere "wheels") and a hand with 2 fingers x 3 joints on an xyz-sliding wrist
- `finger_skate_env.py`: the gym env. Read `step()` first, since that's where the reward lives
- `train.py`: SB3 PPO, plus a logger that puts every reward term in TensorBoard separately
- `watch.py`: live viewer or mp4
- `make_board.py`, `make_park.py`: generate the board and skatepark (any scale)
- `build_leap_scene.py`: turns Menagerie's LEAP hand into a finger-skate scene

## The design choices (and why)

- **Actions are nudges, not positions.** Each action moves the position-controller targets a little (up to 1 cm for the wrist, 0.15 rad for a finger, per 20 ms step). Random actions then produce smooth wiggles instead of teleport-y jerks, which makes early exploration far less chaotic.
- **Observations are relative to the board.** The policy sees "my hand is 2 cm behind the board," not "my hand is at x = 3.41." So it doesn't need to relearn every time the board moves somewhere new.
- **Reward terms are logged separately.** When the total reward goes up, you want to know *which* term did it. That's how you catch reward hacking.

## What to look for in TensorBoard

- `rollout/ep_rew_mean` going up is the obvious one, but check `terms/episode_distance_m` too. That's the number you actually care about.
- `rollout/ep_len_mean` should climb toward 500. If it's stuck low, the policy keeps bailing, so check which failure is happening.
- `terms/r_forward` vs `terms/r_ride`: if forward goes up but ride goes very negative, it's shoving the board away instead of riding.

## Exercises (do these, it's where the learning is)

1. **Break it on purpose.** Set `r_ride` to 0 and retrain. What does the policy do? (Guess before you look.)
2. **Remove `VecNormalize`** and compare the learning curves. Why does it matter so much here?
3. **Change `gamma`** to 0.9 and 0.999. What changes, and why? (Hint: how far into the future does each one "see" at 50 Hz?)
4. **Tactile ablation.** Zero out the two touch bits in `_get_obs` and compare. Does knowing "my finger is on the deck" speed up learning?
5. **Make it steer.** Add a target heading to the observation and reward tracking it. That's level 2.

## Known cheats (fix in later levels)

- Wheels don't spin. The board slides on slippery spheres, so it also slides sideways too easily.
- Gravity compensation on the hand means only the policy presses down on the board.
- No domain randomization yet (friction, mass, etc).
