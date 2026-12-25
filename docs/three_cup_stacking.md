# Ordered Three-Cup Stacking

An original task built on this repository: the arm stacks three cups in a
required order, **pink at the bottom, blue in the middle, green on top**.

| | Cup Stacking | Ordered three-cup stacking |
|---|---|---|
| Task id | `HCIS-CupStacking-SingleArm-v0` | `HCIS-ThreeCupStacking-SingleArm-v0` |
| Cups | 2 | 3 (the third is the blue cup's mesh in green) |
| Pick-and-place moves | 1 | 2; the second depends on the first |
| Which cup starts where | fixed sides | blue and green swap sides at random (50%) |
| Success | blue on pink | blue on pink **and** green on blue, released and at rest |
| Episode length | 20 s | 40 s |

Because the side cups swap places, position does not tell which cup comes
first. The policy has to tell the cups apart by colour. Two cups in the wrong
order never count as a success.

The order is the same in every episode. It is part of the task, not an
instruction the policy reads, so ACT (no language input) can learn it.

## 1. Environment

Files: `packages/simulator/src/simulator/tasks/three_cup_stacking/`.

Start areas (metres, env-local; uniform):

| Cup | x | y |
|---|---|---|
| pink (base) | 8.97 to 9.03 | 6.39 to 6.45 |
| side, left | 8.75 to 8.81 | 6.41 to 6.51 |
| side, right | 9.19 to 9.25 | 6.41 to 6.51 |

- Light: intensity 2500 to 8000, colour temperature 3000 to 6500 K.
- At least 0.16 m lies between any two cups: the 0.2 m wide hand has to fit
  beside a tower that is already two cups high.
- The front camera is moved. In Cup Stacking it looks along the line the cups
  stand on, so three cups would hide each other.

- The gripper is softer than in the course tasks (20 N, damping 100; there
  200 N, damping 10), for recording and rollout alike. In early trials with the
  course values the tower fell at release. The set-down height and the centring
  changed in the same step, so the gripper is not proven to be the only cause.

**Success** (`mdp.stacked_in_order`), all at the same step:

1. blue on pink and green on blue: |dx|, |dy| <= 0.02 m, dz in 0.08 to 0.105 m
   (measured: about 0.093 m);
2. the hand is at least 0.115 m from the green cup, so it is released;
3. the green cup moves at 0.05 m/s or less.

## 2. Demonstrations

`datagen/state_machine/three_cup_stacking.py` repeats nine phases for each
move: hover, approach, grasp, lift, raise, transfer, lower, release, retreat.
Hover, approach and transfer last until the hand has arrived. An attempt that
lifts nothing ends early.

```bash
python scripts/datagen/generate.py \
    --task HCIS-ThreeCupStacking-SingleArm-v0 --num_demos 128 --seed 300 \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder --lerobot_dataset_repo_id ${HF_USER}/three-cup-stacking
```

## 3. Data verification: the Stack Order axis

The course axes check where an episode *starts*. For this task the end matters
too. The new axis (`packages/data_verification/.../axes/stack_order/`) reads the
recorded object positions of every frame and checks each demonstration:

| Rule | Where |
|---|---|
| ends with every cup on the cup below it | SHACL, `StackCompleteShape` |
| has no cup on a cup it does not belong on | SHACL, `NoWrongStackShape` |
| was built bottom to top | SHACL, `BuiltBottomUpShape` |
| both start layouts have enough episodes | Python, `coverage.py` |

`compare` reports rollout success per start layout.

```bash
uv run python scripts/store.py ingest --dataset datasets/${HF_USER}/three-cup-stacking --task HCIS-ThreeCupStacking-SingleArm-v0
uv run python scripts/store.py verify --store stores/three-cup-stacking \
    --spec eval/specs/three_cup_stacking/{object_pose,image_augmentation,stack_order}.ttl
```

Tests without a simulator: `tests/test_stack_order.py`.

## 4. Evaluation protocol

| | Data collection | Evaluation |
|---|---|---|
| Seed | 300 | 42 |
| Episodes | see the dataset card | 50 |
| Start areas, light | section 1 | section 1 |
| Policy sees | front and wrist RGB (640x480), joint positions | the same |
| Time limit | about 22 s, scripted | 40 s |

All recorded successful episodes are used for training; there is no held-out
split of the dataset. Evaluation episodes are new samples, drawn with another
seed and keyed by episode number, so every checkpoint meets the same 50 starts.

```bash
python scripts/rollout.py --task eval/three_cup_stacking_eval.py --seed 42 --eval_rounds 50 ...
```

Report the success rate, the rate per start layout, and the milestones in
`outputs/rollout/three_cup_progress.jsonl`. Each line there belongs to an
episode number; keep the first line of each, and move the file away between
two evaluations, because new lines are appended.

### Reference results

Collected 2026-12-25 with commit `e0b5132`: 128 attempts, 89 saved episodes,
127,476 frames, all three specs met.

| Policy (ACT, 100,000 steps, batch 8) | Training data | Success, seed 42 |
|---|---|---|
| [act_three_cup](https://huggingface.co/Liu7389/act_three_cup) | all 89 episodes | 31/50 |
| [act_three_cup_44ep](https://huggingface.co/Liu7389/act_three_cup_44ep) | first 44 episodes, specs not met | 8/50 |

Dataset: [three-cup-stacking](https://huggingface.co/datasets/Liu7389/three-cup-stacking).
Physics and rendering are not bit-identical between runs: repeating starts 17
to 49 of the second policy gave 3/33 instead of 0/33.

## 5. Reproducibility checklist

- [ ] commit of this repository, and that `git status` was clean
- [ ] simulator image and GPU driver version
- [ ] seeds of collection, training and evaluation
- [ ] number of attempts and of saved episodes
- [ ] dataset repository and revision
- [ ] training command, steps, batch size, learning rate
- [ ] checkpoint repository and revision
- [ ] rollout log, progress log and the specs used
