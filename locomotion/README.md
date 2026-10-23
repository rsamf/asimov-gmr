# Locomotion subset

Picks the clips of the corpus that suit a motion-matching locomotion
controller — forward walking, backward walking, strafing, turning in place,
and walking turns — and makes the pick reviewable in the clip explorer
(`loco` / `loco set` columns, "Locomotion subset" preset).

Classification is by **clip name only** (a deliberate choice: it is cheap,
explainable, and the same rules run over a raw AMASS tree). Root-trajectory
numbers are used only as a QA cross-check on the labels, never as input.

```
uv run locomotion/classify_locomotion.py <corpus>/retargeted [--freeze]
uv run locomotion/classify_locomotion.py <corpus>/retargeted --qa
uv run locomotion/classify_locomotion.py --amass <AMASS_DIR> [--out <list.txt>]
```

`asimov-gmr run` executes the first form as its `locomotion` stage, after
`recompile`. `--freeze` regenerates `curation/locomotion_subset.json`, the
file downstream consumers read; run it after any change to the corpus or
the reject list. `--amass` lists locomotion-class clips in a raw AMASS copy
that are not yet in `curation/clips.txt`; append them there and rerun the
pipeline with `--resume` to add them to the corpus.

## Taxonomy (`rules.py`)

One class per clip, from the title after the second `__`:

| class | meaning | selectable |
|---|---|---|
| `walk_fwd` | walking forward, incl. stand↔walk transitions and slow/medium/fast variants | yes |
| `walk_back` | walking backward | yes |
| `strafe` | side steps / sideways walking | yes |
| `turn` | turning in place (a turn word with no walking word) | yes |
| `walk_turn` | walking turns: circles, 45/90/135° corners, U-turns, direction changes | yes |
| `idle` | standing | yes |
| `run` | running / jogging / trotting (classified, never selected) | no |
| `other` | a descriptive title that is not locomotion | no |
| `unknown` | code-style titles: CMU, BMLmovi, MPI_HDM05, EKUT, HUMAN4D | no |

Tags block selection whatever the class: `run`, `prop` (box, bag, table,
handrail, support), `perturb` (push recovery, displacement), `uneven` (gap,
stones, slope, beam, stairs, seesaw), `stylized` (moonwalk, catwalk, drunk,
one leg, sneak, shuffle, exhausted…), `airborne` (hop, leap, jump, skip),
`combat` (strikes, blocks, dodges, fighting stances, ball sports), `crouch`,
`dance`, `carry`, `gesture`, and `in_place` (see below).

When a title hits several classes (`walksideways_walkbackwards`, "walk
backwards turn forwards") the rarest gait wins: strafe > walk_back > turn >
walk_turn > walk_fwd > idle.

Dataset-specific corrections, each with the measurement that set it, live in
`_dataset_guards` in `rules.py`. The ones that matter:

- **KIT `turn_left/right` and `LeftTurn/RightTurn` are walking turns**, not
  turns in place. Measured on the retargeted root: `turn_*` walks ~1 m out,
  U-turns and walks back (2.0 m path, 180° net yaw, 0.2 m net displacement);
  `*Turn` walks a 90° corner (1.8 m path, 1.5 m displacement). They classify
  `walk_turn`.
- **BioMotionLab_NTroje walks are captured stepping in place.** Measured on
  the AMASS source (495 `*walk*` clips): median max excursion 0.05 m over
  0.43 m of path in 3.1 s. Tagged `in_place`; its `circle_walk` clips really
  travel (2.7 m excursion, 17 m path) and are exempt.
- Transitions_mocap titles are `<action>_<action>`; both halves must be
  walk / walkbackwards / walksideways / turntwist / stand. Its walks loop
  1.3–1.9 m out and back to the start, so they are genuine locomotion even
  though net displacement is ~0.
- ACCAD `C<n>` titles are the running series even when they say "side step".
  BMLhandball `left`/`right` are throw directions.
- Eyes_Japan `walk-NN-<variant>-<subject>` and `turn-NN-<variant>` keep their
  category; `turn-05-turn` clips spin in place repeatedly (11 m of pelvis
  path, 1100–6500° of yaw).

`RULES_VERSION` is bumped whenever the tables change and is written into
every output.

## Selection

A clip is selected when its class is selectable, it carries no tag, it is
not in `curation/rejects.json` (checked directly with whitespace-normalized
names, so a rejection made after the last compile still wins), it is in the
compiled training set (`train/compile_summary.json`, so glitch / fallen /
short / error clips are out), and its airborne fraction from
`clip_metrics.json` is ≤ 5 %. The reason for a non-selection is stored per
clip (`why`) and shown in the explorer's detail pane.

## Outputs

- `<corpus>/retargeted/clip_locomotion.json` — joined by the explorer:
  `{clip_name: {loco, tags, selected, why, rules_version, duration_s}}`.
- `curation/locomotion_subset.json` — the selection by class, with counts,
  thresholds and the rules version. Consumers resolve each name to
  `<corpus>/train/<name>.npz`.

## Current corpus (rules 2026-09-10.2)

| class | in corpus | selected | time |
|---|---|---|---|
| walk_fwd | 460 | 402 | 57.5 min |
| walk_turn | 590 | 583 | 71.8 min |
| walk_back | 96 | 91 | 10.7 min |
| turn | 29 | 25 | 9.9 min |
| strafe | 12 | 11 | 0.9 min |
| idle | 12 | 8 | 1.4 min |
| run | 174 | 0 | |
| other | 1,145 | 0 | |
| unknown | 1,661 | 0 | |
| **total** | **4,179** | **1,120** | **152 min** |

Forward walking and walking turns dominate because that is what AMASS
names. Strafing and turning in place are scarce by name: only ACCAD side
steps and Transitions `walksideways` carry a strafe word, and true
turn-in-place is ACCAD "Turn around", Eyes_Japan `turn-*` and Transitions
`turntwist`. No keyword rule can grow those two classes; a kinematic pass
over the code-named collections (CMU, BMLmovi) is the only route.

Most KIT slow walks label `hard` under the frozen difficulty cutoffs, driven
by joint saturation on straight-legged gait. That is the metric's known
reading, not a retarget problem.

## QA (`--qa`)

Per class, the retargeted root trajectory's net displacement, path length,
share of travel that is forward / backward / lateral (in the pelvis frame),
and net yaw, as median [p10, p90], plus a list of clips whose label the
trajectory contradicts. Class medians line up (forward share ~0.85 for
walk_fwd, backward share ~0.84 for walk_back, lateral share ~0.6 for strafe,
hundreds of degrees of yaw with ~0.1 m displacement for turn). The
outliers it lists are mixed clips (out-and-back Transitions loops, ACCAD
"walk backwards turn forwards"), the two ACCAD martial-arts side steps whose
fighting stance points the pelvis away from the direction of travel, and
two TCD_handMocap walks that step in place. Eyeball them in the explorer.

## Manual filtering

Open the explorer with `ROBOTICS_ROOT` pointing at the corpus, apply the
"Locomotion subset" preset, and step through rows with the arrow keys; the
`loco` facet narrows to one gait at a time. Add a bad clip's name to
`curation/rejects.json` (format `DS/subject/clip_poses.mp4`; ACCAD titles
carry double spaces that must match exactly), then rerun the classifier with
`--freeze`. Selection checks the reject list directly, so nothing needs to
be recompiled for the subset to drop the clip.
