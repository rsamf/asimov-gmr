# Locomotion subset

Picks the clips of the corpus that suit a motion-matching locomotion
controller — forward walking, backward walking, strafing, turning in place,
and walking turns — and makes the pick reviewable in the clip explorer
(`loco` / `loco set` columns, "Locomotion subset" preset).

Classification is by **clip name only** (a deliberate choice: it is cheap,
explainable, and the same rules run over a raw AMASS tree). Root-trajectory
numbers are used only as a QA cross-check on the labels, never as input.
Selection then applies **pose gates** (`pose_gates.py`): forward-kinematics
checks that drop a clip whose body pose is wrong for locomotion even though
its name says "walk" — a T-pose calibration bookend, a hand above the
shoulder, a fighting guard held through a side step.

Code-named collections (CMU, BMLmovi, MPI_HDM05) have no title to read, so
their clips are classified **kinematically** from the retargeted root
trajectory and held to stricter pose limits (`src = kinematic` in the
explorer).

```
uv run locomotion/pose_gates.py <corpus>/retargeted [--regate]
uv run locomotion/classify_locomotion.py <corpus>/retargeted [--freeze]
uv run locomotion/classify_locomotion.py <corpus>/retargeted --qa
uv run locomotion/classify_locomotion.py --amass <AMASS_DIR> [--kinematic] [--out <list.txt>]
```

`asimov-gmr run` executes the first two as its `pose` and `locomotion`
stages, after `recompile`. `--freeze` regenerates `curation/locomotion_subset.json`, the
file downstream consumers read; run it after any change to the corpus or
the reject list. `--amass` lists locomotion-class clips in a raw AMASS copy
that are not yet in `curation/clips.txt`; `--amass --kinematic` does the
same for the code-named collections from the SMPL root trajectory alone
(339 clips found 2026-10-22; expect the pose gates to drop a good share
once retargeted). Append them to `clips.txt` and rerun the pipeline with
`--resume` to add them to the corpus.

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
| `unknown` | code-style titles (CMU, BMLmovi, MPI_HDM05) that the trajectory could not classify either | no |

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
  path, 1100–6500° of yaw). `call`, `look at/around/up/down` and `audience`
  variants are gestures (phone to the ear, waving).
- EKUT titles are trial codes with a readable prefix: `WSTR` = walking
  straight (verified on render), `Push*` = push-recovery trials that look
  like walking on render — which is why the name must decide — and
  `WSU*/WSD*/SLP*/BEAM/SS*` are the terrain series.
- HUMAN4D titles are plain action names (`TalkingWalking`, `Running`,
  `SittingStanding`); none is clean walking.
- TCD_handMocap's two walks step in place (0.02–0.05 m net displacement,
  85–94 % lateral sway); tagged `in_place` like NTroje.

`RULES_VERSION` is bumped whenever the tables change and is written into
every output.

## Kinematic classification (code-named collections)

CMU, BMLmovi and MPI_HDM05 name their clips by subject and trial number,
and between them hold a third of the corpus. For those, the class comes
from the retargeted root trajectory in the heading frame, recorded by
`pose_gates.py` in the same FK pass as the pose features:

- it must be *walking*: root moving (> 0.15 m/s) in at least half the
  frames, peak speed ≤ 2 m/s (named walks peak 0.86 m/s median, 1.33 at
  p90; runs are above 2), path ≥ 1 m;
- the direction with the dominant share of travel names the class:
  forward ≥ 0.7 → `walk_fwd` (or `walk_turn` with ≥ 60° of net heading
  change), backward ≥ 0.6 → `walk_back`, lateral ≥ 0.5 → `strafe`; ≥ 90°
  of yaw within 0.3 m of displacement and under 1 m of path → `turn`.
  The shares are the named classes' medians (0.83 / 0.84 / 0.61) minus a
  margin.

Nothing vouches for what the rest of the body is doing, so a kinematic
pick must also sit within `STRICT_LIMITS` (about the p95–p99 of the
named walks: foot lift ≤ 0.20 m, no frame with an arm at shoulder height
beyond 1 %, wrist reach ≤ 0.30 m forward / 0.45 m lateral, tilt ≤ 20°,
pelvis dip ≤ 0.06 m, elbow flexed > 60° in ≤ 5 % of frames, hands ≥ 0.35 m
from the head). On render (18 picks, 2026-10-22) the ordinary gates let
through a high-knee march and arm gestures that these limits catch; the
clips they pass are plain walking. In the explorer the `loco src` facet
(`kinematic`) lists them for review.

## Selection

A clip is selected when its class is selectable, it carries no tag, it is
not in `curation/rejects.json` (checked directly with whitespace-normalized
names, so a rejection made after the last compile still wins), it is in the
compiled training set (`train/compile_summary.json`, so glitch / fallen /
short / error clips are out), its airborne fraction from
`clip_metrics.json` is ≤ 5 %, it trips no pose gate, and — for a kinematic
pick — it is within the strict limits. The reason for a
non-selection is stored per clip (`why`) and shown in the explorer's detail
pane.

## Pose gates (`pose_gates.py`)

Forward kinematics on the asimov model over every frame of every retargeted
pkl, reduced to a few numbers per clip (`<corpus>/retargeted/clip_pose.json`,
cached and resumable; `--regate` re-applies the thresholds without touching
the pkls). Wrist positions are taken in the heading frame (pelvis x-axis on
the ground), relative to the pelvis, and compared with the shoulder joint.

| gate | trips when | what it catches |
|---|---|---|
| `tpose` | both wrists ≥ 0.40 m lateral within 0.18 m of shoulder height for ≥ 3 frames | calibration T-pose at the start / end of every Eyes_Japan, TotalCapture and Transitions_mocap (mazen) clip; HumanEva `Static` is a T-pose throughout |
| `hands_up` | a wrist above its shoulder joint | waving, pointing, hand to the ear |
| `arms_out` | a wrist within 0.10 m of shoulder height or above in > 5 % of frames | fists held at the chest (ACCAD MartialArts E-series), one arm swung out horizontally in a turn |
| `arms_bent` | an elbow flexed > 60° in > 30 % of frames | a guard held through the clip |
| `hand_head` | a wrist within 0.25 m of the head | phone call, hand to face |
| `high_step` | an ankle rises > 0.30 m above its clip minimum | knee-to-chest steps (NTroje rub025 circle_walk, KIT/317 turn_right03) |
| `lean` | pelvis tilt > 25° | bending forward; a 24° walking-turn lean looks fine on render |
| `crouch` | pelvis dips > 0.08 m below its clip median | squats (the robot stands with the pelvis at 0.63 m) |

Thresholds were set on the 1,120-clip name-only selection of 2026-10-22:
every gate sits beyond the p99 of clean walking (wrist swings peak ~0.27 m
below the shoulder; the T-pose count, arms-out share and elbow share are 0
at p90) and each was checked on rendered frames of the clips it flags and
the nearest clips it spares. The provenance is in `GATES` in the source.

On that selection the gates removed 54 clips and the gesture tag added for
Eyes_Japan `call` / `look at` / `look around` / `look up` / `look down`
titles removed 25 more. 65 of the 79 involve a T-pose bookend; trimming
the bookend frames instead of rejecting the clip would recover ~30 of them
(mostly Eyes_Japan and TotalCapture walks, the Transitions strafes and
backward walks), which is why the explorer shows the numbers: the policy is
whole clips, and this is where it costs.

## Outputs

- `<corpus>/retargeted/clip_locomotion.json` — joined by the explorer:
  `{clip_name: {loco, tags, selected, why, rules_version, duration_s}}`.
- `curation/locomotion_subset.json` — the selection by class, with counts,
  thresholds, the rules / gates versions, and `kinematic_clips` (the picks
  that came from the trajectory rather than a name). Consumers resolve each
  name to `<corpus>/train/<name>.npz`.

## Current corpus (rules 2026-10-22.2, gates 2026-10-22.2)

| class | in corpus | selected | of which kinematic | time |
|---|---|---|---|---|
| walk_fwd | 919 | 599 | 214 | 68.7 min |
| walk_turn | 778 | 675 | 99 | 102.6 min |
| walk_back | 119 | 90 | 7 | 9.0 min |
| strafe | 179 | 78 | 73 | 13.9 min |
| turn | 43 | 4 | 1 | 0.3 min |
| idle | 12 | 3 | 0 | 0.2 min |
| run | 174 | 0 | | |
| other | 1,194 | 0 | | |
| unknown | 1,100 | 0 | | |
| **total** | **4,518** | **1,449** | **394** | **195 min** |

Forward walking and walking turns dominate because that is what AMASS
names. Strafing is scarce by name — only ACCAD side steps and Transitions
`walksideways` carry a strafe word, and the pose gates hit exactly those
(fighting guards, T-pose bookends) — so nearly all of the strafe class is
kinematic: BMLmovi's slow side-steps. Turning in place stays nearly empty:
by name it is ACCAD "Turn around", Eyes_Japan `turn-*` and Transitions
`turntwist` (guards, gestures, bookends), and a turn on the spot is too
easy to mistake for standing in the trajectory, so the kinematic rule is
kept strict and the raw AMASS scan does not look for it.

The 339 kinematic candidates added on 2026-10-22 landed as 157 selected,
77 pose-gated, 20 outside the strict limits, 34 airborne (float > 5 %),
49 unclassifiable once retargeted, 2 glitch / short — the raw root
trajectory over-reaches by about half, which is the expected cost of
scanning without a body model.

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

## Full-selection review (2026-10-23)

Every selected clip, every walking-class clip the gates or strict limits
removed, and every walking-class clip over the float cap was rendered as a
10-frame contact sheet (1,941 clips) and inspected.

- **Selected (1,449)**: all walking. Ten CMU/BMLmovi kinematic picks show a
  brief arm extension (one or two frames of a pointing-like swing). An
  arm-elevation feature (shoulder-to-wrist angle from vertical) does not
  separate them: the gesture clips and plain walks both peak at 50-70 deg,
  because a walking arm swing reaches the same elevation. They stay in.
- **Pose gates (241)**: no over-reach except the known T-pose bookends
  (TotalCapture, Transitions *mazen*, Eyes_Japan *kanno*, KIT 3
  walk_6m_straight_line06, MPI_HDM05 dg/mm 01-03), where the walking
  inside the clip is clean. Trimming is the open option.
- **Strict limits (83)**: ~25 plain walks sit just over a limit
  (wrist_fwd 0.30-0.35 m, tilt 20-23 deg, pelvis_dip 0.06-0.075 m). The
  limits are at p98-p99 of the name-selected walks, and loosening them to
  admit those 25 also admits ~7 more arm-extension clips (CMU 133_15,
  133_23, 73_05, 73_06, 123_06, 91_17, 70_06), so they stay as they are.
- **Float cap (168)**: the 5-8 % band is mostly plain walks whose feet
  float during the retarget (KIT 425 walking_*, BMLmovi); higher floats are
  jumps, bends and martial-arts steps. Floating feet are bad motion-matching
  data whatever the gait, so the cap stays at 5 %.

## Manual filtering

Open the explorer with `ROBOTICS_ROOT` pointing at the corpus, apply the
"Locomotion subset" preset, and step through rows with the arrow keys; the
`loco` facet narrows to one gait at a time. The `pose` facet shows what
the gates removed, grouped by gate, with the `hand z`, `arm up` and
`foot lift` columns to sort by and the full gate list in the detail pane. To loosen or tighten a gate edit `GATES` in `pose_gates.py`,
rerun it with `--regate`, then the classifier with `--freeze`. Add a bad clip's name to
`curation/rejects.json` (format `DS/subject/clip_poses.mp4`; ACCAD titles
carry double spaces that must match exactly), then rerun the classifier with
`--freeze`. Selection checks the reject list directly, so nothing needs to
be recompiled for the subset to drop the clip.
