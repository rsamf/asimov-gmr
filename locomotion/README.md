# Locomotion subset

Picks the clips of a retargeted release that suit a motion-matching
locomotion controller — forward walking, backward walking, strafing, turning
in place, and walking turns — and makes the pick reviewable in the clip
explorer (`loco` / `loco set` columns, "Locomotion subset" preset).

Classification is by **clip name only** (a deliberate choice: it is cheap,
explainable, and the same rules run over a raw AMASS tree). Root-trajectory
numbers are used only as a QA cross-check on the labels, never as input.

```
uv run locomotion/classify_locomotion.py <retargeted_dir> [--train <train_dir>] [--freeze]
uv run locomotion/classify_locomotion.py <retargeted_dir> --qa
uv run locomotion/classify_locomotion.py --amass <AMASS_DIR> [--out curation/locomotion_candidates.txt]
```

`asimov-gmr run` executes the first form as its `locomotion` stage, after
`recompile`. `--freeze` and `--amass` are deliberate manual steps. Several
release dirs may be passed at once (a base release plus a recovery run);
each gets its own `clip_locomotion.json` and the freeze is their union.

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
  turns in place. Measured on v8: `turn_*` walks ~1 m out, U-turns and walks
  back (2.0 m path, 180° net yaw, 0.2 m net displacement); `*Turn` walks a
  90° corner (1.8 m path, 1.5 m displacement). They classify `walk_turn`.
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
names, so a rejection made after the release was compiled still wins), it is
in the release's compiled training set (`compile_summary.json`, so glitch /
fallen / short / error clips are out), and its airborne fraction from
`clip_metrics.json` is ≤ 5 %. The reason for a non-selection is stored
per clip (`why`) and shown in the explorer's detail pane.

## Outputs

- `<retargeted>/clip_locomotion.json` — per release, joined by the explorer:
  `{clip_name: {loco, tags, selected, why, rules_version, duration_s}}`.
- `curation/locomotion_subset.json` — the frozen, release-independent
  selection by class, with counts, thresholds and the rules version.
- `curation/locomotion_candidates.txt` — selectable-class, tag-free clips in
  the local AMASS copy that are in neither `curation/clips.txt` nor
  `curation/rejects.json`: locomotion that was never retargeted.

## v8 result (rules 2026-09-10.2)

| class | in release | selected | selected time |
|---|---|---|---|
| walk_fwd | 220 | 174 | 30.0 min |
| walk_back | 17 | 14 | 2.4 min |
| strafe | 12 | 11 | 0.9 min |
| turn | 5 | 5 | 1.3 min |
| walk_turn | 143 | 138 | 10.2 min |
| idle | 7 | 3 | 0.2 min |
| run | 174 | 0 | |
| other | 1145 | 0 | |
| unknown | 1665 | 0 | |
| **total** | **3388** | **345** | **50.4 min** |

The subset is forward-heavy because the corpus is. Two things limit the
other classes:

1. **The release never sampled most of AMASS's named locomotion.** The
   original batch was a target-hours random sample per subset and the v5
   locomotion top-up selected by root ground speed, which favours clips that
   cover ground over slow gaits. `--amass` finds 795 never-retargeted,
   tag-free locomotion clips (2.5 h of source): 447 walking turns, 240
   forward walks, 79 backward walks, 24 turns in place, 5 idles — 677 of
   them KIT. None are in the reject list. Recover them with

   ```
   asimov-gmr run --amass <AMASS> --out <OUT> --clips curation/locomotion_candidates.txt
   ```

   then re-run the classifier with `--freeze` on the new release.
2. **Strafing and turning in place are scarce in AMASS by name.** Only ACCAD
   side steps and Transitions `walksideways` carry a strafe word; true
   turn-in-place is ACCAD "Turn around", Eyes_Japan `turn-*` and Transitions
   `turntwist`. No keyword rule can grow these; a kinematic pass over the
   code-named collections (CMU, BMLmovi) is the only route.

## With the recovery run (`tune_loco`, 2026-09-26)

The 795 candidates were retargeted as their own release (`asimov-gmr run
--clips curation/locomotion_candidates.txt`, symlinked into the shared
layout as `tune_loco`): 786 clean, 6 glitch, 3 errors (one empty KIT clip,
two SSM_synced clips whose gender field the SMPL-X loader cannot read), 0
fallen. 775 of them select. The frozen subset is now the union of `tune_v8`
and `tune_loco`:

| class | v8 | + loco | total selected | time |
|---|---|---|---|---|
| walk_fwd | 174 | 228 | 402 | 57.5 min |
| walk_turn | 138 | 445 | 583 | 71.8 min |
| walk_back | 14 | 77 | 91 | 10.7 min |
| turn | 5 | 20 | 25 | 9.9 min |
| strafe | 11 | 0 | 11 | 0.9 min |
| idle | 3 | 5 | 8 | 1.4 min |
| **total** | **345** | **775** | **1120** | **152 min** |

Most of the recovered clips label `hard` under the frozen difficulty
cutoffs, driven by joint saturation (KIT slow walks sit at 16.5 % against
the 15.9 % hard cutoff; KIT walking was already at 14.7 % in v8). Ankle-roll
saturation is 0. Part of this is an artefact: the recovery run used the 23-hinge
description (neck welded) while the cutoffs were frozen on 25-hinge data, and
`overall_sat` then averaged over all hinges, so it read 25/23 higher. Since
2026-10-10 it averages over the 23 actuated joints only.

## QA (`--qa`)

Per class, the retargeted root trajectory's net displacement, path length,
share of travel that is forward / backward / lateral (in the pelvis frame),
and net yaw, as median [p10, p90], plus a list of clips whose label the
trajectory contradicts. On v8 the class medians line up (forward share 0.85
for walk_fwd, backward share 0.84 for walk_back, lateral share 0.61 for
strafe, 375° net yaw with 0.13 m displacement for turn). The 8 remaining
outliers are mixed clips (out-and-back Transitions loops, ACCAD "walk
backwards turn forwards") and the two ACCAD martial-arts side steps, whose
fighting stance points the pelvis away from the direction of travel. Eyeball
them in the explorer.
