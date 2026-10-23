"""Classify clips by locomotion type (from their names) and select the
motion-matching locomotion subset.

Three modes:

  classify_locomotion.py <retargeted_dir> [--train <train_dir>] [--freeze]
      Tag every clip in the corpus and write <retargeted_dir>/clip_locomotion.json
      (joined by the clip explorer). A clip is SELECTED when its class is a
      walking-speed gait, it carries no blocking tag, it is not in the human
      reject list (checked directly, so a rejection made after the last
      compile still wins), it made it into the compiled training set, its
      airborne fraction is at most FLOAT_MAX_PCT, and it trips no pose gate
      (pose_gates.py: T-pose bookends, hands raised, fists up, hand to head,
      knee-to-chest steps, leaning, squatting — read from clip_pose.json).
      Code-named collections (CMU, BMLmovi, MPI_HDM05) get their class from
      the root trajectory in clip_pose.json instead of the title
      (src = "kinematic") and must also pass pose_gates.STRICT_LIMITS.
      --freeze also writes curation/locomotion_subset.json — the list of
      selected clip names by class that downstream consumers read.

  classify_locomotion.py <retargeted_dir> --qa
      Cross-check the NAME-based labels against the retargeted root trajectory
      (net displacement, share of travel that is forward / backward / lateral,
      net yaw) and list per-class outliers. Writes nothing; the trajectory is
      never an input to the labels.

  classify_locomotion.py --amass <AMASS_DIR> [--kinematic] [--out <list.txt>]
      Run the same rules over a raw AMASS tree and list the selectable-class,
      tag-free clips that are in neither curation/clips.txt nor
      curation/rejects.json — i.e. locomotion that was never retargeted.
      --kinematic instead scans the code-named collections by their SMPL root
      trajectory (walking-speed travel with a dominant direction) and lists
      the walk-like clips; the pose gates sort them out once retargeted.
      Append the list to curation/clips.txt and rerun the pipeline with
      --resume.

The taxonomy and rule table live in rules.py.
"""
import argparse
import glob
import json
import os
import pickle
import re
import sys
from collections import Counter, defaultdict
from datetime import date

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from rules import (RULES_VERSION, SELECTABLE, CLASSES, NONDESCRIPTIVE_DATASETS,  # noqa: E402
                   classify_title, classify_clip_name, split_clip_name)
from pose_gates import (GATES_VERSION, STRICT_LIMITS, STRICT_HAND_HEAD_MIN_M,  # noqa: E402
                        gate_text, strict_violations)
from retargeting.utils.clip_names import amass_clip_name  # noqa: E402

CURATION = os.path.join(REPO, "curation")
FLOAT_MAX_PCT = 5.0     # clip_metrics float_pct above this = jump or grounding failure
# the batch retargeter never touches these (its EXCLUDE_SUBSTR); mirror them so
# the candidate list only names clips a pipeline run would actually accept
BATCH_EXCLUDE_SUBSTR = ("treadmill", "crawl", "_lie", "upstairs", "downstairs", "stagei")

# Kinematic class for code-named clips, from the root trajectory in the
# heading frame (pose_gates.py). Walking-speed travel with one dominant
# direction; running is cut by peak speed (named walks peak 0.86 m/s median,
# 1.33 p90; runs > 2). Shares are the class medians of the named corpus
# (walk_fwd fwd 0.83, walk_back back 0.84, strafe lat 0.61) minus a margin.
# turn = a large heading change on the spot. Checked on render 2026-10-22
# over 18 picks; the misses were arm gestures, which STRICT_LIMITS catch.
KIN_MIN_MOVING_FRAC = 0.5
KIN_MAX_PEAK_V = 2.0        # m/s
KIN_MIN_PATH_M = 1.0
KIN_FWD_SHARE = 0.7
KIN_BACK_SHARE = 0.6
KIN_LAT_SHARE = 0.5
KIN_TURN_YAW_DEG = 60.0     # walk_fwd -> walk_turn above this heading change
KIN_INPLACE_YAW_DEG = 90.0  # turn: this much yaw within KIN_INPLACE_DISP_M
KIN_INPLACE_DISP_M = 0.3


def kinematic_class(f):
    """Locomotion class from a clip_pose.json feature dict, or None."""
    if f is None or f.get("path_m") is None:
        return None
    if (f["net_yaw_deg"] >= KIN_INPLACE_YAW_DEG and f["disp_m"] < KIN_INPLACE_DISP_M
            and f["path_m"] < KIN_MIN_PATH_M):
        return "turn"
    if (f["moving_frac"] < KIN_MIN_MOVING_FRAC or f["peak_v"] > KIN_MAX_PEAK_V
            or f["path_m"] < KIN_MIN_PATH_M):
        return None
    if f["fwd"] >= KIN_FWD_SHARE:
        return "walk_turn" if f["net_yaw_deg"] >= KIN_TURN_YAW_DEG else "walk_fwd"
    if f["back"] >= KIN_BACK_SHARE:
        return "walk_back"
    if f["lat"] >= KIN_LAT_SHARE:
        return "strafe"
    return None


# ---- corpus classification --------------------------------------------------

def _manifest_names(retargeted):
    """{clip_name: manifest row} for the corpus."""
    path = os.path.join(retargeted, "manifest.json")
    return {amass_clip_name(c["src"])[0]: c for c in json.load(open(path))["clips"]}


def _train_dir_for(retargeted, explicit):
    """The compiled training set: <corpus>/train next to <corpus>/retargeted."""
    if explicit:
        return explicit
    cand = os.path.join(os.path.dirname(os.path.abspath(retargeted)), "train")
    return cand if os.path.isdir(cand) else None


def _kept_set(train):
    """Clip names the compile actually wrote, or None if unknown."""
    if not train:
        return None
    p = os.path.join(train, "compile_summary.json")
    if not os.path.exists(p):
        return None
    return {e["clip"] for e in json.load(open(p))["index"]}


def _norm(s):
    """Whitespace-collapsed name: ACCAD titles carry double/triple spaces that
    do not survive every tool, so reject-list matching must not depend on them."""
    return re.sub(r"\s+", " ", s)


def load_rejects(path):
    """Whitespace-normalized clip names from a rejects.json ('DS/sub/clip_poses.mp4')."""
    if not path or not os.path.exists(path):
        return set()
    out = set()
    for r in json.load(open(path)):
        r = r[:-4] if r.endswith(".mp4") else r
        r = r[:-6] if r.endswith("_poses") else r
        out.add(_norm(r.replace("/", "__")))
    return out


def _float_pct(retargeted):
    p = os.path.join(retargeted, "clip_metrics.json")
    if not os.path.exists(p):
        return {}
    return {k: v.get("float_pct") for k, v in json.load(open(p)).items()}


def _pose(retargeted):
    """{clip_name: features} from pose_gates.py's cache; {} if it never ran."""
    p = os.path.join(retargeted, "clip_pose.json")
    if not os.path.exists(p):
        return {}
    return {k: v for k, v in json.load(open(p)).items() if "error" not in v}


def classify_corpus(retargeted, train=None, rejects=None):
    """{clip_name: {loco, tags, selected, why, rules_version}} for the corpus."""
    names = _manifest_names(retargeted)
    kept = _kept_set(train)
    floats = _float_pct(retargeted)
    poses = _pose(retargeted)
    if not poses:
        print("WARNING: no clip_pose.json — pose gates not applied, code-named "
              "clips stay unknown (run locomotion/pose_gates.py)", file=sys.stderr)
    rej = load_rejects(rejects)
    out = {}
    for name, row in names.items():
        cls, tags = classify_clip_name(name)
        src = "name"
        pf = poses.get(name)
        if cls == "unknown" and pf is not None:
            kc = kinematic_class(pf)
            if kc:
                cls, src = kc, "kinematic"
        why = None
        if cls not in SELECTABLE:
            why = cls if cls in ("run", "unknown") else "not locomotion"
        elif tags:
            why = "tag: " + ",".join(tags)
        elif _norm(name) in rej:
            why = "rejected"
        elif kept is not None and name not in kept:
            why = "not in training set"
        elif kept is None and (row.get("status") != "ok" or row.get("glitch")):
            why = "retarget " + str(row.get("status"))
        elif floats.get(name) is not None and floats[name] > FLOAT_MAX_PCT:
            why = f"float {floats[name]:.1f}% > {FLOAT_MAX_PCT:g}%"
        elif pf is not None and pf.get("gates"):
            why = "pose: " + ",".join(pf["gates"])
        elif src == "kinematic" and strict_violations(pf):
            why = "pose(strict): " + "; ".join(strict_violations(pf))
        out[name] = {"loco": cls, "src": src, "tags": tags, "selected": why is None,
                     "why": why or "", "rules_version": RULES_VERSION,
                     "duration_s": row.get("duration_s")}
    return out


def write_corpus_json(retargeted, data):
    path = os.path.join(retargeted, "clip_locomotion.json")
    json.dump(data, open(path, "w"))
    return path


def summarize(data):
    """Per-class (clips, seconds) for selected clips, plus the class census."""
    census = Counter(v["loco"] for v in data.values())
    sel = defaultdict(lambda: [0, 0.0])
    for v in data.values():
        if v["selected"]:
            sel[v["loco"]][0] += 1
            sel[v["loco"]][1] += float(v.get("duration_s") or 0.0)
    return census, sel


def print_summary(data):
    census, sel = summarize(data)
    kin = Counter(v["loco"] for v in data.values() if v["selected"] and v["src"] == "kinematic")
    print(f"\n{'class':10} {'all':>6} {'selected':>9} {'sel hours':>10} {'kinematic':>10}")
    for cls in CLASSES:
        n, s = sel.get(cls, (0, 0.0))
        print(f"{cls:10} {census.get(cls, 0):6d} {n:9d} {s / 3600:10.2f} {kin.get(cls, 0):10d}")
    tot_n = sum(n for n, _ in sel.values())
    tot_s = sum(s for _, s in sel.values())
    print(f"{'total':10} {sum(census.values()):6d} {tot_n:9d} {tot_s / 3600:10.2f} {sum(kin.values()):10d}")


def freeze(data, path=os.path.join(CURATION, "locomotion_subset.json")):
    _, sel = summarize(data)
    by_class = defaultdict(list)
    for name, v in sorted(data.items()):
        if v["selected"]:
            by_class[v["loco"]].append(name)
    doc = {
        "created": date.today().isoformat(),
        "rules_version": RULES_VERSION,
        "gates_version": GATES_VERSION,
        "selection": {
            "classes": sorted(SELECTABLE),
            "requires": ["no blocking tag", "not in curation/rejects.json",
                         "in compiled training set", f"float_pct <= {FLOAT_MAX_PCT:g}",
                         "no pose gate (locomotion/pose_gates.py)",
                         "kinematic picks: within pose_gates.STRICT_LIMITS"],
            "pose_gates": gate_text(),
            "strict_limits": dict(STRICT_LIMITS, hand_head_m_min=STRICT_HAND_HEAD_MIN_M),
            "kinematic": {"datasets": sorted(NONDESCRIPTIVE_DATASETS),
                          "min_moving_frac": KIN_MIN_MOVING_FRAC, "max_peak_v": KIN_MAX_PEAK_V,
                          "min_path_m": KIN_MIN_PATH_M, "fwd_share": KIN_FWD_SHARE,
                          "back_share": KIN_BACK_SHARE, "lat_share": KIN_LAT_SHARE,
                          "walk_turn_yaw_deg": KIN_TURN_YAW_DEG},
        },
        "counts": {c: {"clips": n, "seconds": round(s, 1)} for c, (n, s) in sorted(sel.items())},
        "sources": dict(Counter(v["src"] for v in data.values() if v["selected"])),
        "clips": {c: by_class[c] for c in sorted(by_class)},
        "kinematic_clips": sorted(n for n, v in data.items()
                                  if v["selected"] and v["src"] == "kinematic"),
    }
    json.dump(doc, open(path, "w"), indent=1)
    return path


# ---- QA against the root trajectory -----------------------------------------
# (the trajectory numbers come from clip_pose.json; pose_gates.py computes
# them in the same FK pass as the pose features)

# What each class SHOULD look like in the trajectory; a clip failing its
# check is printed as an outlier for eyeballing in the explorer.
QA_CHECKS = {
    "walk_fwd": lambda s: s["fwd"] < 0.6,
    "walk_back": lambda s: s["back"] < 0.5,
    "strafe": lambda s: s["lat"] < 0.4,
    "turn": lambda s: s["disp_m"] > 1.0,
    "walk_turn": lambda s: s["net_yaw_deg"] < 30 and s["path_m"] < 1.0,
    "idle": lambda s: s["moving_frac"] > 0.3,
}


def qa(retargeted, data):
    poses = _pose(retargeted)
    rows = defaultdict(list)
    for name, v in data.items():
        s = poses.get(name)
        if v["loco"] in QA_CHECKS and v["src"] == "name" and not v["tags"] and s and "path_m" in s:
            rows[v["loco"]].append((name, s))
    print("\nQA: name labels vs retargeted root trajectory (median [p10, p90])")
    keys = ("disp_m", "path_m", "fwd", "back", "lat", "net_yaw_deg", "peak_v")
    print(f"{'class':10} {'n':>4} " + " ".join(f"{k:>20}" for k in keys))
    for cls in QA_CHECKS:
        if not rows[cls]:
            continue
        cols = []
        for k in keys:
            a = np.array([s[k] for _, s in rows[cls]])
            cols.append(f"{np.median(a):6.2f} [{np.percentile(a, 10):5.2f},{np.percentile(a, 90):5.2f}]")
        print(f"{cls:10} {len(rows[cls]):4d} " + " ".join(f"{c:>20}" for c in cols))
    print("\noutliers (label disagrees with the trajectory):")
    n_out = 0
    for cls, check in QA_CHECKS.items():
        for name, s in rows[cls]:
            if check(s):
                n_out += 1
                print(f"  {cls:10} {name:60} disp={s['disp_m']:.2f} fwd={s['fwd']:.2f} "
                      f"back={s['back']:.2f} lat={s['lat']:.2f} yaw={s['net_yaw_deg']:.0f}")
    print(f"{n_out} outlier(s)")


# ---- AMASS candidate scan ---------------------------------------------------

def _curated_sets():
    have = set()
    p = os.path.join(CURATION, "clips.txt")
    if os.path.exists(p):
        have = {l.strip() for l in open(p) if l.strip()}
    rej = set()
    p = os.path.join(CURATION, "rejects.json")
    if os.path.exists(p):
        for r in json.load(open(p)):
            rej.add((r[:-4] if r.endswith(".mp4") else r) + ".npz")
    return have, rej


def scan_amass(amass):
    """[(rel_path, class, seconds)] of selectable, tag-free clips not yet in clips.txt."""
    have, rej = _curated_sets()
    out = []
    for p in sorted(glob.glob(os.path.join(amass, "*", "*", "*_poses.npz"))):
        rel = os.path.relpath(p, amass)
        low = os.path.basename(rel).lower()
        if any(s in low for s in BATCH_EXCLUDE_SUBSTR):
            continue
        ds, _, clip = rel.split("/", 2)
        cls, tags = classify_title(ds, clip[:-len("_poses.npz")])
        if cls not in SELECTABLE or tags:
            continue
        if rel in have or rel in rej:
            continue
        try:
            d = np.load(p, allow_pickle=True)
            sec = int(d["trans"].shape[0]) / float(d["mocap_framerate"])
        except Exception:
            continue
        out.append((rel, cls, sec))
    return out


# SMPL root forward axis = the body frame's z-axis. Measured 2026-10-22 on
# KIT walking_slow (fwd share 0.77) and walking-backward (back share 0.82)
# clips; every other axis choice scores below 0.3 on at least one of them.
SMPL_FORWARD_AXIS = 2
RAW_MAX_Z_RANGE_M = 0.25    # root height swing beyond this = jump / crouch


def _raw_trajectory(path):
    """Heading-frame root-trajectory features from a raw AMASS npz (no body
    model); same definitions as pose_gates.pose_features, at 30 fps."""
    from scipy.spatial.transform import Rotation as Rot
    d = np.load(path)
    t, ro, fps = d["trans"], d["poses"][:, :3], float(d["mocap_framerate"])
    if len(t) < 10:
        return None
    step = max(1, int(round(fps / 30)))
    t, ro, fps = t[::step], ro[::step], fps / step
    fx = Rot.from_rotvec(ro).as_matrix()[:, :, SMPL_FORWARD_AXIS]
    fx[:, 2] = 0
    fx /= np.linalg.norm(fx, axis=1, keepdims=True) + 1e-9
    v = np.gradient(t[:, :2], axis=0) * fps
    fw, lt = fx[:, :2], np.stack([-fx[:, 1], fx[:, 0]], 1)
    v_f, v_l = (v * fw).sum(1), (v * lt).sum(1)
    speed = np.linalg.norm(v, axis=1)
    moving = speed > 0.15
    if moving.sum() < 3:
        fwd = back = lat = 0.0
    else:
        tot = np.abs(v_f[moving]).sum() + np.abs(v_l[moving]).sum()
        fwd = float(np.clip(v_f[moving], 0, None).sum() / tot)
        back = float(np.clip(-v_f[moving], 0, None).sum() / tot)
        lat = float(np.abs(v_l[moving]).sum() / tot)
    yaw = np.unwrap(np.arctan2(fx[:, 1], fx[:, 0]))
    return {"fwd": fwd, "back": back, "lat": lat, "moving_frac": float(moving.mean()),
            "peak_v": float(np.percentile(speed, 99)),
            "path_m": float(np.linalg.norm(np.diff(t[:, :2], axis=0), axis=1).sum()),
            "disp_m": float(np.linalg.norm(t[-1, :2] - t[0, :2])),
            "net_yaw_deg": float(np.degrees(abs(yaw[-1] - yaw[0]))),
            "z_range_m": float(np.ptp(t[:, 2])), "seconds": len(t) / fps}


def scan_amass_kinematic(amass):
    """[(rel_path, class, seconds)] of walk-like code-named clips not yet in
    clips.txt, from the SMPL root trajectory alone. Expect the pose gates to
    drop a good share once they are retargeted (arms, high knees)."""
    have, rej = _curated_sets()
    out = []
    for ds in sorted(NONDESCRIPTIVE_DATASETS):
        for p in sorted(glob.glob(os.path.join(amass, ds, "*", "*_poses.npz"))):
            rel = os.path.relpath(p, amass)
            if rel in have or rel in rej:
                continue
            try:
                f = _raw_trajectory(p)
            except Exception:
                continue
            if f is None or f["z_range_m"] > RAW_MAX_Z_RANGE_M:
                continue
            cls = kinematic_class(f)
            if cls and cls != "turn":     # a turn on the spot is too easy to fake standing
                out.append((rel, cls, f["seconds"]))
    return out


def write_candidates(cands, path):
    census = defaultdict(lambda: [0, 0.0])
    for _, cls, sec in cands:
        census[cls][0] += 1
        census[cls][1] += sec
    with open(path, "w") as f:
        f.write(f"# locomotion-class clips in the local AMASS copy that are in neither\n"
                f"# curation/clips.txt nor curation/rejects.json (rules {RULES_VERSION},\n"
                f"# {date.today().isoformat()}). Retarget with:\n"
                f"#   asimov-gmr run --amass <AMASS> --out <OUT> --clips {os.path.relpath(path, REPO)}\n")
        for cls, (n, s) in sorted(census.items()):
            f.write(f"#   {cls:10} {n:5d} clips  {s / 3600:5.2f} h\n")
        for rel, cls, _ in cands:
            f.write(f"{rel}\n")
    return census


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("retargeted", nargs="?", help="<corpus>/retargeted (manifest.json + pkls)")
    ap.add_argument("--train", help="compiled training set dir (compile_summary.json); "
                                    "default: the sibling train/ of the corpus")
    ap.add_argument("--rejects", default=os.path.join(CURATION, "rejects.json"),
                    help="human reject list; rejected clips are never selected")
    ap.add_argument("--freeze", action="store_true",
                    help="also write curation/locomotion_subset.json")
    ap.add_argument("--qa", action="store_true",
                    help="cross-check labels against the pkl root trajectories; write nothing")
    ap.add_argument("--amass", help="scan an AMASS tree for never-retargeted locomotion instead")
    ap.add_argument("--kinematic", action="store_true",
                    help="with --amass: scan the code-named collections by root trajectory")
    ap.add_argument("--out", default=os.path.join(CURATION, "locomotion_candidates.txt"),
                    help="candidate list path for --amass")
    a = ap.parse_args()

    if a.amass:
        cands = scan_amass_kinematic(a.amass) if a.kinematic else scan_amass(a.amass)
        census = write_candidates(cands, a.out)
        for cls, (n, s) in sorted(census.items()):
            print(f"  {cls:10} {n:5d} clips  {s / 3600:5.2f} h")
        print(f"{len(cands)} candidate clips -> {a.out}")
        return
    if not a.retargeted:
        ap.error("a retargeted dir or --amass is required")

    train = _train_dir_for(a.retargeted, a.train)
    print(f"corpus: {a.retargeted}\ntraining set: {train or '(none found; using manifest status)'}")
    data = classify_corpus(a.retargeted, train, a.rejects)
    if a.qa:
        qa(a.retargeted, data)
        return
    path = write_corpus_json(a.retargeted, data)
    print_summary(data)
    print(f"DONE -> {path}  ({len(data)} clips, rules {RULES_VERSION})")
    if a.freeze:
        fp = freeze(data)
        print(f"SUBSET -> {fp}")


if __name__ == "__main__":
    main()
