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
      --freeze also writes curation/locomotion_subset.json — the list of
      selected clip names by class that downstream consumers read.

  classify_locomotion.py <retargeted_dir> --qa
      Cross-check the NAME-based labels against the retargeted root trajectory
      (net displacement, share of travel that is forward / backward / lateral,
      net yaw) and list per-class outliers. Writes nothing; the trajectory is
      never an input to the labels.

  classify_locomotion.py --amass <AMASS_DIR> [--out curation/locomotion_candidates.txt]
      Run the same rules over a raw AMASS tree and list the selectable-class,
      tag-free clips that are in neither curation/clips.txt nor
      curation/rejects.json — i.e. locomotion that was never retargeted. Feed
      the list to `asimov-gmr run --clips <file>` to recover it.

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
from rules import (RULES_VERSION, SELECTABLE, CLASSES,  # noqa: E402
                   classify_title, classify_clip_name)
from pose_gates import GATES_VERSION, gate_text  # noqa: E402
from retargeting.utils.clip_names import amass_clip_name  # noqa: E402

CURATION = os.path.join(REPO, "curation")
FLOAT_MAX_PCT = 5.0     # clip_metrics float_pct above this = jump or grounding failure
# the batch retargeter never touches these (its EXCLUDE_SUBSTR); mirror them so
# the candidate list only names clips a pipeline run would actually accept
BATCH_EXCLUDE_SUBSTR = ("treadmill", "crawl", "_lie", "upstairs", "downstairs", "stagei")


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


def _pose_gates(retargeted):
    """{clip_name: [gate, ...]} from pose_gates.py's cache; {} if it never ran."""
    p = os.path.join(retargeted, "clip_pose.json")
    if not os.path.exists(p):
        return {}
    return {k: v.get("gates") or [] for k, v in json.load(open(p)).items()}


def classify_corpus(retargeted, train=None, rejects=None):
    """{clip_name: {loco, tags, selected, why, rules_version}} for the corpus."""
    names = _manifest_names(retargeted)
    kept = _kept_set(train)
    floats = _float_pct(retargeted)
    poses = _pose_gates(retargeted)
    if not poses:
        print("WARNING: no clip_pose.json — pose gates not applied "
              "(run locomotion/pose_gates.py)", file=sys.stderr)
    rej = load_rejects(rejects)
    out = {}
    for name, row in names.items():
        cls, tags = classify_clip_name(name)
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
        elif poses.get(name):
            why = "pose: " + ",".join(poses[name])
        out[name] = {"loco": cls, "tags": tags, "selected": why is None,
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
    print(f"\n{'class':10} {'all':>6} {'selected':>9} {'sel hours':>10}")
    for cls in CLASSES:
        n, s = sel.get(cls, (0, 0.0))
        print(f"{cls:10} {census.get(cls, 0):6d} {n:9d} {s / 3600:10.2f}")
    tot_n = sum(n for n, _ in sel.values())
    tot_s = sum(s for _, s in sel.values())
    print(f"{'total':10} {sum(census.values()):6d} {tot_n:9d} {tot_s / 3600:10.2f}")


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
                         "no pose gate (locomotion/pose_gates.py)"],
            "pose_gates": gate_text(),
        },
        "counts": {c: {"clips": n, "seconds": round(s, 1)} for c, (n, s) in sorted(sel.items())},
        "clips": {c: by_class[c] for c in sorted(by_class)},
    }
    json.dump(doc, open(path, "w"), indent=1)
    return path


# ---- QA against the root trajectory -----------------------------------------

def _yaw_of(q_xyzw):
    """Pelvis heading (rad) from the free-joint quaternion: the body x-axis
    projected on the ground plane."""
    from scipy.spatial.transform import Rotation as Rot
    x = Rot.from_quat(q_xyzw).as_matrix()[:, :, 0]
    return np.arctan2(x[:, 1], x[:, 0])


def trajectory_stats(pkl):
    d = pickle.load(open(pkl, "rb"))
    p = np.asarray(d["root_pos"], float)[:, :2]
    q = np.asarray(d["root_rot"], float)
    fps = float(d["fps"])
    if len(p) < 3:
        return None
    yaw = _yaw_of(q)
    v = np.gradient(p, axis=0) * fps                       # m/s, world xy
    fwd = np.stack([np.cos(yaw), np.sin(yaw)], 1)
    lat = np.stack([-np.sin(yaw), np.cos(yaw)], 1)
    v_f = (v * fwd).sum(1)
    v_l = (v * lat).sum(1)
    moving = np.linalg.norm(v, axis=1) > 0.15             # ignore standing frames
    if moving.sum() < 3:
        share_f = share_b = share_l = 0.0
    else:
        tot = np.abs(v_f[moving]).sum() + np.abs(v_l[moving]).sum()
        share_f = float(np.clip(v_f[moving], 0, None).sum() / tot)
        share_b = float(np.clip(-v_f[moving], 0, None).sum() / tot)
        share_l = float(np.abs(v_l[moving]).sum() / tot)
    net_yaw = float(np.degrees(np.abs(np.unwrap(yaw)[-1] - np.unwrap(yaw)[0])))
    return {"disp_m": float(np.linalg.norm(p[-1] - p[0])),
            "path_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
            "fwd": share_f, "back": share_b, "lat": share_l,
            "net_yaw_deg": net_yaw, "moving_frac": float(moving.mean()),
            "peak_v": float(np.linalg.norm(v, axis=1).max())}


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
    pkls = {}
    for p in glob.glob(os.path.join(retargeted, "**", "*.pkl"), recursive=True):
        if "_rejected" in p:
            continue
        rel = os.path.relpath(p, retargeted)[:-4]
        ds, sub, clip = rel.split("/", 2)
        pkls[f"{ds}__{sub}__{clip[:-6] if clip.endswith('_poses') else clip}"] = p
    rows = defaultdict(list)
    for name, v in data.items():
        if v["loco"] in QA_CHECKS and name in pkls and not v["tags"]:
            s = trajectory_stats(pkls[name])
            if s:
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
    ap.add_argument("--out", default=os.path.join(CURATION, "locomotion_candidates.txt"),
                    help="candidate list path for --amass")
    a = ap.parse_args()

    if a.amass:
        cands = scan_amass(a.amass)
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
