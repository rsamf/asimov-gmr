"""Pose gates: kinematic checks that drop clips whose BODY POSE is wrong for
a locomotion controller even though the clip name says "walk".

The name rules in rules.py cannot see a T-pose calibration bookend, a hand
raised to the ear, or a fighting stance held through a side step. This pass
runs forward kinematics over every retargeted pkl and reduces each clip to a
few pose numbers; a clip that trips any gate is excluded from the locomotion
subset with the reason "pose: <gates>" (classify_locomotion.py) and the
numbers are shown in the clip explorer so the verdict can be checked.

  uv run locomotion/pose_gates.py <corpus>/retargeted [--workers N] [--regate]

Output: <retargeted>/clip_pose.json  {clip_name: {<features>, gates: [...]}}.
Resumable — clips already in the cache are skipped; --regate re-applies the
GATES table to cached features without touching the pkls (use it after
changing a threshold).

Thresholds were set from the 1,120-clip locomotion selection of 2026-10-22
(percentiles quoted in GATES are over those clips); every gate was checked
on rendered frames of the clips it flags and of the nearest clips it spares.
"""
import argparse
import glob
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""   # fork-safe; this is CPU work
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from retargeting.utils.clip_names import amass_clip_name  # noqa: E402
from retargeting.utils.model import check_dof_width  # noqa: E402

GATES_VERSION = "2026-10-22.1"

# Features are in metres / degrees / fractions of frames, all expressed so
# that "bigger = worse" except hand_head_m. Heading frame = pelvis x-axis
# projected on the ground, so "lateral" and "forward" follow the robot.
FEATURES = {
    "wrist_up_m": "highest wrist above its shoulder joint (m); walking swings stay ~0.27 below",
    "arm_raised_frac": "share of frames with a wrist within 0.10 m of shoulder height or above",
    "tpose_frames": "frames with BOTH wrists >= 0.40 m lateral and within 0.18 m of shoulder height",
    "elbow_bent_frac": "share of frames with an elbow flexed > 60 deg",
    "hand_head_m": "closest wrist-to-head distance (m)",
    "foot_lift_m": "largest ankle rise above its own clip minimum (m)",
    "tilt_deg": "largest pelvis tilt from upright (deg)",
    "pelvis_dip_m": "pelvis height, clip median minus clip minimum (m)",
    "wrist_lat_m": "largest wrist lateral offset from the pelvis (m)",
    "wrist_fwd_m": "largest wrist forward reach from the pelvis (m)",
}

# (gate, feature, op, threshold, provenance)
GATES = [
    ("tpose", "tpose_frames", ">=", 3,
     "p90 = 0 frames on the selection; >= 3 frames (0.1 s) flags every Eyes_Japan, "
     "TotalCapture and Transitions_mocap/mazen clip (calibration T-pose at the "
     "start and/or end), the three HumanEva Static clips (T-pose throughout) "
     "and KIT/3 walk_6m_straight_line06"),
    ("hands_up", "wrist_up_m", ">", 0.0,
     "a wrist above the shoulder joint; p99 = 0.05 m. Waving (Eyes_Japan "
     "audience), turn-and-look gestures, fists-up martial-arts stance"),
    ("arms_out", "arm_raised_frac", ">", 0.05,
     "p90 = 0, p99 = 0.77; > 5 %% of frames with an arm at shoulder height: "
     "pointing, fists held at chest (ACCAD MartialArts E1/E2/E9/E10), one arm "
     "swung out horizontally during a turn (KIT/3 turn_right10)"),
    ("arms_bent", "elbow_bent_frac", ">", 0.3,
     "p99 = 0.01; a guard held through the clip (ACCAD E1 = 0.95)"),
    ("hand_head", "hand_head_m", "<", 0.25,
     "p1 = 0.35 m; hand to ear / face (Eyes_Japan audience, 'call')"),
    ("high_step", "foot_lift_m", ">", 0.30,
     "p99 = 0.24 m; knee-to-chest step (NTroje rub025 circle_walk 0.54, "
     "KIT/317 turn_right03 0.34)"),
    ("lean", "tilt_deg", ">", 25.0,
     "p99 = 20 deg; a 24 deg KIT walking-turn lean looks fine on render"),
    ("crouch", "pelvis_dip_m", ">", 0.08,
     "p99 = 0.06 m; the robot stands with the pelvis at 0.63 m, so an 8 cm "
     "dip is a squat, not a stride"),
]

_OPS = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b}

_G = {}   # per-worker singletons


def gates_for(feat):
    """Names of the gates a feature dict trips (pure)."""
    out = []
    for gate, key, op, thr, _ in GATES:
        v = feat.get(key)
        if v is not None and _OPS[op](v, thr):
            out.append(gate)
    return out


def gate_text():
    return [f"{g}: {k} {op} {thr:g}" for g, k, op, thr, _ in GATES]


def _init_worker():
    import mujoco
    import retargeting as g
    m = mujoco.MjModel.from_xml_path(str(g.ROBOT_XML_DICT["asimov"]))
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    jq = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] - 7
    _G.update(
        m=m, d=mujoco.MjData(m), mujoco=mujoco,
        B={"pel": bid("pelvis_link"), "head": bid("neck_pitch_link"),
           "lsh": bid("left_shoulder_pitch_link"), "rsh": bid("right_shoulder_pitch_link"),
           "lwr": bid("left_wrist_yaw_link"), "rwr": bid("right_wrist_yaw_link"),
           "lft": bid("left_ankle_roll_link"), "rft": bid("right_ankle_roll_link")},
        elbows=[jq("left_elbow_joint"), jq("right_elbow_joint")])


def pose_features(root_pos, root_rot_xyzw, dof_pos):
    """Feature dict for one clip from its pkl arrays (FK per frame)."""
    if not _G:
        _init_worker()
    m, d, mujoco, B = _G["m"], _G["d"], _G["mujoco"], _G["B"]
    rp = np.asarray(root_pos, float); rr = np.asarray(root_rot_xyzw, float)
    dp = np.asarray(dof_pos, float)
    n = len(rp)
    X = np.zeros((n, m.nbody, 3)); zz = np.zeros(n); fx = np.zeros((n, 3))
    for i in range(n):
        d.qpos[:3] = rp[i]; d.qpos[3] = rr[i][3]; d.qpos[4:7] = rr[i][:3]; d.qpos[7:] = dp[i]
        mujoco.mj_kinematics(m, d)
        X[i] = d.xpos
        R = d.xmat[B["pel"]].reshape(3, 3)
        zz[i] = R[2, 2]; fx[i] = R[:, 0]
    pel, head = X[:, B["pel"]], X[:, B["head"]]
    fx[:, 2] = 0
    fx /= np.linalg.norm(fx, axis=1, keepdims=True) + 1e-9
    fy = np.stack([-fx[:, 1], fx[:, 0], np.zeros(n)], 1)

    def heading(b):            # body position in the heading frame, pelvis-relative
        v = X[:, B[b]] - pel
        return np.stack([(v * fx).sum(1), (v * fy).sum(1), v[:, 2]], 1)

    lw, rw, lsh, rsh = heading("lwr"), heading("rwr"), heading("lsh"), heading("rsh")
    wrist_up = np.maximum(lw[:, 2] - lsh[:, 2], rw[:, 2] - rsh[:, 2])
    tpose = ((np.abs(lw[:, 1]) > 0.40) & (np.abs(rw[:, 1]) > 0.40)
             & (np.abs(lw[:, 2] - lsh[:, 2]) < 0.18) & (np.abs(rw[:, 2] - rsh[:, 2]) < 0.18))
    elbow = np.degrees(np.abs(dp[:, _G["elbows"]])).max(1)
    hand_head = np.minimum(np.linalg.norm(X[:, B["lwr"]] - head, axis=1),
                           np.linalg.norm(X[:, B["rwr"]] - head, axis=1))
    foot_lift = max(np.ptp(X[:, B["lft"], 2]), np.ptp(X[:, B["rft"], 2]))
    return {
        "wrist_up_m": round(float(wrist_up.max()), 3),
        "arm_raised_frac": round(float((wrist_up > -0.10).mean()), 3),
        "tpose_frames": int(tpose.sum()),
        "elbow_bent_frac": round(float((elbow > 60).mean()), 3),
        "hand_head_m": round(float(hand_head.min()), 3),
        "foot_lift_m": round(float(foot_lift), 3),
        "tilt_deg": round(float(np.degrees(np.arccos(np.clip(zz, -1, 1))).max()), 1),
        "pelvis_dip_m": round(float(np.median(pel[:, 2]) - pel[:, 2].min()), 3),
        "wrist_lat_m": round(float(np.maximum(np.abs(lw[:, 1]), np.abs(rw[:, 1])).max()), 3),
        "wrist_fwd_m": round(float(np.maximum(lw[:, 0], rw[:, 0]).max()), 3),
    }


def _clip_name(pkl, retargeted):
    rel = os.path.relpath(pkl, retargeted)
    if rel.startswith("_rejected_glitch/"):
        rel = rel[len("_rejected_glitch/"):]
    return amass_clip_name(rel[:-4])[0]


def compute_one(args):
    pkl, retargeted = args
    import pickle
    name = _clip_name(pkl, retargeted)
    try:
        D = pickle.load(open(pkl, "rb"))
        if not _G:
            _init_worker()
        check_dof_width(_G["m"], D["dof_pos"].shape[1], name)
        f = pose_features(D["root_pos"], D["root_rot"], D["dof_pos"])
        f["gates"] = gates_for(f)
        return name, f
    except Exception as e:   # one bad pkl must not kill the batch
        return name, {"error": f"{type(e).__name__}: {e}", "gates": []}


def corpus_pkls(retargeted):
    return sorted(p for p in glob.glob(os.path.join(retargeted, "**", "*.pkl"), recursive=True)
                  if "_rejected" not in os.path.relpath(p, retargeted))


def run(retargeted, workers, regate=False):
    cache_path = os.path.join(retargeted, "clip_pose.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    if regate:
        for f in cache.values():
            f["gates"] = gates_for(f)
    todo = [(p, retargeted) for p in corpus_pkls(retargeted)
            if _clip_name(p, retargeted) not in cache]
    print(f"{len(cache)} cached, {len(todo)} to compute", flush=True)
    if todo:
        with mp.Pool(workers, initializer=_init_worker) as pool:
            for k, (name, f) in enumerate(pool.imap_unordered(compute_one, todo, chunksize=4), 1):
                cache[name] = f
                if k % 500 == 0 or k == len(todo):
                    print(f"  {k}/{len(todo)}", flush=True)
                    json.dump(cache, open(cache_path, "w"))
    for f in cache.values():
        f["gates_version"] = GATES_VERSION
    json.dump(cache, open(cache_path, "w"))
    return cache_path, cache


def summarize(cache):
    from collections import Counter
    c = Counter(g for f in cache.values() for g in f.get("gates", []))
    n_bad = sum(1 for f in cache.values() if f.get("gates"))
    print(f"{n_bad} of {len(cache)} clips trip a gate; "
          f"{sum(1 for f in cache.values() if 'error' in f)} errors")
    for gate, key, op, thr, _ in GATES:
        print(f"  {gate:10} {key} {op} {thr:<6g} {c.get(gate, 0):5d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("retargeted", help="<corpus>/retargeted (the pkl tree)")
    ap.add_argument("--workers", type=int, default=max(1, min(16, mp.cpu_count() - 2)))
    ap.add_argument("--regate", action="store_true",
                    help="re-apply GATES to the cached features; compute nothing")
    a = ap.parse_args()
    path, cache = run(a.retargeted, a.workers, a.regate)
    summarize(cache)
    print(f"DONE -> {path}  (gates {GATES_VERSION})")


if __name__ == "__main__":
    main()
