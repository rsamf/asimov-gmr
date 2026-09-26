"""Joint layout derived from the robot description, not hardcoded.

The asimov description has changed shape before — upstream froze the two neck
joints, taking the model from 25 hinges to 23 — so anything that indexes
`dof_pos` must read the layout from the model rather than assume a width. A
hardcoded index list does not fail loudly when the model changes; it silently
shifts every joint after the edit.
"""
import mujoco

#: Actuated joints in training order (right arm before left), the 23 the
#: training format carries. Deliberately excludes the neck: it is unactuated in
#: training, and upstream has since frozen it out of the model entirely.
ACTUATED_JOINTS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
    "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
    "right_elbow", "right_wrist_yaw",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
    "left_elbow", "left_wrist_yaw",
]


def load(model_or_path):
    if isinstance(model_or_path, mujoco.MjModel):
        return model_or_path
    return mujoco.MjModel.from_xml_path(str(model_or_path))


def hinge_columns(model_or_path):
    """{joint name without the `_joint` suffix: its column in dof_pos}.

    dof_pos is `qpos[7:]`, i.e. everything after the floating base.
    """
    m = load(model_or_path)
    out = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if nm:
                out[nm.replace("_joint", "")] = int(m.jnt_qposadr[j] - 7)
    return out


def n_hinges(model_or_path):
    """Width of dof_pos for this model."""
    return len(hinge_columns(model_or_path))


def actuated_columns(model_or_path, names=None):
    """Columns of the actuated joints, in training order.

    Returns [0..22] on the current 23-hinge model and [0..12, 15..24] on the
    older 25-hinge one — same joints either way, which is the point.
    """
    names = list(ACTUATED_JOINTS if names is None else names)
    cols = hinge_columns(model_or_path)
    missing = [n for n in names if n not in cols]
    if missing:
        raise SystemExit(
            f"robot description is missing expected joints: {missing}\n"
            f"  model has: {sorted(cols)}")
    return [cols[n] for n in names]


def check_dof_width(model_or_path, width, source=""):
    """Fail loudly when saved clips do not match the model's joint count.

    Clips retargeted against a different model version have a different dof_pos
    width. Slicing them anyway would misalign every joint past the difference
    without raising, so this is checked wherever saved clips meet the model.
    """
    expected = n_hinges(model_or_path)
    if width != expected:
        where = f" ({source})" if source else ""
        raise SystemExit(
            f"joint-count mismatch{where}: clip has {width} joints, the robot "
            f"description has {expected}.\n"
            f"  These clips were retargeted against a different version of the "
            f"asimov description.\n"
            f"  Re-retarget them, or point ASIMOV_ROBOT_DIR/ASIMOV_ROBOT_XML at "
            f"the version they were built with.")
    return expected
