"""The joint layout must follow the robot description, not a hardcoded list.

Upstream took the asimov model from 25 hinges to 23 by freezing the neck. The
old code carried the 25-DOF index list as a literal, which would silently
mis-slice every joint past the neck rather than fail.
"""
import mujoco
import pytest

from retargeting.utils.model import (ACTUATED_JOINTS, actuated_columns,
                                     check_dof_width, hinge_columns, n_hinges)


def _model(joint_names):
    """A free-floating chain with one hinge per named joint, in order."""
    body = "".join(
        f'<body name="l{i}" pos="0 0 -0.1">'
        f'<joint name="{n}_joint" type="hinge" axis="0 1 0"/>'
        f'<geom type="sphere" size="0.02"/>'
        for i, n in enumerate(joint_names))
    xml = ('<mujoco><worldbody><body name="pelvis_link">'
           '<freejoint/><geom type="sphere" size="0.05"/>'
           + body + "</body>" * len(joint_names) +
           "</body></worldbody></mujoco>")
    return mujoco.MjModel.from_xml_string(xml)


NECK = ["neck_yaw", "neck_pitch"]


def _with_neck():
    """The old 25-hinge layout: neck sits between waist and the right arm."""
    names = list(ACTUATED_JOINTS)
    return names[:13] + NECK + names[13:]


def test_columns_are_contiguous_on_the_neckless_model():
    m = _model(ACTUATED_JOINTS)
    assert n_hinges(m) == 23
    assert actuated_columns(m) == list(range(23))


def test_columns_skip_the_neck_on_the_older_model():
    m = _model(_with_neck())
    assert n_hinges(m) == 25
    # the same 23 joints, now with the neck's two columns skipped
    assert actuated_columns(m) == [0,1,2,3,4,5,6,7,8,9,10,11,12,
                                   15,16,17,18,19,20,21,22,23,24]


def test_columns_select_the_same_joints_across_both_layouts():
    a, b = _model(ACTUATED_JOINTS), _model(_with_neck())
    na = {v: k for k, v in hinge_columns(a).items()}
    nb = {v: k for k, v in hinge_columns(b).items()}
    assert [na[c] for c in actuated_columns(a)] == [nb[c] for c in actuated_columns(b)]
    assert [na[c] for c in actuated_columns(a)] == ACTUATED_JOINTS


def test_missing_joint_is_reported_not_silently_dropped():
    m = _model(ACTUATED_JOINTS[:-1])          # model lacks left_wrist_yaw
    with pytest.raises(SystemExit) as e:
        actuated_columns(m)
    assert "left_wrist_yaw" in str(e.value)


def test_width_mismatch_raises_instead_of_misaligning():
    m = _model(ACTUATED_JOINTS)               # 23 hinges
    assert check_dof_width(m, 23) == 23       # matching width is fine
    with pytest.raises(SystemExit) as e:
        check_dof_width(m, 25, "CMU__55__55_07")   # clip from the older model
    msg = str(e.value)
    assert "25" in msg and "23" in msg and "CMU__55__55_07" in msg
