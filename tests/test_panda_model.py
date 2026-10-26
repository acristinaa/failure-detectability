import mujoco
import numpy as np

from sim.assets import PANDA_SCENE_XML

ARM_JOINTS = 7
ACTUATORS = 8  # 7 arm joints + 1 gripper


def load_at_home() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(str(PANDA_SCENE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    return model, data


def test_panda_model_has_arm_and_gripper_actuators() -> None:
    model, _ = load_at_home()
    assert model.nu == ACTUATORS


def test_panda_holds_home_pose_for_two_seconds() -> None:
    model, data = load_at_home()
    home = data.qpos[:ARM_JOINTS].copy()
    for _ in range(int(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))
    np.testing.assert_allclose(data.qpos[:ARM_JOINTS], home, atol=0.01)
