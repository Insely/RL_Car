"""检查导入车体与源 URDF 的对应关系及实际接触，不训练或加载策略。

.venv/bin/python check_urdf_model.py --render
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from balance_bot import BalanceBotEnv
from balance_bot.terrain_drive import ROUTES, TerrainDriveEnv


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "balance_bot/assets/urdf_source/Balance_Chassis_Assembly_SW.urdf"


def tensor(inertia):
    x = {key: float(value) for key, value in inertia.attrib.items()}
    return np.array([[x["ixx"], x["ixy"], x["ixz"]], [x["ixy"], x["iyy"], x["iyz"]], [x["ixz"], x["iyz"], x["izz"]]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    source = ET.parse(SOURCE).getroot()
    config = json.loads(SOURCE.with_name("model_config.json").read_text())
    axle = np.array(config["axle_origin_in_urdf"])
    output = ROOT / "runs/urdf_model_review"
    output.mkdir(parents=True, exist_ok=True)
    env = BalanceBotEnv(render_mode="rgb_array" if args.render else None)
    report = {}
    try:
        env.reset(seed=123, options={"pitch": 0})
        assert (env.model.nq, env.model.nv, env.model.nu) == (9, 8, 2)
        for link_name, body_name in (("base", "chassis"), ("link2", "left_wheel"), ("link1", "right_wheel")):
            link = source.find(f"link[@name='{link_name}']")
            body = env.model.body(body_name)
            np.testing.assert_allclose(body.mass[0], float(link.find("inertial/mass").get("value")), atol=1e-12)
            shift = -axle if link_name == "base" else 0
            np.testing.assert_allclose(body.ipos, np.fromstring(link.find("inertial/origin").get("xyz"), sep=" ") + shift, atol=1e-12)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, body.iquat)
            rotation = rotation.reshape(3, 3)
            reconstructed = rotation @ np.diag(body.inertia) @ rotation.T
            np.testing.assert_allclose(reconstructed, tensor(link.find("inertial/inertia")), atol=1e-11, rtol=1e-8)
        expected_mass = sum(float(item.get("value")) for item in source.findall("link/inertial/mass"))
        np.testing.assert_allclose(mujoco.mj_getTotalmass(env.model), expected_mass, atol=1e-12)
        expected_com = np.zeros(3)
        for link in source.findall("link"):
            offset = np.zeros(3)
            if link.get("name") != "base":
                joint = next(j for j in source.findall("joint") if j.find("child").get("link") == link.get("name"))
                offset = np.fromstring(joint.find("origin").get("xyz"), sep=" ")
            expected_com += float(link.find("inertial/mass").get("value")) * (
                np.fromstring(link.find("inertial/origin").get("xyz"), sep=" ") + offset - axle)
        expected_com /= expected_mass
        np.testing.assert_allclose(env.data.subtree_com[env.chassis_id] - env.data.xpos[env.chassis_id], expected_com, atol=1e-12)
        for side in ("left", "right"):
            np.testing.assert_allclose(env.model.body(f"{side}_wheel").pos, config["wheels"][side]["joint_position"], atol=1e-12)
            np.testing.assert_array_equal(env.model.joint(f"{side}_axle").axis, [0, 1, 0])
        assert env.model.actuator_trnid[0, 0] == env.model.joint("left_axle").id
        assert env.model.actuator_trnid[1, 0] == env.model.joint("right_axle").id
        print("PASS: URDF masses, full inertia tensors, COM, left/right joints and action order")

        np.testing.assert_allclose(env.model.site("imu").pos, -axle, atol=1e-12)
        np.testing.assert_array_equal(env.model.site("imu").quat, [1, 0, 0, 0])
        velocity = env.data.qvel.copy()
        env.data.qvel[:] = [0.4, -0.2, 0.1, 1, 2, 3, 0, 0]
        mujoco.mj_forward(env.model, env.data)
        np.testing.assert_allclose(env.data.sensor("body_gyro").data, [1, 2, 3], atol=1e-12)
        np.testing.assert_allclose(env.data.sensor("body_velocity").data,
                                   np.array([0.4, -0.2, 0.1]) + np.cross([1, 2, 3], -axle), atol=1e-12)
        env.data.qvel[:] = velocity
        mujoco.mj_forward(env.model, env.data)
        print("PASS: IMU matches the URDF origin and forward/left/up axes; sensor velocity includes its position offset")

        # 初始状态没有轮胎与地面之外的干涉；落稳后的地面接触应都来自轮胎。
        assert env.data.ncon == 0
        for _ in range(20):
            mujoco.mj_step(env.model, env.data)
        mujoco.mj_forward(env.model, env.data)
        contact_names = [{env.model.geom(c.geom1).name, env.model.geom(c.geom2).name} for c in env.data.contact]
        assert {"floor", "left_tyre"} in contact_names and {"floor", "right_tyre"} in contact_names
        assert all(pair <= {"floor", "left_tyre", "right_tyre"} for pair in contact_names), contact_names
        print("PASS: both wheels contact the floor; chassis has no initial ground penetration")

        # 车架两层托板之间的实际空隙：小球不得再与整车凸包发生虚假碰撞。
        model_path = ROOT / "balance_bot/assets/balance_bot.xml"
        # 临时模型放在原资产目录的路径上下文中，避免改变 include 与 STL 的相对路径。
        spec = mujoco.MjSpec.from_file(str(model_path))
        point = np.array([0.05, 0, -0.03]) - axle + [0, 0, 0.0302]
        spec.worldbody.add_geom(name="gap_probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.002, 0, 0], pos=point)
        probe_model = spec.compile()
        probe_data = mujoco.MjData(probe_model)
        mujoco.mj_forward(probe_model, probe_data)
        probe_id = probe_model.geom("gap_probe").id
        assert not any(probe_id in (contact.geom1, contact.geom2) for contact in probe_data.contact)
        print("PASS: the open space between chassis decks remains free of collision geometry")

        report = {"source": str(SOURCE.relative_to(ROOT)), "nq": env.model.nq, "nv": env.model.nv, "nu": env.model.nu,
                  "total_mass_kg": expected_mass, "center_of_mass_from_axle_m": expected_com.tolist(),
                  "wheel_radius_m": config["wheels"]["left"]["radius"],
                  "wheel_width_m": config["wheels"]["left"]["width"],
                  "wheel_track_m": config["wheels"]["left"]["geometry_center"][1] - config["wheels"]["right"]["geometry_center"][1],
                  "imu_position_from_axle_m": (-axle).tolist(),
                  "checks": ["source_inertias", "source_mass_and_com", "joint_mapping", "imu_frame_and_velocity", "wheel_ground_contact", "chassis_gap"]}
        if args.render:
            from PIL import Image

            env.reset(seed=123, options={"pitch": 0})
            env._camera.lookat[:] = [0, 0, 0.085]
            env._camera.distance = 0.48
            Image.fromarray(env.render()).save(output / "vehicle.png")
    finally:
        env.close()
    terrain = TerrainDriveEnv(randomize_commands=False, render_mode="rgb_array" if args.render else None)
    try:
        for route in ROUTES:
            obs, info = terrain.reset(seed=123, options={"route": route, "pitch": 0})
            assert np.isfinite(obs).all() and not terrain._has_fallen(info)
            assert not info["body_contact"], (route, info)
        print("PASS: all terrain route spawns have valid height and no chassis penetration")
        report["checks"].append("terrain_route_spawns")
        if args.render:
            from PIL import Image

            terrain.reset(seed=123, options={"route": "uphill", "pitch": 0})
            Image.fromarray(terrain.render()).save(output / "terrain.png")
    finally:
        terrain.close()
    # 新 CAD 的前后重心偏置不能沿用旧模型“零俯仰即平衡”的辨识假设。
    # 这里只检查离线参考生成流程，不训练网络，也不调用已保存的策略。
    from balance_bot import ResponsiveDriveEnv
    from balance_bot.warm_start import identify_reference, reference_actions

    reference_env = ResponsiveDriveEnv(randomize_commands=False)
    try:
        reference = identify_reference(reference_env)
        np.testing.assert_allclose(reference["equilibrium_pitch"], -np.arctan2(expected_com[0], expected_com[2]), atol=1e-12)
        assert np.isfinite(reference["gain"]).all()
        observation, _ = reference_env.reset(seed=123, options={"pitch": 0, "command": (0, 0)})
        for _ in range(round(3 / reference_env.dt)):
            observation, _, ended, _, info = reference_env.step(reference_actions(observation, reference)[0])
            assert not ended and info["tilt"] < 0.02, info
        report["equilibrium_pitch_rad"] = reference["equilibrium_pitch"]
        report["checks"].append("reference_identification_and_three_second_hold")
        print("PASS: reference identification accounts for CAD COM offset; offline feedback holds for 3 seconds")
    finally:
        reference_env.close()
    (output / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report: {output / 'checks.json'}")


if __name__ == "__main__":
    main()
