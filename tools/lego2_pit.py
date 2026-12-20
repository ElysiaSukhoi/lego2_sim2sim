"""复现 MJLab v4/19999 的固定中央坑，用 rl_sar 原生程序求解，生成配对报告和回放。

场景使用 MJLab 地形生成器，复位状态来自已校验的评估报告。录像读取两侧实际
保存的状态，只做正运动学和渲染。本脚本从 MJLab 的 uv 环境启动。
"""

import argparse
import hashlib
import json
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from mjlab.tasks.velocity.config.lego2.blind_pit_metrics import pit_stages
from mjlab.tasks.velocity.config.lego2.blind_pit_reward_v4_env_cfg import (
  lego2_blind_pit_reward_v4_eval_cfg,
)
from mjlab.terrains.terrain_generator import TerrainGenerator

ARCHIVE_MEMBER = "v4_long_eval_AmcY5V/v4_long_19999"
TRACE = "trace_0.300000.jsonl"
CENTER = (-5.0, 0.0)
DT = 0.02
VX = 0.5
DEPTH = 0.3


def load_baseline(archive, model_path, checkpoint):
  """校验回传包、轨迹和 checkpoint/ONNX 对，并读入已有 MJLab 对照数据。"""
  expected_archive = archive.with_suffix(".gz.sha256").read_text().split()[0]
  received = checkpoint.parent
  expected = dict(
    (name, digest)
    for digest, name in (
      line.split() for line in (received / "SHA256SUMS").read_text().splitlines()
    )
  )
  for path, digest in (
    (archive, expected_archive),
    (model_path, expected[model_path.resolve().name]),
    (checkpoint, expected[checkpoint.name]),
  ):
    with path.open("rb") as stream:
      if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
        raise ValueError(f"SHA256 mismatch: {path}")
  with tarfile.open(archive) as tar:
    with tar.extractfile(f"{ARCHIVE_MEMBER}/report.json") as stream:
      report = json.load(stream)
    with tar.extractfile(f"{ARCHIVE_MEMBER}/{TRACE}") as stream:
      raw = stream.read()
  (measurement,) = report["heights"]
  if (
    hashlib.sha256(raw).hexdigest() != report["trace_sha256"][TRACE]
    or expected[checkpoint.name] != report["checkpoint_sha256"]
    or report["fixed_forward_speed_m_s"] != VX
    or measurement["height_m"] != DEPTH
  ):
    raise ValueError("Unexpected reference policy, trace or evaluation conditions")
  rows = [json.loads(line) for line in raw.splitlines()]
  return measurement["samples"], rows


def write_scene(flat, path, samples, rows):
  """继承已有部署 MJCF，用 MJLab 生成的实际盒体替换平地，并登记三份 reset。"""
  cfg = lego2_blind_pit_reward_v4_eval_cfg(DEPTH, VX)
  terrain_cfg = cfg.scene.terrain.terrain_generator
  terrain_spec = mujoco.MjSpec()
  generator = TerrainGenerator(terrain_cfg, device="cpu")
  generator.compile(terrain_spec)
  np.testing.assert_allclose(generator.terrain_origins[0, 0], (*CENTER, -DEPTH))

  scene = ET.parse(flat)
  root = scene.getroot()
  root.find("compiler").set("meshdir", str(flat.parent / "assets"))
  option = root.find("option")
  flag = option.find("flag")
  if flag is None or flag.get("nativeccd") != "enable":
    raise ValueError("Lego2 acceptance scene must explicitly enable nativeccd")
  option.set("tolerance", str(cfg.sim.mujoco.tolerance))
  option.set("ls_tolerance", str(cfg.sim.mujoco.ls_tolerance))
  world = root.find("worldbody")
  world.remove(world.find("./geom[@name='terrain']"))
  terrain = ET.fromstring(terrain_spec.to_xml()).find(
    "./worldbody/body[@name='terrain']"
  )
  # MuJoCo 3.2.7 需静态非 worldbody 质量非零，显式惯量不改变碰撞几何。
  terrain.insert(0, ET.Element("inertial", pos="0 0 0", mass="1", diaginertia="1 1 1"))
  for index, geom in enumerate(terrain.findall("geom")):
    geom.set("name", f"pit_ground_{index}")
  world.insert(0, terrain)
  keys = root.find("keyframe")
  root.find("size").set("nkey", str(1 + len(samples)))

  def fmt(values):
    return " ".join(map(str, values))

  robot = mujoco.MjModel.from_xml_path(str(flat))
  names = [robot.joint(idx).name for idx in range(1, robot.njnt)]
  for sample in samples:
    initial = sample["initial_state"]
    ref = next(row for row in rows if row["episode"] == sample["episode"])
    indices = [ref["joint_names"].index(name.removeprefix("robot/")) for name in names]
    joint_pos = np.asarray(initial["joint_pos"])[indices]
    joint_vel = np.asarray(initial["joint_vel"])[indices]
    root_vel = [*initial["root_lin_vel_w"], *initial["root_ang_vel_w"]]
    np.testing.assert_array_equal(root_vel, np.zeros(6))
    ET.SubElement(
      keys,
      "key",
      name=f"pit_{sample['reset_seed']}",
      qpos=fmt([*initial["root_pose_w"], *joint_pos]),
      qvel=fmt([*root_vel, *joint_vel]),
      ctrl=keys[0].get("ctrl"),
    )
  scene.write(path, encoding="utf-8")


def native_run(executable, scene, policy, model, sample, ref_rows, trace, version):
  """原生入口运行一整回合，再复用 MJLab 的轮缘与接触判据做统计。"""
  seed = sample["reset_seed"]
  with trace.open("w") as log:
    subprocess.run([executable, scene, policy, f"pit_{seed}"], stdout=log, check=True)
  lines = trace.read_text().splitlines()
  if f"mujoco={version} nativeccd=enable" not in lines:
    raise ValueError(f"Unexpected MuJoCo runtime or nativeccd flag: {trace}")
  frames = read_frames(lines)
  first = next(line for line in lines if line.startswith("initial_policy "))
  first = np.fromstring(first.removeprefix("initial_policy "), sep=" ")
  obs_err = float(
    np.max(np.abs(first[:144] - sample["initial_state"]["actor_observation"]))
  )
  action_err = float(np.max(np.abs(first[144:] - ref_rows[0]["raw_action"])))
  if obs_err > 1e-5 or action_err > 1e-4:
    raise ValueError(f"Different reset observation/action: {obs_err=}, {action_err=}")
  metrics, qpos = measure_pit(frames, model)
  metrics.update(first_observation_max_abs=obs_err, first_action_max_abs=action_err)
  return metrics, qpos


def read_frames(lines):
  """读取按控制步排列的原生轨迹，保留实际复位帧。"""
  frames = np.array(
    [np.fromstring(line[6:], sep=" ") for line in lines if line.startswith("frame ")]
  )
  if (
    len(frames) < 2
    or not np.isfinite(frames).all()
    or not np.array_equal(frames[:, 0], np.arange(len(frames)))
  ):
    raise ValueError("Incomplete or invalid frame sequence")
  return frames


def measure_pit(frames, model):
  """对已有轨迹应用与 MJLab 对齐的坑沿支撑及结束判据。"""
  qpos = frames[:, 1 : 1 + model.nq]
  qvel = frames[:, 1 + model.nq : 1 + model.nq + model.nv]
  native = frames[1:]
  wheel = native[:, 1 + model.nq + model.nv : -3].reshape(-1, 4, 11)
  as_tensor = torch.as_tensor
  normal = np.zeros((len(wheel), 4, 3))
  force = np.zeros_like(normal)
  normal[:, :, 2], force[:, :, 2] = wheel[:, :, -2], wheel[:, :, -1]
  gravity = np.empty((len(native), 3))
  speed_error = np.empty((len(native), 2))
  for index, (pose, vel) in enumerate(zip(qpos[1:], qvel[1:], strict=True)):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, pose[3:7])
    rotation = rotation.reshape(3, 3)
    gravity[index] = -rotation[2]
    speed_error[index] = [VX, 0] - (rotation.T @ vel[:3])[:2]
  # 轮接触量来自原生求解器。阶段判定直接调用训练侧函数。
  stages = pit_stages(
    as_tensor(wheel[:, :, :6:2]),
    as_tensor(wheel[:, :, 1:6:2]),
    as_tensor(np.tile(CENTER, (len(native), 1))),
    torch.zeros(len(native)),
    argparse.Namespace(
      found=as_tensor(force[:, :, 2] > 0),
      force=as_tensor(force),
      normal=as_tensor(normal),
      pos=as_tensor(wheel[:, :, 6:9]),
    ),
    as_tensor(qpos[1:, :3]),
    as_tensor(gravity),
    [0, 1],
    [2, 3],
  )
  stable = stages["stable_now"].numpy() & ~native[:, -2].astype(bool)
  hold = 0
  latched = []
  for on_rim in stable:
    hold = hold + 1 if on_rim else 0
    latched.append(hold >= round(0.5 / DT) or (latched[-1] if latched else False))
  metrics = dict(
    **{key + "_s": first_time(values) for key, values in stages.items()},
    stable_pass_s=first_time(latched),
    end_s=round(len(native) * DT, 2),
    end_reason="fell"
    if native[-1, -2]
    else "tile_boundary"
    if native[-1, -1]
    else "timeout",
    speed_rmse=float(np.sqrt(np.mean(np.sum(speed_error**2, axis=1)))),
    nonfoot_frames=int(native[:, -3].sum()),
    end_xy_relative_m=(qpos[-1, :2] - CENTER).tolist(),
  )
  if metrics["end_reason"] == "timeout" and len(native) != round(20 / DT):
    raise ValueError("Native run ended before the evaluation limit")
  return metrics, qpos


def first_time(values):
  indices = np.flatnonzero(values)
  return round(float(indices[0] + 1) * DT, 2) if len(indices) else None


def render_replay(model, path, native, reference, seed, version):
  """以实际保存的 qpos 渲染同一时钟下的两侧轨迹。"""
  width, height = 640, 400
  camera = mujoco.MjvCamera()
  camera.azimuth, camera.elevation, camera.distance = 90, -23, 2.75
  options = mujoco.MjvOption()
  options.geomgroup[3] = 0
  options.sitegroup[:] = 0
  data = mujoco.MjData(model)
  with (
    mujoco.Renderer(model, height, width) as renderer,
    subprocess.Popen(
      [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{2 * width}x{height}",
        "-framerate",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
      ],
      stdin=subprocess.PIPE,
    ) as encoder,
  ):
    for frame in range(0, max(len(native), len(reference)), 2):
      views = []
      for track in (reference, native):
        data.qpos[:] = track[min(frame, len(track) - 1)]
        mujoco.mj_forward(model, data)
        camera.lookat[:] = [data.qpos[0] + 0.24, data.qpos[1], 0.12]
        renderer.update_scene(data, camera=camera, scene_option=options)
        views.append(renderer.render().copy())
      image = Image.fromarray(np.concatenate(views, axis=1))
      draw = ImageDraw.Draw(image)
      draw.rectangle((0, 0, 2 * width, 34), fill="#14283b")
      draw.line((width, 0, width, height), fill="#dbeafe", width=2)
      for x, label, track in (
        (16, "MJLab reference", reference),
        (width + 16, f"rl_sar / MuJoCo {version}", native),
      ):
        elapsed = min(frame, len(track) - 1) * DT
        caption = f"{label}  |  Seed {seed}  |  {elapsed:.2f} s"
        if frame >= len(track) - 1:
          caption += "  |  End"
        draw.text((x, 8), caption, fill="white", font_size=18)
      encoder.stdin.write(image.tobytes())
    encoder.stdin.close()
    if encoder.wait():
      raise RuntimeError("FFmpeg could not encode the replay")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--replay-seed", type=int, choices=(7, 8, 9), default=7)
  parser.add_argument("--skip-video", action="store_true")
  runtime = parser.add_mutually_exclusive_group()
  runtime.add_argument(
    "--mj327", action="store_true", help="Use the 3.2.7 regression target."
  )
  runtime.add_argument("--mj311", action="store_true", help=argparse.SUPPRESS)
  args = parser.parse_args()
  version = "3.2.7" if args.mj327 else "3.11.0"
  executable_name = "lego2_sim2sim_mj327" if args.mj327 else "lego2_sim2sim"
  prefix = "pit30_v4_19999_nativeccd_" + ("mj327" if args.mj327 else "mj311")
  sim = Path(__file__).resolve().parents[1]
  checks = sim / "checks"
  archive = Path("docs/codex/remote_results/v4_long_ZBQH4m/v4_long_eval_AmcY5V.tar.gz")
  policy = sim / "models/lego2_v4_19999.onnx"
  checkpoint = policy.resolve().with_name("model_19999.pt")
  samples, rows = load_baseline(archive, policy, checkpoint)
  flat = sim / "rl_sar/src/rl_sar_zoo/lego2_description/mjcf/scene.xml"
  scene = checks / "pit30_v4_19999_nativeccd_scene.xml"
  write_scene(flat, scene, samples, rows)
  model = mujoco.MjModel.from_xml_path(str(scene))
  comparisons = []
  for sample in samples:
    seed = sample["reset_seed"]
    ref = [row for row in rows if row["episode"] == sample["episode"]]
    native, poses = native_run(
      sim / "build/bin" / executable_name,
      scene,
      policy,
      model,
      sample,
      ref,
      checks / f"{prefix}_seed{seed}.log",
      version,
    )
    reference = dict(
      **{
        field + "_s": first_time([row["stages"][field] for row in ref])
        for field in ("front_up", "rear_up", "complete", "stable_pass")
      },
      end_s=round(sample["steps"] * DT, 2),
      speed_rmse=sample["speed_rmse"],
      nonfoot_frames=sample["quality"]["nonfoot_frames"],
    )
    comparisons.append(dict(seed=seed, mjlab=reference, rl_sar=native))
    print(json.dumps(comparisons[-1]), flush=True)
    if seed == args.replay_seed:
      reference_qpos = [model.key(f"pit_{seed}").qpos.copy()]
      names = [model.joint(i).name.removeprefix("robot/") for i in range(1, model.njnt)]
      indices = [ref[0]["joint_names"].index(name) for name in names]
      reference_qpos.extend(
        [*row["root"], *np.asarray(row["joint_pos"])[indices]] for row in ref
      )
      replay = poses, reference_qpos, seed
  (checks / f"{prefix}_comparison.json").write_text(
    json.dumps(
      dict(
        mujoco=version,
        nativeccd=True,
        depth_m=DEPTH,
        vx_m_s=VX,
        step_s=DT,
        comparisons=comparisons,
      ),
      indent=2,
    )
    + "\n"
  )
  if not args.skip_video:
    render_replay(
      model, checks / f"{prefix}_seed{args.replay_seed}.mp4", *replay, version
    )


if __name__ == "__main__":
  main()
