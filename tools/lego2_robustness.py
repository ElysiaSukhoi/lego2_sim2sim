"""用现有 Lego2 3.11.0 C++ 入口做单因素抗扰，保存原始帧和结构化对照。

摩擦只改轮子接触的滑动项。延迟以 20 ms 策略步计，分别施加到本体观测
（含航向反馈）或已推理动作的执行端。坑继续使用历史 seed 7/8/9 的真实复位。
从 MJLab 根目录用 uv run 启动，结果写入 Lego2 的 checks。
"""

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from lego2_pit import CENTER, DT, VX, load_baseline, measure_pit, read_frames

SLIP_M_S = 0.2
FLAT_REQUIRED_M = 2.0
NOMINAL_MU = 0.4
LAST_WINDOW_STEPS = round(1.0 / DT)


@dataclass(frozen=True)
class Condition:
  name: str
  friction: float = NOMINAL_MU
  observation_steps: int = 0
  action_steps: int = 0

  def arguments(self) -> list[str]:
    return [
      "--stress",
      str(self.friction),
      str(self.observation_steps),
      str(self.action_steps),
    ]


def run_case(executable, scene, policy, model, trace, condition, seed=None):
  """运行原生闭环。坑使用原支撑判据，平地记录 5 秒前进表现。"""
  command = [executable, scene, policy]
  if seed is not None:
    command.append(f"pit_{seed}")
  process = subprocess.run(
    [*command, *condition.arguments()], text=True, capture_output=True, check=True
  )
  lines = process.stdout.splitlines()
  if "mujoco=3.11.0 nativeccd=enable" not in lines:
    raise ValueError("Stress screening requires MuJoCo 3.11.0 with nativeccd")
  signature = next(line for line in lines if line.startswith("stress "))
  if list(map(float, signature.split()[1:])) != [
    condition.friction,
    condition.observation_steps,
    condition.action_steps,
  ]:
    raise ValueError("Stress settings did not reach the simulator")
  with gzip.open(trace, "wt") as stream:
    stream.write(process.stdout)
  frames = read_frames(lines)
  slips = np.array(
    [np.fromstring(line[5:], sep=" ") for line in lines if line.startswith("slip ")]
  )
  np.testing.assert_array_equal(slips[:, 0], frames[:, 0])
  if not np.isfinite(slips).all():
    raise ValueError(f"Non-finite slip telemetry in {trace}")
  slip_speed = slips[1:, 1:]
  supported = slip_speed >= 0
  slipping = slip_speed > SLIP_M_S
  if not supported.any():
    raise ValueError(f"No valid wheel support samples in {trace}")
  metrics = dict(
    scene="pit30" if seed is not None else "flat",
    seed=seed,
    trace=trace.name,
    slip_pct=100.0 * float(slipping.sum() / supported.sum()),
    supported_wheel_samples=int(supported.sum()),
    slip_any_s=round(float(slipping.any(axis=1).sum()) * DT, 2),
    slip_p95_m_s=float(np.percentile(slip_speed[supported], 95)),
    forward_m=float(frames[-1, 1] - frames[0, 1]),
    lateral_m=float(frames[-1, 2] - frames[0, 2]),
    nonfoot_frames=int(frames[1:, -3].sum()),
    fell=bool(frames[1:, -2].any()),
    end_s=round(float(frames[-1, 0]) * DT, 2),
  )
  if seed is None:
    speed_error = []
    for frame in frames[1:]:
      rotation = np.empty(9)
      mujoco.mju_quat2Mat(rotation, frame[4:8])
      root_vel = frame[1 + model.nq : 1 + model.nq + 3]
      speed_error.append([VX, 0] - (rotation.reshape(3, 3).T @ root_vel)[:2])
    metrics["speed_rmse"] = float(
      np.sqrt(np.mean(np.sum(np.square(speed_error), axis=1)))
    )
    metrics["passed"] = (
      metrics["end_s"] == 5.0
      and not metrics["fell"]
      and metrics["forward_m"] >= FLAT_REQUIRED_M
    )
    metrics["edge_stall"] = False
  else:
    pit, _ = measure_pit(frames, model)
    wheels = frames[-LAST_WINDOW_STEPS:, 1 + model.nq + model.nv : -3].reshape(
      -1, 4, 11
    )
    leading_x = wheels[:, :, 0] + wheels[:, :, 1] - CENTER[0]
    near_edge = (np.abs(leading_x - 1.5) <= 0.20).any(axis=1)
    metrics.update(pit)
    metrics["passed"] = pit["stable_pass_s"] is not None and not metrics["fell"]
    metrics["edge_stall"] = bool(
      pit["end_reason"] == "timeout"
      and not metrics["passed"]
      and near_edge.mean() >= 0.5
      and np.ptp(frames[-LAST_WINDOW_STEPS:, 1]) < 0.05
    )
  return metrics, frames


def assert_baseline(frames, seed, checks):
  """零扰动抗扰入口必须与既有 CMake 验收状态序列一致。"""
  if seed is None:
    lines = (checks / "lego2-flat-nativeccd-mj311.log").read_text().splitlines()
    expected = [
      np.fromstring(line[6:], sep=" ")[:-3]
      for line in lines
      if line.startswith("state ")
    ]
    width = len(expected[0])
    np.testing.assert_allclose(
      frames[: len(expected), :width], expected, atol=1e-9, rtol=0
    )
    end_x = next(line for line in lines if line.startswith("episode=0"))
    np.testing.assert_allclose(
      frames[-1, 1], float(end_x.split(" x=")[1].split()[0]), atol=1e-9
    )
  else:
    path = checks / f"pit30_v4_19999_nativeccd_mj311_seed{seed}.log"
    np.testing.assert_allclose(
      frames, read_frames(path.read_text().splitlines()), atol=1e-9, rtol=0
    )


def summarize(cases):
  """总体按独立初态计数，打滑比例按有效承重轮采样加权。"""
  supports = sum(row["supported_wheel_samples"] for row in cases)
  return dict(
    passed=sum(row["passed"] for row in cases),
    trials=len(cases),
    edge_stall=sum(row["edge_stall"] for row in cases),
    falls=sum(row["fell"] for row in cases),
    slip_pct=sum(row["slip_pct"] * row["supported_wheel_samples"] for row in cases)
    / supports,
    speed_rmse_m_s=float(np.mean([row["speed_rmse"] for row in cases])),
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prefix", default="robustness_v4_19999_mj311")
  parser.add_argument("--cases", nargs="+", help="Run only the named conditions.")
  args = parser.parse_args()
  if not args.prefix or Path(args.prefix).name != args.prefix:
    raise ValueError("Prefix must be a filename stem")
  torch.set_num_threads(1)
  sim = Path(__file__).resolve().parents[1]
  checks = sim / "checks"
  policy = sim / "models/lego2_v4_19999.onnx"
  executable = sim / "build/bin/lego2_sim2sim"
  archive = Path("docs/codex/remote_results/v4_long_ZBQH4m/v4_long_eval_AmcY5V.tar.gz")
  samples, _ = load_baseline(
    archive, policy, policy.resolve().with_name("model_19999.pt")
  )
  seeds = [sample["reset_seed"] for sample in samples]
  flat = sim / "rl_sar/src/rl_sar_zoo/lego2_description/mjcf/scene.xml"
  pit = checks / "pit30_v4_19999_nativeccd_scene.xml"
  flat_model = mujoco.MjModel.from_xml_path(str(flat))
  pit_model = mujoco.MjModel.from_xml_path(str(pit))
  cases = [
    Condition("nominal"),
    *(
      Condition(f"mu{round(mu * 100):02d}", friction=mu)
      for mu in (0.15, 0.18, 0.20, 0.25, 0.30, 0.50, 0.65)
    ),
    *(Condition(f"obs{step * 20:02d}", observation_steps=step) for step in range(1, 5)),
    *(Condition(f"act{step * 20:02d}", action_steps=step) for step in range(1, 5)),
  ]
  if args.cases:
    unknown = set(args.cases) - {condition.name for condition in cases}
    if unknown:
      parser.error(f"Unknown conditions: {', '.join(sorted(unknown))}")
    cases = [condition for condition in cases if condition.name in args.cases]
  report = []
  for condition in cases:
    prefix = f"{args.prefix}_{condition.name}"
    single, frames = run_case(
      executable, flat, policy, flat_model, checks / f"{prefix}_flat.log.gz", condition
    )
    if condition.name == "nominal":
      assert_baseline(frames, None, checks)
    pit_runs = []
    for seed in seeds:
      trial, frames = run_case(
        executable,
        pit,
        policy,
        pit_model,
        checks / f"{prefix}_pit{seed}.log.gz",
        condition,
        seed,
      )
      if condition.name == "nominal":
        assert_baseline(frames, seed, checks)
      pit_runs.append(trial)
    row = dict(
      condition=condition.name,
      wheel_mu=condition.friction,
      observation_delay_ms=round(condition.observation_steps * DT * 1000),
      action_delay_ms=round(condition.action_steps * DT * 1000),
      flat=summarize([single]),
      pit=summarize(pit_runs),
      runs=[single, *pit_runs],
    )
    report.append(row)
    print(
      f"{condition.name:<8} flat={row['flat']['passed']}/1 "
      f"pit={row['pit']['passed']}/{len(seeds)} stall={row['pit']['edge_stall']} "
      f"slip={row['flat']['slip_pct']:.1f}%/{row['pit']['slip_pct']:.1f}%",
      flush=True,
    )
  metadata = dict(
    mujoco="3.11.0",
    nativeccd=True,
    onnx_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
    wheel_slip_threshold_m_s=SLIP_M_S,
    flat_min_forward_m=FLAT_REQUIRED_M,
    physics_step_s=0.005,
    policy_step_s=DT,
    vx_m_s=VX,
    pit_depth_m=0.3,
    pit_reset_seeds=seeds,
    conditions=report,
  )
  (checks / f"{args.prefix}.json").write_text(json.dumps(metadata, indent=2) + "\n")
  with (checks / f"{args.prefix}.csv").open("w", newline="") as stream:
    rows = [
      {
        **{key: val for key, val in item.items() if key not in ("flat", "pit", "runs")},
        **{
          f"{scene}_{key}": val
          for scene in ("flat", "pit")
          for key, val in item[scene].items()
        },
      }
      for item in report
    ]
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
