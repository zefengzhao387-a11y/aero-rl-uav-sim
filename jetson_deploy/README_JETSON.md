# Jetson Orin Nano Super 8GB + PX4 Offboard Deployment Guide

## 1. Included Lightweight Models (~56-59 KB)
- `generalized_residual_actor_cpu.pt` / `.onnx` (22-D obs, 11,811 params, single-goal domain-randomized interception)
- `multi_goal_obs_actor_cpu.pt` / `.onnx` (30-D obs, 3-tower Bayesian intent + 3D building CBF avoidance)

## 2. Optional TensorRT FP16 Build on Jetson
```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=generalized_residual_actor.onnx \
  --saveEngine=generalized_residual_actor_fp16.plan \
  --fp16
```

## 3. ROS 2 + PX4 Offboard Velocity Setpoint Pipeline
1. Subscribe `/fmu/out/vehicle_local_position` and `/fmu/out/vehicle_attitude` (PX4 `px4_msgs`).
2. Fuse onboard stereo camera detections into `(est_pos, est_vel, est_sigma)`.
3. Run `ResidualRLOffboardController.equal_time_pip(...)` + `infer_residual(obs)` at `20-50 Hz`.
4. Convert `v_cmd_enu` via `enu_to_px4_ned` and publish to `/fmu/in/trajectory_setpoint`.
