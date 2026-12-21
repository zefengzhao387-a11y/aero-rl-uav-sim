# AERO-RL · 3D UAV Interception Simulation & Lightweight Residual RL

轻量级残差强化学习（`56–59 KB` MLP）驱动的三维无人机轨迹预测与目标前拦截仿真平台，包含 **WebGL 3D 海湾试验场交互可视化**、**6-DOF 域随机化与抗风/抗噪鲁棒性压测**、以及 **Jetson Orin Nano + PX4 Offboard 真机部署包**。

- **在线交互演示（Vercel）**：https://aero-rl-uav-sim-zefengzhao387-a11ys-projects.vercel.app

## 核心亮点

- **极致轻量残差策略（`56~59 KB`）**：在等时间几何拦截点（Equal-Time PIP）基线上叠加残差 RL 控制，面向 `NVIDIA Jetson Orin Nano` 等中低端机载算力设计。
- **视场保持与绕障协同**：在固定前置窄视场双目相机约束下，同时兼顾多目标塔佯攻意图推断（Bayesian Intent Inference）、3D 建筑障碍规避与高速拦截。
- **高鲁棒性验证**（128 episodes / 测试点）：
  - `6.0 m/s` 强阵风拦截率：**ResidualRL `96.9%`** vs PIP `53.1%` vs APN `36.7%`
  - `2.5×` 双目观测噪声下视场保持率：**ResidualRL `93.9%`** vs PIP `19.7%` vs APN `21.1%`
- **模块化 WebGL 3D 交互引擎（`static/`）**：PBR 材质与天空盒光照、高精细多旋翼与海湾试验场建模、实时机载 FPV 画中画 + HUD、同屏分屏 PK、风噪压测图表与 60fps 录屏。

## 项目结构

```text
uav-3d-interception-sim/
├── interactive_sim_dashboard.py   # 本机实时交互 3D 仿真服务器 (http://127.0.0.1:8765)
├── launch_dashboard.py            # 一键启动脚本
├── build_frontend.py              # 将 static/ 与回放包打包为单文件静态发布页
├── static/                        # 模块化 WebGL 3D 前端源码与 PBR/天空盒资源
├── vercel_deploy/                 # Vercel 静态发布目录（含单文件构建产物与 INT8 推理引擎）
├── public_static_site/            # 离线可双击打开的便携静态包
├── env_domain_rand.py             # 6-DOF 域随机化无人机拦截环境
├── train_multi_goal_obs.py        # 三目标塔佯攻 + 3D 障碍环境与残差 RL 训练
├── real_dataset_tcn_predictor.py  # 真实轨迹数据集预测基线与对比
├── build_deploy_and_robustness.py # 128 轮抗风/抗噪压测与部署模型导出
├── jetson_deploy/                 # Jetson Orin Nano + PX4 Offboard 真机部署节点与文档
└── results/                       # 训练权重 (.pt)、压测数据与对比图表/视频
```

## 快速开始

### 1. 启动本机实时 3D 交互仿真台

```bash
python interactive_sim_dashboard.py
# 浏览器打开 http://127.0.0.1:8765
```

### 2. 重新打包静态发布页

修改 `static/` 下的前端代码或建模后，运行：

```bash
python build_frontend.py
```

该脚本会自动重新生成 `vercel_deploy/index.html` 与 `public_static_site/index.html`。

### 3. Jetson + PX4 部署参考

详见 [jetson_deploy/README_JETSON.md](jetson_deploy/README_JETSON.md)。
