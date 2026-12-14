# Piper Real Robot Model Workflows

这个仓库集中保存松灵 Piper 双臂机器人运行不同模型 checkpoint 的真机部署流程。
各套部署流程都在 `models/` 下，分别维护服务端、客户端、测试和说明。
公共 ROS 和网络资料放在根目录的 `docs/` 和 `reference/`。

> **当前使用关节控制（joint control）。** OpenPI pi0.5、WAM / UVA-DiT、FastWAM 和 LAW
> 均读取 Piper 双臂关节状态，并在真机执行时发布关节目标。启动 Piper 时使用 `mode:=1`，
> 不要把这些客户端接到 `mode:=0` 或 EEF / Cartesian 控制链路。

## 模型与目录

```text
.
├── README.md
├── docs/                         公共 ROS、网络和机器人初始化说明
├── models/
│   ├── openpi_pi05/
│   │   ├── README.md             pi0.5 完整部署说明
│   │   ├── server/               OpenPI checkpoint server
│   │   └── client/               Piper ROS client、协议、录像和测试
│   ├── uva_dit/
│   │   ├── README.md             WAM/UVA-DiT 完整部署说明
│   │   ├── server/               Puzzle checkpoint server、启动器和测试
│   │   ├── client/               Piper ROS client、录制/replay 和测试
│   │   └── requirements-piper.txt
│   ├── fastwam/
│   │   ├── README.md             FastWAM Puzzle/crimp 完整部署说明
│   │   ├── server/               protected/raw server、配置和测试
│   │   └── client/               Piper ROS client、复位、录像和测试
│   └── LAW/
│       ├── README.md             LAW 模型与任务部署索引
│       ├── scripts/              推理服务、机器人客户端、动作后处理与回放
│       ├── configs/              拼图、多米诺骨牌等任务配置
│       ├── models/               LingBot-VA 与 FastWAM 独立实现
│       ├── vendor/               速度自适应、时序平滑与视觉语言模型组件
│       ├── docs/                 CogWAM 部署与轨迹回放说明
│       └── tests/                客户端、服务端与协议测试
└── reference/                    公共底层 WebSocket、ROS/CAN 参考代码
```

| 模型 | Server | Client | 详细说明 |
| --- | --- | --- | --- |
| OpenPI pi0.5 | `models/openpi_pi05/server/` | `models/openpi_pi05/client/` | [`models/openpi_pi05/README.md`](models/openpi_pi05/README.md) |
| WAM / UVA-DiT | `models/uva_dit/server/` | `models/uva_dit/client/` | [`models/uva_dit/README.md`](models/uva_dit/README.md) |
| FastWAM Puzzle/crimp | `models/fastwam/server/` | `models/fastwam/client/` | [`models/fastwam/README.md`](models/fastwam/README.md) |
| [LAW](models/LAW/) | [推理启动脚本](models/LAW/scripts/) | [Piper 客户端](models/LAW/scripts/websocket_policy_client.py) | [`models/LAW/README.md`](models/LAW/README.md) |

模型权重、训练代码、HDF5 轨迹和视频不进入 Git。不要混用不同模型目录中的
server 与 client。

## 公共三端拓扑

不同模型使用相同的三端角色，但监听地址和 SSH 端口由各模型的实际命令决定：

```text
机器人端 client
  ws://<local-computer-ip>:<forwarded-port>
            |
            v
本地电脑 SSH tunnel
  <local-bind> -> server 127.0.0.1:<model-port>
            |
            v
开发服务器 model server
```

pi0.5 当前使用 SSH `3763` 和 `10.13.10.63:18001`；UVA-DiT 当前使用 SSH
`7156` 和 `10.13.0.133:17081`；FastWAM 当前使用 SSH `7156` 和
`10.13.0.96:18001`。网络变化时需同时替换 tunnel bind 地址和机器人命令中的
WebSocket URI。LAW 的端口按任务配置，转发前先对照服务端 YAML 的 `port` 和对应客户端的 `--uri`。

启动任一模型前，先按照
[`docs/agilex_robot_ros_startup.md`](docs/agilex_robot_ros_startup.md) 初始化 Piper，
并确认左右臂 state 与三路相机 topic 持续发布。

## 连接、启动与部署机器人端

### 查找机器人 IP 并 SSH 登录

在机器人本机接上显示器和键盘后，打开终端运行以下任意一条命令，记录与本地电脑
处于同一机器人网络网段的 IPv4 地址：

```bash
hostname -I
# 或：ifconfig
# 或：ip -br addr
```

从本地电脑连接机器人：

```bash
ssh agilex@<robot-ip>
```

将 `<robot-ip>` 替换为上一步得到的地址。首次连接时按提示确认主机指纹；密码应在
交互式提示中输入，**不要写进命令、脚本、README 或 Git 历史**。若网络地址改变，
还需同步更新终端 2 tunnel 的监听地址与终端 3 中 `--uri` 的本地电脑 IP。

### 机器人 ROS 启动概要

开始 policy client 前，先完成现场安全检查（上电、急停释放、工作区净空），然后在
机器人端按以下顺序启动 ROS：

1. 启动 `roscore`。
2. 配置 CAN，并启动 Piper：`roslaunch piper start_ms_piper.launch mode:=1 auto_enable:=false`。
3. 启动三路 RealSense 相机。
4. 按现场需要启动 Tracer 底盘和实时投影节点。
5. 确认 `/puppet/joint_left`、`/puppet/joint_right` 与三路 compressed image topic
   正在发布，再启动模型 client。

完整命令、topic 映射、CAN 检查、相机排障和正常停止顺序见
[`docs/agilex_robot_ros_startup.md`](docs/agilex_robot_ros_startup.md)。

### 部署模型 client 到机器人

在仓库根目录按下表同步客户端文件，保留各模型的相对路径。下面的命令创建公共录像目录。
LAW 启动脚本使用自己的录像目录，详见 [LAW 部署说明](models/LAW/README.md)。

```bash
ssh agilex@<robot-ip> \
  'mkdir -p /home/agilex/piper-openpi-real-robot/recordings'
```

| 模型 | 从仓库复制的 client 文件 | 机器人端目标目录 | 额外要求 |
| --- | --- | --- | --- |
| OpenPI pi0.5 | `models/openpi_pi05/client/camera_video_recorder.py`、`websocket_policy_client.py`、`ws_policy_protocol.py` | `/home/agilex/piper-openpi-real-robot/models/openpi_pi05/client/` | 创建该模型目录；不要混入 FastWAM client。 |
| WAM / UVA-DiT | `camera_video_recorder.py`、`piper_start_pose.py`、`piper_state_history.py`、`trajectory_hdf5_recorder.py`、`websocket_policy_client.py`、`ws_policy_protocol.py` | `/home/agilex/piper-openpi-real-robot/scripts/` | 这是为兼容已有机器人环境保留的路径；另需现场已有 `/home/agilex/piper-openpi-real-robot/configs/piper_uva_dit_puzzle_b_left_observation_pose.json`。 |
| FastWAM | `camera_video_recorder.py`、`piper_start_pose.py`、`websocket_policy_client.py`、`ws_policy_protocol.py`、`piper_fastwam_puzzle_start_pose.json` | `/home/agilex/piper-openpi-real-robot/models/fastwam/client/` | `piper_fastwam_puzzle_start_pose.json` 是“先复位再执行”时需要的起始位配置。 |
| LAW | [`models/LAW/`](models/LAW/) 下的 `scripts/`、`configs/`、`models/`、`vendor/` | `/home/agilex/piper-openpi-real-robot/models/LAW/` | 保持目录结构，按 [LAW 部署索引](models/LAW/README.md) 配对客户端与服务端。 |

FastWAM 示例：

```bash
ssh agilex@<robot-ip> \
  'mkdir -p /home/agilex/piper-openpi-real-robot/models/fastwam/client'

scp \
  models/fastwam/client/camera_video_recorder.py \
  models/fastwam/client/piper_start_pose.py \
  models/fastwam/client/websocket_policy_client.py \
  models/fastwam/client/ws_policy_protocol.py \
  models/fastwam/client/piper_fastwam_puzzle_start_pose.json \
  agilex@<robot-ip>:/home/agilex/piper-openpi-real-robot/models/fastwam/client/
```

各套流程的部署步骤、权重和录像参数见
[OpenPI pi0.5](models/openpi_pi05/README.md)、
[WAM / UVA-DiT](models/uva_dit/README.md)、
[FastWAM](models/fastwam/README.md) 和
[LAW](models/LAW/README.md)。

## OpenPI pi0.5 三终端启动

下面是 pi0.5 单步 dry-run。它使用真实相机和真实 checkpoint，但终端 3 使用
`--executor mock`，不会发布机械臂 action。

### pi0.5 终端 1：Policy Server

在本地电脑执行：

```bash
ssh -F /dev/null -p 3763 -tt root@10.40.1.215 "\
cd /bh/zbh_self/projects/piper-openpi-real-robot && \
export CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
HF_HUB_OFFLINE=1 \
HF_DATASETS_OFFLINE=1 \
PYTHONPATH=/bh/media/section/iclr_proj/zbh/openpi/src:/bh/media/section/iclr_proj/zbh/openpi/packages/openpi-client/src && \
exec /bh/media/section/iclr_proj/third_party/openpi/.venv/bin/python -u \
models/openpi_pi05/server/piper_openpi_policy_server.py \
--host 127.0.0.1 \
--port 7081 \
--openpi-root /bh/media/section/iclr_proj/zbh/openpi \
--config pi05_cmap_all_tasks_v21 \
--checkpoint /bh/media/section/iclr_proj/zbh/openpi/training_runs/pi05_all_tasks_openpi_v21_8gpu_b512_80k/checkpoints/pi05_cmap_all_tasks_v21/pi05_all_tasks_openpi_v21_pi05_8gpu_b512_80k_correct_20260718/60000 \
--horizon 10 \
--action-dt 0.1 \
--max-joint-step 0.05"
```

### pi0.5 终端 2：SSH Tunnel

在本地电脑另开终端并保持运行：

```bash
ssh -F /dev/null -p 3763 -N -g \
  -o ExitOnForwardFailure=yes \
  -o StrictHostKeyChecking=accept-new \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  -L 0.0.0.0:18001:127.0.0.1:7081 \
  root@10.40.1.215
```

### pi0.5 终端 3：机器人 Dry-run Client

```bash
ssh -A -tt agilex@10.13.11.215 "\
source /opt/ros/noetic/setup.bash && \
source /home/agilex/agilex_ws/devel/setup.bash && \
source /home/agilex/cobot_magic/camera_ws/devel/setup.bash && \
source /home/agilex/cobot_magic/Piper_ros_private-ros-noetic/devel/setup.bash && \
exec /home/agilex/miniconda3/envs/xrocs-env/bin/python \
/home/agilex/piper-openpi-real-robot/models/openpi_pi05/client/websocket_policy_client.py \
--uri ws://10.13.10.63:18001 \
--instruction 'Arrange the dominoes on the table in a horizontal row and then knock them over.' \
--source ros \
--executor mock \
--max-steps 1 \
--camera-topic head=/camera_f/color/image_raw/compressed \
--camera-topic left_wrist=/camera_l/color/image_raw/compressed \
--camera-topic right_wrist=/camera_r/color/image_raw/compressed \
--compressed-images \
--require-images"
```

pi0.5 的文件部署、录像参数和真机执行命令见
[`models/openpi_pi05/README.md`](models/openpi_pi05/README.md)。

## WAM / UVA-DiT 三终端启动

下面是 Puzzle 0812-E checkpoint 的当前真机执行流程。终端 1 在开发服务器运行，
终端 2 在连接机器人网络的本地电脑运行，终端 3 在机器人端运行。

终端 3 会真实发布机器人 action。执行前必须确认 checkpoint、起始位姿、相机、
ROS topic、急停和工作区净空。机器人目录中需要已经部署 `scripts/` client 及
`configs/piper_uva_dit_puzzle_b_left_observation_pose.json`。

### WAM 终端 1：Policy Server

在开发服务器执行：

```bash
cd /bh/zbh_self/projects/UVA_dit

GPU=0 \
HOST=127.0.0.1 \
PORT=7081 \
RUN_DIR=/bh/media/unify/joyzhang/checkpoints_unidit_ur_usb/puzzle_0812_E_from_0811Cbest_circle0805_0810_new70_old30_p2p_noar_grasp25_place25_righthead_lr5e7_1k_port23456 \
CKPT_NAME=checkpoint_final \
NORM_STATS=/bh/media/unify/joyzhang/checkpoints_unidit_ur_usb/pertask_norm_stats_puzzle_circle_0805_0810_train1650_mask14_p2p_armsgrip_gripfull.pt \
EXECUTE_STEPS=8 \
REPLAN_EVERY_CALL=0 \
ACTION_DT=0.067 \
RAW_ACTION_STEPS=8 \
INACTIVE_ACTION_MODE=hold \
STATE_OOB_MODE=clip \
ACTION_OUTPUT_CLIP=0 \
MAX_JOINT_STEP=0.10 \
ACTION_LATENT_FP32=1 \
ACTION_SMOOTH_WINDOW=11 \
ACTION_SMOOTH_POLY=2 \
ACTION_SMOOTH_GRIPPERS=0 \
bash realmachine_deploy_v2/piper/server/run_piper_puzzle_c_noar_policy_server.sh
```

### WAM 终端 2：SSH Tunnel

在本地电脑执行并保持运行：

```bash
ssh -o ExitOnForwardFailure=yes \
  -p 7156 \
  -N \
  -L 10.13.0.133:17081:127.0.0.1:7081 \
  root@10.40.1.215
```

### WAM 终端 3：机器人真机 Client

在机器人端执行：

```bash
cd /home/agilex/piper-openpi-real-robot

source /home/agilex/cobot_magic/Piper_ros_private-ros-noetic/devel/setup.bash

python3 scripts/websocket_policy_client.py \
  --uri ws://10.13.0.133:17081 \
  --instruction '拼图（圆形）' \
  --source ros \
  --executor ros \
  --execute-actions \
  --no-home-on-start \
  --left-observation-pose configs/piper_uva_dit_puzzle_b_left_observation_pose.json \
  --home-right-on-start \
  --transport-image-profile fastwam \
  --compressed-images \
  --require-images \
  --camera-topic head=/camera_f/color/image_raw/compressed \
  --camera-topic left_wrist=/camera_l/color/image_raw/compressed \
  --camera-topic right_wrist=/camera_r/color/image_raw/compressed \
  --publish-hz 100 \
  --record-videos \
  --record-trajectory \
  --record-dir /home/agilex/piper-openpi-real-robot/recordings \
  --record-session-name piper_c_$(date +%Y%m%d_%H%M%S)
```

WAM 的 checkpoint 配置、安全 hold、state history、轨迹录制和 replay 说明见
[`models/uva_dit/README.md`](models/uva_dit/README.md)。

## FastWAM Puzzle/crimp 三终端启动

下面是 FastWAM 单步 dry-run。它使用真实图像、状态和 checkpoint，但终端 3 使用
`--executor mock`，不会发布机械臂 action。FastWAM 有标准保护模式和人工监护原样模式；
此处默认标准保护模式。完整执行、原样模式、起始位、录像和 checkpoint 切换见
[`models/fastwam/README.md`](models/fastwam/README.md)。

### FastWAM 终端 1：标准保护 Policy Server

在本地电脑执行：

```bash
ssh -F /dev/null -tt -p 7156 root@10.40.1.215 \
  'cd /bh/zbh_self/projects/piper-openpi-real-robot/models/fastwam/server && \
   CUDA_VISIBLE_DEVICES=0 exec bash run_piper_fastwam_server.sh'
```

### FastWAM 终端 2：SSH Tunnel

在本地电脑另一终端执行并保持运行：

```bash
ssh -F /dev/null -N -g -p 7156 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  -L 0.0.0.0:18001:127.0.0.1:7081 \
  root@10.40.1.215
```

### FastWAM 终端 3：机器人 Dry-run Client

```bash
ssh -tt agilex@10.13.0.155 '
source /opt/ros/noetic/setup.bash
source /home/agilex/cobot_magic/Piper_ros_private-ros-noetic/devel/setup.bash

/home/agilex/miniconda3/envs/xrocs-env/bin/python \
  /home/agilex/piper-openpi-real-robot/models/fastwam/client/websocket_policy_client.py \
  --uri ws://10.13.0.96:18001 \
  --instruction crimp \
  --source ros \
  --executor mock \
  --max-steps 1 \
  --control-hz 30 \
  --compressed-images \
  --transport-image-profile fastwam \
  --require-images \
  --camera-topic head=/camera_f/color/image_raw/compressed \
  --camera-topic left_wrist=/camera_l/color/image_raw/compressed \
  --camera-topic right_wrist=/camera_r/color/image_raw/compressed
'
```

## LAW 部署与动作优化

从仓库根目录执行 `cd models/LAW`，在 [LAW 部署索引](models/LAW/README.md) 中按模型和任务
选择同一行的服务端、客户端和配置。原 `LAW_real` 分支的代码已合入 `main`，无需切换分支。

- **π0.5 和 FastWAM** 支持拼图与多米诺骨牌任务，共用[动作后处理模块](models/LAW/scripts/motion_postprocessor.py)，可进行速度自适应和时序平滑。
- **[CogWAM](models/LAW/docs/cogwam_deployment.md)** 在拼图任务中用视觉语言模型规划子任务、判断进度并更新后续动作。
- **[LingBot-VA](models/LAW/models/lingbotva/README.md)** 使用独立的服务端和机器人客户端，部署说明包含模型加载检查与单步通信测试。

LAW 中的 π0.5 和 FastWAM 使用各自的任务配置和执行步数，请勿与同级的
`models/openpi_pi05/`、`models/fastwam/` 混用。**`models/LAW/scripts/run_*_client.sh` 会下发真机动作。**
首次联调先用不执行动作的客户端验证通信，核对现场条件后再运行真机脚本。五个启动脚本的录像默认保存在
`models/LAW/recordings/`。

## pi0.5 切换到真机执行

先完成 pi0.5 的单步 dry-run，并核对 server 返回的 action、机器人当前位姿、
相机、ROS topic、急停和工作区净空。确认无误后，终端 1 和终端 2 保持不变，
终端 3 将：

```text
--executor mock
--max-steps 1
```

替换为：

```text
--executor ros
--execute-actions
--enable-on-start
```

真机执行前必须继续遵循 pi0.5 README 中的起始位姿、动作限幅、
退出 hold 和 checkpoint 契约，不能只依据这段公共参数直接运行。

## 公共资料

- [`docs/agilex_robot_ros_startup.md`](docs/agilex_robot_ros_startup.md)：机器人 ROS 初始化。
- [`docs/architecture.md`](docs/architecture.md)：三端通信和 action schema。
- [`reference/README.md`](reference/README.md)：底层 WebSocket、ROS/CAN 与旧接口参考。
