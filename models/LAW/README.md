# LAW · Piper 真机部署

LAW 位于 [`models/`](../) 下，与 [OpenPI pi0.5](../openpi_pi05/)、[WAM / UVA-DiT](../uva_dit/) 和 [FastWAM](../fastwam/) 并列。原 `LAW_real` 分支已合入 `main`。从仓库根目录执行 `cd models/LAW`，再按下表选择同一行的启动脚本和配置。

## 按模型和任务查找入口

| 模型与任务 | 服务端 | 机器人端 | 任务配置 |
| --- | --- | --- | --- |
| π0.5 拼图 | [启动脚本](scripts/run_pi05_puzzle_server.sh) | [客户端](scripts/run_pi05_puzzle_client.sh) | [YAML](configs/piper_openpi_puzzle.yaml) |
| π0.5 多米诺骨牌 | [启动脚本](scripts/run_pi05_domino_server.sh) | [客户端](scripts/run_pi05_domino_client.sh) | [YAML](configs/piper_openpi_domino.yaml) |
| FastWAM 拼图 | [启动脚本](scripts/run_piper_fastwam_server.sh) | [客户端](scripts/run_fastwam_client.sh) | [YAML](configs/piper_fastwam_puzzle.yaml) |
| FastWAM 多米诺骨牌 | [启动脚本](scripts/run_piper_fastwam_domino_server.sh) | [客户端](scripts/run_fastwam_domino_client.sh) | [YAML](configs/piper_fastwam_domino.yaml) |
| [CogWAM 拼图](docs/cogwam_deployment.md) | [启动脚本](scripts/run_cogwam_server.sh) | [客户端](scripts/run_cogwam_puzzle_client.sh) | [YAML](configs/piper_cogwam_jigsaw.yaml) |
| [LingBot-VA](models/lingbotva/README.md) | [启动脚本](models/lingbotva/server/run_piper_lingbotva_server.sh) | [客户端](models/lingbotva/client/run_lingbotva_robot_client.sh) | [YAML](models/lingbotva/server/piper_lingbotva_realrobot.yaml) |

π0.5 和 FastWAM 通过 [动作后处理模块](scripts/motion_postprocessor.py) 接入速度自适应与时序平滑。调试时对照 [客户端](scripts/websocket_policy_client.py) 的执行步数与任务 YAML 中的预测长度。轨迹复核可参考 [RoboMIND 回放说明](docs/piper_robomind_puppet_episode_382_replay.md)。

## 部署前检查

保留 `scripts/`、`configs/`、`models/` 和 `vendor/` 的相对位置。五个 `scripts/run_*_client.sh` 从脚本位置查找本目录下的客户端并把录像写入 `models/LAW/recordings/`。模型权重、归一化文件、ROS 工作区和 Python 环境由部署机器提供。先核对启动脚本和配置中的路径、设备、端口与隧道映射。

**表中机器人端脚本可能直接使能机械臂并下发动作。** 按 [ROS 初始化说明](docs/agilex_robot_ros_startup.md) 核对现场条件，先用不执行动作的方式验证通信。LAW 与同级的 `openpi_pi05/`、`fastwam/` 使用不同的任务配置和执行步数，服务端和客户端须配套使用。

[原分支部署记录](README.legacy.md) 保留旧环境的实验和录像说明。当前参数以表中的启动脚本和 YAML 为准。

## 离线测试

不同目录有同名 Python 模块，分别在独立进程运行。仓库根目录的默认 pytest 发现会跳过 LAW，避免与其他模型混用模块。在 `models/LAW/` 下执行以下命令。

```bash
python -m pytest -q tests
python -m pytest -q models/fastwam/client
python -m pytest -q models/fastwam/server
```

LingBot-VA 的权重归一化测试还需要部署环境中的 `action_norm.json`。
