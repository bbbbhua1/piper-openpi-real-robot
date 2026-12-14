# CogWAM deployment for Piper

Run the commands below from `models/LAW/`. Use the [jigsaw configuration](../configs/piper_cogwam_jigsaw.yaml) with the [CogWAM server](../scripts/cogwam_piper_policy_server.py) and the [Piper client](../scripts/websocket_policy_client.py).

## Deployment

Check the paths for the external CogWAM checkout, WAM weights, dataset statistics, Qwen base model and the Q1/Q2 adapters. Keep the local [overlay](../vendor/cogwam_overlay/) alongside `scripts/`. Verify the ROS setup, joint limits and per-waypoint limits for the actual robot before enabling motion.

To load the model without opening a serving socket, run the preflight on the inference machine.

```bash
bash scripts/run_cogwam_server.sh --preflight-only
```

The [server launcher](../scripts/run_cogwam_server.sh) uses WebSocket on `127.0.0.1:7085` by default. Configure the tunnel so the robot can reach that endpoint. The [robot launcher](../scripts/run_cogwam_puzzle_client.sh) explicitly enables motion. Complete the [ROS checks](agilex_robot_ros_startup.md) and a non-executing communication test before using it.

## Inference and task progress

The configured model predicts 32 joint waypoints. The robot launcher accepts an execution horizon from 4 to 32 in multiples of four. The client executes that prefix as a single chunk, then sends a fresh observation with `observation_only`. The server updates memory and schedules Q2 checks asynchronously. The check interval is measured in policy steps, while the frequency of fresh observations depends on the chosen execution horizon.

The WAM uses `static_kv` attention and short-term memory. The VLM uses five memory frames. Q1 plans subtasks and Q2 checks completion. The current configuration requires one positive check to advance. At a transition the server can report `stop_current_chunk` and update the plan for the remaining subtasks. Q2 can also mark the final subtask complete. The client exits its inference loop on a policy response with `final_task_done`.

Actions follow Piper wire order `[L1..L6,Lg,R1..R6,Rg]`. Arm positions use radians and gripper openings use metres. The server applies configured joint bounds and per-waypoint limits after motion postprocessing.
