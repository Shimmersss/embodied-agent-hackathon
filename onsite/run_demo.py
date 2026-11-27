#!/usr/bin/env python3
"""Start one onsite EX001 demo using live observations and no Case argument."""

import argparse
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
SCENE_LOOKS = int(os.environ.get("ONSITE_SCENE_LOOKS", "3"))
DEMO_GOALS = {
    "demo1": ("Read the colour card from top to bottom. Put the matching tape rolls into the brown box "
              "in that order, each entirely below the rim. Leave unrelated objects in place."),
    "demo2": ("Identify the eligible waste visible on the table. Sort recyclable waste onto the blue plate, "
              "hazardous waste onto the red plate, and other waste onto the yellow plate. Stand any drink "
              "bottle upright. Keep each item inside the rim of its plate and leave distractors in place."),
    "demo3": ("Read the colour card from top to bottom. Stack the matching cubes in pairs on the pink plate, "
              "starting a new stack for each pair from left to right as the robot sees it. Place an odd last "
              "cube by itself. Leave each stack stable for at least three seconds after release."),
    "demo4": ("Lift the large towel off and leave it entirely on one side of the tabletop. Observe the newly "
              "uncovered items. If an open brown box is visible, put identifiable items revealed by the towel "
              "fully inside it. Leave the small hand towel and other distractors in place."),
    "demo5": ("Read the colour card from top to bottom. In that order, spread each indicated towel if needed, "
              "fold it in half once on the table, then put the folded towel fully inside the brown box."),
}
CONTAINER_CLIENT = r"""
set -e
source /opt/xr/bot/setup.bash >/dev/null 2>&1
exec 3<&0
env --default-signal=INT timeout --preserve-status --signal=INT --kill-after=20s "$1" \
    bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh "${@:2}" &
client=$!
# Docker forwards the launcher's stdin. EOF requests the native client's normal stop.
(read -r <&3 || :; kill -INT "$client" 2>/dev/null || :) &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || :' EXIT
wait "$client"
"""
EMBODIMENT = "quanta_x1_pro/gripper-g"
INFER_PARAMS = ('{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":8,'
                '"async_params":{"api_schema":"public_v2","embodiment":"quanta_x1_pro/gripper-g",'
                '"normalization":"provided","control_context":"masked"}}')
RETURN_BODY = '{"car_pose":false,"head_pose":false,"lift":false}'


def client_command(args, goal):
    return [
        "docker", "exec", "-i", args.container, "bash", "-c", CONTAINER_CLIENT, "_", f"{args.seconds}s",
        "--attach", "--model-address", f"ws://127.0.0.1:{args.port}", "--infer-type", "sync",
        "--image-wire-format", "base64", "--wait-timeout", "4", "--instruction", goal,
        "--embodiment", EMBODIMENT, "--return-body", RETURN_BODY, "--infer-params", INFER_PARAMS,
    ]


HOME_COMMAND = r"""
source /opt/xr/bot/setup.bash >/dev/null 2>&1
at_home() { timeout 10 ros2 service call /realtime_controller_manager/is_robot_at_home protocol/srv/RequestIsAtHome "{}" 2>&1 | grep -oE "res=(True|False)"; }
if [ "$(at_home)" = res=True ]; then echo "already at home"; exit 0; fi
if pgrep -f "[i]nfer_session|[s]tart_ex001" >/dev/null; then echo "an inference session is running"; exit 3; fi
echo "requesting the official application homing"
reply=$(timeout 60 ros2 service call /application/request/homing protocol/srv/RequestHoming "{}" 2>&1)
echo "$reply" | grep -E "res=" || true
echo "$reply" | grep -q "res=True, error_code=0" || { echo "homing was not accepted"; exit 4; }
for i in $(seq 1 45); do
    if [ "$(at_home)" = res=True ]; then echo "at home"; exit 0; fi
    sleep 2
done
echo "home not reached within 90 s"; exit 5
"""


def home_robot(args, run_dir):
    """Official application homing in the robot container, then wait until the controller reports home."""
    log = run_dir / "homing.log"
    print("正在回零……", flush=True)
    with log.open("w") as out:
        done = subprocess.run(["docker", "exec", args.container, "bash", "-c", HOME_COMMAND], stdout=out,
                              stderr=subprocess.STDOUT, timeout=180)
    if done.returncode:
        raise RuntimeError(f"回零未完成，本轮不启动。请查看 {log}")
    print("机器人已在零位。", flush=True)


HOME_PITCH = 0.40          # head pitch (rad) after the official homing on EX001, 2026-11-27; the card read there
PITCH_TOLERANCE = 0.08     # ~4.6 degrees


def report_head(port):
    """Print the head pitch at the start; warn when it is far from the pitch the card was read at."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
            head = json.load(reply).get("head") or {}
    except (OSError, ValueError):
        head = {}
    pitch = head.get("pitch")
    if pitch is None:
        print("未读到头部俯仰角。", flush=True)
    elif abs(pitch - HOME_PITCH) > PITCH_TOLERANCE:
        print(f"头部俯仰 {pitch:.3f} rad，与回零后的 {HOME_PITCH:.2f} rad 相差较大，色卡和道具可能不完整在画面内。",
              flush=True)
    else:
        print(f"头部俯仰 {pitch:.3f} rad。", flush=True)


SENSOR_COMMAND = 'source /opt/xr/bot/setup.bash >/dev/null 2>&1; exec python3 -u -c "$1" "$2"'


def start_sensors(args, run_dir, env):
    """Start the read-only sensor bridge in the robot container; on success the relay gets head depth for choosing
    the gripper and the run keeps a 50 Hz record of both jaws. Without it the run goes on without arm hints."""
    import json
    import urllib.request

    port = args.port + 10
    script = (HERE / "sensor_bridge.py").read_text()
    out = (run_dir / "sensor_bridge.jsonl").open("w")
    err = (run_dir / "sensor_bridge.log").open("w")
    bridge = subprocess.Popen(["docker", "exec", "-i", args.container, "bash", "-c", SENSOR_COMMAND, "_", script,
                               str(port)], stdin=subprocess.PIPE, stdout=out, stderr=err, start_new_session=True)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and bridge.poll() is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as reply:
                health = json.load(reply)
            if health.get("depth") and health.get("depth_info") and health.get("color_info"):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/frame", timeout=2) as reply:
                    reply.read()
                env["ONSITE_SENSOR_PORT"] = str(port)
                # Naming the gripper is opt-in: in real Demo1 runs 3-6 WALL-X used the named gripper for about half of
                # the rolls, and in run 6 the named left arm stopped mid-air while the right one went for another roll.
                env.setdefault("ONSITE_ARM_HINT", "1" if args.arm_hint else "0")
                print(f"头部深度、夹爪和外力记录已接入（端口 {port}）。", flush=True)
                report_head(port)
                return bridge
        except (OSError, ValueError):
            pass
        time.sleep(0.5)
    print(f"头部深度未就绪，本轮不指定手臂。请查看 {run_dir / 'sensor_bridge.log'}", flush=True)
    stop_sensors(bridge)
    return None


def stop_sensors(bridge):
    if bridge is None:
        return
    try:
        bridge.stdin.close()
    except BrokenPipeError:
        pass
    try:
        bridge.wait(timeout=8)
    except subprocess.TimeoutExpired:
        bridge.terminate()
        try:
            bridge.wait(timeout=5)
        except subprocess.TimeoutExpired:
            bridge.kill()


def run_demo(args, goal, run_dir, env):
    relay_command = [
        sys.executable, str(HERE / "onsite_harness.py"), "--host", "127.0.0.1",
        "--port", str(args.port), "--variant", "struct", "--grasp-feedback", "--guard-actions",
        "--audit-actions", "--run-dir", str(run_dir),
    ]
    relay_path = run_dir / "relay.log"
    client_path = run_dir / "client.log"
    with relay_path.open("w") as relay_log, relay_path.open() as relay_tail:
        relay = subprocess.Popen(relay_command, env=env, stdout=relay_log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            deadline = time.monotonic() + 20
            while True:
                if "Onsite harness listening at " in relay_tail.read():
                    break
                if relay.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"中继未启动，请查看 {relay_path}")
                time.sleep(0.2)
            with client_path.open("w") as client_log:
                client = subprocess.Popen(client_command(args, goal), stdin=subprocess.PIPE,
                                          stdout=client_log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
                outcome = "官方客户端已结束（到达时限或在 WebUI 停止）"
                events = ""
                try:
                    print("已启动。按 Ctrl+C 可请求正常停止。", flush=True)
                    while True:
                        events = events[-4096:] + relay_tail.read()     # a marker may straddle two reads
                        if '"event": "complete"' in events:
                            outcome = "Agent 判定完成"
                            break
                        if '"event": "scene_plan_failed"' in events:
                            match = re.search(r'"event": "scene_plan_failed".*?"head_pitch": ([-0-9.]+|null)', events)
                            pitch = f"，头部俯仰 {match.group(1)} rad" if match and match.group(1) != "null" else ""
                            raise RuntimeError(f"连续 {SCENE_LOOKS} 次没有从画面得出计划（多为色卡未读出{pitch}），"
                                               f"本轮未开始任务动作。请检查摆位与头部角度后重开，详见 {relay_path}")
                        if "Harness failed:" in events or relay.poll() is not None:
                            raise RuntimeError(f"中继会话中断，请查看 {relay_path}")
                        if "Connection closed;" in events:
                            break           # the client closed the session itself: its time limit or a WebUI stop
                        if client.poll() is not None:
                            break
                        time.sleep(0.2)
                finally:
                    try:
                        client.stdin.close()
                    except BrokenPipeError:
                        pass
                    try:
                        client.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        raise RuntimeError("未收到客户端停止确认，请在 WebUI 检查并结束推理") from None
            client_output = client_path.read_text(errors="replace")
            if client.returncode or "[infer-session] done" not in client_output:
                raise RuntimeError(f"未确认客户端正常 STOP/CLOSE，请检查 WebUI 和 {client_path}")
            if outcome != "Agent 判定完成":
                raise RuntimeError(f"{outcome}，Agent 未报告完成。请查看 {relay_path}")
            print(f"{outcome}，官方客户端已正常停止。")
        finally:
            if relay.poll() is None:
                relay.terminate()
                try:
                    relay.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    relay.kill()
                    relay.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=DEMO_GOALS)
    parser.add_argument("--dry-run", action="store_true", help="print the task without starting services")
    parser.add_argument("--seconds", type=int, default=480, help="client time limit in seconds (default: 480)")
    parser.add_argument("--port", type=int, default=8002, help="dedicated loopback relay port (default: 8002)")
    parser.add_argument("--container", default="ex001_client-robot_client-1")
    parser.add_argument("--no-home", action="store_true",
                        help="skip the official homing before the run (the robot must already be at home)")
    parser.add_argument("--arm-hint", action="store_true",
                        help="name the gripper from head depth in each pickup command (off by default)")
    parser.add_argument("--no-sensors", action="store_true",
                        help="do not start the head-depth / gripper sensor bridge (no arm hints)")
    args = parser.parse_args()
    if args.seconds <= 0 or not 1 <= args.port <= 65525:
        parser.error("--seconds must be positive and --port must be between 1 and 65525")
    goal = DEMO_GOALS[args.demo]
    print(f"{args.demo.upper()}\n{goal}", flush=True)
    if args.dry_run:
        return 0
    if not sys.stdin.isatty():
        parser.error("现场启动需要交互终端")
    env = os.environ.copy()
    key_dir = Path.home() / ".embodied-agent-hackathon"
    for name, default in (("WALLX_HEADERS_FILE", "wallx_headers.json"), ("DEEPSEEK_KEY_FILE", "deepseek.key")):
        path = Path(env.get(name, key_dir / default)).expanduser().resolve()
        if not path.is_file() or not os.access(path, os.R_OK):
            parser.error(f"找不到可读取的 {name} 文件，请检查 {path}")
        env[name] = str(path)
    try:
        input("确认 WebUI 已结束上一轮、本轮场景已摆好、工作区无人，按 Enter 回零并开始。"
              if not args.no_home else "确认 WebUI 已结束上一轮、机器人已复位且本轮随机场景已摆好，按 Enter 开始。")
        runs = HERE / "runs"
        runs.mkdir(exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix=time.strftime(f"%Y%m%d_%H%M%S_{args.demo}_"), dir=runs))
        env.update(AGENT_VARIANT="struct", AGENT_STRUCT_DEMOS="all", AGENT_BLIND_DEMO="1", AGENT_DIR=str(run_dir),
                   AGENT_NO_HOME="1", AGENT_WARMUP_CHUNKS="1", AGENT_DONE_FILE="")
        # Hold both arms while a first verdict is re-checked, and bound each DeepSeek call (real Demo1 run, 2026-11-27).
        for name, value in (("AGENT_FAST_RECHECK", "1"), ("AGENT_JAW_CHECK", "1"), ("AGENT_PICK_FIRST", "1"),
                            ("DEEPSEEK_TIMEOUT", "30"),
                            ("DEEPSEEK_RETRIES", "2")):
            env.setdefault(name, value)
        print(f"本轮日志位于 {run_dir}", flush=True)
        if not args.no_home:
            home_robot(args, run_dir)
        sensors = None if args.no_sensors else start_sensors(args, run_dir, env)
        try:
            run_demo(args, goal, run_dir, env)
        finally:
            stop_sensors(sensors)
        return 0
    except KeyboardInterrupt:
        print("\n已请求停止。请在 WebUI 确认本轮已结束。", file=sys.stderr)
        return 130
    except subprocess.TimeoutExpired:
        print("启动或运行中断。回零超时，本轮未启动。", file=sys.stderr)
        return 1
    except (EOFError, OSError, RuntimeError) as exc:
        print(f"启动或运行中断。{exc or type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
