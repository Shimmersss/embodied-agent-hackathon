"""Tests for the run monitor (dashboard_server.py and onsite/dashboard/). No robot, no DeepSeek."""
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import dashboard_server as ds
from dashboard.chassis import ChassisRunner
from dashboard.runner import DemoRunner
from dashboard.tail import JsonlTail
import robot_session


def write_jsonl(path: Path, records, mode="w"):
    with path.open(mode) as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def fake_run(root: Path, name="20261127_120000_demo1_test") -> Path:
    """A run folder shaped like run_demo.py's: agent_log, action audit, sensor bridge, relay and client logs."""
    run = root / name
    (run / "action_audit").mkdir(parents=True)
    t = 1795780000.0
    write_jsonl(run / "agent_log.jsonl", [
        {"event": "episode", "task": "Read the colour card ...", "demo": "d1", "t": t},
        {"event": "card", "bars": ["purple", "yellow"], "found": True, "t": t + 1},
        {"event": "plan", "items": ["purple", "yellow"], "exclude": [], "t": t + 2},
        {"event": "send", "step": 0, "instruction": "put the light purple tape roll flat inside the brown box", "t": t + 2},
        {"event": "onsite_hold_start", "reason": "arm_select", "t": t + 2.1},
        {"event": "arm_select", "target": "light purple tape roll", "arm": "right", "status": "chosen",
         "point_base": [0.45, -0.09, 0.77], "t": t + 5},
        {"event": "onsite_hold_end", "reason": "arm_select", "requests": 2, "t": t + 5.2},
        {"event": "grasp_jaw_veto", "arm": "right", "target": "light purple tape roll", "jaw": -0.0017, "t": t + 9},
        {"event": "verify", "item": 0, "llm_s": 6.5, "answers": {"cur": True}, "in_target": ["purple"], "t": t + 20},
        {"event": "onsite_hold_start", "reason": "placement", "t": t + 20.1},
        {"event": "item_done", "item": 0, "colour": "purple", "t": t + 24},
    ])
    write_jsonl(run / "action_audit" / "120001_abcd.jsonl", [{"event": "metadata", "action_horizon": 32}] + [
        {"event": "chunk", "index": i, "instruction": "put ...", "agent_ms": 3.0, "wallx_ms": 400.0, "relay_ms": 0.2,
         "raw_actions": {"left_ee": [[0, 0, 0, 0, 0, 0, 0.5]] * 32, "right_ee": [[0, 0, 0, 0, 0, 0, 0.1]] * 32},
         "state": {"left_ee": {"position": [0.3, 0.27, 0.18], "rotation_rpy": [0, 0, 0], "gripper": 0.5},
                   "right_ee": {"position": [0.3, -0.27, 0.18], "rotation_rpy": [0, 0, 0], "gripper": 0.09}}}
        for i in range(5)])
    records = [{"event": "sensor_bridge_ready", "port": 8012},
               {"event": "wrench_baseline", "arm": "left", "f_base": [1, 2, 3], "spread": [0.1, 0.1, 0.1]}]
    for k in range(40):
        ns = int((t + k * 0.05) * 1e9)
        records += [{"event": "gripper", "arm": "right", "stamp_ns": ns, "pos": 0.09, "vel": 0.0, "eff": -1.0},
                    {"event": "wrench", "arm": "right", "stamp_ns": ns, "f_base": [0, 0, 1], "f_base_delta": [3, 4, 0]}]
    records.append({"event": "head", "pitch": 0.4003, "yaw": 0.0, "stamp_ns": int(t * 1e9)})
    write_jsonl(run / "sensor_bridge.jsonl", records)
    (run / "client.log").write_text("[infer-session] START\n[infer-session] done\n")
    return run


class DashboardTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        self.enterContext(patch.object(ds.shutil, "which", return_value=None))
        self.enterContext(patch.object(ds, "native_client_running", return_value=False))
        self.enterContext(patch.object(robot_session, "native_client_running", return_value=False))
        self.enterContext(patch.object(robot_session, "lock_path", return_value=self.tmp / "operation.lock"))

    def test_recorded_run_and_topics(self):
        state = ds.DashboardState(initial_run="2026-11-27-demo1-live")
        payload = state.get_state_payload()
        self.assertEqual(len(payload["demos"]), 5)
        self.assertGreaterEqual(len(payload["stages"]), 5)
        for cam in ("front", "left_wrist", "right_wrist", "head_depth"):
            self.assertIn(cam, payload["available_cameras"])
        topics = payload["topics"]
        self.assertEqual(len(topics["source_groups"]), 4)
        self.assertEqual(len(topics["joints"]), 19)
        self.assertIsNotNone(topics["left_ee"])
        self.assertEqual(payload["status"], "review")

    def test_no_events_are_made_up_for_a_run_without_an_agent_log(self):
        state = ds.DashboardState(initial_run="2026-11-27-demo1-live")
        thinking = state.get_state_payload()["thinking"]
        self.assertEqual((thinking["source"], thinking["events"], thinking["items"]), ("none", [], []))
        self.assertIsNone(thinking["card_order"])

    def test_depth_rendering_and_chassis_camera(self):
        state = ds.DashboardState(initial_run="2026-11-27-calibration")
        state.select_stage(next(i for i, s in enumerate(state._data().current_stages()) if s["name"] == "mobile-side"))
        png, ctype, stats = state.get_camera_bytes("head_depth")
        self.assertTrue(png.startswith(b"\x89PNG") and ctype == "image/png")
        self.assertGreater(stats["valid_pct"], 50.0)
        jpg, ctype2, _ = state.get_camera_bytes("chassis")
        self.assertTrue(jpg.startswith(b"\xff\xd8") and ctype2 == "image/jpeg")

    def test_key_events_holds_ledger_and_sensors_from_a_run(self):
        run = fake_run(self.tmp)
        state = ds.DashboardState(runs_dir=self.tmp, initial_run=run.name)
        p = state.get_state_payload()
        th = p["thinking"]
        self.assertEqual(th["source"], "agent_log.jsonl")
        self.assertEqual(th["card_order"], ["purple", "yellow"])
        self.assertEqual([(i["name"], i["status"]) for i in th["items"]], [("purple", "done"), ("yellow", "todo")])
        self.assertEqual(th["llm_seconds"], [6.5])
        self.assertEqual(p["hold"]["reason"], "placement")
        labels = [k["label"] for k in p["key_events"]]
        self.assertEqual(labels, ["保持开始", "选臂", "保持结束", "夹口否决", "保持开始", "完成"])
        self.assertEqual(p["key_events"][1]["fields"]["arm"], "right")
        self.assertEqual(p["audit_summary"]["total_chunks"], 5)
        self.assertNotIn("raw_actions", p["audit_summary"]["latest"])            # summaries only
        self.assertEqual(p["audit_summary"]["latest"]["right_grip_curve"][0], 0.1)
        sv = p["sensors"]
        self.assertEqual(sv["jaw"]["right"]["pos"], 0.09)
        self.assertEqual(sv["wrench"]["right"]["delta_norm"], 5.0)
        self.assertEqual(sv["head"]["pitch"], 0.4003)
        self.assertGreater(len(sv["history"]["right"]), 5)
        self.assertIn("client.log", p["logs"])

    def test_deepseek_calls_are_merged_from_llm_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "20261127_222336_demo1_x"
            run.mkdir()
            now = time.time()
            lines = [
                {"event": "llm_request", "id": "1-1", "t": now - 9, "system": "You inspect a table-top robot scene and answer yes / no questions", "prompt": "Task"},
                {"event": "llm_reply", "id": "1-1", "t": now - 5, "seconds": 4.0, "content": '{"answers": {"cur": false}}', "reasoning": "look"},
                {"event": "llm_request", "id": "1-2", "t": now - 3, "system": "You inspect a robot gripper. Reply with JSON only.", "prompt": "held?"},
                {"event": "llm_request", "id": "1-3", "t": now - 40, "system": "You are a visual grounding system.", "prompt": "box"},
                {"event": "llm_retry", "id": "1-3", "t": now - 10, "reason": "TimeoutError after 30.0 s"},
                {"event": "llm_error", "id": "1-3", "t": now - 8, "seconds": 32.0, "error": "RuntimeError"},
            ]
            (run / "llm_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            calls = {c["id"]: c for c in ds.RunData(run).llm_calls()}
            self.assertEqual((calls["1-1"]["status"], calls["1-1"]["purpose"], calls["1-1"]["seconds"]), ("ok", "复核画面", 4.0))
            self.assertEqual((calls["1-2"]["status"], calls["1-2"]["purpose"]), ("pending", "抓取核对"))
            self.assertGreaterEqual(calls["1-2"]["waiting_s"], 2.5)
            self.assertEqual((calls["1-3"]["status"], calls["1-3"]["retries"]), ("error", ["TimeoutError after 30.0 s"]))

    def test_a_removed_run_folder_falls_back_to_the_newest_run(self):
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            for name in ("20261127_100000_demo1_a", "20261127_110000_demo1_b"):
                (runs / name).mkdir()
                (runs / name / "relay.log").write_text("")
            state = ds.DashboardState(runs_dir=[runs], runner=DemoRunner())
            self.addCleanup(state.ros.close)
            state.select_run("20261127_110000_demo1_b")
            shutil.rmtree(runs / "20261127_110000_demo1_b")
            payload = state.get_state_payload()
            self.assertEqual(payload["active_run"], "20261127_100000_demo1_a")

    def test_logs_are_read_incrementally(self):
        path = self.tmp / "a.jsonl"
        write_jsonl(path, [{"event": "x", "n": 1}])
        with path.open("a") as f:
            f.write('{"event": "x", "n": 2')                       # half-written line
        tail = JsonlTail(path)
        self.assertEqual([r["n"] for r in tail.poll()], [1])
        with path.open("a") as f:
            f.write("}\n")
        self.assertEqual([r["n"] for r in tail.poll()], [1, 2])
        write_jsonl(path, [{"event": "y", "n": 9}])                # replaced by a shorter file
        self.assertEqual([r["n"] for r in tail.poll()], [9])

    def test_start_needs_the_operator_confirmation(self):
        state = ds.DashboardState(runs_dir=self.tmp)
        with self.assertRaisesRegex(ValueError, "确认"):
            state.start("demo1")
        self.assertFalse(state.runner.active)

    def test_runner_drives_run_demo_through_its_prompt_and_ctrl_c(self):
        run_dir = self.tmp / "20261127_130000_demo1_x"
        release = self.tmp / "release"
        script = release / "onsite" / "fake_run_demo.py"
        script.parent.mkdir(parents=True)
        script.write_text(textwrap.dedent(f"""
            import os, sys, time
            assert sys.stdin.isatty(), "run_demo.py needs a terminal"
            assert os.getcwd() == {str(release.resolve())!r}, "start from the selected release"
            print("DEMO1", flush=True)
            input("确认 WebUI 已结束上一轮、本轮场景已摆好、工作区无人，按 Enter 回零并开始。")
            os.makedirs({str(run_dir)!r}, exist_ok=True)
            print("本轮日志位于 {run_dir}", flush=True)
            print("正在回零……", flush=True)
            print("已启动。按 Ctrl+C 可请求正常停止。", flush=True)
            try:
                time.sleep(30)
            except KeyboardInterrupt:
                print("已请求停止。请在 WebUI 确认本轮已结束。", flush=True)
                sys.exit(130)
        """))
        runner = DemoRunner(python=sys.executable, script=script)
        state = ds.DashboardState(runs_dir=self.tmp, runner=runner)
        state.start("demo2", confirm=True, seconds=60)
        for _ in range(100):
            if runner.view()["phase"] == "running":
                break
            time.sleep(0.05)
        view = runner.view()
        self.assertEqual((view["phase"], view["demo"], view["run_dir"]), ("running", "demo2", str(run_dir)))
        self.assertIn("demo2", view["output"][0])
        p = state.get_state_payload()
        self.assertEqual((p["active_run"], p["status"]), (run_dir.name, "running"))   # follows the live run
        with self.assertRaisesRegex(RuntimeError, "已有一轮"):
            state.start("demo1", confirm=True)
        state.stop()
        for _ in range(100):
            if not runner.active:
                break
            time.sleep(0.05)
        view = runner.view()
        self.assertEqual((view["phase"], view["returncode"]), ("stopped", 130))
        self.assertTrue(any("已请求停止" in line for line in view["output"]))

    def test_terminal_operation_blocks_dashboard_start_and_reset(self):
        state = ds.DashboardState(runs_dir=self.tmp)
        with patch.dict("os.environ", {"ONSITE_RUN_SOURCE": "terminal"}):
            with robot_session.robot_operation(state.container, "demo1"):
                session = state.get_state_payload()["robot_session"]
                self.assertEqual(session, {"busy": True, "source": "terminal", "operation": "demo1"})
                with self.assertRaisesRegex(RuntimeError, "已有一轮"):
                    state.start("demo2", confirm=True)
                with self.assertRaisesRegex(RuntimeError, "已有一轮"):
                    state.reset(confirm=True)
                with self.assertRaisesRegex(RuntimeError, "已有一轮"):
                    with robot_session.robot_operation(state.container, "reset"):
                        self.fail("second operation acquired the lock")
        self.assertFalse(robot_session.operation_status()["busy"])

    def test_native_client_blocks_before_an_operation(self):
        with patch.object(robot_session, "native_client_running", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "官方客户端"):
                with robot_session.robot_operation("example", "reset"):
                    self.fail("native client was still active")
        self.assertFalse(robot_session.operation_status()["busy"])

    def test_explicit_takeover_stops_native_clients_under_the_operation_lock(self):
        ordering = []

        def stop_native(container):
            self.assertEqual(container, "example")
            self.assertTrue(robot_session.operation_status()["busy"])
            ordering.append("stopped")

        with (patch.object(robot_session, "native_client_running", return_value=True),
              patch.object(robot_session, "stop_native_clients", side_effect=stop_native)):
            with robot_session.robot_operation("example", "demo3", replace_native=True):
                ordering.append("started")
        self.assertEqual(ordering, ["stopped", "started"])

    def test_takeover_rejects_unrecognized_clients_before_signaling(self):
        path = b"/opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.py"
        with (patch.object(robot_session, "native_clients", return_value=[20, 21]),
              patch.object(robot_session.os, "pidfd_open", side_effect=lambda pid: pid + 100, create=True),
              patch.object(robot_session.os, "close"),
              patch.object(robot_session.Path, "read_bytes", side_effect=[
                  b"python3\0" + path + b"\0--attach\0", b"python3\0/tmp/start_ex001.py\0--attach\0"]),
              patch.object(robot_session.select, "select", return_value=([], [], [])),
              patch.object(robot_session.signal, "pidfd_send_signal", create=True) as send):
            with self.assertRaisesRegex(RuntimeError, "PID 20"):
                robot_session.stop_native_clients("example")
            send.assert_not_called()

    def test_dashboard_requires_takeover_confirmation_for_native_session(self):
        state = ds.DashboardState(runs_dir=self.tmp)
        with (patch.object(ds, "native_client_running", return_value=True),
              patch.object(state.runner, "start") as run):
            with self.assertRaisesRegex(RuntimeError, "官方客户端"):
                state.start("demo3", confirm=True)
            with self.assertRaisesRegex(RuntimeError, "官方客户端"):
                state.reset(confirm=True)
            state.start("demo3", confirm=True, replace_native=True)
            self.assertIs(run.call_args.kwargs["replace_native"], True)

    def test_runner_confirms_manual_reset_and_reports_completion(self):
        script = self.tmp / "onsite" / "run_demo.py"
        script.parent.mkdir()
        script.write_text(textwrap.dedent("""
            import os, sys
            assert sys.argv[1:] == ["--container", "test-container", "--reset"]
            assert os.environ["ONSITE_RUN_SOURCE"] == "dashboard"
            input("工作区无人，按 Enter 回零。")
            print("正在回零……", flush=True)
            print("机器人已在零位。", flush=True)
        """))
        runner = DemoRunner(script=script)
        state = ds.DashboardState(runs_dir=self.tmp, runner=runner, container="test-container")
        state.reset(confirm=True)
        for _ in range(100):
            if not runner.active:
                break
            time.sleep(0.05)
        result = runner.view()
        self.assertEqual((result["operation"], result["phase"], result["returncode"]), ("reset", "completed", 0))
        self.assertIn("机器人已在零位。", result["output"])

    def test_http_endpoints(self):
        run = fake_run(self.tmp)
        state = ds.DashboardState(runs_dir=self.tmp, initial_run=run.name)
        server = ThreadingHTTPServer(("127.0.0.1", 0), ds.make_handler(state))
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def post(body):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/control", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
                html = r.read().decode("utf-8")
                self.assertIn("EX001", html)
                self.assertIn("chassis_move.py", html)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state") as r:
                self.assertEqual(json.loads(r.read())["active_run"], run.name)
            status, body = post({"action": "select_demo", "demo": "demo3"})
            self.assertEqual((status, body["state"]["selected_demo"]), (200, "demo3"))
            status, body = post({"action": "start", "demo": "demo1"})          # no confirmation
            self.assertEqual(status, 400)
            self.assertIn("确认", body["error"])
            status, body = post({"action": "reset"})
            self.assertEqual(status, 400)
            self.assertIn("确认", body["error"])
            status, body = post({"action": "chassis_move", "direction": "backward", "mm": 50, "execute": True})
            self.assertEqual(status, 400)
            self.assertIn("确认", body["error"])
            status, _ = post({"action": "pause"})
            self.assertEqual(status, 400)
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(f"http://127.0.0.1:{port}/../dashboard_server.py")
        finally:
            server.shutdown()
            server.server_close()

    def test_chassis_runner_precheck_execute_and_cancel(self):
        script = self.tmp / "fake_chassis_move.py"
        script.write_text(textwrap.dedent("""
            import argparse, json, sys, time
            p = argparse.ArgumentParser()
            p.add_argument("direction")
            p.add_argument("--mm", type=int, default=50)
            p.add_argument("--degrees", type=int, default=10)
            p.add_argument("--execute", action="store_true")
            p.add_argument("--container", default="x")
            args = p.parse_args()
            if not args.execute:
                print(json.dumps({"status": "ready", "action": "/backup", "direction": args.direction,
                                  "quantity": args.mm / 1000, "unit": "m"}), flush=True)
                sys.exit(0)
            if args.direction == "forward":
                print("底盘操作未完成。当前原厂导航模式 2，请先开启带避障模式", flush=True)
                sys.exit(1)
            try:
                time.sleep(10)
            except KeyboardInterrupt:
                sys.exit(130)
        """))
        chassis = ChassisRunner(python=sys.executable, script=script)
        state = ds.DashboardState(runs_dir=self.tmp, chassis=chassis)

        with self.assertRaisesRegex(ValueError, "20–200"):
            state.chassis_move("backward", mm=5, execute=False)
        with self.assertRaisesRegex(ValueError, "确认"):
            state.chassis_move("backward", mm=50, execute=True, confirm=False)

        state.chassis_move("backward", mm=50, execute=False)
        for _ in range(60):
            if not chassis.active:
                break
            time.sleep(0.05)
        self.assertEqual(chassis.view()["phase"], "ready")
        self.assertEqual(chassis.view()["last_result"]["action"], "/backup")

        state.chassis_move("forward", mm=50, execute=True, confirm=True)
        for _ in range(60):
            if not chassis.active:
                break
            time.sleep(0.05)
        self.assertEqual(chassis.view()["phase"], "error")
        self.assertIn("模式 2", chassis.view()["error"])

        state.chassis_move("backward", mm=50, execute=True, confirm=True)
        self.assertTrue(chassis.active)
        state.chassis_cancel()
        for _ in range(60):
            if not chassis.active:
                break
            time.sleep(0.05)
        self.assertEqual(chassis.view()["phase"], "cancelled")


if __name__ == "__main__":
    unittest.main()
