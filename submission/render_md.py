"""Validate demos_submission.json against the rules and render a readable Markdown copy.

Usage: python3 render_md.py demos_submission.json demos_submission.md

Checks (from the official rules):
  - at most 5 demos
  - every atomic action code is in the Appendix I library
  - each demo has at least 5 distinct atomic actions
  - each demo has: task description, props with size/material/color/photo,
    execution steps (video section only if provided)
"""
import json
import sys

LIB = {"M1", "M2", "M3", "M4", "G1", "G2", "G3", "P1", "P2", "P3", "F1", "F2", "F3", "F4", "F5",
       "C1", "C2", "C3", "T1", "T2", "T3", "D1", "D2", "D3", "D4", "L1", "L2", "L3",
       "M_Mem1", "M_Mem2", "M_Mem3", "H1", "H2"}

src, dst = sys.argv[1], sys.argv[2]
d = json.load(open(src, encoding="utf-8"))
errs = []
if len(d["demos"]) > 5:
    errs.append("more than 5 demos")

out = ["# Demo 方案提交 / Demo Proposals", "", f"**{d['competition']}**", "",
       f"队伍 / Team：{d['team']['name']}　联系邮箱 / Email：{d['team']['contact_email']}", "",
       "| 角色 / Role | 姓名 / Name | 电话 / Phone |", "|---|---|---|"] + [
       f"| {m['role']} | {m['name']} | {m['phone']} |" for m in d["team"]["members"]] + ["",
       "| 编号 | Demo | 难度 | 原子动作（去重） |", "|---|---|---|---|"]
sim_note = d.get("simulation")
for x in d["demos"]:
    ids = x["distinct_action_ids"]
    used = {a["action_id"] for a in x["atomic_actions"]}
    bad = used - LIB
    if bad:
        errs.append(f"{x['demo_id']}: codes not in library {sorted(bad)}")
    if set(ids) != used:
        errs.append(f"{x['demo_id']}: distinct_action_ids mismatch {sorted(set(ids) ^ used)}")
    if len(used) < 5:
        errs.append(f"{x['demo_id']}: fewer than 5 distinct atomic actions")
    for p in x["props"]:
        for k in ("size", "material", "color", "photo"):
            if not p.get(k):
                errs.append(f"{x['demo_id']} prop {p['no']}: missing {k}")
    if not x["execution_steps"]["zh"]:
        errs.append(f"{x['demo_id']}: no execution steps")
    out.append(f"| {x['demo_id']} | {x['name_zh']}<br>{x['name_en']} | {x['difficulty_level']} | "
               f"{len(used)} 个：{' '.join(ids)} |")

if sim_note:
    out += ["", "**仿真说明 / Simulation**", "", sim_note["zh"], "", sim_note["en"]]
import os
base = os.path.dirname(os.path.abspath(src))
for x in d["demos"]:
    v = x.get("video")
    if v:
        for k in ("file", "run_log"):
            if not os.path.exists(os.path.join(base, v[k])):
                errs.append(f"{x['demo_id']}: video {k} missing: {v[k]}")
    out += ["", "---", "", f"## {x['demo_id']}（{x['difficulty_level']}）：{x['name_zh']}", f"## {x['name_en']}", "",
            "### 1. 任务描述 / Task description", "", x["task_description"]["zh"], "", x["task_description"]["en"], "",
            "### 2. 道具列表 / Required objects and props", "",
            "| 序号 | 名称 / Name | 数量 | 尺寸 / Size | 材质 / Material | 颜色 / Color | 照片 / Photo |",
            "|---|---|---|---|---|---|---|"]
    for p in x["props"]:
        out.append(f"| {p['no']} | {p['name_zh']}<br>{p['name_en']} | {p['qty']} | {p['size']} | {p['material']} | {p['color']} | `{p['photo']}` |")
    out += ["", "### 3. 任务执行步骤 / Task execution steps", ""]
    for i, (zh, en) in enumerate(zip(x["execution_steps"]["zh"], x["execution_steps"]["en"]), 1):
        out += [f"{i}. {zh}", f"   {en}"]
    out += ["", "**原子动作拆解 / Atomic-action breakdown**", "",
            "| 步 | 原子动作 | 执行臂 | 动作说明 | 物理介质 | 精度要求 | 精度修正 |",
            "|---|---|---|---|---|---|---|"]
    for a in x["atomic_actions"]:
        pc = a["precision_correction"]
        out.append(f"| {a['step']} | **{a['action_id']}** {a['action_name']} | {a['arm']} | {a['description']} | "
                   f"{a['physical_medium']} | {pc['tolerance']} | {pc['correction']} |")
    if x.get("loop"):
        out += ["", f"循环：{x['loop']}"]
    g = x["generalization"]
    out += ["", "**泛化能力 / Generalization**", "",
            f"- 位置泛化：{g['position']}", f"- 人为干扰：{g['human_disturbance']}", f"- 视觉与背景：{g['visual_background']}",
            "", f"**作业空间与安全 / Workspace and safety**：{x['workspace_and_safety']}"]
    if x.get("video"):
        v = x["video"]
        out += ["", "### 4. 任务执行视频 / Execution video", "", v["type"], "",
                f"- 视频 / Video：`{v['file']}`", f"- 运行记录 / Run log：`{v['run_log']}`", "",
                v["description"]["zh"], "", v["description"]["en"]]

open(dst, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("errors:", errs or "none")
