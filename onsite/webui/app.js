(() => {
  const COLOR_HEX = {
    red: "#ef4444", black: "#1f2937", "earth-yellow": "#d4b483", yellow: "#eab308", purple: "#8b5cf6",
    "light purple": "#a78bfa", green: "#22c55e", blue: "#38bdf8", white: "#f8fafc", pink: "#f472b6", orange: "#f97316",
  };
  const PHASE_TEXT = {
    review: "查看记录", live: "正在运行（终端/其他会话启动）", idle: "空闲", starting: "启动中", homing: "回零中", running: "运行中", stopping: "停止中",
    completed: "Agent 判定完成", stopped: "已停止", ended: "已结束",
  };
  const ACTIVE = new Set(["starting", "homing", "running", "stopping", "live"]);
  const D4_BLIND_INSTRUCTION = "单手掀开大毛巾，把它放在远离收纳盒的一侧。观察原来被遮住的区域，把新露出的物品放进收纳盒。保持原本露在外面的物品不动。";
  const HOLD_TEXT = {
    arm_select: "选臂", grasp: "抓取核对", wrong_roll: "拿错卷", drop: "就地放下", placement: "入盒复核",
    extra: "盒内多卷", final: "最终检查", scene_plan: "重读场景",
  };

  let latest = null;
  let pendingOperation = null;
  let filter = "all";
  let zoomedCam = null;
  let lastCamKey = "";
  let polling = false;
  let pollDisconnected = false;
  const caseDrafts = new Map();
  let draftDemoId = readDraft("demo");

  function readDraft(key) {
    if (caseDrafts.has(key)) return caseDrafts.get(key);
    try { return localStorage.getItem(`ex001-draft:${key}`); } catch { return null; }
  }

  function saveDraft(key, value) {
    caseDrafts.set(key, value);
    try { localStorage.setItem(`ex001-draft:${key}`, value); } catch { /* Keep the draft in this tab. */ }
  }

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  const fmtTime = (ts) => (ts ? new Date(ts * 1000).toLocaleTimeString("zh-CN", { hour12: false }) : "");
  const num = (v, d = 3) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "--" : Number(v).toFixed(d));

  async function control(action, payload = {}) {
    const res = await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, ...payload }),
    });
    const data = await res.json();
    if (data.state) render(data.state);
    if (!data.ok && data.error) showError(data.error);
    return data;
  }

  function showError(text) {
    const box = $("errorBanner");
    box.textContent = text;
    box.classList.toggle("hidden", !text);
  }

  // ---------------------------------------------------------------- header and run controls
  function renderHeader(s) {
    const run = s.runner || {};
    const session = s.robot_session || {};
    const owner = {
      dashboard: "看板",
      terminal: "终端",
      native: "官方客户端",
    }[session.source] || "现场";
    const operation = session.operation === "reset" ? "回零" : session.operation?.toUpperCase();
    const phase = !run.active && session.busy ? (operation === "回零" ? "homing" : "live") : s.status;
    $("statusDot").className = "brand-dot " + (ACTIVE.has(phase) ? "running" : phase === "ended" ? "paused" : "");
    let statusDetail = "";
    if (session.busy) statusDetail = `${owner} · ${operation || "检测到会话"}`;
    if ((!session.busy || session.source === "dashboard") &&
        (run.operation === "reset" || (!run.run_dir && run.phase === "ended"))) {
      const lastLine = run.output?.at(-1);
      statusDetail = lastLine && !lastLine.startsWith("$ ") ? lastLine : statusDetail || "正在启动";
    }
    if (session.error) statusDetail = session.error;
    $("subtitleBar").textContent = `记录: ${s.active_run}` + (statusDetail ? ` · ${statusDetail}` : "");
    const pill = $("pillStatus");
    pill.textContent = `状态: ${session.source === "native" ? "检测到官方客户端会话" : PHASE_TEXT[phase] || phase}`;
    pill.className = "pill " + (ACTIVE.has(phase) ? "ok" : phase === "ended" ? "warn" : "");

    const hold = s.hold;
    $("pillHold").textContent = hold ? `保持: ${HOLD_TEXT[hold.reason] || hold.reason}` : "保持: 无";
    $("pillHold").className = "pill " + (hold ? "warn" : "");

    const t = s.topics || {};
    const ph = $("pillHealth");
    ph.textContent = t.estop ? "急停触发" : t.healthy === true ? "设备健康: OK" : t.healthy === false ? "设备故障" : "设备健康: 无数据";
    ph.className = "pill " + (t.estop || t.healthy === false ? "danger" : t.healthy === true ? "ok" : "");

    $("pillTimer").textContent = s.elapsed_s !== null && s.elapsed_s !== undefined ? `${num(s.elapsed_s, 0)}s / ${s.budget_s}s` : "--";
    $("activeGoalText").textContent = s.goal || "--";

    const blocked = !!(run.active || session.busy || session.error);
    $("btnStart").disabled = !!(run.active || session.error || (session.busy && session.source !== "native"));
    $("btnStart").textContent = session.source === "native" ? "结束旧会话并开跑" : "▶ 开跑";
    $("btnReset").disabled = blocked;
    $("btnStop").disabled = !run.active || run.phase === "stopping" || run.operation === "reset";
    $("btnForce").classList.toggle("hidden", !run.can_force);
    if (document.activeElement !== $("optFollow")) $("optFollow").checked = !!s.follow_live;

    const lr = s.live_ros || {};
    const rl = s.ros_live || {};
    $("rosStatusText").textContent = rl.error && s.camera_mode === "live" ? rl.error : lr.telemetry ? `ROS2 话题已读取 (${fmtTime(lr.polled_at)})` : lr.error ? `ROS2: ${lr.error}` : "";
    if (s.last_error) showError(s.last_error);
  }

  function renderDemos(s) {
    const box = $("demoButtons");
    if (!s.demos.some((d) => d.id === draftDemoId)) draftDemoId = s.selected_demo;
    const sig = s.demos.map((d) => d.id).join("|") + draftDemoId;
    if (box.dataset.sig !== sig) {
      box.dataset.sig = sig;
      box.innerHTML = "";
      for (const d of s.demos) {
        const b = document.createElement("button");
        b.className = "demo-btn" + (draftDemoId === d.id ? " active" : "");
        b.innerHTML = `<span class="d-num">[${d.index}] ${esc(d.code)}</span><span class="d-name">${esc(d.title_zh)}</span>`;
        b.title = d.goal;
        b.onclick = () => {
          draftDemoId = d.id;
          saveDraft("demo", d.id);
          renderDemos(latest);
        };
        box.appendChild(b);
      }
    }
    const active = s.demos.find((d) => d.id === draftDemoId);
    $("demoShortDesc").textContent = active ? active.short_zh : "";
    renderCaseDraft(active);
  }

  function renderCaseDraft(demo) {
    const cases = demo?.cases || [];
    $("draftTask").classList.toggle("hidden", !cases.length);
    if (!cases.length) return;
    const pick = $("draftCase");
    const signature = JSON.stringify([demo.id, cases]);
    if (pick.dataset.sig === signature) return;
    pick.dataset.sig = signature;
    pick.innerHTML = "";
    if (demo.id === "new-demo4") pick.add(new Option("盲测（未知摆场）", "blind"));
    cases.forEach((_, i) => pick.add(new Option(`A 榜 Case ${i + 1}`, String(i + 1))));
    pick.add(new Option("自定义指令", ""));
    const saved = readDraft(`case:${demo.id}`);
    pick.value = Array.from(pick.options).some((option) => option.value === saved) ? saved : String(Math.min(3, cases.length));
    const instruction = $("draftInstruction");
    const draftKey = () => `instruction:${demo.id}:${pick.value}`;
    const showDraft = () => {
      const preset = pick.value === "blind" ? D4_BLIND_INSTRUCTION : cases[Number(pick.value) - 1] || "";
      instruction.value = readDraft(draftKey()) ?? preset;
    };
    pick.onchange = () => {
      saveDraft(`case:${demo.id}`, pick.value);
      showDraft();
    };
    instruction.oninput = () => saveDraft(draftKey(), instruction.value);
    showDraft();
  }

  function renderRuns(s) {
    const sel = $("runSelect");
    const sig = s.runs.map((r) => r.name).join("|");
    if (sel.dataset.sig !== sig) {
      sel.dataset.sig = sig;
      sel.innerHTML = s.runs
        .map((r) => `<option value="${esc(r.name)}">${r.live ? "● " : ""}${esc(r.name)}${r.release ? ` · ${esc(r.release.replace("2026-11-27-", ""))}` : ""}${r.has_agent_log ? "" : "（无 agent 日志）"}</option>`)
        .join("");
    }
    if (document.activeElement !== sel) sel.value = s.active_run;

    const stageSel = $("stageSelect");
    const stageSig = s.stages.map((x) => x.name).join("|");
    if (stageSel.dataset.sig !== stageSig) {
      stageSel.dataset.sig = stageSig;
      stageSel.innerHTML = s.stages.map((x, i) => `<option value="${i}">${i + 1}. ${esc(x.name)}</option>`).join("");
    }
    stageSel.value = String(s.stage_index || 0);
    $("stageMeta").textContent = s.stages.length ? `帧: ${s.current_stage} (${(s.stage_index || 0) + 1}/${s.stages.length})` : "本轮没有快照帧";
  }

  // ---------------------------------------------------------------- cameras
  function refreshCameras(s, force = false) {
    const cam4 = $("cam4Source").value;
    const cmap = $("depthCmap").value;
    const avail = new Set(s.available_cameras || []);
    $("cam4Title").textContent = { agent_frame: "Agent 检查画面", head_depth: "头部深度", chassis: "底盘前视" }[cam4];
    const age = ((s.ros_live || {}).camera_age_s || {}).front;
    $("liveBadge").textContent = s.camera_mode === "live" && (s.ros_live || {}).ok
      ? `● 实时 ROS${age !== undefined ? ` · ${age}s` : ""}` : s.live_camera ? "● 实时（传感器桥）" : "记录帧";
    if (document.activeElement !== $("camMode")) $("camMode").value = s.camera_mode || "record";
    $("camMode").querySelector('option[value="live"]').disabled = !(s.ros_live || {}).enabled;
    const ds = s.depth_stats || {};
    $("metaCam4").textContent =
      cam4 === "head_depth" && ds.median_mm ? `有效 ${ds.valid_pct}% · 中位 ${ds.median_mm} mm`
        : avail.has(cam4) ? "" : "本轮没有这一路";
    const live = s.live_camera || ACTIVE.has(s.status) || (s.camera_mode === "live" && (s.ros_live || {}).ok);
    const key = `${s.active_run}|${s.current_stage}|${cam4}|${cmap}|${(s.audit_summary || {}).total_chunks}`;
    if (!force && !live && key === lastCamKey) return;
    lastCamKey = key;
    const tick = Date.now();
    $("imgFront").src = `/api/camera/front?t=${tick}`;
    $("imgLeft").src = `/api/camera/left_wrist?t=${tick}`;
    $("imgRight").src = `/api/camera/right_wrist?t=${tick}`;
    $("imgCam4").src = `/api/camera/${cam4}?colormap=${cmap}&t=${tick}`;
    if (zoomedCam) $("modalImg").src = `/api/camera/${zoomedCam === "cam4" ? cam4 : zoomedCam}?colormap=${cmap}&t=${tick}`;
  }

  // ---------------------------------------------------------------- agent record
  function spark(canvas, series, opts = {}) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    const vals = series.filter((v) => v !== null && v !== undefined && !Number.isNaN(v));
    if (vals.length < 2) return;
    const lo = opts.lo ?? Math.min(...vals), hi = opts.hi ?? Math.max(...vals);
    const span = hi - lo || 1;
    for (const [y, color] of opts.lines || []) {
      ctx.strokeStyle = color; ctx.setLineDash([3, 3]); ctx.beginPath();
      const yy = h - 2 - ((y - lo) / span) * (h - 4);
      ctx.moveTo(0, yy); ctx.lineTo(w, yy); ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.strokeStyle = opts.color || "#38bdf8"; ctx.lineWidth = 1.5; ctx.beginPath();
    series.forEach((v, i) => {
      if (v === null || v === undefined) return;
      const x = (i / (series.length - 1)) * w;
      const y = h - 2 - ((Math.min(hi, Math.max(lo, v)) - lo) / span) * (h - 4);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  }

  function renderThinking(s) {
    const th = s.thinking || {};
    $("thinkingSource").textContent = th.source === "none"
      ? ((s.llm_calls || []).length ? "Agent 事件尚未写出，DeepSeek 调用见下方" : "本轮没有 agent 事件记录")
      : `数据源: ${th.source} · 运行 ${s.active_run || "--"}`;
    $("currentSubInstr").textContent = th.current_instruction || "--";
    const last = (s.audit_summary || {}).latest || {};
    $("latencyPills").textContent = last.index !== undefined
      ? `#${last.index} · Agent ${last.agent_ms ?? "--"} ms · WALL-X ${last.wallx_ms ?? "--"} ms · Relay ${last.relay_ms ?? "--"} ms` : "";

    $("cardBars").innerHTML = (th.card_order || []).length
      ? th.card_order.map((c) => `<span class="color-chip"><span class="color-swatch" style="background:${COLOR_HEX[c] || "#94a3b8"}"></span>${esc(c)}</span>`).join("")
      : `<span class="muted">未读取</span>`;
    $("itemChips").innerHTML = (th.items || [])
      .map((it) => `<span class="item-chip ${esc(it.status)}">${esc(it.name)} · ${esc(it.status)}</span>`)
      .join("") || `<span class="muted">还没有计划</span>`;

    const llm = th.llm_seconds || [];
    spark($("llmSpark"), llm, { lo: 0, hi: Math.max(30, ...llm), color: "#f59e0b", lines: [[10, "#334155"], [30, "#7f1d1d"]] });
    $("llmText").textContent = llm.length ? `最近 ${num(llm[llm.length - 1], 1)} s · 最长 ${num(Math.max(...llm), 1)} s` : "";

    const diag = $("vlmDiagBox");
    const r = th.vlm_diagnosis && th.vlm_diagnosis.result;
    diag.classList.toggle("hidden", !r);
    if (r) diag.innerHTML = `<strong>画面诊断 (${fmtTime(th.vlm_diagnosis.t)})</strong><div>${esc(r.seen)}</div><div class="mono">ready=${r.ready} · card=${esc(JSON.stringify(r.card_order || []))} · next=${esc(r.next_action)}</div>`;

    const events = (th.events || []).filter((e) => filter === "all" || e.category === filter);
    $("thinkingStream").innerHTML = events.slice().reverse().map((ev) => {
      const parts = [];
      if (ev.seen) parts.push(`<div>${esc(ev.seen)}</div>`);
      if (ev.notes) parts.push(`<div><strong>说明:</strong> ${esc(ev.notes)}</div>`);
      if (ev.instruction) parts.push(`<div class="mono"><strong>指令:</strong> ${esc(ev.instruction)}</div>`);
      if (ev.command) parts.push(`<div class="mono"><strong>纠正:</strong> ${esc(ev.command)}</div>`);
      if (ev.bars) parts.push(`<div class="mono"><strong>色条:</strong> ${esc(ev.bars.join(" → "))}</div>`);
      if (ev.reason) parts.push(`<div><strong>原因:</strong> ${esc(ev.reason)}</div>`);
      if (ev.error) parts.push(`<div class="mono err-text">${esc(ev.error)}</div>`);
      const qa = ev.answers && typeof ev.answers === "object"
        ? `<div class="qa-grid">${Object.entries(ev.answers).map(([k, v]) => `<span class="qa-pill ${v ? "yes" : "no"}" title="${esc((ev.questions || {})[k] || k)}">${esc(k)}: ${v ? "是" : "否"}</span>`).join("")}</div>` : "";
      const body = parts.join("") || `<pre class="kv-pre">${esc(JSON.stringify(Object.fromEntries(Object.entries(ev).filter(([k]) => !["t", "event", "category"].includes(k))), null, 1))}</pre>`;
      return `<article class="thought-card phase-${esc(ev.category)}">
        <div class="thought-head"><span class="phase-badge">${esc(ev.event)}</span>
        <span class="muted mono">${ev.chunk !== undefined ? `chunk ${ev.chunk} · ` : ""}${ev.llm_s ? `${ev.llm_s}s · ` : ""}${fmtTime(ev.t)}</span></div>
        <div class="thought-body">${body}${qa}</div></article>`;
    }).join("") || `<div class="muted">没有符合条件的事件</div>`;
  }

  // ---------------------------------------------------------------- DeepSeek calls (llm_log.jsonl)
  const llmOpen = new Set();
  function renderLlm(s) {
    const calls = s.llm_calls || [];
    const pending = calls.filter((c) => c.status === "pending").length;
    const done = calls.filter((c) => c.seconds !== undefined && c.seconds !== null);
    const avg = done.length ? done.reduce((a, c) => a + c.seconds, 0) / done.length : null;
    $("llmSummary").textContent = calls.length
      ? `${calls.length} 次调用${pending ? ` · ${pending} 次等待中` : ""}${avg !== null ? ` · 平均 ${num(avg, 1)} s` : ""}`
      : "本轮还没有 DeepSeek 调用记录";
    $("llmStream").innerHTML = calls.slice().reverse().map((c) => {
      const state = c.status === "pending" ? `<span class="llm-state pending">等待中 ${num(c.waiting_s, 0)} s</span>`
        : c.status === "error" ? `<span class="llm-state error">失败 ${num(c.seconds, 1)} s</span>`
        : `<span class="llm-state ok">${num(c.seconds, 1)} s</span>`;
      const retries = (c.retries || []).length ? `<div class="mono err-text">重试: ${esc(c.retries.join("; "))}</div>` : "";
      const open = llmOpen.has(c.id);
      const reply = c.status === "error" ? `<div class="mono err-text">${esc(c.error || "")}</div>`
        : c.content ? `<pre class="llm-reply">${esc(c.content)}</pre>` : "";
      const more = open ? `${c.reasoning ? `<div class="llm-label">推理</div><pre class="llm-reason">${esc(c.reasoning)}</pre>` : ""}
        <div class="llm-label">提示</div><pre class="llm-reason">${esc(c.prompt || "")}</pre>` : "";
      return `<article class="llm-card" data-id="${esc(c.id)}">
        <div class="thought-head"><span class="phase-badge">${esc(c.purpose || "DeepSeek")}</span>${state}
        <span class="muted mono">${fmtTime(c.t)}</span><button class="btn btn-xs llm-toggle">${open ? "收起" : "推理/提示"}</button></div>
        ${retries}${reply}${more}</article>`;
    }).join("") || "";
    $("llmStream").querySelectorAll(".llm-toggle").forEach((b) => (b.onclick = () => {
      const id = b.closest(".llm-card").dataset.id;
      llmOpen.has(id) ? llmOpen.delete(id) : llmOpen.add(id);
      if (latest) renderLlm(latest);
    }));
  }

  // ---------------------------------------------------------------- key events and sensors
  function renderKeyEvents(s) {
    const rows = s.key_events || [];
    $("keyEventCount").textContent = `${rows.length} 条`;
    $("keyEventsBody").innerHTML = rows.slice().reverse().map((k) => {
      const f = Object.entries(k.fields).map(([a, b]) => `${esc(a)}=${esc(typeof b === "object" ? JSON.stringify(b) : b)}`).join("  ");
      return `<tr class="ke-${esc(k.category)}"><td>${fmtTime(k.t)}</td><td>${esc(k.label)}</td><td>${f}</td></tr>`;
    }).join("") || `<tr><td colspan="3" class="muted">本轮没有记录关键事件</td></tr>`;
  }

  function renderSensors(s) {
    const sv = s.sensors || {};
    const head = (sv.ros || {}).head || sv.head;
    $("sensorMeta").textContent = (sv.ros ? "实时 ROS · " : sv.live ? "传感器桥在线 · " : "") + (head ? `头部俯仰 ${num(head.pitch, 3)} rad` : "本轮没有传感器记录");
    const grid = $("sensorGrid");
    const arms = ["left", "right"];
    if (!grid.dataset.ready) {
      grid.dataset.ready = "1";
      grid.innerHTML = arms.map((a) => `
        <div class="sensor-card">
          <div class="sensor-title">${a === "left" ? "左" : "右"}爪</div>
          <div class="mono" id="jawText-${a}">--</div>
          <canvas class="spark" id="jawSpark-${a}" width="300" height="40"></canvas>
          <div class="mono muted" id="wrenchText-${a}">--</div>
          <canvas class="spark" id="wrenchSpark-${a}" width="300" height="30"></canvas>
        </div>`).join("");
    }
    for (const a of arms) {
      const rosJaw = ((sv.ros || {}).jaw || {})[a];
      const jaw = rosJaw || (sv.jaw || {})[a], wr = (sv.wrench || {})[a], hist = (sv.history || {})[a] || [];
      const pos = jaw ? Number(jaw.pos) : null;
      const verdict = pos === null ? "" : pos >= 0.25 ? "张开" : pos >= 0.03 ? "夹着东西（开口停在卷宽）" : "合拢（空）";
      $(`jawText-${a}`).textContent = jaw ? `开口 ${num(jaw.pos, 3)} · 力矩 ${num(jaw.eff, 2)} · ${verdict}` : "无夹爪数据";
      $(`wrenchText-${a}`).textContent = wr ? `外力 Δ|F| ${num(wr.delta_norm, 1)} N（相对开局零点）` : "无外力数据";
      spark($(`jawSpark-${a}`), hist.map((p) => p[1]), { lo: -0.02, hi: 0.6, color: "#22c55e", lines: [[0.03, "#334155"], [0.25, "#334155"]] });
      spark($(`wrenchSpark-${a}`), hist.map((p) => p[3]), { lo: 0, color: "#a78bfa" });
    }
  }

  // ---------------------------------------------------------------- bottom tabs
  function renderBottom(s) {
    const t = s.topics || {};
    const vec = (a) => (Array.isArray(a) ? a.slice(0, 3).map((v) => num(v)).join(", ") : "--");
    $("quickTelemetrySummary").textContent = `EE_L [${vec(t.left_ee?.position)}] · EE_R [${vec(t.right_ee?.position)}] · Lift ${t.lift_m ?? "--"} m`;

    const logs = s.logs || {};
    $("rawLogsContainer").innerHTML = Object.entries(logs)
      .map(([name, txt]) => `<div class="raw-log-item"><strong>${esc(name)}</strong><pre class="mono">${esc(txt)}</pre></div>`)
      .join("") || `<div class="muted">本轮没有文本日志</div>`;
    $("cmdHistoryList").innerHTML = (s.command_history || [])
      .map((h) => `<div>[${fmtTime(h.t)}] <strong>${esc(h.action)}</strong> ${esc(h.detail)}</div>`).join("") || `<div class="muted">--</div>`;

    const aud = s.audit_summary || {};
    $("auditLatestSummary").innerHTML = `<div class="muted">动作块 <strong>${aud.total_chunks || 0}</strong></div>`;
    $("auditTableBody").innerHTML = (aud.recent_chunks || []).slice().reverse().map((c) => `
      <tr><td>${c.index}</td><td>${esc(c.instruction)}</td><td>${c.agent_ms ?? "--"}</td><td>${c.wallx_ms ?? "--"}</td>
      <td>${c.relay_ms ?? "--"}</td><td>${c.adjusted ? "是" : ""}</td>
      <td>L [${(c.left_grip_curve || []).join(", ")}]<br>R [${(c.right_grip_curve || []).join(", ")}]</td></tr>`).join("")
      || `<tr><td colspan="7" class="muted">没有动作审计记录</td></tr>`;

    $("topicsGrid").innerHTML = (t.source_groups || []).map((g) => `
      <div class="topic-group-card"><div><div class="topic-group-title">${esc(g.script)}</div><div class="topic-group-role">${esc(g.role)}</div></div>
      ${(g.topics || []).map((tp) => `<div class="topic-item"><div class="topic-item-head"><span class="topic-name">${esc(tp.topic)}</span>
      <span class="fresh-badge ${tp.fresh ? "ok" : "stale"}">${tp.fresh ? "有数据" : "无"}</span></div>
      <div class="muted">${esc(tp.msg_type)}</div><pre class="kv-pre">${esc(JSON.stringify(tp.fields, null, 2))}</pre></div>`).join("")}</div>`).join("");

    const card = (title, obj) => `<div class="ee-card"><h4>${title}</h4><pre class="kv-pre">${esc(obj ? JSON.stringify(obj, null, 2) : "无数据")}</pre></div>`;
    $("eeSummaryCards").innerHTML = card("左臂末端", t.left_ee) + card("右臂末端", t.right_ee)
      + card("升降与头部", { lift_m: t.lift_m, head_yaw_pitch: t.head_pose, sync_gap_ms: t.sync_gap_ms });
    $("jointsTableBody").innerHTML = (t.joints || []).map((j) => {
      const pct = Math.min(100, Math.max(0, ((Number(j.position || 0) + 3.14) / 6.28) * 100));
      return `<tr><td>${esc(j.name)}</td><td>${j.position ?? "--"}</td><td><div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div></td><td>${j.velocity ?? "--"}</td><td>${j.effort ?? "--"}</td></tr>`;
    }).join("") || `<tr><td colspan="5" class="muted">当前帧没有关节快照</td></tr>`;
  }

  function renderChassis(s) {
    const ch = s.chassis || {};
    const phaseMap = {
      idle: "空闲", checking: "预检中", moving: "移动中", ready: "预检就绪",
      complete: "完成", cancelled: "已中止", error: "受阻/失败",
    };
    const pill = $("chassisPhasePill");
    pill.textContent = phaseMap[ch.phase] || ch.phase || "空闲";
    pill.className = "pill " + (ch.phase === "moving" || ch.phase === "complete" || ch.phase === "ready"
      ? "ok" : ch.phase === "checking" ? "warn" : ch.phase === "error" ? "danger" : "");

    const session = s.robot_session || {};
    const busy = !!(ch.active || (s.runner || {}).active || session.busy);
    ["btnChassisFwd", "btnChassisBack", "btnChassisLeft", "btnChassisRight", "btnChassisCheck"].forEach((id) => {
      $(id).disabled = busy && id !== "btnChassisCheck" ? true : !!ch.active;
    });
    $("btnChassisCancel").classList.toggle("hidden", !ch.active);

    const noLocalDocker = !(s.ros_live || {}).enabled;
    $("chassisSshWrap").classList.toggle("hidden", !noLocalDocker);
    if (noLocalDocker && (s.chassis_ssh || {}).host && !$("chassisSshHost").value) {
      $("chassisSshHost").value = s.chassis_ssh.host;
    }

    const txt = $("chassisStatusText");
    if (ch.error) {
      txt.textContent = ch.error;
      txt.className = "mono chassis-status err-text";
    } else if (ch.last_result) {
      const r = ch.last_result;
      txt.textContent = r.status === "complete"
        ? `完成 ${r.direction}: 实测 ${r.measured} ${r.unit}`
        : `就绪 ${r.direction}: 目标 ${r.quantity} ${r.unit} (${r.action})`;
      txt.className = "mono chassis-status";
    } else if (ch.active) {
      txt.textContent = `${ch.execute ? "执行中" : "预检中"}: ${ch.direction} ${ch.amount}${ch.unit === "deg" ? "°" : " mm"}...`;
      txt.className = "mono chassis-status";
    } else {
      txt.textContent = "仅在原厂带避障模式 (mode=1) 下允许执行";
      txt.className = "mono chassis-status";
    }
  }

  function render(s) {
    latest = s;
    renderHeader(s);
    renderDemos(s);
    renderRuns(s);
    renderChassis(s);
    refreshCameras(s);
    renderThinking(s);
    renderLlm(s);
    renderKeyEvents(s);
    renderSensors(s);
    renderBottom(s);
  }

  async function poll() {
    if (polling) return;
    polling = true;
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (pollDisconnected) {
        pollDisconnected = false;
        showError("");
      }
      render(data);
    } catch (e) {
      pollDisconnected = true;
      showError("无法连接监控服务：" + e);
    } finally {
      polling = false;
    }
  }

  // ---------------------------------------------------------------- events
  function bind() {
    $("btnStart").onclick = () => {
      const d = (latest?.demos || []).find((x) => x.id === draftDemoId);
      if (!d || $("btnStart").disabled) return;
      const seconds = Number($("optSeconds").value) || 480;
      const no_home = $("optNoHome").checked;
      const no_sensors = $("optNoSensors").checked;
      const replace_native = latest?.robot_session?.source === "native";
      const options = { action: "start", demo: d.id, seconds, no_home, no_sensors, replace_native };
      const confirmTask = $("confirmTask");
      confirmTask.classList.toggle("hidden", !d.cases?.length);
      if (d.cases?.length) {
        const instruction = $("draftInstruction").value.trim();
        if (!instruction) { showError("请先填写下一轮指令"); return; }
        const caseNumber = Number($("draftCase").value);
        if (caseNumber > 0 && instruction === d.cases[caseNumber - 1]) options.case = caseNumber;
        else options.instruction = instruction;
        confirmTask.textContent = instruction;
      }
      pendingOperation = options;
      $("confirmTitle").textContent = `开跑 ${d.code} ${d.title_zh}`;
      $("confirmDetail").textContent = `限时 ${seconds} s` + (no_home ? " · 跳过回零" : " · 开跑前自动回零")
        + (no_sensors ? " · 不接传感器桥" : "");
      $("confirmScene").classList.remove("hidden");
      $("confirmPrevious").textContent = replace_native ? "先正常结束占用控制器的原厂会话" : "WebUI 已结束上一轮";
      $("confirmOk").textContent = replace_native ? "确认结束旧会话并开跑" : "都已确认，开跑";
      $("confirmModal").classList.remove("hidden");
    };
    $("btnReset").onclick = () => {
      pendingOperation = { action: "reset" };
      $("confirmTask").classList.add("hidden");
      $("confirmTitle").textContent = "手动回零确认";
      $("confirmPrevious").textContent = "WebUI 已结束上一轮";
      $("confirmScene").classList.add("hidden");
      $("confirmDetail").textContent = "调用原厂回零，完成后停在零位。";
      $("confirmOk").textContent = "都已确认，回零";
      $("confirmModal").classList.remove("hidden");
    };
    $("confirmCancel").onclick = () => {
      pendingOperation = null;
      $("confirmModal").classList.add("hidden");
    };
    $("confirmOk").onclick = async () => {
      if (!pendingOperation) return;
      const { action, ...options } = pendingOperation;
      pendingOperation = null;
      $("confirmModal").classList.add("hidden");
      showError("");
      await control(action, { ...options, confirm: true });
    };
    $("btnStop").onclick = () => control("stop");
    $("btnForce").onclick = () => {
      if (confirm("强制结束 run_demo.py？客户端可能来不及 STOP/CLOSE，之后必须在 WebUI 确认机器人已停。")) control("stop", { force: true });
    };

    const requestChassis = (direction, execute) => {
      const mm = Number($("chassisMm").value) || 50;
      const degrees = Number($("chassisDeg").value) || 10;
      const sshRaw = ($("chassisSshHost").value || "").trim();
      const payload = { direction, mm, degrees, execute };
      if (sshRaw) payload.ssh_host = sshRaw;
      if (!execute) return control("chassis_move", payload);
      if ($("chassisQuickExec").checked) return control("chassis_move", { ...payload, confirm: true });
      const labels = { forward: "前进", backward: "后退", left: "左转", right: "右转" };
      const qty = direction === "left" || direction === "right" ? `${degrees}°` : `${mm} mm`;
      pendingOperation = { action: "chassis_move", ...payload };
      $("confirmTask").classList.add("hidden");
      $("confirmTitle").textContent = `底盘${labels[direction]}确认 (${qty})`;
      $("confirmPrevious").textContent = "已核对周围无障碍物，底盘移动路径净空";
      $("confirmScene").classList.add("hidden");
      $("confirmDetail").textContent = `将通过原厂导航接口执行 ${direction} ${qty}，移动中可随时点“中止”。`;
      $("confirmOk").textContent = "确认移动底盘";
      $("confirmModal").classList.remove("hidden");
    };
    $("btnChassisFwd").onclick = () => requestChassis("forward", true);
    $("btnChassisBack").onclick = () => requestChassis("backward", true);
    $("btnChassisLeft").onclick = () => requestChassis("left", true);
    $("btnChassisRight").onclick = () => requestChassis("right", true);
    $("btnChassisCheck").onclick = () => requestChassis("backward", false);
    $("btnChassisCancel").onclick = () => control("chassis_cancel");

    $("btnPollRos").onclick = () => control("poll_ros");
    $("btnVlmDiagnose").onclick = async () => {
      const b = $("btnVlmDiagnose");
      b.disabled = true; b.textContent = "🧠 诊断中…";
      try { await control("vlm_diagnose"); } finally { b.disabled = false; b.textContent = "🧠 画面诊断"; }
    };
    $("optFollow").onchange = () => control("follow_live", { on: $("optFollow").checked });
    $("runSelect").onchange = () => control("select_run", { run: $("runSelect").value });
    $("stageSelect").onchange = () => control("select_stage", { index: Number($("stageSelect").value) });
    $("btnPrevStage").onclick = () => control("select_stage", { index: Math.max(0, Number($("stageSelect").value || 0) - 1) });
    $("btnNextStage").onclick = () => control("select_stage", { index: Number($("stageSelect").value || 0) + 1 });
    $("cam4Source").onchange = () => latest && refreshCameras(latest, true);
    $("camMode").onchange = () => control("camera_mode", { mode: $("camMode").value });
    $("depthCmap").onchange = () => latest && refreshCameras(latest, true);

    $("thinkingFilters").querySelectorAll(".tab-btn").forEach((b) => (b.onclick = () => {
      $("thinkingFilters").querySelectorAll(".tab-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      filter = b.dataset.filter;
      if (latest) renderThinking(latest);
    }));
    $("bottomTabs").querySelectorAll(".tab-btn").forEach((b) => (b.onclick = () => {
      $("bottomTabs").querySelectorAll(".tab-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      ["logs", "audit", "topics", "joints"].forEach((t) => $(`tab-${t}`).classList.toggle("hidden", t !== b.dataset.tab));
    }));

    document.querySelectorAll(".cam-card").forEach((card) => (card.querySelector(".cam-frame").onclick = () => {
      zoomedCam = card.dataset.cam;
      $("modalTitle").textContent = card.querySelector(".cam-title").textContent;
      $("zoomModal").classList.remove("hidden");
      if (latest) refreshCameras(latest, true);
    }));
    const closeZoom = () => { zoomedCam = null; $("zoomModal").classList.add("hidden"); };
    $("modalClose").onclick = closeZoom;
    $("modalBackdrop").onclick = closeZoom;
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { closeZoom(); $("confirmModal").classList.add("hidden"); }
    });
  }

  bind();
  poll();
  setInterval(poll, 1200);
})();
