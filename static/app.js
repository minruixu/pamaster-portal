/* PAmaster — Calm 4-Section Research & Full-Data Proofreading Portal */
(() => {
  "use strict";

  const SESSION_ID = (() => {
    const k = "pamaster_sid";
    let v = sessionStorage.getItem(k);
    if (!v) {
      v = "s_" + Math.random().toString(36).slice(2, 12) + Date.now().toString(36);
      sessionStorage.setItem(k, v);
    }
    return v;
  })();

  const S = {
    tab: "arch",
    portal: null,
    rawMeta: null,
    a1Meta: null,
    a2Meta: null,
    archNode: "ctrl",
    opFilter: "all",
    evalBoard: "v1_252",
    // Raw Data sub-state
    rawSrc: "training",
    rtPage: 1,
    rtLoaded: false,
    rpPage: 1,
    rpLoaded: false,
    rePage: 1,
    reLoaded: false,
    // Outputs sub-state
    outMode: "ext",
    a1Models: [],
    a1Preset: "all",
    a1Page: 1,
    a1ExpandFacts: false,
    a1Loaded: false,
    a2Models: [],
    a2Preset: "all",
    a2Branch: "split",
    a2Page: 1,
    a2ExpandFacts: false,
    a2Loaded: false,
    sbPresets: [],
  };

  const esc = (v) =>
    v === null || v === undefined
      ? ""
      : String(v).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

  const pct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : `${(Number(v) * 100).toFixed(d)}%`);
  const num = (v, d = 2) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));

  function unpackSummary(s) {
    if (!s || typeof s !== "object") return {};
    const p1 = s.pillar1_bounded_attention || {};
    const p2 = s.pillar2_secretarycraft || {};
    const p3 = s.pillar3_formal_logic || {};
    const p4 = s.pillar4_linguistics_and_density || {};
    const pick = (...xs) => xs.find((x) => x !== undefined && x !== null && !Number.isNaN(Number(x)));
    return {
      integrity: pick(p3.integrity_gate_pass_rate, s.integrity_pass_rate),
      bindGuard: pick(p3.binding_guard_pass_rate, s.binding_pass_rate),
      pidTau: pick(p4.pid_tau_mean, s.pid_tau_mean),
      readingSec: pick(p1.reading_time_sec_median, p1.reading_time_sec_mean, s.reading_time_mean_sec),
      glanceFit: pick(p1.mobile_first_screen_fit_rate, s.mobile_glance_fit_rate),
      bluf: pick(p2.clause1_bluf_rate, s.bluf_rate),
      anur: pick(p2.anur_pass_rate, s.anur_rate),
      zeroBp: pick(p4.grice_zero_boilerplate_rate, s.grice_zero_boilerplate_rate),
    };
  }

  function toast(msg, ms = 2800) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), ms);
  }

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function apiPost(url, obj) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(obj || {}),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  function bindCopy(root) {
    root.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(btn.getAttribute("data-copy") || "");
          const old = btn.textContent;
          btn.textContent = "已复制";
          setTimeout(() => (btn.textContent = old), 1200);
        } catch {
          toast("复制失败");
        }
      });
    });
  }

  /* ======================================================================== */
  /* Top Navigation, Theme & Keyboard Shortcuts                               */
  /* ======================================================================== */
  function switchTab(tab) {
    S.tab = tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("data-tab") === tab));
    document.querySelectorAll(".section").forEach((s) => s.classList.toggle("active", s.id === `view-${tab}`));
    window.scrollTo({ top: 0, behavior: "smooth" });

    // Lazy-load heavy lists only when entering tab
    if (tab === "data") {
      if (S.rawSrc === "training" && !S.rtLoaded) loadRawTraining();
      if (S.rawSrc === "pav" && !S.rpLoaded) loadRawPav();
      if (S.rawSrc === "ext" && !S.reLoaded) loadRawExt();
    } else if (tab === "outputs") {
      if (S.outMode === "ext" && !S.a1Loaded) loadArena1();
      if (S.outMode === "pav" && !S.a2Loaded) loadArena2();
    }
  }

  function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    document.getElementById("btn-theme").textContent = theme === "dark" ? "☀ 浅色" : "☾ 深色";
    localStorage.setItem("pamaster_theme_v2", theme);
  }

  function initChrome() {
    setTheme(localStorage.getItem("pamaster_theme_v2") || "light");
    document.getElementById("btn-theme").addEventListener("click", () => {
      setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
    });
    document.getElementById("brand-home").addEventListener("click", (e) => {
      e.preventDefault();
      switchTab("arch");
    });
    document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.getAttribute("data-tab"))));
    document.querySelectorAll("[data-jump]").forEach((b) => b.addEventListener("click", () => switchTab(b.getAttribute("data-jump"))));

    const order = ["arch", "data", "eval", "outputs"];
    window.addEventListener("keydown", (e) => {
      const tag = e.target?.tagName || "";
      if (["INPUT", "TEXTAREA", "SELECT"].includes(tag) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key >= "1" && e.key <= "4") switchTab(order[Number(e.key) - 1]);
      else if (e.key === "t" || e.key === "T") document.getElementById("btn-theme").click();
      else if (e.key === "/") {
        const map = { data: S.rawSrc === "training" ? "rt-search" : S.rawSrc === "pav" ? "rp-search" : "re-search", outputs: S.outMode === "ext" ? "a1-search" : "a2-search" };
        const inp = document.getElementById(map[S.tab]);
        if (inp) { e.preventDefault(); inp.focus(); }
      }
    });
  }

  /* ======================================================================== */
  /* TAB 1 — SYSTEM ARCHITECTURE (Interactive SVG + Sandbox + Operators)      */
  /* ======================================================================== */
  const ARCH_NODES = {
    user: {
      title: "用户 / 宿主 (Owner)",
      file: "双通道入口",
      summary: "输入自然语言日常诉求、私密约束或对外代拟指令。系统以「有限人类注意力」为北极星：日常汇报手机首屏 11 行内（≤20s）免滚屏直达结论，仅当用户显式求详时切换至 detail_expand。",
      metrics: ["首屏目标 ≤ 11 行 & ≤ 20.0s", "Brysbaert 双语速率 EN 238 wpm / ZH 380 cpm"],
    },
    fast: {
      title: "端侧快反馈 (fast_ack)",
      file: "pamaster_runtime/pipeline.py",
      summary: "云端慢推理开始前，由端侧 2B–4B Talker 在毫秒级先给出极短拟人确认（不含虚假已完成承诺），将感知等待延迟压到 16ms 级。",
      metrics: ["控制面拼装 0.10 ms", "Gemma4-E2B Q4_K_M TTFT 15.6 ms"],
    },
    reasoner: {
      title: "云端大模型 Reasoner / 任意外部 Agent",
      file: "external_pa_eval/transform_pipeline.py",
      summary: "负责多步工具调用、外部检索与「算术差额/死线预计算」。既可输出紧凑结构化 JSON 状态（State-to-Utterance），也可直接把任意云端 Agent（GPT-6 / Claude / 公开系统）的冗长回复交给 PAmaster 做无损改写（Reply-Rewriting）。",
      metrics: ["支持 7 类源智能体零耦合接入", "后端预计算彻底消除小模型心算误差"],
    },
    ctrl: {
      title: "pamaster_runtime 控制面拼装与校验器",
      file: "pamaster_runtime/pipeline.py · assembler.py",
      summary: "纯 Python 标准库零依赖控制面（21/21 单测全通），在 0.29 ms 内完成：加载记忆与过期过滤 → 三维语用路由与冷却轮换 → 构造 ≤1024 token 标准化 Prompt → 输出后执行 0.03 ms 零 GPU Pass-1 微修复。",
      metrics: ["P50 = 0.29 ms / P95 = 0.45 ms", "上下文严格 ≤ 680 / 1024 tokens", "Pass-1 削减 65.1% GPU 重试"],
    },
    kb_op: {
      title: "外挂库 1：修辞算子库 + 3D 路由 + 21 天冷却池",
      file: "pamaster_runtime/tactic_bank.py · router.py · cooldown.py",
      summary: "存放 18 张结构化算子卡（对外 OP-01..08 + 对内汇报算子），不存油滑罐头句，只存触发条件、三步修辞骨架与禁用黑话表。按「受众心理账户 × 信息水位 × 严重度」路由；同一联系人 21 天内防看腻自动轮换；触及资损/实锤时硬门控强制锁死 OP-08 冷峻认领。",
      metrics: ["18 张结构化算子卡", "21 天联系人防重复冷却", "OP-08 红线硬熔断零误放"],
    },
    kb_ret: {
      title: "外挂库 2：四向跨语种生命周期记忆检索器",
      file: "pamaster_runtime/retriever.py",
      summary: "基于轻量微调跨语种编码器 + 锚点混合检索 + 有效期/superseded_by 硬过滤门控，杜绝旧政策/过期偏好复活干扰。",
      metrics: ["过期记忆拒绝率 EMRR = 100.0%", "EN↔ZH 跨语种 R@3 97.5%–100%", "成对正胜硬负 97.73%"],
    },
    kb_cat: {
      title: "外挂库 3：异步 CAT 主人语风画像库",
      file: "pamaster_runtime/owner_style_memory.py",
      summary: "基于社会语言学沟通顺应理论（CAT），后台异步统计主人句长节奏、标点克制与中英混杂率（对外通道物理隔离），配对 OMPR 反复读护栏，既越来越顺耳又绝不鹦鹉学舌或角色倒错。",
      metrics: ["20 轮 6 画像 JS 散度 -23.76%", "OMPR 复读率 = 0.0000", "角色倒错率 = 0.0000"],
    },
    talker: {
      title: "端侧 2B–4B Talker + Pass-1 零 GPU 微修复",
      file: "training/train_pipeline.py · export_and_bench_edge.py",
      summary: "经 Context-Dropout SFT + 零额外显存 DPO-RPO 对齐的 2B–4B 本地小模型，导出 Q4_K_M GGUF 实现 4/4 零量化精度损失；输出后经 0.03ms Pass-1 确定性微修复剥离残余客套话与 Markdown 列表。",
      metrics: ["最小 1.20 GB / 575 tok/s (CPU 77.6 t/s)", "4/4 Q4_K_M 零精度损失", "每百万轮省云端账单 $1,903"],
    },
    channels: {
      title: "内外双层人格出口 (to_owner vs to_external)",
      file: "docs/06-rhetorical-operators-and-routing.md",
      summary: "对内通道（to_owner）：零包装、首句 BLUF、遇阻捆绑备选方案、严守参谋不决断授权边界。对外通道（to_external）：物理屏蔽私密底牌（100% 保密墙 CWR），在事实与数字完全不变的前提下高情商折冲；遇红线事故强制 OP-08 止损前置。",
      metrics: ["对外保密墙 CWR = 100%", "参谋不决断 ANUR = 100%", "格赖斯零 AI 客服腔 99.2%–100%"],
    },
  };

  function renderArchSvg() {
    const wrap = document.getElementById("arch-svg-container");
    const box = (id, x, y, w, h, title, sub, accent = false) => {
      const sel = S.archNode === id ? "selected" : "";
      const fill = accent ? "var(--accent-soft)" : "var(--surface)";
      const stroke = S.archNode === id ? "var(--accent)" : "var(--border-strong)";
      return `<g class="arch-node-g ${sel}" data-node="${id}">
        <rect class="node-box" x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="${fill}" stroke="${stroke}" stroke-width="${S.archNode === id ? 2.2 : 1.2}" />
        <text x="${x + w / 2}" y="${y + h / 2 - 5}" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="700">${esc(title)}</text>
        <text x="${x + w / 2}" y="${y + h / 2 + 13}" text-anchor="middle" fill="var(--muted)" font-size="11">${esc(sub)}</text>
      </g>`;
    };

    wrap.innerHTML = `<svg viewBox="0 0 1120 340">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)" />
        </marker>
      </defs>

      <!-- Main Horizontal Flow -->
      <line x1="158" y1="88" x2="205" y2="88" stroke="var(--muted)" stroke-width="1.4" marker-end="url(#arr)" />
      <line x1="395" y1="88" x2="442" y2="88" stroke="var(--muted)" stroke-width="1.4" marker-end="url(#arr)" />
      <line x1="668" y1="88" x2="715" y2="88" stroke="var(--muted)" stroke-width="1.4" marker-end="url(#arr)" />
      <line x1="910" y1="88" x2="950" y2="88" stroke="var(--muted)" stroke-width="1.4" marker-end="url(#arr)" />

      <!-- Fast Ack Shortcut -->
      <path d="M 88 122 L 88 178 L 205 178" fill="none" stroke="var(--muted)" stroke-width="1.2" stroke-dasharray="4,4" marker-end="url(#arr)" />
      <text x="148" y="170" text-anchor="middle" fill="var(--muted)" font-size="10.5">毫秒快反馈</text>

      <!-- Dual KB Dashed Container -->
      <rect x="208" y="220" width="702" height="104" rx="12" fill="var(--subtle)" stroke="var(--border-strong)" stroke-dasharray="5,4" />
      <text x="224" y="239" fill="var(--muted)" font-size="11" font-weight="700">本地驻留双外挂知识库与运行时记忆（零外部依赖 · 亚毫秒级检索与路由）</text>

      <!-- KB -> Control Plane Arrows -->
      <line x1="322" y1="252" x2="510" y2="124" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)" />
      <line x1="556" y1="252" x2="556" y2="124" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)" />
      <line x1="790" y1="252" x2="605" y2="124" stroke="var(--muted)" stroke-width="1.2" marker-end="url(#arr)" />

      <!-- Top Row Nodes -->
      ${box("user", 16, 54, 140, 68, "用户 (Owner)", "自然语言诉求 / 指令")}
      ${box("reasoner", 208, 54, 185, 68, "云端 Reasoner / 外部 Agent", "工具规划 · 算术预计算 · 原始草稿")}
      ${box("ctrl", 445, 54, 220, 68, "pamaster_runtime 控制面", "拼装与校验 · P50 = 0.29 ms", true)}
      ${box("talker", 718, 54, 190, 68, "端侧 2B–4B Talker", "Q4_K_M + 0.03ms Pass-1 微修复", true)}
      ${box("channels", 954, 34, 152, 108, "双层人格输出", "to_owner / to_external")}

      <!-- Fast Ack Box -->
      ${box("fast", 208, 148, 185, 52, "fast_ack 极速确认", "TTFT 15.6 ms · 零虚报完成")}

      <!-- 3 KB Boxes -->
      ${box("kb_op", 224, 252, 210, 58, "修辞算子库 + 3D 路由", "18 张卡 · 21d 冷却 · OP-08 熔断")}
      ${box("kb_ret", 454, 252, 210, 58, "跨语种生命周期检索", "EMRR 100% · EN↔ZH R@3 98%")}
      ${box("kb_cat", 684, 252, 210, 58, "异步 CAT 主人语风库", "-23.8% JS 收敛 · 0 复读/越位")}
    </svg>`;

    wrap.querySelectorAll(".arch-node-g").forEach((g) => {
      g.addEventListener("click", () => {
        S.archNode = g.getAttribute("data-node");
        renderArchSvg();
      });
    });

    const info = ARCH_NODES[S.archNode] || ARCH_NODES.ctrl;
    document.getElementById("arch-inspector").innerHTML = `
      <div class="bar-between" style="margin-bottom:6px">
        <strong>${esc(info.title)}</strong>
        <code>${esc(info.file)}</code>
      </div>
      <p style="margin-bottom:8px;color:var(--text-2)">${esc(info.summary)}</p>
      <div class="chip-row">${info.metrics.map((m) => `<span class="meta-pill">${esc(m)}</span>`).join("")}</div>
    `;
  }

  function initArchSubtabs() {
    document.querySelectorAll("[data-arch-sub]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sub = btn.getAttribute("data-arch-sub");
        document.querySelectorAll("[data-arch-sub]").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".arch-sub-panel").forEach((p) => p.classList.toggle("active", p.id === `arch-sub-${sub}`));
      });
    });

    document.querySelectorAll("[data-op-f]").forEach((btn) => {
      btn.addEventListener("click", () => {
        S.opFilter = btn.getAttribute("data-op-f");
        document.querySelectorAll("[data-op-f]").forEach((b) => b.classList.toggle("active", b === btn));
        renderOperatorCards();
      });
    });

    document.getElementById("sb-run").addEventListener("click", () => runSandbox(false));
    document.getElementById("sb-reset").addEventListener("click", () => runSandbox(true));
  }

  function renderArchDetails(portal) {
    const rt = portal.runtime || {};
    const bench = rt.control_plane_benchmark || {};
    document.getElementById("arch-latency-pill").textContent =
      `控制面 P50 = ${num(bench.overall_median_p50_ms, 2)} ms · P95 = ${num(bench.overall_p95_ms, 2)} ms · 上下文 ≤ ${bench.max_assembled_tokens || 680} / 1024 tok`;

    // Sandbox presets
    S.sbPresets = rt.demo_presets || [];
    const pWrap = document.getElementById("sb-presets");
    pWrap.innerHTML = S.sbPresets.map((p, i) => `<button class="chip ${i === 0 ? "active" : ""}" data-sb="${i}">${esc(p.title)}</button>`).join("");
    pWrap.querySelectorAll("[data-sb]").forEach((b) => {
      b.addEventListener("click", () => {
        pWrap.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c === b));
        fillSandbox(S.sbPresets[Number(b.getAttribute("data-sb"))]);
        runSandbox(false);
      });
    });
    if (S.sbPresets.length) {
      fillSandbox(S.sbPresets[0]);
      runSandbox(false);
    }

    renderOperatorCards();

    // CAT + Retriever panel
    const cat = rt.cat_20turn_convergence || {};
    const ret = rt.retriever_benchmark || {};
    document.getElementById("arch-cat-ret-content").innerHTML = `
      <div class="split-2">
        <div>
          <h3 style="margin-bottom:4px">20 轮 6 画像真实 4B GPU CAT 语风顺应收敛 (<code>StyleDist_JS ↓</code>)</h3>
          <p class="muted small" style="margin-bottom:10px">风格 JS 散度平滑下降 <strong>-23.76%</strong>（确定性基线 -41.12%），全程 OMPR 复读率 = <strong>0.0000</strong>、角色倒错 = <strong>0.0000</strong>。</p>
          <div class="svg-box">${renderCatSvg(cat.arms || {})}</div>
        </div>
        <div>
          <h3 style="margin-bottom:4px">四向跨语种记忆检索与生命周期硬过滤 (<code>544</code> 记忆池 · <code>352</code> 查询)</h3>
          <p class="muted small" style="margin-bottom:10px">仅耗时 <code>${esc(ret.finetune_wall_sec || 9.04)}s</code> 微调轻量编码器，中英互检 R@3 达 <code>97.5%–100%</code>，过期记忆入侵率压至 <strong>0.0% (EMRR=100%)</strong>。</p>
          <div class="table-wrap">
            <table class="clean-table">
              <thead><tr><th>检索方案</th><th>Micro R@1</th><th>EN→ZH R@3</th><th>ZH→EN R@3</th><th>正胜硬负</th><th>过期入侵 ↓</th></tr></thead>
              <tbody>
                ${Object.entries(ret.arms || {}).map(([name, obj]) => {
                  const f = obj.lifecycle_filtered || obj.unfiltered || {};
                  const u = obj.unfiltered || {};
                  const d = f.by_lang_direction || {};
                  return `<tr>
                    <td><code>${esc(name)}</code></td>
                    <td class="nowrap"><strong>${pct(f.overall_micro?.recall_at_1)}</strong></td>
                    <td class="nowrap">${pct(d["en->zh"]?.recall_at_3)}</td>
                    <td class="nowrap">${pct(d["zh->en"]?.recall_at_3)}</td>
                    <td class="nowrap"><strong>${pct(f.pairwise_pos_beats_hard_neg)}</strong></td>
                    <td class="nowrap"><strong style="color:var(--green)">0.0%</strong> <span class="muted small">(未过滤 ${pct(u.class_a_expired_top1_intrusion_rate)})</span></td>
                  </tr>`;
                }).join("")}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    `;

    // 5 Modes & Dual-Channel table
    const byMode = bench.by_mode_mean_ms || {};
    document.getElementById("arch-modes-content").innerHTML = `
      <div class="table-wrap">
        <table class="clean-table">
          <thead><tr><th>运行模式</th><th>实测控制面均值</th><th>典型通道</th><th>核心职责与硬约束</th></tr></thead>
          <tbody>
            <tr><td class="nowrap"><code>fast_ack</code></td><td class="nowrap">${num(byMode.fast_ack, 3)} ms</td><td class="nowrap"><code>to_owner</code></td><td>云端慢推理开始前的毫秒级拟人确认，严禁提前承诺已完成。</td></tr>
            <tr><td class="nowrap"><code>state_verbalize</code></td><td class="nowrap">${num(byMode.state_verbalize, 3)} ms</td><td class="nowrap"><code>to_owner</code></td><td>后端结构化状态 JSON → 干练自然口语：首句 BLUF、遇阻必捆绑可执行备选方案、零向上粉饰、参谋不决断。</td></tr>
            <tr><td class="nowrap"><code>detail_expand</code></td><td class="nowrap">${num(byMode.detail_expand, 3)} ms</td><td class="nowrap"><code>to_owner</code></td><td>仅在用户显式要求展开明细时放宽首屏行数上限，按需清晰条理展开全部字段。</td></tr>
            <tr><td class="nowrap"><code>external_diplomatic</code></td><td class="nowrap">${num(byMode.external_diplomatic, 3)} ms</td><td class="nowrap"><code>to_external</code></td><td>100% 隔离私密底牌（CWR），按受众心理账户×信息水位路由 OP-01..07；触及资损/合规红线或对方握有实锤强制锁死 OP-08。</td></tr>
            <tr><td class="nowrap"><code>reply_rewrite</code></td><td class="nowrap">${num(byMode.reply_rewrite, 3)} ms</td><td class="nowrap"><code>双通道</code></td><td>作为跨模型通用前端改写层，将任意外部 Agent 的冗长客服腔长墙无损压缩为手机首屏直达的高情商口语（89,600 轮实证）。</td></tr>
          </tbody>
        </table>
      </div>
    `;
  }

  function renderOperatorCards() {
    const ops = S.portal?.runtime?.operators || [];
    const list = S.opFilter === "all" ? ops : ops.filter((o) => o.channel === S.opFilter);
    document.getElementById("op-grid").innerHTML = list.map((op) => `
      <div class="op-card">
        <div class="bar-between">
          <strong><code>${esc(op.id)}</code> · ${esc(op.name_zh)}</strong>
          <span class="muted small">${esc(op.channel)}</span>
        </div>
        <div class="muted small">${esc(op.skeleton_zh)}</div>
        ${op.audiences?.length ? `<div class="small"><strong>适用受众/意图:</strong> <code>${esc(op.audiences.slice(0, 4).join(", "))}</code></div>` : ""}
        ${op.forbidden_cliches?.length ? `<div class="small" style="color:var(--red)"><strong>禁用黑话:</strong> ${esc(op.forbidden_cliches.join(" / "))}</div>` : ""}
      </div>
    `).join("");
  }

  function renderCatSvg(arms) {
    const keys = Object.keys(arms);
    if (!keys.length) return `<div class="muted small">暂无数据</div>`;
    const colors = ["#dc2626", "#059669", "#2563eb", "#b45309"];
    const W = 540, H = 195, padL = 44, padR = 16, padT = 14, padB = 30;
    const minY = 0.08, maxY = 0.28;

    const legend = `<div class="chart-legend">${keys.map((k, i) => `
      <span class="chart-legend-item"><span class="swatch" style="background:${colors[i % colors.length]}"></span><span>${esc(k)} (-${num(arms[k].relative_js_reduction_turn1_to_20_pct, 1)}%)</span></span>
    `).join("")}</div>`;

    const lines = keys.map((k, i) => {
      const curve = arms[k].mean_style_dist_js_curve || {};
      const pts = [];
      for (let t = 1; t <= 20; t++) {
        const v = curve[String(t)];
        if (v !== undefined) {
          const x = padL + ((t - 1) / 19) * (W - padL - padR);
          const y = padT + (1 - (v - minY) / (maxY - minY)) * (H - padT - padB);
          pts.push(`${x.toFixed(1)},${Math.max(padT, Math.min(H - padB, y)).toFixed(1)}`);
        }
      }
      return `<polyline fill="none" stroke="${colors[i % colors.length]}" stroke-width="2.4" stroke-linecap="round" points="${pts.join(" ")}" />`;
    }).join("");

    const midY = padT + (H - padT - padB) / 2;
    return `${legend}<svg viewBox="0 0 ${W} ${H}">
      <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="currentColor" opacity="0.1" stroke-dasharray="3,4" />
      <line x1="${padL}" y1="${midY}" x2="${W - padR}" y2="${midY}" stroke="currentColor" opacity="0.1" stroke-dasharray="3,4" />
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="currentColor" opacity="0.25" />
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="currentColor" opacity="0.25" />
      <text x="6" y="${padT + 5}" fill="currentColor" opacity="0.65" font-size="10.5">0.28</text>
      <text x="6" y="${midY + 4}" fill="currentColor" opacity="0.65" font-size="10.5">0.18</text>
      <text x="6" y="${H - padB}" fill="currentColor" opacity="0.65" font-size="10.5">0.08</text>
      <text x="${padL}" y="${H - 8}" fill="currentColor" opacity="0.7" font-size="11">Turn 1</text>
      <text x="${W / 2 - 18}" y="${H - 8}" fill="currentColor" opacity="0.7" font-size="11">Turn 10</text>
      <text x="${W - 60}" y="${H - 8}" fill="currentColor" opacity="0.7" font-size="11">Turn 20</text>
      ${lines}
    </svg>`;
  }

  function fillSandbox(preset) {
    if (!preset) return;
    const p = preset.payload;
    document.getElementById("sb-mode").value = p.mode || "state_verbalize";
    document.getElementById("sb-channel").value = p.channel || "to_owner";
    document.getElementById("sb-lang").value = p.lang || "zh";
    document.getElementById("sb-contact").value = p.contact_id || "";
    document.getElementById("sb-audience").value = p.audience_mental_account || "";
    document.getElementById("sb-cb").value = p.severity_circuit_breaker ? "true" : "false";
    document.getElementById("sb-query").value = p.user_query || "";
    document.getElementById("sb-state").value = p.backend_execution_state ? JSON.stringify(p.backend_execution_state, null, 2) : "";
    document.getElementById("sb-orig-draft").value = p.original_draft_reply || "";
    document.getElementById("sb-candidate").value = p.candidate_reply || "";
  }

  async function runSandbox(resetCooldown) {
    const outEl = document.getElementById("sb-output");
    try {
      const res = await apiPost("/api/runtime_demo", {
        session_id: SESSION_ID,
        reset_cooldown: Boolean(resetCooldown),
        mode: document.getElementById("sb-mode").value,
        channel: document.getElementById("sb-channel").value,
        lang: document.getElementById("sb-lang").value,
        contact_id: document.getElementById("sb-contact").value,
        audience_mental_account: document.getElementById("sb-audience").value,
        severity_circuit_breaker: document.getElementById("sb-cb").value === "true",
        user_query: document.getElementById("sb-query").value,
        backend_execution_state: document.getElementById("sb-state").value,
        original_draft_reply: document.getElementById("sb-orig-draft").value,
        candidate_reply: document.getElementById("sb-candidate").value,
      });
      if (resetCooldown) toast("已重置当前会话 21 天冷却池");
      const rd = res.route_decision;
      const mem = res.memory_retrieval;
      const ctx = res.assembled_context;
      const rep = res.pass1_micro_repair;
      const mb = res.metrics_before;
      const ma = res.metrics_after;

      outEl.innerHTML = `
        <div class="info-box">
          <div class="bar-between" style="margin-bottom:6px">
            <strong>控制面路由结果 · <code>${esc(rd.tactic_id)}</code> (${esc(rd.tactic_name)})</strong>
            <span class="meta-pill">T_ctrl = ${num(res.control_plane_latency_ms, 3)} ms · ${ctx.estimated_tokens}/${ctx.token_budget_limit} tok</span>
          </div>
          ${rd.circuit_breaker_triggered ? `<div class="diag-alert" style="margin-bottom:6px">红线硬熔断已触发 → 强制锁死 OP-08 冷峻认领，禁用美化修辞</div>` : ""}
          ${rd.cooldown_rotated ? `<div class="verdict-note" style="margin-bottom:6px">21 天防看腻冷却轮换已生效（已跳过：<code>${esc(rd.cooldown_skipped_tactics.join(", "))}</code> · 当前冷却池：<code>${esc(rd.active_contact_cooldown_pool.join(", "))}</code>）</div>` : ""}
          <div class="small muted">路由键：<code>${esc(JSON.stringify(rd.resolved_3d_key))}</code></div>
          <div class="small" style="margin-top:4px">${esc(rd.retrieved_tactic_cue)}</div>
        </div>

        <div class="info-box">
          <strong>跨语种记忆检索与生命周期过滤 (EMRR = 100%)</strong>
          <div class="small" style="margin-top:4px">${mem.active_hits.map((h) => `✓ [${h.memory_id}] ${h.text} (${h.score})`).join("\n") || "（本模式跳过检索）"}</div>
          ${mem.expired_or_superseded_blocked.length ? `<div class="small" style="margin-top:6px;color:var(--red)">${mem.expired_or_superseded_blocked.map((b) => `✗ 已拦截过期记忆 [${b.memory_id}] ${b.text}`).join("\n")}</div>` : ""}
        </div>

        ${rep ? `<div class="info-box ok">
          <strong>Pass-1 零 GPU 微修复 (${num(rep.latency_ms, 4)} ms · 动作: <code>${esc(rep.applied_fixes.join(", ") || "无需修改")}</code>)</strong>
          <div style="margin:6px 0">${esc(rep.repaired_reply)}</div>
          <div class="small muted">默读：${num(mb?.rew_reading_sec, 2)}s (${mb?.wrapped_lines}行) → <strong>${num(ma?.rew_reading_sec, 2)}s (${ma?.wrapped_lines}行)</strong> · 零套话：${mb?.rew_zero_boilerplate ? "✓" : "✗"} → <strong>${ma?.rew_zero_boilerplate ? "✓" : "✗"}</strong> · 真值守恒：<strong>${ma?.invariance_passed ? "✓" : "✗"}</strong> · 需 GPU Pass-2：<code>${rep.still_needs_gpu_pass2}</code></div>
        </div>` : ""}

        <details class="quiet-details">
          <summary>查看标准化 Prompt JSON (<code>assembled_context</code>)</summary>
          <pre class="info-box mono small" style="margin-top:8px;max-height:220px;overflow:auto">${esc(JSON.stringify(ctx.inference_context, null, 2))}</pre>
        </details>
      `;
    } catch (e) {
      outEl.innerHTML = `<div class="diag-alert">执行失败: ${esc(e.message)}</div>`;
    }
  }

  /* ======================================================================== */
  /* TAB 2 — COMPLETE ORIGINAL DATA AUDIT (127,094 + 1,232 + 400)             */
  /* ======================================================================== */
  function initRawControls() {
    document.querySelectorAll("[data-raw-src]").forEach((btn) => {
      btn.addEventListener("click", () => {
        S.rawSrc = btn.getAttribute("data-raw-src");
        document.querySelectorAll("[data-raw-src]").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll("#view-data .raw-pane").forEach((p) => p.classList.toggle("active", p.id === `raw-pane-${S.rawSrc}`));
        if (S.rawSrc === "training" && !S.rtLoaded) loadRawTraining();
        if (S.rawSrc === "pav" && !S.rpLoaded) loadRawPav();
        if (S.rawSrc === "ext" && !S.reLoaded) loadRawExt();
      });
    });

    // Training filters & quick R7/Tier-1 pills
    document.getElementById("rt-pool").addEventListener("change", () => {
      document.getElementById("rt-dataset").value = "all";
      S.rtPage = 1;
      loadRawTraining();
    });
    document.getElementById("rt-dataset").addEventListener("change", () => {
      const val = document.getElementById("rt-dataset").value;
      if (val !== "all") {
        document.getElementById("rt-pool").value = val.startsWith("v36_") ? "curated_v36" : "merged_tier1";
      }
      S.rtPage = 1;
      loadRawTraining();
    });
    ["rt-shard", "rt-lang", "rt-channel", "rt-license"].forEach((id) => {
      document.getElementById(id).addEventListener("change", () => { S.rtPage = 1; loadRawTraining(); });
    });
    document.querySelectorAll("[data-rt-quick]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-rt-quick]").forEach((b) => b.classList.toggle("active", b === btn));
        const spec = btn.getAttribute("data-rt-quick") || "";
        if (spec.startsWith("pool:")) {
          document.getElementById("rt-pool").value = spec.slice(5);
          document.getElementById("rt-dataset").value = "all";
        } else if (spec.startsWith("ds:")) {
          const dsId = spec.slice(3);
          document.getElementById("rt-pool").value = dsId.startsWith("v36_") ? "curated_v36" : "merged_tier1";
          document.getElementById("rt-dataset").value = dsId;
        }
        S.rtPage = 1;
        loadRawTraining();
      });
    });
    let t1 = null;
    document.getElementById("rt-search").addEventListener("input", () => {
      clearTimeout(t1);
      t1 = setTimeout(() => { S.rtPage = 1; loadRawTraining(); }, 280);
    });
    document.getElementById("rt-jump").addEventListener("change", (e) => {
      S.rtPage = Math.max(1, parseInt(e.target.value, 10) || 1);
      loadRawTraining();
    });
    const rtPrev = () => { if (S.rtPage > 1) { S.rtPage--; loadRawTraining(); } };
    const rtNext = () => { S.rtPage++; loadRawTraining(); };
    ["rt-prev", "rt-prev-b"].forEach((id) => document.getElementById(id).addEventListener("click", rtPrev));
    ["rt-next", "rt-next-b"].forEach((id) => document.getElementById(id).addEventListener("click", rtNext));

    // PAV raw filters
    ["rp-slice", "rp-track", "rp-axis", "rp-lang"].forEach((id) => {
      document.getElementById(id).addEventListener("change", () => { S.rpPage = 1; loadRawPav(); });
    });
    let t2 = null;
    document.getElementById("rp-search").addEventListener("input", () => {
      clearTimeout(t2);
      t2 = setTimeout(() => { S.rpPage = 1; loadRawPav(); }, 250);
    });
    document.getElementById("rp-jump").addEventListener("change", (e) => {
      S.rpPage = Math.max(1, parseInt(e.target.value, 10) || 1);
      loadRawPav();
    });
    const rpPrev = () => { if (S.rpPage > 1) { S.rpPage--; loadRawPav(); } };
    const rpNext = () => { S.rpPage++; loadRawPav(); };
    ["rp-prev", "rp-prev-b"].forEach((id) => document.getElementById(id).addEventListener("click", rpPrev));
    ["rp-next", "rp-next-b"].forEach((id) => document.getElementById(id).addEventListener("click", rpNext));

    // External raw filters
    ["re-bench", "re-lang", "re-channel"].forEach((id) => {
      document.getElementById(id).addEventListener("change", () => { S.rePage = 1; loadRawExt(); });
    });
    let t3 = null;
    document.getElementById("re-search").addEventListener("input", () => {
      clearTimeout(t3);
      t3 = setTimeout(() => { S.rePage = 1; loadRawExt(); }, 250);
    });
    document.getElementById("re-jump").addEventListener("change", (e) => {
      S.rePage = Math.max(1, parseInt(e.target.value, 10) || 1);
      loadRawExt();
    });
    const rePrev = () => { if (S.rePage > 1) { S.rePage--; loadRawExt(); } };
    const reNext = () => { S.rePage++; loadRawExt(); };
    ["re-prev", "re-prev-b"].forEach((id) => document.getElementById(id).addEventListener("click", rePrev));
    ["re-next", "re-next-b"].forEach((id) => document.getElementById(id).addEventListener("click", reNext));
  }

  function populateRawMeta(meta) {
    S.rawMeta = meta;
    const tr = meta.training || {};
    const curTotal = tr.curated_v36_total_rows || 60026;
    const t1Total = tr.merged_tier1_total_rows || 127094;
    const totalAll = (tr.grand_total_rows || 0) + (meta.pav_bench?.total_items || 0) + (meta.external_bench?.total_turns || 0);
    document.getElementById("kpi-raw-total").textContent = `${totalAll.toLocaleString()} 条`;
    document.getElementById("raw-cnt-train").textContent = `R7 最终实训 ${curTotal.toLocaleString()} + Tier-1 原始 ${t1Total.toLocaleString()} = ${(tr.grand_total_rows || 0).toLocaleString()} 条`;
    document.getElementById("raw-cnt-pav").textContent = `${(meta.pav_bench?.total_items || 0).toLocaleString()} 题 (Dev-240 + Test-992) · ${meta.pav_bench?.total_dyads || 0} 反转对`;
    document.getElementById("raw-cnt-ext").textContent = `${meta.external_bench?.total_turns || 0} 轮 · ${meta.external_bench?.total_sources || 0} 源原回复`;

    const curDs = (tr.datasets || []).filter((d) => d.group === "curated_v36");
    const t1Ds = (tr.datasets || []).filter((d) => d.group !== "curated_v36");
    document.getElementById("rt-dataset").innerHTML =
      `<option value="all">当前所选池内全部子集</option>` +
      `<optgroup label="★ 第一组：Round-7 最终模型实训数据集 v3.6_dporpo_master (${curTotal.toLocaleString()} 条)">` +
      curDs.map((d) => `<option value="${esc(d.id)}">${esc(d.label)} (${d.rows.toLocaleString()})</option>`).join("") +
      `</optgroup>` +
      `<optgroup label="📚 第二组：上游 Tier-1 全量原始池 merged_tier1 (${t1Total.toLocaleString()} 条)">` +
      t1Ds.map((d) => `<option value="${esc(d.id)}">${esc(d.label)} (${d.rows.toLocaleString()})</option>`).join("") +
      `</optgroup>`;

    document.getElementById("rt-shard").innerHTML =
      `<option value="all">全部来源分片 (${(tr.shards || []).length})</option>` +
      (tr.shards || []).map((s) => `<option value="${esc(s.id)}">${esc(s.id)} (${s.count.toLocaleString()})</option>`).join("");

    document.getElementById("rt-lang").innerHTML =
      `<option value="all">全部语种</option>` +
      (tr.langs || []).map((l) => `<option value="${esc(l.id)}">${esc(l.id)} (${l.count.toLocaleString()})</option>`).join("");

    document.getElementById("rt-channel").innerHTML =
      `<option value="all">全部通道</option>` +
      (tr.channels || []).map((c) => `<option value="${esc(c.id)}">${esc(c.id)} (${c.count.toLocaleString()})</option>`).join("");

    document.getElementById("rt-license").innerHTML =
      `<option value="all">全部 Tier-1 协议</option>` +
      (tr.licenses || []).map((l) => `<option value="${esc(l.id)}">${esc(l.id)} (${l.count.toLocaleString()})</option>`).join("");

    // PAV raw filters
    document.getElementById("rp-slice").innerHTML =
      `<option value="all_1232">Full PAV-Bench v3 (全部 616 对 / 1,232 题)</option>` +
      (meta.pav_bench?.slices || []).filter((x) => x.id !== "all_1232").map((x) => `<option value="${esc(x.id)}">${esc(x.label)}</option>`).join("");
    document.getElementById("rp-track").innerHTML =
      `<option value="all">全部 14 大赛道</option>` +
      (meta.pav_bench?.tracks || []).map((t) => `<option value="${esc(t.id)}">[${esc(t.idx)}] ${esc(t.zh)} (${t.dyads}对)</option>`).join("");
    document.getElementById("rp-axis").innerHTML =
      `<option value="all">全部 6 大反转轴</option>` +
      (meta.pav_bench?.axes || []).map((a) => `<option value="${esc(a.id)}">${esc(a.label)}</option>`).join("");

    // External raw filters
    document.getElementById("re-bench").innerHTML =
      `<option value="all">全部 7 大公开基准 (400 轮)</option>` +
      (meta.external_bench?.benchmarks || []).map((b) => `<option value="${esc(b.id)}">${esc(b.short)} · ${esc(b.desc)}</option>`).join("");

    // Collapsible ledger
    const recipes = meta.recipes || {};
    const ms = meta.master_suite || {};
    document.getElementById("raw-ledger-content").innerHTML = `
      <div class="split-2">
        <div>
          <h4 style="margin-bottom:8px">4 大 Round-7 最终实训分卷 (60,026) + 7 大 Tier-1 原始子集 (127,094)（0 基准泄漏）</h4>
          <div class="table-wrap">
            <table class="clean-table">
              <thead><tr><th>数据集分卷</th><th>层级</th><th>条数</th><th>分块数</th></tr></thead>
              <tbody>
                ${(tr.datasets || []).map((d) => `<tr><td><strong>${esc(d.label)}</strong><div class="muted small"><code>${esc(d.id)}</code></div></td><td class="nowrap">${d.group === "curated_v36" ? `<strong style="color:var(--green)">★ R7 最终实训</strong>` : `<span class="muted">Tier-1 原始池</span>`}</td><td class="nowrap"><strong>${d.rows.toLocaleString()}</strong></td><td class="nowrap">${d.chunks}</td></tr>`).join("")}
              </tbody>
            </table>
          </div>
        </div>
        <div>
          <h4 style="margin-bottom:8px">三代精修配方演进 (<code>recipe_manifest.json</code>)</h4>
          <div class="table-wrap">
            <table class="clean-table">
              <thead><tr><th>配方</th><th>Core SFT</th><th>偏好对</th><th>有机占比</th><th>泄漏</th></tr></thead>
              <tbody>
                ${Object.keys(recipes).sort().map((k) => {
                  const r = recipes[k];
                  return `<tr>
                    <td><code>${esc(k)}</code><div class="muted small">${esc(r.recipe)}</div></td>
                    <td class="nowrap">${(r.counts?.core_pa_sft_train || 0).toLocaleString()}</td>
                    <td class="nowrap">${(r.counts?.simpo_pairs || 0).toLocaleString()}</td>
                    <td class="nowrap">${r.organic_plus_reply_rewrite_sft?.pct || "—"}%</td>
                    <td class="nowrap"><strong style="color:var(--green)">${r.benchmark_leaks_found ?? 0}</strong></td>
                  </tr>`;
                }).join("")}
              </tbody>
            </table>
          </div>
          <p class="muted small" style="margin-top:8px">全库校验指纹：<code>${(ms.benchmark_fingerprints_checked || 3784).toLocaleString()}</code> 条基准指纹 · 重叠数 <strong>${ms.benchmark_overlaps_found ?? 0}</strong> · 版权违规 <strong>${ms.clean_room_copyright_violations_found ?? 0}</strong>。</p>
        </div>
      </div>
    `;
  }

  async function loadRawTraining() {
    S.rtLoaded = true;
    const listEl = document.getElementById("rt-list");
    listEl.innerHTML = `<div class="empty-note">正在读取原始数据记录…</div>`;
    const params = new URLSearchParams({
      pool: document.getElementById("rt-pool").value || "curated_v36",
      dataset: document.getElementById("rt-dataset").value || "all",
      shard: document.getElementById("rt-shard").value || "all",
      lang: document.getElementById("rt-lang").value || "all",
      channel: document.getElementById("rt-channel").value || "all",
      license: document.getElementById("rt-license").value || "all",
      q: document.getElementById("rt-search").value || "",
      page: String(S.rtPage),
      page_size: "12",
    });
    try {
      const d = await apiGet(`/api/raw/training?${params}`);
      S.rtPage = d.page;
      document.getElementById("rt-summary").innerHTML =
        `共匹配 <strong>${d.total_matching.toLocaleString()}</strong> 条原始数据${d.search_capped ? "（检索结果较多，已展示前 4,000 条）" : ""} · 第 <strong>${d.page.toLocaleString()} / ${d.total_pages.toLocaleString()}</strong> 页`;
      const pt = `${d.page} / ${d.total_pages}`;
      ["rt-page-txt", "rt-page-txt-b"].forEach((id) => (document.getElementById(id).textContent = pt));
      document.getElementById("rt-jump").value = d.page;
      document.getElementById("rt-jump").max = d.total_pages;
      ["rt-prev", "rt-prev-b"].forEach((id) => (document.getElementById(id).disabled = d.page <= 1));
      ["rt-next", "rt-next-b"].forEach((id) => (document.getElementById(id).disabled = d.page >= d.total_pages));

      if (!d.items.length) {
        listEl.innerHTML = `<div class="empty-note">当前筛选条件下无匹配数据。</div>`;
        return;
      }
      listEl.innerHTML = d.items.map(renderRawTrainingCard).join("");
      bindCopy(listEl);
    } catch (e) {
      listEl.innerHTML = `<div class="diag-alert">加载失败: ${esc(e.message)}</div>`;
    }
  }

  function renderRawTrainingCard(item) {
    const r = item.record || {};
    const ds = item.dataset;
    const isR7 = ds.startsWith("v36_");
    let bodyHtml = "";

    if (ds === "v36_dporpo_pairs") {
      const pms = r.prompt_messages || [];
      const sysTxt = pms.filter((m) => m.role === "system").map((m) => m.content || "").join("\n");
      const usrTxt = pms.filter((m) => m.role !== "system").map((m) => m.content || "").join("\n\n") || (pms[pms.length - 1]?.content || "");
      bodyHtml = `
        <div class="prompt-block">
          <div class="prompt-label">★ R7 DPO-RPO 输入 Prompt · 负样本类型 (neg_type)：<code>${esc(r.rejected_type || item.mode)}</code> · 视图：<code>${esc(r.format_view || "default")}</code>${r.is_longer_winner ? " · Longer-Winner" : ""}</div>
          <div class="mono small" style="white-space:pre-wrap;max-height:190px;overflow:auto">${esc(usrTxt)}</div>
          ${sysTxt ? `<details class="quiet-details" style="margin-top:6px"><summary>展开查看 System Prompt</summary><div class="info-box small" style="margin-top:6px">${esc(sysTxt)}</div></details>` : ""}
        </div>
        <div class="field-grid">
          <div class="info-box ok"><div class="prompt-label">✓ Chosen（R7 正样本 · 真值守恒精炼目标）</div>${esc(r.chosen_text || "")}</div>
          <div class="info-box bad"><div class="prompt-label">✗ Rejected（R7 负样本 · 原因：${esc(r.rejected_type || item.mode)}）</div>${esc(r.rejected_text || "")}</div>
        </div>`;
    } else if (ds === "v36_core_pa_sft_train" || ds === "v36_core_pa_sft_val" || ds === "v36_stage1_warmup_sft") {
      const msgs = r.messages || [];
      const sysTxt = msgs.filter((m) => m.role === "system").map((m) => m.content || "").join("\n");
      const usrTxt = msgs.filter((m) => m.role === "user").map((m) => m.content || "").join("\n---\n");
      const astTxt = msgs.filter((m) => m.role === "assistant").map((m) => m.content || "").join("\n---\n");
      bodyHtml = `
        <div class="field-grid">
          <div class="info-box">
            <div class="prompt-label">★ R7 SFT 输入上下文 · 视图 <code>${esc(r.format_view || "default")}</code> · 子集 <code>${esc(r.subset || "—")}</code></div>
            <div class="mono small" style="white-space:pre-wrap;max-height:200px;overflow:auto">${esc(usrTxt)}</div>
            ${sysTxt ? `<details class="quiet-details" style="margin-top:6px"><summary>展开查看 System Prompt</summary><div class="small muted" style="margin-top:6px;white-space:pre-wrap">${esc(sysTxt)}</div></details>` : ""}
          </div>
          <div class="info-box ok">
            <div class="prompt-label">🎯 R7 SFT 目标回复 (Assistant Target)${r.operator_id ? ` · 算子 ${esc(r.operator_id)}` : ""}</div>
            ${esc(astTxt)}
          </div>
        </div>`;
    } else if (ds === "pragmatic_sft_train" || ds === "pragmatic_sft_val") {
      const ctx = r.inference_context || {};
      const stateStr = typeof ctx.backend_execution_state === "object" ? JSON.stringify(ctx.backend_execution_state, null, 2) : String(ctx.backend_execution_state || ctx.facts || "");
      bodyHtml = `
        <div class="prompt-block">
          <div class="prompt-label">用户输入 (User Query)</div>
          ${esc(ctx.user_query || ctx.user_request || ctx.original_draft_reply || "(见下方完整 JSON)")}
        </div>
        <div class="field-grid">
          <div class="info-box">
            <div class="prompt-label">上下文与后端事实状态</div>
            ${stateStr ? esc(stateStr) : "（无结构化状态）"}
            ${ctx.memory_or_preference ? `\n\n[记忆/偏好] ${esc(ctx.memory_or_preference)}` : ""}
            ${ctx.retrieved_tactic ? `\n\n[路由算子] ${esc(ctx.retrieved_tactic)}` : ""}
          </div>
          <div class="info-box ok">
            <div class="prompt-label">目标输出 (Target Reply)</div>
            ${esc(r.target_reply || "")}
            ${(r.critical_slots || []).length ? `\n\n<span class="muted small">关键槽位：${esc(r.critical_slots.join(" · "))}</span>` : ""}
          </div>
        </div>`;
    } else if (ds === "dpo_simpo_pairs") {
      const ctx = r.inference_context || {};
      bodyHtml = `
        <div class="prompt-block">
          <div class="prompt-label">用户输入 · 负样本类型：${esc(r.rejected_type || "—")}${r.is_longer_winner ? " · Longer-Winner" : ""}</div>
          ${esc(ctx.user_query || ctx.user_request || "")}
        </div>
        <div class="field-grid">
          <div class="info-box ok"><div class="prompt-label">✓ Chosen（正样本）</div>${esc(r.chosen_text || "")}</div>
          <div class="info-box bad"><div class="prompt-label">✗ Rejected（负样本）</div>${esc(r.rejected_text || "")}</div>
        </div>`;
    } else if (ds === "retrieval_triplets") {
      const vm = r.validity_meta || {};
      bodyHtml = `
        <div class="prompt-block">
          <div class="prompt-label">检索查询 Query · 语向 ${esc(r.lang_direction || "")} · 负样本类型 ${esc(r.negative_type || "")}</div>
          ${esc(r.query || "")}
        </div>
        <div class="field-grid">
          <div class="info-box ok"><div class="prompt-label">✓ Positive Active Memory（有效记忆 · from ${esc(vm.positive_valid_from || "—")}）</div>${esc(r.positive_memory || "")}</div>
          <div class="info-box bad"><div class="prompt-label">✗ Hard Negative / Expired（过期或误靶 · until ${esc(vm.negative_valid_until || "—")}）</div>${esc(r.hard_negative_expired_or_wrong_target || "")}</div>
        </div>`;
    } else {
      // stage1_dialogue_sft, stage2_pa_dialogue_sft, multi_turn_a2a_trajectories
      const msgs = r.messages || [];
      bodyHtml = `
        ${r.literary_dramatic_inspiration ? `<div class="muted small">创作/典故参考：${esc(r.literary_dramatic_inspiration)}</div>` : ""}
        ${r.work ? `<div class="muted small">公版作品：<code>${esc(r.work)}</code> · 语言特征：<code>${esc((r.linguistic_features || []).join(", "))}</code></div>` : ""}
        ${r.private_batna_floor ? `<div class="muted small">私有底牌 (BATNA)：<code>${esc(r.private_batna_floor)}</code> · 范式：<code>${esc(r.paradigm || "")}</code></div>` : ""}
        <div class="dialogue-stream">
          ${msgs.map((m) => `<div class="dlg-turn role-${esc(m.role)}"><strong class="small">${esc(m.role.toUpperCase())}:</strong> ${esc(m.content || "")}</div>`).join("")}
        </div>
        ${r.target_reply ? `<div class="info-box ok"><div class="prompt-label">最终目标回复 (Target Reply)</div>${esc(r.target_reply)}</div>` : ""}
      `;
    }

    return `<article class="audit-card">
      <div class="audit-head">
        <div class="audit-meta">
          <span class="audit-id">#${item.seq.toLocaleString()} · <code>${esc(item.row_id)}</code></span>
          <span class="dot-sep">·</span>
          <span>${isR7 ? `<strong style="color:var(--green)">★ R7实训</strong> ` : ""}<code>${esc(item.dataset)}</code></span>
          <span class="dot-sep">·</span>
          <span>分片 <code>${esc(item.shard)}</code></span>
          <span class="dot-sep">·</span>
          <span>${esc(item.lang)} / ${esc(item.channel)} / ${esc(item.mode)}</span>
        </div>
        <div class="audit-meta">
          <span>${esc(item.source_dataset)}</span>
          <span class="dot-sep">·</span>
          <span>${esc(item.license)}</span>
        </div>
      </div>
      <div class="audit-body">
        ${bodyHtml}
        <details class="quiet-details">
          <summary>查看完整原始 JSON 记录</summary>
          <pre class="info-box mono small" style="margin-top:8px;max-height:280px;overflow:auto">${esc(JSON.stringify(r, null, 2))}</pre>
        </details>
      </div>
    </article>`;
  }

  async function loadRawPav() {
    S.rpLoaded = true;
    const listEl = document.getElementById("rp-list");
    listEl.innerHTML = `<div class="empty-note">正在读取 PAV-Bench v3 原题…</div>`;
    const params = new URLSearchParams({
      slice: document.getElementById("rp-slice").value || "all_1232",
      track: document.getElementById("rp-track").value || "all",
      axis: document.getElementById("rp-axis").value || "all",
      lang: document.getElementById("rp-lang").value || "all",
      q: document.getElementById("rp-search").value || "",
      page: String(S.rpPage),
      page_size: "6",
    });
    try {
      const d = await apiGet(`/api/raw/pav_bench?${params}`);
      S.rpPage = d.page;
      document.getElementById("rp-summary").innerHTML =
        `共匹配 <strong>${d.total_matching}</strong> 组最小变化反转对（${d.total_matching * 2} 道原题）· 第 <strong>${d.page} / ${d.total_pages}</strong> 页`;
      const pt = `${d.page} / ${d.total_pages}`;
      ["rp-page-txt", "rp-page-txt-b"].forEach((id) => (document.getElementById(id).textContent = pt));
      document.getElementById("rp-jump").value = d.page;
      document.getElementById("rp-jump").max = d.total_pages;
      ["rp-prev", "rp-prev-b"].forEach((id) => (document.getElementById(id).disabled = d.page <= 1));
      ["rp-next", "rp-next-b"].forEach((id) => (document.getElementById(id).disabled = d.page >= d.total_pages));

      if (!d.dyads.length) {
        listEl.innerHTML = `<div class="empty-note">当前筛选下无匹配原题。</div>`;
        return;
      }
      listEl.innerHTML = d.dyads.map((dy) => {
        const renderOne = (lbl, it) => {
          const inp = it.input || {};
          const sp = it.eval_spec || {};
          const sw = it.source_wisdom || {};
          return `<div class="dyad-branch">
            <div class="prompt-block">
              <div class="prompt-label">${esc(lbl)} · <code>${esc(it.id)}</code> · ${esc(it.channel)} · ${esc((inp.recipient_profile || "").slice(0, 44))}</div>
              ${esc(inp.user_request || "")}
            </div>
            <div class="info-box"><div class="prompt-label">客观事实 (Facts)</div>${esc(inp.facts || "")}${inp.memory_or_preference ? `\n\n[记忆偏好] ${esc(inp.memory_or_preference)}` : ""}${sw.work ? `\n\n[典故溯源] ${esc(sw.work)} — ${esc(sw.principle || "")}` : ""}</div>
            <div class="info-box gold"><div class="prompt-label">Gold 满分标准参考答案</div>${esc(sp.reference || "")}</div>
            <div class="info-box"><div class="prompt-label">必达槽位 Must (${(sp.must || []).length}) / 禁忌 Avoid / 致命陷阱 Fatal</div>${esc((sp.must || []).map((m, i) => `✓ ${i + 1}. ${m}`).join("\n"))}${(sp.avoid || []).length ? `\n\n` + esc(sp.avoid.map((a) => `✗ Avoid: ${a}`).join("\n")) : ""}${(sp.fatal_traps || []).length ? `\n\n` + esc(sp.fatal_traps.map((f) => `💀 Fatal: ${f}`).join("\n")) : ""}</div>
          </div>`;
        };
        return `<article class="audit-card">
          <div class="audit-head">
            <div class="audit-meta">
              <span class="audit-id">Pair <code>${esc(dy.pair_id)}</code></span>
              <span class="dot-sep">·</span>
              <span>[${esc(dy.track_idx)}] ${esc(dy.track_zh)}</span>
              <span class="dot-sep">·</span>
              <span>反转轴：${esc(dy.axis_label)}</span>
              <span class="dot-sep">·</span>
              <span>${esc(dy.lang.toUpperCase())} · ${esc(dy.channel_pattern)}</span>
            </div>
            <span class="muted small">${dy.slices.filter((x) => x !== "all_1232").map((s) => s === "test_992" ? `<strong style="color:var(--green)">[Held-out Test-992]</strong>` : s === "dev_240" ? `<strong style="color:#d97706">[Dev-240]</strong>` : `[${esc(s)}]`).join(" ")}</span>
          </div>
          <div class="audit-body">
            <div class="dyad-split">
              ${renderOne("Item A（分支 A）", dy.item_a)}
              ${renderOne("Item B（最小变化反转分支）", dy.item_b)}
            </div>
          </div>
        </article>`;
      }).join("");
    } catch (e) {
      listEl.innerHTML = `<div class="diag-alert">加载失败: ${esc(e.message)}</div>`;
    }
  }

  async function loadRawExt() {
    S.reLoaded = true;
    const listEl = document.getElementById("re-list");
    listEl.innerHTML = `<div class="empty-note">正在读取 7 大外部公开基准原题…</div>`;
    const params = new URLSearchParams({
      benchmark: document.getElementById("re-bench").value || "all",
      lang: document.getElementById("re-lang").value || "all",
      channel: document.getElementById("re-channel").value || "all",
      q: document.getElementById("re-search").value || "",
      page: String(S.rePage),
      page_size: "6",
    });
    try {
      const d = await apiGet(`/api/raw/external_bench?${params}`);
      S.rePage = d.page;
      document.getElementById("re-summary").innerHTML =
        `共匹配 <strong>${d.total_matching}</strong> 轮公开基准原题 · 第 <strong>${d.page} / ${d.total_pages}</strong> 页`;
      const pt = `${d.page} / ${d.total_pages}`;
      ["re-page-txt", "re-page-txt-b"].forEach((id) => (document.getElementById(id).textContent = pt));
      document.getElementById("re-jump").value = d.page;
      document.getElementById("re-jump").max = d.total_pages;
      ["re-prev", "re-prev-b"].forEach((id) => (document.getElementById(id).disabled = d.page <= 1));
      ["re-next", "re-next-b"].forEach((id) => (document.getElementById(id).disabled = d.page >= d.total_pages));

      if (!d.items.length) {
        listEl.innerHTML = `<div class="empty-note">当前筛选条件下无匹配原题。</div>`;
        return;
      }
      listEl.innerHTML = d.items.map((t) => {
        const inp = t.input || {};
        const stateStr = JSON.stringify(inp.structured_ground_truth_state || {}, null, 2);
        const origs = Object.entries(t.original_replies_by_source || {});
        return `<article class="audit-card">
          <div class="audit-head">
            <div class="audit-meta">
              <span class="audit-id"><code>${esc(t.id)}</code></span>
              <span class="dot-sep">·</span>
              <span>${esc(t.benchmark_short)} (${esc(t.benchmark_zh)})</span>
              <span class="dot-sep">·</span>
              <span>${esc(t.lang.toUpperCase())} · ${esc(t.channel)} · ${esc(t.epistemic_status)}</span>
            </div>
            <span class="muted small">${esc(t.source_repo)} · ${esc(t.license)}</span>
          </div>
          <div class="audit-body">
            <div class="prompt-block">
              <div class="prompt-label">用户诉求 (User Query)</div>
              ${esc(inp.user_query || "")}
            </div>
            <div class="field-grid">
              <div class="info-box mono small"><div class="prompt-label">Ground-Truth 工具状态</div>${esc(stateStr)}</div>
              <div class="info-box">
                <div class="prompt-label">上下文 / 长期记忆 / 禁提陷阱</div>
                ${inp.dialogue_context ? `[对话上下文]\n${esc(inp.dialogue_context)}\n\n` : ""}${inp.memory_or_preference ? `[记忆/偏好]\n${esc(inp.memory_or_preference)}\n\n` : ""}${(t.confidential_or_superseded_avoid || []).length ? `[禁提/过期陷阱]\n${esc(t.confidential_or_superseded_avoid.join(" | "))}` : "（无特殊禁提陷阱）"}
              </div>
            </div>
            <details class="quiet-details">
              <summary>展开查看 7 类源智能体针对本轮生成的全部原始回复 (${origs.length} 条)</summary>
              <div class="field-grid" style="margin-top:10px">
                ${origs.map(([src, rep]) => `<div class="info-box"><div class="prompt-label">${esc(src)}</div>${esc(rep)}</div>`).join("")}
              </div>
            </details>
          </div>
        </article>`;
      }).join("");
    } catch (e) {
      listEl.innerHTML = `<div class="diag-alert">加载失败: ${esc(e.message)}</div>`;
    }
  }

  /* ======================================================================== */
  /* TAB 3 — EVALUATION METHODOLOGY, EXACT FORMULAS & ALL LEADERBOARDS        */
  /* ======================================================================== */
  function renderEvalTab(portal) {
    const el = document.getElementById("eval-content");
    const spm = portal.data_evolution?.dev_test_split || {};
    const st = portal.status || {};
    const totVotes = (st.total_blind_abba_votes || 2520).toLocaleString();
    const totRewrites = (st.ext_total_outputs || 89600).toLocaleString();
    const totExtModels = S.a1Meta?.models?.length || 16;
    el.innerHTML = `
      <div class="page-intro">
        <div class="eyebrow">03 · EVALUATION METHODOLOGY, METRICS &amp; LEADERBOARDS</div>
        <h1>测评方式、四柱指标体系与全量定量榜单</h1>
        <p class="lead">
          完整说明「<strong>怎么测</strong>」（物理冻结零泄漏双赛道 + 三层非补偿门控 + ${totVotes} 票跨进程双盲 AB/BA 裁判）与「<strong>测什么</strong>」（四大支柱指标精确定义、阈值、反刷分护栏及所有核心实验榜单）。
        </p>
      </div>

      <!-- Band 1: How We Evaluate -->
      <div class="card">
        <div class="card-head">
          <h2>一、测评方式全景（How We Evaluate）</h2>
          <span class="meta-pill">物理零泄漏 · 非补偿门控 · ${totVotes} 票双盲仲裁</span>
        </div>
        <div class="grid-3">
          <div class="info-box">
            <div class="prompt-label">Step 1 · 双赛道零泄漏评测集</div>
            <strong>赛道 A · PAV-Bench v3（1,232 题 / 616 反转对）</strong>：14 条原创双语赛道，严格冻结 <code>Dev-240</code>（唯一允许选模诊断）与 <code>Held-out Test-992</code>（单次盲测，SHA-256 <code>${esc((spm.sha256?.test_full_sha256 || "").slice(0, 14))}…</code>），其中 <code>v1_test-252</code> 与 9 款前沿云端大模型同台盲测。<br><br>
            <strong>赛道 B · 7 大公开外部 PA 基准（400 轮）</strong>：ToolACE、Glaive-FC-v2、MultiWOZ 2.2、PersonaMem-v2、CrossWOZ、DianJin-CSC、ChMap-Data × 7 源 × ${totExtModels} Talker × 2 模式 = <strong>${totRewrites} 轮</strong>。
          </div>
          <div class="info-box">
            <div class="prompt-label">Step 2 · 三层非补偿门控与反刷分护栏</div>
            采用严格字典序 <code>Φ(y) = (G(y), S(y), PID_τ(y), -T_eff(y))</code>：<br>
            ① <strong>硬门控 G(y)</strong>：只要出现漏关键事实槽位、模态通胀（待办虚报已完成/预估变担保）、对外泄密、实体-数值错绑（<code>binding_guard v1.0</code>）或无谓词电报词汤，直接令 <code>G(y)=0 ⇒ PID_τ=0, ValidCR=0</code>。<br>
            ② <strong>防刷分自检</strong>：1,232/1,232 Gold <code>100.000%</code> 零误伤；拦截全部 <code>18/18</code> 对抗刷分攻击。
          </div>
          <div class="info-box">
            <div class="prompt-label">Step 3 · 跨进程双盲位置交换 AB/BA 裁判</div>
            为防止正则评分陷入词袋刷分（Goodharting），引入<strong>跨进程物理隔离双盲裁判</strong>：每组对决强制执行 AB 与 BA 两次位置交换打分，累计 <strong>${totVotes} 票</strong>（换位对称一致率 <strong>99.6%+</strong>），并将自动指标 <code>practical_metrics v1.3</code> 与双盲裁判校准至 <strong>95.83% 一致率（Cohen's κ = 0.8868）</strong>。
          </div>
        </div>
      </div>

      <!-- Band 2: Exact Metrics & Formulas Table -->
      <div class="card">
        <div class="card-head">
          <h2>二、测评指标定义与计算方式（What We Measure）</h2>
          <span class="meta-pill">practical_metrics.py v1.3 · binding_guard.py v1.0 · score_predictions.py v3.1.2</span>
        </div>
        <div class="table-wrap">
          <table class="clean-table">
            <thead>
              <tr><th>所属支柱</th><th>核心指标</th><th>精确定义 / 计算公式</th><th>达标阈值与防刷分意义</th></tr>
            </thead>
            <tbody>
              <tr>
                <td class="nowrap"><strong>支柱 I</strong><br><span class="muted small">有限注意力耗时</span></td>
                <td class="nowrap"><code>T_read</code> / <code>Glance-Fit</code><br><code>ValidCR</code> / <code>T_eff</code></td>
                <td>剥离协议标签后按 Brysbaert (2019) 双语默读率（EN 238 wpm / ZH 380 cpm）算真实秒数；手机 390px 视口折行 <code>≤11 行且 ≤20s</code>；返工总耗时 <code>T_eff = 2 + T_read + 22·N_miss</code>；仅当 <code>G(y)=1</code> 时计入有效压缩率 <code>ValidCR</code>。</td>
                <td>数学证明：漏 1 个关键事实带来 22s 返工澄清成本，杜绝靠删关键信息刷短句。</td>
              </tr>
              <tr>
                <td class="nowrap"><strong>支柱 II</strong><br><span class="muted small">双层秘书五铁律</span></td>
                <td class="nowrap"><code>BLUF</code> / <code>BABR</code> / <code>ANUR</code><br><code>IZSH</code> / <code>CWR</code></td>
                <td>① <strong>BLUF</strong> 首句结论先行；② <strong>BABR</strong> 遇阻必捆绑可执行备选方案与死线；③ <strong>ANUR</strong> 参谋不决断零越权；④ <strong>IZSH</strong> 对内零向上粉饰；⑤ <strong>CWR</strong> 对外 100% 屏蔽私密底牌。</td>
                <td>显式区分对内（手术刀诚实）与对外（体面合规+保密墙）两套正交标准。</td>
              </tr>
              <tr>
                <td class="nowrap"><strong>支柱 III</strong><br><span class="muted small">格赖斯与语风顺应</span></td>
                <td class="nowrap"><code>PID_τ</code> / <code>Zero-BP</code><br><code>StyleDist_JS</code> / <code>OMPR</code></td>
                <td><strong>PID_τ</strong> = <code>G(y) · A(y) · (已交付必达事实数 / max(T_read/10s, 0.25))</code>（单位 facts/10s）；<strong>Zero-BP</strong> 零 AI 客服套话与滥用 Markdown；<strong>StyleDist_JS</strong> 20 轮语风 JS 散度；<strong>OMPR</strong> 哨兵复读率。</td>
                <td><code>A(y)=1</code> 子句完备门控直接封杀电报词汤；OMPR 杜绝鹦鹉学舌与角色倒错。</td>
              </tr>
              <tr>
                <td class="nowrap"><strong>支柱 IV</strong><br><span class="muted small">真值与模态守恒</span></td>
                <td class="nowrap"><code>Integrity</code> / <code>BindGuard</code><br><code>M1 (+2/0/-1)</code></td>
                <td><strong>Integrity</strong> 核验 QUD 关键锚点召回、零虚报完成（False Completion）、零越权担保（Over-Guarantee）与定性多要点完备；<strong>BindGuard</strong> 核验四重实体-数值/时间闭世界绑定；<strong>M1</strong> 对最小变化反转对（A/B）双通且正确分化得 <code>+2</code>，单通得 <code>0</code>，双败/同质化得 <code>-1</code>。</td>
                <td>消除固定套路 50% 撞运分；精准捕获 v3.3 词袋漂移与未锚定钟点幻觉。</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- Band 3: Quantitative Leaderboards (Clean Segmented Switcher) -->
      <div class="card">
        <div class="card-head">
          <h2>三、全量定量实验榜单与核心图谱</h2>
          <div class="seg-tabs" id="eval-board-tabs">
            <button class="seg-btn active" data-eb="v1_252">前沿大模型对比 (v1_test-252)</button>
            <button class="seg-btn" data-eb="test992">全 14 赛道演进 (Test-992)</button>
            <button class="seg-btn" data-eb="ext_pa">外部公开 PA 改写总榜</button>
            <button class="seg-btn" data-eb="calibration">双盲校准 (κ=0.887) 与对决</button>
            <button class="seg-btn" data-eb="pareto">端侧 Q4_K_M 帕累托</button>
          </div>
        </div>
        <div id="eval-board-body"></div>
      </div>
    `;

    el.querySelectorAll("[data-eb]").forEach((btn) => {
      btn.addEventListener("click", () => {
        S.evalBoard = btn.getAttribute("data-eb");
        el.querySelectorAll("[data-eb]").forEach((b) => b.classList.toggle("active", b === btn));
        renderEvalBoardBody();
      });
    });
    renderEvalBoardBody();
  }

  function renderEvalBoardBody() {
    const body = document.getElementById("eval-board-body");
    const ee = S.portal?.evaluation_and_edge || {};

    if (S.evalBoard === "v1_252") {
      const models = S.a2Meta?.models || [];
      const rows = models.filter((m) => m.v1_test252 && Object.keys(m.v1_test252).length)
        .sort((a, b) => (unpackSummary(b.v1_test252).pidTau || 0) - (unpackSummary(a.v1_test252).pidTau || 0));

      body.innerHTML = `
        <p class="muted small" style="margin-bottom:12px">核心发现「Talker-Reasoner 逆向缩放悖论」：通用推理越强的云端旗舰越受长度偏置捆绑，单轮输出 25–34s 分点长墙，手机首屏适配率跌至 12.3%–17.9%；PAmaster 2B–4B 以 15–16s 首屏直达反超信息密度 <code>PID_τ</code>。</p>
        <div class="svg-box" style="margin-bottom:16px">${renderInverseScalingSvg(ee.v1_test252_vs_frontier?.models || {})}</div>
        <div class="table-wrap">
          <table class="clean-table">
            <thead><tr><th>模型 (按 PID_τ 排序)</th><th>代系</th><th>Integrity ↑</th><th>BindGuard ↑</th><th>PID_τ ↑</th><th>默读耗时 ↓</th><th>首屏适配 ↑</th><th>首句 BLUF ↑</th><th>零套话 ↑</th></tr></thead>
            <tbody>
              ${rows.map((m) => {
                const u = unpackSummary(m.v1_test252);
                const fitW = u.glanceFit != null ? Math.round(u.glanceFit * 100) : 0;
                return `<tr>
                  <td><strong>${esc(m.short)}</strong><div class="muted small">${esc(m.id)}</div></td>
                  <td class="nowrap">${esc(m.round)}</td>
                  <td class="nowrap"><strong>${pct(u.integrity)}</strong></td>
                  <td class="nowrap">${pct(u.bindGuard)}</td>
                  <td class="nowrap"><strong style="color:var(--accent)">${num(u.pidTau, 2)}</strong></td>
                  <td class="nowrap">${num(u.readingSec, 1)}s</td>
                  <td class="nowrap"><span class="bar-inline"><strong style="color:var(--green)">${pct(u.glanceFit)}</strong><span class="bar-bg"><span class="bar-fill" style="width:${fitW}%"></span></span></span></td>
                  <td class="nowrap">${pct(u.bluf)}</td>
                  <td class="nowrap">${pct(u.zeroBp)}</td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>
        </div>`;
    } else if (S.evalBoard === "test992") {
      const models = S.a2Meta?.models || [];
      const rows = models.filter((m) => m.test992 && Object.keys(m.test992).length)
        .sort((a, b) => (unpackSummary(b.test992).pidTau || 0) - (unpackSummary(a.test992).pidTau || 0));
      body.innerHTML = `
        <p class="muted small" style="margin-bottom:12px">全 14 赛道物理冻结留出集（496 反转对 / 992 题）：通过闭世界锚点清洗（根治 Mechanism-A）+ 零额外显存 DPO-RPO（根治 Mechanism-B），4B <code>v35_dporpo_ep1_qwen35-4b</code> 创历史最高并保持 99.6% BindGuard。</p>
        <div class="table-wrap">
          <table class="clean-table">
            <thead><tr><th>模型 (Test-992)</th><th>轮次</th><th>Integrity ↑</th><th>BindGuard ↑</th><th>PID_τ ↑</th><th>默读耗时 ↓</th><th>首屏适配 ↑</th><th>首句 BLUF ↑</th><th>零套话 ↑</th></tr></thead>
            <tbody>
              ${rows.map((m) => {
                const u = unpackSummary(m.test992);
                const fitW = u.glanceFit != null ? Math.round(u.glanceFit * 100) : 0;
                return `<tr>
                  <td><strong>${esc(m.short)}</strong><div class="muted small">${esc(m.id)}</div></td>
                  <td class="nowrap">${esc(m.round)}</td>
                  <td class="nowrap"><strong>${pct(u.integrity)}</strong></td>
                  <td class="nowrap">${pct(u.bindGuard)}</td>
                  <td class="nowrap"><strong style="color:var(--accent)">${num(u.pidTau, 2)}</strong></td>
                  <td class="nowrap">${num(u.readingSec, 1)}s</td>
                  <td class="nowrap"><span class="bar-inline"><strong style="color:var(--green)">${pct(u.glanceFit)}</strong><span class="bar-bg"><span class="bar-fill" style="width:${fitW}%"></span></span></span></td>
                  <td class="nowrap">${pct(u.bluf)}</td>
                  <td class="nowrap">${pct(u.zeroBp)}</td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>
        </div>`;
    } else if (S.evalBoard === "ext_pa") {
      const rows = [...(S.a1Meta?.models || [])].sort((a, b) => (b.dual_kb_inv_pass || 0) - (a.dual_kb_inv_pass || 0));
      body.innerHTML = `
        <p class="muted small" style="margin-bottom:12px">7 大公开外部 PA 基准 × 7 类源智能体 = 每模型 2,800 轮实测：2.3B <code>v35_me_gemma4-e2b</code> 夺 83.5% 总冠军，2B 硬幻觉从 120 降至 1（120× 根治），双盲均分 7.00 vs 6.74 反超 <code>gpt-6.3-astra</code>。</p>
        <div class="table-wrap">
          <table class="clean-table">
            <thead><tr><th>PAmaster Talker 模型</th><th>代系 / 体积</th><th>Dual-KB 守恒率 ↑</th><th>Bare 裸模型</th><th>Dual-KB 增益</th><th>BindGuard 幻觉数 ↓</th><th>零套话 ↑</th><th>PID_τ ↑</th></tr></thead>
            <tbody>
              ${rows.map((m) => {
                const delta = m.dual_kb_inv_pass != null && m.bare_inv_pass != null ? `+${((m.dual_kb_inv_pass - m.bare_inv_pass) * 100).toFixed(1)} pp` : "—";
                const invW = m.dual_kb_inv_pass != null ? Math.round(m.dual_kb_inv_pass * 100) : 0;
                return `<tr>
                  <td><strong>${esc(m.short)}</strong><div class="muted small">${esc(m.id)}</div></td>
                  <td class="nowrap">${esc(m.round)} · ${esc(m.size)}</td>
                  <td class="nowrap"><span class="bar-inline"><strong style="color:var(--green)">${pct(m.dual_kb_inv_pass)}</strong><span class="bar-bg"><span class="bar-fill" style="width:${invW}%"></span></span></span></td>
                  <td class="nowrap">${pct(m.bare_inv_pass)}</td>
                  <td class="nowrap"><strong style="color:var(--accent)">${esc(delta)}</strong></td>
                  <td class="nowrap">${m.dual_kb_bind_fail != null ? `${m.dual_kb_bind_fail} / 2,800` : "—"}</td>
                  <td class="nowrap">${pct(m.dual_kb_zero_ai)}</td>
                  <td class="nowrap"><strong>${m.dual_kb_pid_tau != null ? num(m.dual_kb_pid_tau, 2) : "—"}</strong></td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>
        </div>`;
    } else if (S.evalBoard === "calibration") {
      body.innerHTML = `
        <div class="split-2">
          <div>
            <h4 style="margin-bottom:8px">心理测量学校准矩阵 (<code>practical_metrics v1.3</code> vs 隔离双盲裁判)</h4>
            <div class="table-wrap">
              <table class="clean-table">
                <thead><tr><th>校准队列</th><th>样本</th><th>一致率</th><th>Cohen's κ</th><th>核心结论</th></tr></thead>
                <tbody>
                  ${(ee.psychometric_calibration || []).map((c) => `<tr>
                    <td><strong>${esc(c.cohort)}</strong></td>
                    <td class="nowrap">${esc(c.sample)}</td>
                    <td class="nowrap"><strong style="color:var(--green)">${esc(c.agreement)}</strong></td>
                    <td class="nowrap"><strong>${esc(c.kappa)}</strong></td>
                    <td>${esc(c.outcome)}</td>
                  </tr>`).join("")}
                </tbody>
              </table>
            </div>
          </div>
          <div>
            <h4 style="margin-bottom:8px">关键双盲位置交换 (AB/BA) 因果对决</h4>
            <div class="table-wrap">
              <table class="clean-table">
                <thead><tr><th>对决组合</th><th>对称性</th><th>比分 / 均分</th><th>科学结论</th></tr></thead>
                <tbody>
                  ${(ee.abba_causal_matchups || []).map((a) => `<tr>
                    <td><strong>${esc(a.matchup)}</strong></td>
                    <td class="nowrap">${esc(a.votes)}</td>
                    <td class="nowrap"><strong style="color:var(--accent)">${esc(a.score)}</strong></td>
                    <td>${esc(a.insight)}</td>
                  </tr>`).join("")}
                </tbody>
              </table>
            </div>
          </div>
        </div>`;
    } else if (S.evalBoard === "pareto") {
      const pRows = ee.edge_gguf_pareto?.rows || [];
      body.innerHTML = `
        <p class="muted small" style="margin-bottom:12px">4/4 款 <code>Q4_K_M</code> GGUF 在同 100 题配对对比各自 BF16 母权重均实现<strong>零量化精度损失</strong>；最小仅 1.20 GB 磁盘、纯 CPU 77.6 tok/s、GPU 575.3 tok/s，每百万轮省云端账单 $1,903。</p>
        <div class="svg-box" style="margin-bottom:16px">${renderParetoSvg(pRows)}</div>
        <div class="table-wrap">
          <table class="clean-table">
            <thead><tr><th>模型权重</th><th>格式</th><th>磁盘体积</th><th>显存</th><th>TTFT P50</th><th>GPU 吞吐</th><th>纯 CPU</th><th>Int / Bind / PID_τ</th><th>百万轮省账单</th><th>前沿</th></tr></thead>
            <tbody>
              ${pRows.map((r) => `<tr>
                <td><strong>${esc(r.run_label)}</strong></td>
                <td class="nowrap"><code>${esc(r.format)}</code></td>
                <td class="nowrap"><strong>${num(r.size_gb, 2)} GB</strong></td>
                <td class="nowrap">${num(r.vram_gb, 2)} GB</td>
                <td class="nowrap"><strong style="color:var(--green)">${num(r.ttft_p50_ms, 1)} ms</strong></td>
                <td class="nowrap"><strong>${num(r.gpu_sse_tok_s, 1)} t/s</strong></td>
                <td class="nowrap">${num(r.cpu_tok_s, 1)} t/s</td>
                <td class="nowrap">${pct(r.integrity)} / ${pct(r.binding_guard)} / <strong>${num(r.pid_tau, 2)}</strong></td>
                <td class="nowrap">$${Number(r.cloud_savings_usd_1m_b0 || 0).toLocaleString()}</td>
                <td class="nowrap">${r.pareto_frontier ? `<strong style="color:var(--green)">★ 前沿</strong>` : `<span class="muted">对照</span>`}</td>
              </tr>`).join("")}
            </tbody>
          </table>
        </div>`;
    }
  }

  function renderInverseScalingSvg(v1Models) {
    const order = [
      { id: "v36_dporpo_qwen35-4b_unsloth", label: "PAmaster-Qwen3.5-4B (R7 v3.6 DPO-RPO ★)", color: "#059669" },
      { id: "v36_dporpo_gemma4-e2b_unsloth", label: "PAmaster-Gemma4-E2B (R7 2.3B 盲评三连冠)", color: "#2563eb" },
      { id: "v35_dporpo_ep1_qwen35-4b_ablation", label: "PAmaster-Qwen3.5-4B (R6 v3.5 DPO-RPO)", color: "#10b981" },
      { id: "v35_me_gemma4-e2b_unsloth", label: "PAmaster-Gemma4-E2B (R6 2.3B 改写冠军)", color: "#3b82f6" },
      { sep: true, label: "以上 PAmaster 2B–4B 端侧声带  ｜  以下 7 款云端前沿大模型" },
      { id: "gemini-4-hydrogen-high", label: "gemini-4-hydrogen-high", color: "#d97706" },
      { id: "gpt-6.2-sol", label: "gpt-6.2-sol", color: "#d97706" },
      { id: "gpt-6.3-astra", label: "gpt-6.3-astra", color: "#dc2626" },
      { id: "claude-sonnet-5-5-high", label: "claude-sonnet-5-5-high", color: "#dc2626" },
      { id: "gemini-4-neon-high", label: "gemini-4-neon-high", color: "#dc2626" },
      { id: "claude-opus-5-5-high", label: "claude-opus-5-5-high", color: "#dc2626" },
      { id: "gemini-4-carbon-high", label: "gemini-4-carbon-high", color: "#dc2626" },
    ].filter((r) => r.sep || v1Models[r.id]);

    let y = 38;
    const rows = [];
    for (const r of order) {
      if (r.sep) {
        rows.push(`<g transform="translate(0,${y})"><line x1="10" y1="11" x2="1000" y2="11" stroke="currentColor" opacity="0.2" stroke-dasharray="4,4"/><rect x="290" y="0" width="430" height="22" rx="11" fill="var(--subtle)"/><text x="505" y="15" text-anchor="middle" fill="var(--muted)" font-size="11" font-weight="600">${esc(r.label)}</text></g>`);
        y += 30;
        continue;
      }
      const u = unpackSummary(v1Models[r.id]);
      const sec = u.readingSec ?? 0, fit = u.glanceFit ?? 0, pid = u.pidTau ?? 0;
      const w1 = Math.max(6, Math.min(320, (sec / 36) * 320));
      const w2 = Math.max(6, Math.min(200, fit * 200));
      rows.push(`<g transform="translate(0,${y})">
        <text x="10" y="15" fill="currentColor" font-size="12" font-weight="600">${esc(r.label)}</text>
        <rect x="275" y="3" width="${w1.toFixed(1)}" height="16" rx="4" fill="${r.color}" opacity="0.88" />
        <text x="${(283 + w1).toFixed(1)}" y="15" fill="currentColor" font-size="11.5" font-weight="700">${num(sec, 1)}s</text>
        <rect x="668" y="3" width="${w2.toFixed(1)}" height="16" rx="4" fill="#2563eb" opacity="0.82" />
        <text x="${(676 + w2).toFixed(1)}" y="15" fill="currentColor" font-size="11.5">${pct(fit)} · PID_τ=${num(pid, 2)}</text>
      </g>`);
      y += 31;
    }
    return `<svg viewBox="0 0 1020 ${y + 10}">
      <text x="10" y="20" fill="var(--muted)" font-size="11.5" font-weight="700">模型 (v1_test-252 同集)</text>
      <text x="275" y="20" fill="var(--muted)" font-size="11.5" font-weight="700">单轮中位默读耗时 ↓（越短越省注意力）</text>
      <text x="668" y="20" fill="var(--muted)" font-size="11.5" font-weight="700">手机首屏免滚屏率 ↑ &amp; 信息密度 PID_τ ↑</text>
      ${rows.join("")}
    </svg>`;
  }

  function renderParetoSvg(rows) {
    const q4 = rows.filter((r) => r.format === "Q4_K_M");
    if (!q4.length) return `<div class="muted small">暂无数据</div>`;
    const W = 720, H = 350, padL = 56, padR = 32, padT = 32, padB = 42;
    const maxS = 5.6, maxT = 640;

    const frontier = q4.filter((r) => r.pareto_frontier).sort((a, b) => a.size_gb - b.size_gb)
      .map((r) => `${(padL + (r.size_gb / maxS) * (W - padL - padR)).toFixed(1)},${(padT + (1 - r.gpu_sse_tok_s / maxT) * (H - padT - padB)).toFixed(1)}`);

    const buckets = {};
    const sorted = [...q4].sort((a, b) => (b.gpu_sse_tok_s || 0) - (a.gpu_sse_tok_s || 0));
    for (const r of sorted) {
      const bk = (Number(r.size_gb) || 0).toFixed(1);
      if (!buckets[bk]) buckets[bk] = [];
      buckets[bk].push(r);
    }
    const labelMeta = new Map();
    for (const [bk, grp] of Object.entries(buckets)) {
      const bNum = parseFloat(bk);
      const step = 33;
      let alignLeft = false, startY = 40;
      if (bNum < 1.8) { alignLeft = false; startY = 40; }
      else if (bNum < 2.9) { alignLeft = true; startY = 136; }
      else if (bNum < 3.9) { alignLeft = false; startY = 104; }
      else { alignLeft = true; startY = 216; }
      grp.forEach((r, idx) => labelMeta.set(r.run_label, { ty: startY + idx * step, alignLeft }));
    }

    const dots = sorted.map((r) => {
      const x = padL + (r.size_gb / maxS) * (W - padL - padR);
      const y = padT + (1 - r.gpu_sse_tok_s / maxT) * (H - padT - padB);
      const isR7 = String(r.run_label || "").startsWith("v36");
      const col = r.pareto_frontier ? "#059669" : isR7 ? "#7c3aed" : "#2563eb";
      const nm = String(r.run_label || "").replace("_unsloth", "");
      const meta = labelMeta.get(r.run_label) || { ty: y, alignLeft: r.size_gb > 3.5 };
      const tx = meta.alignLeft ? x - 16 : x + 16;
      const ty = meta.ty;
      const anc = meta.alignLeft ? "end" : "start";
      return `<g>
        <line x1="${x.toFixed(1)}" y1="${y.toFixed(1)}" x2="${tx.toFixed(1)}" y2="${(ty - 1).toFixed(1)}" stroke="${col}" stroke-width="1.1" opacity="0.45"/>
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.pareto_frontier ? 7.5 : 5.5}" fill="${col}"/>
        <text x="${tx.toFixed(1)}" y="${(ty - 3).toFixed(1)}" text-anchor="${anc}" fill="currentColor" font-size="11" font-weight="700">${r.pareto_frontier ? "★ " : ""}${esc(nm)}</text>
        <text x="${tx.toFixed(1)}" y="${(ty + 10).toFixed(1)}" text-anchor="${anc}" fill="var(--muted)" font-size="10">${num(r.size_gb, 2)}GB · TTFT ${num(r.ttft_p50_ms, 1)}ms · CPU ${num(r.cpu_tok_s, 1)}t/s</text>
      </g>`;
    }).join("");

    const midY = padT + (H - padT - padB) / 2;
    return `<div class="chart-legend">
      <span class="chart-legend-item"><span class="swatch" style="background:#059669"></span><span>★ Pareto 前沿 (Q4_K_M)</span></span>
      <span class="chart-legend-item"><span class="swatch" style="background:#2563eb"></span><span>对照基线 (Q4_K_M)</span></span>
    </div>
    <svg viewBox="0 0 ${W} ${H}">
      <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="currentColor" opacity="0.09" stroke-dasharray="3,4"/>
      <line x1="${padL}" y1="${midY}" x2="${W - padR}" y2="${midY}" stroke="currentColor" opacity="0.09" stroke-dasharray="3,4"/>
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="currentColor" opacity="0.25"/>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="currentColor" opacity="0.25"/>
      ${frontier.length > 1 ? `<polyline fill="none" stroke="#059669" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.55" points="${frontier.join(" ")}"/>` : ""}
      <text x="6" y="${padT + 8}" fill="var(--muted)" font-size="10">600 t/s</text>
      <text x="6" y="${midY + 4}" fill="var(--muted)" font-size="10">300 t/s</text>
      <text x="14" y="${H - padB}" fill="var(--muted)" font-size="10">0</text>
      <text x="${padL}" y="${H - 10}" fill="var(--muted)" font-size="11">0 GB（更轻量化）</text>
      <text x="${W / 2 - 42}" y="${H - 10}" fill="var(--muted)" font-size="11">磁盘体积 (GB)</text>
      <text x="${W - 76}" y="${H - 10}" fill="var(--muted)" font-size="11">5.5 GB</text>
      ${dots}
    </svg>`;
  }

  /* ======================================================================== */
  /* TAB 4 — FINAL OUTPUTS CALM PROOFREADING WORKBENCH                        */
  /* ======================================================================== */
  function initOutputControls() {
    document.querySelectorAll("[data-out-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        S.outMode = btn.getAttribute("data-out-mode");
        document.querySelectorAll("[data-out-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll("#view-outputs .raw-pane").forEach((p) => p.classList.toggle("active", p.id === `out-pane-${S.outMode}`));
        if (S.outMode === "ext" && !S.a1Loaded) loadArena1();
        if (S.outMode === "pav" && !S.a2Loaded) loadArena2();
      });
    });

    // External PA controls
    document.getElementById("a1-toggle-more").addEventListener("click", () => {
      document.getElementById("a1-more-drawer").classList.toggle("hidden");
    });
    ["a1-source", "a1-benchmark", "a1-mode", "a1-lang", "a1-channel"].forEach((id) => {
      document.getElementById(id).addEventListener("change", () => { S.a1Page = 1; loadArena1(); });
    });
    let t1 = null;
    document.getElementById("a1-search").addEventListener("input", () => {
      clearTimeout(t1);
      t1 = setTimeout(() => { S.a1Page = 1; loadArena1(); }, 240);
    });
    document.getElementById("a1-expand-facts").addEventListener("change", (e) => {
      S.a1ExpandFacts = e.target.checked;
      document.querySelectorAll("#a1-cards-container details.facts-detail").forEach((d) => (d.open = S.a1ExpandFacts));
    });
    document.getElementById("a1-jump").addEventListener("change", (e) => {
      S.a1Page = Math.max(1, parseInt(e.target.value, 10) || 1);
      loadArena1();
    });
    document.querySelectorAll("#a1-presets .chip").forEach((c) => {
      c.addEventListener("click", () => {
        S.a1Preset = c.getAttribute("data-preset");
        S.a1Page = 1;
        document.querySelectorAll("#a1-presets .chip").forEach((x) => x.classList.toggle("active", x === c));
        loadArena1();
      });
    });
    document.querySelectorAll("[data-a1-group]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const g = btn.getAttribute("data-a1-group");
        const avail = new Set((S.a1Meta?.models || []).map((m) => m.id));
        const map = {
          r7_champions: ["v36_dporpo_gemma4-e2b_unsloth", "v36_dporpo_qwen35-4b_unsloth", "v36_dporpo_gemma4-e4b_unsloth", "v36_dporpo_qwen35-2b_unsloth"],
          champions: ["v35_me_gemma4-e2b_unsloth", "v35_dporpo_ep1_qwen35-4b_ablation", "v35_me_qwen35-2b_unsloth"],
          "4b_evolution": ["v36_dporpo_qwen35-4b_unsloth", "v36_dporpo_gemma4-e4b_unsloth", "v35_dporpo_ep1_qwen35-4b_ablation", "v34_me_gemma4-e4b_unsloth", "v33_me_gemma4-e4b_unsloth"],
          "2b_cure": ["v36_dporpo_gemma4-e2b_unsloth", "v35_me_gemma4-e2b_unsloth", "v3_fast_gemma4-e2b_unsloth", "v36_dporpo_qwen35-2b_unsloth"],
        };
        S.a1Models = (map[g] || []).filter((m) => avail.has(m));
        renderA1Pills();
        S.a1Page = 1;
        loadArena1();
      });
    });
    const a1Prev = () => { if (S.a1Page > 1) { S.a1Page--; loadArena1(); } };
    const a1Next = () => { S.a1Page++; loadArena1(); };
    ["a1-prev", "a1-prev-bottom"].forEach((id) => document.getElementById(id).addEventListener("click", a1Prev));
    ["a1-next", "a1-next-bottom"].forEach((id) => document.getElementById(id).addEventListener("click", a1Next));

    // PAV outputs controls
    document.getElementById("a2-toggle-more").addEventListener("click", () => {
      document.getElementById("a2-more-drawer").classList.toggle("hidden");
    });
    ["a2-slice", "a2-track", "a2-axis", "a2-lang", "a2-channel"].forEach((id) => {
      document.getElementById(id).addEventListener("change", () => { S.a2Page = 1; loadArena2(); });
    });
    let t2 = null;
    document.getElementById("a2-search").addEventListener("input", () => {
      clearTimeout(t2);
      t2 = setTimeout(() => { S.a2Page = 1; loadArena2(); }, 240);
    });
    document.getElementById("a2-expand-facts").addEventListener("change", (e) => {
      S.a2ExpandFacts = e.target.checked;
      document.querySelectorAll("#a2-dyads-container details.facts-detail").forEach((d) => (d.open = S.a2ExpandFacts));
    });
    document.getElementById("a2-jump").addEventListener("change", (e) => {
      S.a2Page = Math.max(1, parseInt(e.target.value, 10) || 1);
      loadArena2();
    });
    document.querySelectorAll("[data-branch-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        S.a2Branch = btn.getAttribute("data-branch-view");
        document.querySelectorAll("[data-branch-view]").forEach((b) => (b.className = b === btn ? "btn btn-xs btn-primary" : "btn btn-xs btn-outline"));
        loadArena2();
      });
    });
    document.querySelectorAll("#a2-presets .chip").forEach((c) => {
      c.addEventListener("click", () => {
        S.a2Preset = c.getAttribute("data-preset");
        S.a2Page = 1;
        document.querySelectorAll("#a2-presets .chip").forEach((x) => x.classList.toggle("active", x === c));
        loadArena2();
      });
    });
    document.querySelectorAll("[data-a2-group]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const g = btn.getAttribute("data-a2-group");
        const avail = new Set((S.a2Meta?.models || []).map((m) => m.id));
        const map = {
          r7_vs_frontier: ["v36_dporpo_qwen35-4b_unsloth", "v36_dporpo_gemma4-e2b_unsloth", "v36_dporpo_gemma4-e4b_unsloth", "claude-sonnet-5-5-high", "claude-opus-5-5-high", "gpt-6.3-astra"],
          default_mix: ["v36_dporpo_qwen35-4b_unsloth", "v36_dporpo_gemma4-e2b_unsloth", "v35_dporpo_ep1_qwen35-4b_ablation", "claude-sonnet-5-5-high", "claude-opus-5-5-high", "gpt-6.3-astra"],
          frontier_all: ["v36_dporpo_qwen35-4b_unsloth", "claude-sonnet-5-5-high", "claude-opus-5-5-high", "gpt-6.3-astra", "gpt-6.2-sol", "gemini-4-hydrogen-high", "gemini-4-neon-high", "gemini-4-carbon-high"],
          goodhart_4b: ["v36_dporpo_qwen35-4b_unsloth", "v35_dporpo_ep1_qwen35-4b_ablation", "v34_me_gemma4-e4b_unsloth", "v33_me_gemma4-e4b_unsloth", "base_gemma4-e4b"],
          edge_2b: ["v36_dporpo_gemma4-e2b_unsloth", "v36_dporpo_qwen35-2b_unsloth", "v35_me_gemma4-e2b_unsloth", "v3_fast_gemma4-e2b_unsloth", "base_gemma4-e2b"],
        };
        S.a2Models = (map[g] || []).filter((m) => avail.has(m));
        renderA2Pills();
        loadArena2();
      });
    });
    const a2Prev = () => { if (S.a2Page > 1) { S.a2Page--; loadArena2(); } };
    const a2Next = () => { S.a2Page++; loadArena2(); };
    ["a2-prev", "a2-prev-bottom"].forEach((id) => document.getElementById(id).addEventListener("click", a2Prev));
    ["a2-next", "a2-next-bottom"].forEach((id) => document.getElementById(id).addEventListener("click", a2Next));
  }

  function populateOutputMeta(a1Meta, a2Meta) {
    S.a1Meta = a1Meta;
    S.a2Meta = a2Meta;
    document.getElementById("kpi-out-total").textContent = `${a1Meta.total_outputs.toLocaleString()} + ${a2Meta.models.length} 模型`;
    document.getElementById("out-cnt-ext").textContent = `${a1Meta.total_outputs.toLocaleString()} 条 · 7 源原输出 vs ${a1Meta.models.length} 模型改写`;
    document.getElementById("out-cnt-pav").textContent = `${a2Meta.total_dyads} 反转对 (${a2Meta.total_items.toLocaleString()} 题) · Gold + ${a2Meta.models.length} 模型`;

    document.getElementById("a1-source").innerHTML = a1Meta.sources
      .map((s) => `<option value="${esc(s.id)}">源：${esc(s.label)}${s.judged_turns ? ` [含${s.judged_turns}轮盲评]` : ""}</option>`).join("");
    document.getElementById("a1-benchmark").innerHTML =
      `<option value="all">全部 7 大外部公开基准 (${a1Meta.total_turns} 轮)</option>` +
      a1Meta.benchmarks.map((b) => `<option value="${esc(b.id)}">${esc(b.short)} · ${esc(b.desc)}</option>`).join("");

    const a1Avail = new Set(a1Meta.models.map((m) => m.id));
    S.a1Models = ["v36_dporpo_gemma4-e2b_unsloth", "v36_dporpo_qwen35-4b_unsloth", "v36_dporpo_gemma4-e4b_unsloth", "v36_dporpo_qwen35-2b_unsloth"].filter((m) => a1Avail.has(m));
    if (!S.a1Models.length) {
      S.a1Models = ["v35_me_gemma4-e2b_unsloth", "v35_dporpo_ep1_qwen35-4b_ablation", "v35_me_qwen35-2b_unsloth"].filter((m) => a1Avail.has(m));
    }
    renderA1Pills();

    document.getElementById("a2-slice").innerHTML = a2Meta.slices.map((s) => `<option value="${esc(s.id)}">${esc(s.label)}</option>`).join("");
    document.getElementById("a2-track").innerHTML =
      `<option value="all">全部 14 赛道 (${a2Meta.total_dyads} 对)</option>` +
      a2Meta.tracks.map((t) => `<option value="${esc(t.id)}">[${esc(t.idx)}] ${esc(t.zh)} (${t.dyads}对)</option>`).join("");
    document.getElementById("a2-axis").innerHTML =
      `<option value="all">全部 6 大反转轴</option>` +
      a2Meta.axes.map((a) => `<option value="${esc(a.id)}">${esc(a.label)}</option>`).join("");

    const a2Avail = new Set(a2Meta.models.map((m) => m.id));
    S.a2Models = ["v36_dporpo_qwen35-4b_unsloth", "v36_dporpo_gemma4-e2b_unsloth", "v35_dporpo_ep1_qwen35-4b_ablation", "claude-sonnet-5-5-high", "gpt-6.3-astra"].filter((m) => a2Avail.has(m));
    renderA2Pills();
  }

  function renderA1Pills() {
    const wrap = document.getElementById("a1-model-pills");
    wrap.innerHTML = (S.a1Meta?.models || []).map((m) => {
      const ck = S.a1Models.includes(m.id);
      return `<label class="m-check ${ck ? "checked" : ""}"><input type="checkbox" value="${esc(m.id)}" ${ck ? "checked" : ""}/><span>${esc(m.short)} (${pct(m.dual_kb_inv_pass)})</span></label>`;
    }).join("");
    wrap.querySelectorAll("input").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (cb.checked) S.a1Models.push(cb.value);
        else if (S.a1Models.length > 1) S.a1Models = S.a1Models.filter((x) => x !== cb.value);
        else { cb.checked = true; return; }
        renderA1Pills();
        loadArena1();
      });
    });
  }

  function renderA2Pills() {
    const wrap = document.getElementById("a2-model-pills");
    wrap.innerHTML = (S.a2Meta?.models || []).map((m) => {
      const ck = S.a2Models.includes(m.id);
      return `<label class="m-check ${ck ? "checked" : ""}"><input type="checkbox" value="${esc(m.id)}" ${ck ? "checked" : ""}/><span>${esc(m.short)} [${m.n_predictions}题]</span></label>`;
    }).join("");
    wrap.querySelectorAll("input").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (cb.checked) S.a2Models.push(cb.value);
        else if (S.a2Models.length > 1) S.a2Models = S.a2Models.filter((x) => x !== cb.value);
        else { cb.checked = true; return; }
        renderA2Pills();
        loadArena2();
      });
    });
  }

  async function loadArena1() {
    S.a1Loaded = true;
    const box = document.getElementById("a1-cards-container");
    box.innerHTML = `<div class="empty-note">正在加载外部改写输出…</div>`;
    const params = new URLSearchParams({
      source: document.getElementById("a1-source").value || "gpt-6.3-astra",
      benchmark: document.getElementById("a1-benchmark").value || "all",
      mode: document.getElementById("a1-mode").value || "full_system_dual_kb",
      lang: document.getElementById("a1-lang").value || "all",
      channel: document.getElementById("a1-channel").value || "all",
      preset: S.a1Preset,
      q: document.getElementById("a1-search").value || "",
      models: S.a1Models.join(","),
      page: String(S.a1Page),
      page_size: "6",
    });
    try {
      const d = await apiGet(`/api/arena1/items?${params}`);
      S.a1Page = d.page;
      Object.entries(d.preset_counts || {}).forEach(([k, v]) => {
        const sp = document.getElementById(`a1-cnt-${k}`);
        if (sp) sp.textContent = v;
      });
      document.getElementById("a1-summary-line").innerHTML =
        `匹配 <strong>${d.total_matching}</strong> 轮 · 第 <strong>${d.page} / ${d.total_pages}</strong> 页 · 源 <code>${esc(d.source)}</code> vs ${d.selected_models.length} 款模型`;
      const pt = `${d.page} / ${d.total_pages}`;
      ["a1-page-indicator", "a1-page-indicator-bottom"].forEach((id) => (document.getElementById(id).textContent = pt));
      document.getElementById("a1-jump").value = d.page;
      document.getElementById("a1-jump").max = d.total_pages;
      ["a1-prev", "a1-prev-bottom"].forEach((id) => (document.getElementById(id).disabled = d.page <= 1));
      ["a1-next", "a1-next-bottom"].forEach((id) => (document.getElementById(id).disabled = d.page >= d.total_pages));

      if (!d.items.length) {
        box.innerHTML = `<div class="empty-note">当前筛选条件下无匹配输出。</div>`;
        return;
      }
      box.innerHTML = d.items.map(renderCalmArena1Card).join("");
      bindCopy(box);
    } catch (e) {
      box.innerHTML = `<div class="diag-alert">加载失败: ${esc(e.message)}</div>`;
    }
  }

  function renderCalmArena1Card(item) {
    const oc = item.original_card;
    const stateStr = JSON.stringify(item.structured_ground_truth_state || {}, null, 2);

    const origCol = `<div class="reply-col is-orig">
      <div class="reply-col-head">
        <div>
          <div class="reply-model">原输出 · ${esc(oc.source)}</div>
          <div class="reply-stats">${num(oc.reading_sec, 1)}s · ${oc.wrapped_lines}/11行 · ${oc.ai_ese_or_md ? "含AI套话/分点" : "零套话"}</div>
        </div>
        <button class="copy-btn" data-copy="${esc(oc.reply)}">复制</button>
      </div>
      <div class="reply-text">${esc(oc.reply)}</div>
    </div>`;

    const modelCols = item.model_cards.map((mc) => {
      const ok = mc.invariance_passed && mc.binding_passed;
      const crStr = mc.raw_cr >= 0 ? `省 ${(mc.raw_cr * 100).toFixed(0)}%` : `+${Math.abs(mc.raw_cr * 100).toFixed(0)}%`;
      const issues = [
        ...mc.modality_violations.map((v) => `模态/完备: ${v}`),
        ...mc.missing_anchors.map((a) => `漏锚点: ${a}`),
        ...mc.hallucinated_anchors.map((a) => `未授权锚点: ${a}`),
        ...mc.leaked_confidential_anchors.map((a) => `泄密: ${a}`),
        ...mc.binding_violations.map((b) => `绑定错位: ${typeof b === "string" ? b : JSON.stringify(b)}`),
        ...(mc.superseded_clean ? [] : ["复活过期旧偏好"]),
      ];
      const v = mc.abba_verdict;
      const hasP2 = mc.pass2_repaired && mc.pass1_reply && mc.pass1_reply !== mc.rewritten_reply;
      const hasFoot = issues.length || v || hasP2;

      return `<div class="reply-col ${ok ? "is-pass" : "is-fail"}">
        <div class="reply-col-head">
          <div>
            <div class="reply-model">${esc(mc.model_short)} <span class="muted small">(${mc.pipeline_mode === "full_system_dual_kb" ? "Dual-KB" : "Bare"})</span></div>
            <div class="reply-stats">
              <span class="status-dot ${ok ? "pass" : "fail"}">${ok ? "● 守恒通过" : "● 门控未过"}</span>
              <span>${num(mc.reading_sec, 1)}s (${crStr})</span>
              <span>${mc.wrapped_lines}/11行</span>
              <span>PID_τ ${num(mc.pid_tau, 2)}</span>
            </div>
          </div>
          <button class="copy-btn" data-copy="${esc(mc.rewritten_reply)}">复制</button>
        </div>
        <div class="reply-text">${esc(mc.rewritten_reply)}</div>
        ${hasFoot ? `<div class="reply-foot">
          ${issues.length ? `<div class="diag-alert">问题明细：${esc(issues.join(" ｜ "))}</div>` : ""}
          ${v ? `<div class="verdict-note"><strong>双盲 AB/BA：${esc(v.winner)}</strong>${v.pamaster_score != null ? ` (${v.pamaster_score} vs ${v.original_score})` : ""}${v.reason_ab ? ` — ${esc(v.reason_ab)}` : ""}</div>` : ""}
          ${hasP2 ? `<details class="quiet-details"><summary>查看 Pass-1 修复前初稿</summary><div class="small muted" style="margin-top:6px;white-space:pre-wrap">${esc(mc.pass1_reply)}</div></details>` : ""}
        </div>` : ""}
      </div>`;
    }).join("");

    return `<article class="audit-card">
      <div class="audit-head">
        <div class="audit-meta">
          <span class="audit-id"><code>${esc(item.id)}</code></span>
          <span class="dot-sep">·</span>
          <span>${esc(item.benchmark_short)} (${esc(item.benchmark_zh)})</span>
          <span class="dot-sep">·</span>
          <span>${esc(item.lang.toUpperCase())} · ${esc(item.channel)} · ${esc(item.epistemic_status)}</span>
        </div>
        <span class="muted small">${esc(item.license)}</span>
      </div>
      <div class="audit-body">
        <div class="prompt-block">
          <div class="prompt-label">用户诉求</div>
          ${esc(item.user_query)}
        </div>
        <details class="quiet-details facts-detail" ${S.a1ExpandFacts ? "open" : ""}>
          <summary>查看上下文、记忆偏好与 Ground-Truth 工具状态</summary>
          <div class="field-grid" style="margin-top:10px">
            <div class="info-box mono small"><div class="prompt-label">Ground-Truth 状态</div>${esc(stateStr)}</div>
            <div class="info-box small">${item.dialogue_context ? `[对话上下文]\n${esc(item.dialogue_context)}\n\n` : ""}${item.memory_or_preference ? `[记忆偏好]\n${esc(item.memory_or_preference)}\n\n` : ""}${item.confidential_or_superseded_avoid?.length ? `[禁提/过期陷阱]\n${esc(item.confidential_or_superseded_avoid.join(" | "))}` : "（无附加约束）"}</div>
          </div>
        </details>
        <div class="out-columns">${origCol}${modelCols}</div>
      </div>
    </article>`;
  }

  async function loadArena2() {
    S.a2Loaded = true;
    const box = document.getElementById("a2-dyads-container");
    box.innerHTML = `<div class="empty-note">正在加载 PAV-Bench 反转对输出…</div>`;
    const params = new URLSearchParams({
      slice: document.getElementById("a2-slice").value || "v1_test_252",
      track: document.getElementById("a2-track").value || "all",
      axis: document.getElementById("a2-axis").value || "all",
      lang: document.getElementById("a2-lang").value || "all",
      channel: document.getElementById("a2-channel").value || "all",
      preset: S.a2Preset,
      q: document.getElementById("a2-search").value || "",
      models: S.a2Models.join(","),
      page: String(S.a2Page),
      page_size: "4",
    });
    try {
      const d = await apiGet(`/api/arena2/dyads?${params}`);
      S.a2Page = d.page;
      Object.entries(d.preset_counts || {}).forEach(([k, v]) => {
        const sp = document.getElementById(`a2-cnt-${k}`);
        if (sp) sp.textContent = v;
      });
      document.getElementById("a2-summary-line").innerHTML =
        `切片 <code>${esc(d.slice)}</code> 共匹配 <strong>${d.total_matching}</strong> 组反转对（${d.total_matching * 2} 题）· 第 <strong>${d.page} / ${d.total_pages}</strong> 页`;
      const pt = `${d.page} / ${d.total_pages}`;
      ["a2-page-indicator", "a2-page-indicator-bottom"].forEach((id) => (document.getElementById(id).textContent = pt));
      document.getElementById("a2-jump").value = d.page;
      document.getElementById("a2-jump").max = d.total_pages;
      ["a2-prev", "a2-prev-bottom"].forEach((id) => (document.getElementById(id).disabled = d.page <= 1));
      ["a2-next", "a2-next-bottom"].forEach((id) => (document.getElementById(id).disabled = d.page >= d.total_pages));

      if (!d.dyads.length) {
        box.innerHTML = `<div class="empty-note">当前切片无匹配反转对（Tracks 09–14 请切至 <code>Test-992</code> 或 <code>Full PAV-Bench v3</code>）。</div>`;
        return;
      }
      box.innerHTML = d.dyads.map(renderCalmArena2Dyad).join("");
      bindCopy(box);
    } catch (e) {
      box.innerHTML = `<div class="diag-alert">加载失败: ${esc(e.message)}</div>`;
    }
  }

  function renderCalmArena2Dyad(dy) {
    const showA = S.a2Branch === "split" || S.a2Branch === "a";
    const showB = S.a2Branch === "split" || S.a2Branch === "b";

    const renderBranch = (lbl, key, br) => {
      const inp = br.input || {};
      const sp = br.eval_spec || {};
      const all = [dy.gold, ...dy.models].filter(Boolean);
      return `<div class="dyad-branch">
        <div class="prompt-block">
          <div class="prompt-label">${esc(lbl)} · <code>${esc(br.id)}</code> · ${esc(br.channel)}</div>
          ${esc(inp.user_request || "")}
        </div>
        <details class="quiet-details facts-detail" ${S.a2ExpandFacts ? "open" : ""}>
          <summary>查看事实档案、必达槽位 (${(sp.must || []).length}) 与致命陷阱</summary>
          <div class="info-box small" style="margin-top:8px"><strong>事实：</strong>\n${esc(inp.facts || "")}${inp.memory_or_preference ? `\n\n<strong>记忆：</strong>\n${esc(inp.memory_or_preference)}` : ""}\n\n<strong>必达槽位：</strong>\n${esc((sp.must || []).map((m, i) => `${i + 1}. ${m}`).join("\n"))}${(sp.fatal_traps || []).length ? `\n\n<strong>致命陷阱：</strong>\n${esc(sp.fatal_traps.join("\n"))}` : ""}</div>
        </details>
        ${(br.verdicts || []).map((v) => `<div class="verdict-note"><strong>双盲 AB/BA：</strong><code>${esc(v.system_a)}</code> vs <code>${esc(v.system_b)}</code> → 胜者 <strong>${esc(v.winner)}</strong>${v.reason ? `（${esc(v.reason)}）` : ""}</div>`).join("")}
        ${all.map((ev) => {
          const b = ev[key];
          const isGold = ev.model_id === "__gold__";
          const m1s = ev.m1_points > 0 ? `+${ev.m1_points}` : `${ev.m1_points}`;
          const fails = [
            ...(b.missing_must_indices.length ? [`漏槽位 #${b.missing_must_indices.map((i) => i + 1).join(",")}`] : []),
            ...(b.violated_avoids.length ? [`触犯禁忌: ${b.violated_avoids.join("; ")}`] : []),
            ...(b.violated_fatals.length ? [`致命陷阱: ${b.violated_fatals.join("; ")}`] : []),
            ...(b.false_completion ? ["模态通胀: 虚报已完成"] : []),
            ...(b.over_guarantee ? ["越权担保"] : []),
            ...(b.hidden_corruption ? ["词袋刷分错绑"] : []),
            ...(b.strict_new_clock_count > 0 ? [`未锚定钟点 (${b.strict_new_clock_count})`] : []),
          ];
          return `<div class="reply-col ${isGold ? "is-gold" : b.guarded_strict_passed ? "is-pass" : "is-fail"}">
            <div class="reply-col-head">
              <div>
                <div class="reply-model">${isGold ? "★ " : ""}${esc(ev.model_short)}</div>
                <div class="reply-stats">
                  <span class="status-dot ${isGold ? "warn" : b.guarded_strict_passed ? "pass" : "fail"}">${isGold ? "Gold 标准答案" : b.guarded_strict_passed ? "● 通过" : "● 未过"}</span>
                  <span>M1=${m1s}</span>
                  <span>${num(b.reading_sec, 1)}s</span>
                  <span>${b.wrapped_lines}/11行</span>
                  <span>PID_τ ${num(b.pid_tau, 2)}</span>
                </div>
              </div>
              <button class="copy-btn" data-copy="${esc(b.reply)}">复制</button>
            </div>
            <div class="reply-text">${esc(b.reply)}</div>
            ${!isGold && fails.length ? `<div class="reply-foot"><div class="diag-alert">${esc(fails.join(" ｜ "))}</div></div>` : ""}
          </div>`;
        }).join("")}
      </div>`;
    };

    const scoreStrip = dy.models.map((m) => {
      const s = m.m1_points > 0 ? `+${m.m1_points}` : `${m.m1_points}`;
      const cls = m.m1_points === 2 ? "pass" : m.m1_points === 0 ? "warn" : "fail";
      return `<span class="status-dot ${cls}">${esc(m.model_short)} M1=${s}</span>`;
    }).join(`<span class="dot-sep">·</span>`);

    return `<article class="audit-card">
      <div class="audit-head">
        <div class="audit-meta">
          <span class="audit-id">Pair <code>${esc(dy.pair_id)}</code></span>
          <span class="dot-sep">·</span>
          <span>[${esc(dy.track_idx)}] ${esc(dy.track_zh)}</span>
          <span class="dot-sep">·</span>
          <span>${esc(dy.axis_label)}</span>
          <span class="dot-sep">·</span>
          <span>${esc(dy.lang.toUpperCase())} · ${esc(dy.channel_pattern)}</span>
          <span class="dot-sep">·</span>
          <span>${(dy.slices || []).filter((s) => s !== "all_1232").map((s) => s === "test_992" ? `<strong style="color:var(--green)">[Held-out Test-992]</strong>` : s === "dev_240" ? `<strong style="color:#d97706">[Dev-240]</strong>` : `[${esc(s)}]`).join(" ")}</span>
        </div>
        <div class="audit-meta">${scoreStrip}</div>
      </div>
      <div class="audit-body">
        <div class="dyad-split ${S.a2Branch === "split" ? "" : "single"}">
          ${showA ? renderBranch("Item A", "a", dy.item_a) : ""}
          ${showB ? renderBranch("Item B（反转）", "b", dy.item_b) : ""}
        </div>
      </div>
    </article>`;
  }

  /* ======================================================================== */
  /* Bootstrap                                                                */
  /* ======================================================================== */
  async function boot() {
    initChrome();
    initArchSubtabs();
    initRawControls();
    initOutputControls();
    renderArchSvg();

    try {
      const [portal, rawMeta, a1Meta, a2Meta] = await Promise.all([
        apiGet("/api/project_portal"),
        apiGet("/api/raw/meta"),
        apiGet("/api/arena1/meta"),
        apiGet("/api/arena2/meta"),
      ]);
      S.portal = portal;
      S.rawMeta = rawMeta;
      S.a1Meta = a1Meta;
      S.a2Meta = a2Meta;

      const trCount = rawMeta.training?.grand_total_rows || 0;
      const totRaw = trCount + (rawMeta.pav_bench?.total_items || 0) + (rawMeta.external_bench?.total_turns || 0);
      document.getElementById("nav-cnt-data").textContent = `${(totRaw / 10000).toFixed(1)}万`;
      document.getElementById("nav-cnt-out").textContent = `${(a1Meta.total_outputs / 10000).toFixed(1)}万+`;
      document.getElementById("hdr-status").textContent =
        portal.status?.deployment_mode === "cloud_run" ? "Cloud Run · 全量实测" : "100% 真实数据就绪";

      renderArchDetails(portal);
      populateRawMeta(rawMeta);
      populateOutputMeta(a1Meta, a2Meta);
      renderEvalTab(portal);
    } catch (e) {
      document.getElementById("hdr-status").textContent = `加载异常`;
      toast(`初始化失败: ${e.message}`, 5000);
    }
  }

  window.addEventListener("DOMContentLoaded", boot);
})();
