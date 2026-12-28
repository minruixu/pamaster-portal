# PAmaster · System Architecture, Full Original Data, Evaluation & Output Audit Portal

Standalone, zero-dependency Python 3 web application packaged for **Google Antigravity Apps (`.cloud.run`) / Google Cloud Run Starter Tier (`--no-build`)**.

## Four Core Sections

1. **01 系统架构 (Architecture)**: Interactive end-to-end Talker-Reasoner + Dual-KB SVG diagram, 18 structured rhetorical operator cards (`TacticOperatorBank`), 20-turn CAT convergence curve, 4-way cross-lingual retriever (`EMRR=100%`), and live `<1ms` `pamaster_runtime` interactive sandbox (per-visitor isolated 21-day cooldown state).
2. **02 原始数据 (Complete Original Data Audit)**: 100% browsable, searchable, paginated access to every original record:
   - **127,094** Tier-1 commercial-clean training rows across all 7 datasets (`pragmatic_sft_train`, `pragmatic_sft_val`, `dpo_simpo_pairs`, `stage1_dialogue_sft`, `stage2_pa_dialogue_sft`, `retrieval_triplets`, `multi_turn_a2a_trajectories`) and 17 source shards;
   - **1,232** `PAV-Bench v3` original items (**616** minimal-change inversion dyads) with `must`/`avoid`/`fatal_traps` and Gold References;
   - **400** external public PA benchmark turns with ground-truth tool states and original replies from all 7 source agents.
3. **03 测评与指标 (Evaluation & Metrics)**: Full evaluation protocol (frozen `Dev-240 / Test-992`, 3-layer non-compensatory lexicographic gate, `binding_guard v1.0`, 1,824-vote blind AB/BA judge calibrated at `κ = 0.8868`), exact 4-pillar formulas & thresholds, and all quantitative leaderboards + `Q4_K_M` GGUF Pareto frontier.
4. **04 最终输出校对 (Final Output Proofreading)**: Calm, reading-first proofreading workbench covering all **67,200** external PA rewrite outputs (400 turns × 7 sources × 12 models × Dual-KB/Bare) and all **1,232 × 28** PAV-Bench model outputs alongside Gold References.

## Run Locally

```bash
python3 main.py
# Open http://localhost:8080
```

## Deploy to `.cloud.run` with Antigravity Apps

1. Start a **Remote Agents** conversation in Google Antigravity (switch **This Computer** → **Remote** in the Antigravity App, open `antigravity.google.com`, or run `agy --remote-agent`).
2. Attach this GitHub repository (`minruixu/pamaster-portal`) under **Project Settings → Resources**.
3. Connect **Google Cloud: Antigravity Apps** and deploy `main.py` (`python313`, `--no-build`, listening on `0.0.0.0:${PORT:-8080}`) to Cloud Run Starter Tier with a custom `.cloud.run` domain.
