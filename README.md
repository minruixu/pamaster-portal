# PAmaster · System Architecture, Final Training & Original Data, Evaluation & Output Audit Portal (Round 7 · `v3.6_dporpo_master`)

Standalone, zero-dependency Python 3 web application packaged for **Google Antigravity Apps (`.cloud.run`) / Google Cloud Run Starter Tier (`--no-build`)**.

## Four Core Sections (100% Real Data · Zero Mock Data)

1. **01 系统架构 (Architecture)**: Interactive end-to-end Talker-Reasoner + Dual-KB SVG diagram, 18 structured rhetorical operator cards (`TacticOperatorBank`), 20-turn CAT convergence curve, 4-way cross-lingual retriever (`EMRR=100%`), and live `<1ms` `pamaster_runtime` interactive sandbox (per-visitor isolated 21-day cooldown state).
2. **02 原始数据 (Final Training & Complete Original Data Audit — 188,752 Browsable Records)**: 100% browsable, searchable, paginated access to every record we used:
   - **60,026** Round-7 `curated_v36` (`v3.6_dporpo_master`) final training rows (highlighted & grouped at the top):
     - `v36_core_pa_sft_train` (**34,223** Core PA SFT training rows)
     - `v36_dporpo_pairs` (**16,657** DPO-RPO positive/negative preference pairs with prompt, chosen, rejected, `neg_type`, lang, channel, source)
     - `v36_core_pa_sft_val` (**7,946** Core PA SFT validation rows)
     - `v36_stage1_warmup_sft` (**1,200** Stage-1 literary dialogue warmup rows)
   - **127,094** upstream Tier-1 commercial-clean raw pool (`merged_tier1`) across all 7 datasets (`pragmatic_sft_train`, `pragmatic_sft_val`, `dpo_simpo_pairs`, `stage1_dialogue_sft`, `stage2_pa_dialogue_sft`, `retrieval_triplets` [3,196 E5 cross-lingual retriever triplets], `multi_turn_a2a_trajectories` [684 rows]) and 17 source shards;
   - **1,232** `PAV-Bench v3` original items (**616** minimal-change inversion dyads, tagged `Dev-240` / `Held-out Test-992`) with `must`/`avoid`/`fatal_traps` and Gold References;
   - **400** external public PA benchmark turns with ground-truth tool states and original replies from all 7 source agents.
3. **03 测评与指标 (Evaluation & Metrics)**: Full evaluation protocol (frozen `Dev-240 / Test-992`, 3-layer non-compensatory lexicographic gate, `binding_guard v1.0`, **2,520-vote** blind position-swapped AB/BA judge calibrated at `κ = 0.8868`), exact 4-pillar formulas & thresholds, and all Round 1 → Round 7 quantitative leaderboards + **14-row** `Q4_K_M` / `Q8_0` GGUF Pareto frontier.
4. **04 最终输出校对 (Final Output Proofreading)**: Calm, reading-first proofreading workbench covering all **89,600** external PA rewrite outputs (400 turns × 7 sources × 16 models × Dual-KB/Bare = 224 corpora) and all **1,232 × 32** PAV-Bench model outputs (9 Frontier LLMs + 23 Base & R1→R7 PAmaster SLMs) alongside Gold References.

## Run Locally

```bash
python3 main.py
# Open http://localhost:8080
```

## Deploy to `.cloud.run` with Antigravity Apps

1. Start a **Remote Agents** conversation in Google Antigravity (switch **This Computer** → **Remote** in the Antigravity App, open `antigravity.google.com`, or run `agy --remote-agent`).
2. Attach this GitHub repository (`minruixu/pamaster-portal`) under **Project Settings → Resources**.
3. Connect **Google Cloud: Antigravity Apps** and deploy `main.py` (`python313`, `--no-build`, listening on `0.0.0.0:${PORT:-8080}`) to Cloud Run Starter Tier with a custom `.cloud.run` domain.
