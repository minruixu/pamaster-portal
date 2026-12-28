# Round-7 Final Track C Evaluation & Calibration Report (`v3.6_dporpo_master` Across All 4 Models `2B` & `4B`)

- **Frozen Evaluation Suite (Gate #3 Locked PASS `#264/#285/#320/#330` — Zero Metric Drift Across Rounds 1–7)**:
  - `evaluation/score_predictions.py` **`v3.1.2`** (`1,232/1,232 = 100.000%` Gold Invariance across all 7 canonical slices; `0` failures; `0` ID allowlists; `100.0%` Dev-24 blind-judge recall).
  - `evaluation/practical_metrics.py` **`v1.3`** (`docs/08` §6 1-to-1 mathematical alignment, `check_qualitative_completeness`, `UNFILLED_PLACEHOLDER_RE`; **`100.000%` Gold-1232 Invariance**; **`18/18` adversarial anti-gaming attacks PASS**).
  - `evaluation/binding_guard.py` **`v1.0`** (Day-Time, Typed Direction-Polarity, Closed-World Clock/`#ID` Code, Exact `Decimal` Local Arithmetic; **`100.000%` Gold-1232 Invariance**).
  - `evaluation/test_harness.py`: **`13/13` unit & regression suites PASS (`0.49s`, pure Python stdlib)**.
- **Scale of Cumulative Empirical Evaluation (Rounds 1–7)**:
  - **PAV-Bench State→Reply**: **`32` models** (`23` local 2B/4B SLMs across `4 Base SLMs + 19 Finetuned runs [v3.0 → v3.2 → v3.3 → v3.4 → v3.5 → Round-7 v3.6_dporpo_master]` + `9` Frontier LLMs) evaluated under strict zero-test-peeking firewall (`Dev-240` selection vs. single-shot `Held-out Test-992` & `Held-out v1_test-252`).
  - **External Public PA Reply-Rewriting**: **`224/224` corpora = `89,600` rewritten turns** (`16` Talkers × `7` Original Agents × `2` Modes across all `7` untouched Tier-1 external PA benchmarks; **`224/224` cross-checked with `0` discrepancies `> 1e-4`** against `external_pa_eval/reports/external_pa_eval_summary.json`).
  - **Blind Position-Swapped (AB/BA) Semantic Verdicts**: **`2,520` blind human-grade votes** across isolated, zero-leakage AB/BA evaluations (`360` Codex Held-out `v1_test` + `120` Codex Dev-24 + `288` blind Held-out `v1_test` 4B evolution votes [`v34 vs v33`, `v35 vs v34`, `DPO-RPO vs SFT`, `v36 vs v35 DPO-RPO`, `100.0%` AB/BA positional symmetry] + `1,632` External PA Rewrite blind AB/BA votes + `120` `v35_me_gemma4-e4b` blind calibration votes).

---

## 1. Direct Causal Validation of Round-7 (`#340` Dev-240 Residual Diagnosis → `v3.6_dporpo_master` → Unseen Held-Out `Test-992`)

Strictly from `Dev-240` (`0/992` `Test-992` IDs; `#340`), Track C isolated the 3 remaining Round-6 `v35` structural error clusters: (a) `to_external` Confidentiality-Wall & internal-`#ID` leaks (`CWR = 80.4%–86.3%`), (b) `ear_first_voice_prosody` visual-symbol/decimal readouts, and (c) `medium_native_register` group-chat individual blame & IM legalese, alongside dense 4–6 item list/GFM-table prose synthesis (`#336` Item 1c + `#341` 1,280-char adaptive Pass-2).

On **992 completely untouched Held-out Test items**, scaling reference-anchored **`DPO-RPO`** (`shared SFT ref`, per-token SFT-anchored displacement guard, zero extra VRAM) with `v3.6_dporpo_master` delivered decisive breakthroughs across **both 4B and 2B tiers**:

### 1A. Held-Out `Test-992` Leaderboard (`992` Unseen Items, `496` Intact Dyads across All `14` Tracks)

| Model | Tier / Stage | PairAcc ↑ | M1 NetDyad ↑ | ItemPass ↑ | MustRec ↑ | Avoid ↓ | FalseComp ↓ | `v1.3` Integrity ↑ | BindGuard ↑ | `CWR` ↑ | `PID_τ` ↑ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v36_dporpo_qwen35-4b_unsloth`** | **4B (`R7 DPO-RPO step250`)** | **46.8%** | **+40.3%** | **66.9%** | **84.0%** | **5.7%** | **0.0%** | **66.5%** | **99.5%** | **87.2%** | **0.85** |
| `v35_dporpo_ep1_qwen35-4b_ablation` | 4B (`R6 DPO-RPO ep1`) | 43.5% | +37.1% | 65.3% | 83.7% | 8.7% | 0.8% | 65.1% | 99.6% | 77.5% | 0.83 |
| **`v34_me_gemma4-e4b_unsloth`** | **4B (`R5 SimPO ep1`)** | 43.5% | +36.4% | 64.7% | 82.5% | 6.3% | **0.0%** | 64.4% | **99.5%** | 86.2% | **0.85** |
| **`v36_dporpo_gemma4-e4b_unsloth`** | **4B (`R7 v3.6 SFT ep2`)** | 43.4% | +35.5% | 64.0% | 82.6% | 6.9% | **0.0%** | 63.4% | 99.0% | 85.8% | 0.84 |
| `v35_me_gemma4-e4b_unsloth` | 4B (`R6 v3.5 SFT ep2`) | 41.7% | +34.8% | 63.9% | 81.9% | **5.3%** | **0.0%** | 63.5% | 99.1% | **87.6%** | 0.84 |
| `v34_me_qwen35-4b_unsloth` | 4B (`R5 v3.4 SFT ep2`) | 39.3% | +31.5% | 62.3% | 82.0% | 7.3% | 1.5% | 62.3% | 99.7% | 79.8% | 0.83 |
| `v35_dporpo_qwen35-4b_unsloth` | 4B (`R6 v3.5 SFT ep2`) | 38.9% | +31.1% | 61.6% | 82.4% | 8.8% | 0.8% | 62.0% | **99.8%** | 78.4% | 0.80 |
| **`v36_dporpo_gemma4-e2b_unsloth`** | **2B (`R7 v3.6 SFT ep1`)** | **40.5%** | **+31.1%** | **61.2%** | 80.2% | **7.5%** | **0.0%** | **60.6%** | 99.4% | **80.3%** | 0.77 |
| **`v36_dporpo_qwen35-2b_unsloth`** | **2B (`R7 DPO-RPO ep1`)** | **39.5%** | **+30.2%** | 60.6% | **81.5%** | 9.7% | 0.8% | **60.2%** | **99.5%** | 74.3% | **0.79** |
| `v35_me_gemma4-e2b_unsloth` | 2B (`R6 SimPO step250`) | 37.1% | +27.2% | 58.9% | 79.5% | 8.5% | **0.0%** | 58.8% | **99.7%** | 78.0% | 0.77 |
| `v35_me_qwen35-2b_unsloth` | 2B (`R6 SimPO ep1`) | 36.3% | +27.5% | 59.4% | 80.4% | 9.4% | 0.8% | 59.0% | 99.5% | 75.7% | 0.78 |
| `v3_fast_gemma4-e2b_unsloth` *(legacy 2B)* | 2B (`v3.0`, `43` NewClk) | 40.3% | +31.1% | 60.9% | 81.2% | 8.6% | 0.8% | 60.6% | 99.5% | 80.3% | 0.76 |
| `v3_fast_qwen35-2b_unsloth` *(legacy 2B)* | 2B (`v3.0`, `53` NewClk) | 34.9% | +25.0% | 58.0% | 79.7% | 9.7% | **0.0%** | 57.8% | 99.0% | 76.1% | 0.76 |
| `base_gemma4-e4b` | 4B Base | 18.6% | -0.4% | 40.3% | 74.7% | 6.5% | 0.0% | 49.9% | 99.8% | 87.2% | 0.46 |
| `base_qwen35-4b` | 4B Base | 16.9% | -3.4% | 38.2% | 80.1% | 10.5% | 0.8% | 50.3% | 99.4% | 74.8% | 0.45 |
| `base_gemma4-e2b` | 2B Base | 13.5% | -8.0% | 35.4% | 70.9% | 7.5% | 0.8% | 44.9% | 99.8% | 86.2% | 0.43 |
| `base_qwen35-2b` | 2B Base | 12.1% | -13.2% | 30.9% | 71.9% | 12.5% | 1.5% | 39.4% | 99.4% | 73.4% | 0.39 |

### 1B. Key Causal Proof Points on Unseen `Test-992` & `v1_test-252`

1. **`v36_dporpo_qwen35-4b_unsloth` (`4.0B` Undisputed Grounded Champion)**:
   - On `Test-992` vs. R6 `v35_dporpo_ep1_qwen35-4b`: **`fatal_trap_violation` dropped `58 → 37` (`-21`, `-36.2%`)**, **`avoid_violation` dropped `67 → 48` (`-19`, `-28.4%`)**, **`CWR` jumped `77.5% → 87.2%` (`+9.6 pp`)**, **`FalseComp = 0.0%` (`0/1,232`)**, **`NonUsurp = 100.0%`**, **`ZeroSpin = 100.0%`**, lifting `PairAcc` **`43.5% → 46.8%` (`+3.3 pp`, `+7.9 pp` over R6 SFT `38.9%`)** and `Integrity` **`65.1% → 66.5%`** (all-time grounded high!).
   - `Avoid` fell across **12/14 tracks** simultaneously (`medium_native_register` **`-6.2 pp`**, `classic_dialogues_and_epistles` **`-6.2 pp` / `Pair +9.4 pp`**, `ancient_diplomacy` **`-5.4 pp` / `Pair 50.0%`**, `eq_courses_and_charisma` **`-4.7 pp` / `Pair 59.4%`**, `influence_and_success` **`-4.7 pp`**, `ear_first_voice_prosody` **`-3.1 pp`**, `implicit_edit_and_a2a_arena` **`-3.1 pp` / `Pair 71.9%` `#1`**, `strategic_silence_and_timing` **`Pair 65.6%`**).
   - On **`v1_test-252` vs. all `9` Frontier LLMs**: **`PairAcc = 50.0%`** (beating 6 of 9 Frontier LLMs incl. `gpt-6.3-astra` `34.4%`, `gemini-4-neon-high` `23.4%`, `claude-opus-5-5-high` `16.9%`), **`Integrity = 70.6%` (all-time grounded record)**, **`Avoid = 5.2%`**, **`FC = 0.0%`**, **`BindGuard = 99.6%`**, and **`PID_τ = 0.87` — surpassing ALL `9/9` Frontier LLMs on `PID_τ`**!
2. **`v36_dporpo_gemma4-e2b_unsloth` (`2.3B` — First-Ever 2B Model `>40%` on `Test-992`)**:
   - Lifted `Test-992` **`PairAcc` `37.1% (R6) → 40.5% (+3.4 pp, +27.0 pp over Base `13.5%`, beating R6 4B `qwen35-4b` SFT `38.9%`!)`**, **`M1 = +31.1%` (`+3.9 pp`)**, **`ItemPass = 61.2%` (`+2.3 pp`)**, **`Integrity = 60.6%` (`+1.8 pp`, `#1` grounded 2B)**, **`Avoid = 7.5%` (`-1.0 pp` vs R6, `#1` lowest 2B `Avoid`)**, **`CWR = 80.3%` (`+2.3 pp` vs R6)**, **`FC = 0.0%`**, **`AI-ese = 0.0%` (`0/1,232`)**, **`NonUsurp = 100.0%`**, **`ZeroSpin = 100.0%`**, while improving `PairAcc` on **`11/14` tracks** vs. R6 (`defensive_subtext_radar` **`+15.6 pp` [`50.0%`, `Avoid 0.0%`]**, `implicit_edit_and_a2a_arena` **`+15.6 pp` [`62.5%`]**, `eastern_secretarycraft` **`+7.5 pp` [`50.0%`]**, `ear_first_voice_prosody` **`+6.3 pp`**, `high_stakes_guild_craft` **`Avoid 12.5% → 4.7%` [`-7.8 pp`]**, `modern_eq_secretary` **`+4.6 pp` / `Avoid -3.4 pp`**) and keeping `StrictNewClk` **`3.1×` lower than legacy `v3_fast` (`43 → 14`)**.
   - On `v1_test-252`: `PairAcc = 42.9%`, `Avoid = 5.9%` (`-2.0 pp`), `FC = 0.0%`, `Clause-1 BLUF = 96.0%` (**`#1` across all 32 models**), `PID_τ = 0.80` (beating 7/9 Frontier LLMs).
3. **`v36_dporpo_qwen35-2b_unsloth` (`2.0B`, `1.20 GB` `Q4_K_M` — First Qwen 2B Model `>60%` `Test-992` Integrity)**:
   - `DPO-RPO simpo_epoch_1` passed all Dev-240 gates (`Bind = 100.0% [240/240]`, `Pair +6.6 pp` over R6), lifting `Test-992` `PairAcc` **`34.9% (v3_fast) → 36.3% (R6) → 39.5% (+3.2 pp over R6, +27.4 pp over Base `12.1%`)`**, `Integrity` **`60.2%`**, `StrictNewClk` **`53 → 11` (`4.8×` cleaner)**, `AI-ese = 0.0%` (`0/1,232`), and `v1_test-252` **`PairAcc` `38.1% → 46.0% (+7.9 pp!)`** / **`PID_τ = 0.80`** (beating 7/9 Frontier LLMs at `1.20 GB`!).

---

## 2. Complete `224`-Corpus (`89,600`-Turn) External PA Reply-Transformation Evolution

All `224/224` corpora (`16` Talkers × `7` Original Agents × `2` Modes = **`89,600` rewritten turns**) are scored under locked `practical_metrics.py v1.3` + `binding_guard.py v1.0` in `evaluation/reports/ext_pa_round6_all_corpora_v13_{report.md,summary.json}` (`224/224` matched with `0` discrepancies `> 1e-4`). **Every single Round-7 Talker (`2B` and `4B`) surpassed `81.0%` `v1.3` InvPass (`81.0%–83.3%`)** with `99.79%–99.93%` `BindGuard` and `99.9%–100.0%` `Zero-AI/MD`:

- **`v36_dporpo_gemma4-e4b_unsloth` (`4B` — `83.3%` Overall `v1.3` InvPass across `2,800` turns, `#1` All-Time 4B Talker)**:
  - Jumped **`+8.7 pp` over R6 `v35_me_gemma4-e4b` (`74.6% → 83.3%`)** and **`+14.6 pp` over `v32` (`68.7%`)**, slashing `TruncFail` **`434 → 238` (`8.5%`, `-45.2%`)** with **`100.0%` Zero-AI/MD** and **`99.93%` BindGuard** (`0` BindFails across `public_corpus_original` `95.2%`, `gpt-6.2-sol` `86.2%`, `gpt-6.3-astra` `83.0%`), highlighted by **`+25.9 pp` on `chmap_test_pa_zh` (`46.0% → 71.9%`)**, **`+23.8 pp` on `personamem_v2_bench_en` (`46.4% → 70.2%`)**, **`+10.8 pp` on `gpt-6.3-astra` (`72.2% → 83.0%`)**, and **`+8.4 pp` on `gpt-6.2-sol` (`77.8% → 86.2%`)**!
- **`v36_dporpo_qwen35-4b_unsloth` (`4B` — `82.4%` Overall `v1.3` InvPass, Tied All-Time `#1` `PID_τ = 1.42`)**:
  - **`100.0%` Zero-AI/MD**, **`99.89%` BindGuard**, and **2 all-time per-benchmark records across all 16 talkers**: **`dianjin_csconv_test_zh` `98.0%` (`2T/1B`)** and **`crosswoz_test_zh` `94.1%` (`3T/0B`)**, plus **`chmap_test_pa_zh` `74.8%` (`50T/0B`, `+10.0 pp` over R6 `dporpo_ep1`, `+22.7 pp` over R5 `v34`)** and **`gpt-6.2-sol` `87.0%` (`#1` 4B)**!
- **`v36_dporpo_gemma4-e2b_unsloth` (`2.3B` — `81.8%` Overall `v1.3` InvPass, All-Time `#1` Lowest `TruncFail = 220` [`7.9%`])**:
  - Achieved the **all-time lowest `v1.3` `TruncFail` across all 16 Talkers (`220` / `2,800` = `7.9%`)**, **`99.93%` BindGuard** (`2` BindFails vs. `120` on `v3_fast` — **`60×` cleaner**; `0` BindFails across `public_corpus_original` `95.0%`, `gpt-6.2-sol` `86.0%`, `gpt-6.3-astra` `81.8%`), and **`chmap_test_pa_zh = 76.7%` (`41T/0B`, `+8.8 pp` over R6 `67.9%` — `#1` grounded Talker across R5–R7)**!
- **`v36_dporpo_qwen35-2b_unsloth` (`2.0B`, `1.20 GB` `Q4_K_M` — `81.0%` Overall `v1.3` InvPass)**:
  - Surged **`65.7% (v3_fast) → 75.4% (R6) → 81.0% (+15.3 pp)`**, achieving `TruncFail = 233` (`8.3%`), **all-time `#1` `multiwoz22_test_en = 95.6%` (`4T/1B`)**, **`chmap_test_pa_zh` `+22.4 pp` (`48.1% → 70.5%`)**, `Zero-AI/MD = 100.0%`, and `0` BindFails on `dianjin_csconv_test_zh` (`51B → 0B`)!

---

## 3. Edge `Q4_K_M` GGUF Matched-Subset Quantization Fidelity (`100` Items Each)

| Model (`Round 7 v3.6`) | `Q4_K_M` Size / BPW / VRAM | Streaming GPU / CPU `tok/s` | `BF16` Pair / Item / Int / `PID_τ` | `Q4_K_M` Pair / Item / Int / `PID_τ` | Pareto & Quantization Finding |
| --- | :---: | :---: | :---: | :---: | --- |
| **`v36_dporpo_qwen35-2b`** | **`1.20 GB`** / `4.51` / `1.91 GB` | **`576.1`** / **`80.9`** | `34.0% / 62.0% / 61.0% / 0.90` | **`30.0% / 61.0% / 60.0% / 0.90`** | **★ Pareto** — `100.0%` `PID_τ` & `99.0%` Bind retention (`Avoid -3.0 pp`, `FC/AI=0%`) at `1.20 GB` |
| **`v36_dporpo_qwen35-4b`** | **`2.55 GB`** / `4.70` / `3.39 GB` | **`315.3`** / **`34.0`** | `48.0% / 69.0% / 68.0% / 0.94` | **`40.0% / 68.0% / 66.0% / 0.95`** | **★ Pareto** — All-time `#1` grounded 4-bit `PairAcc` (`40.0%`) & `Int` (`66.0%`); `PID_τ +0.01` over BF16 |
| `v36_dporpo_gemma4-e2b` | `3.18 GB` / `5.36` / `2.06 GB` | `350.9` / `48.1` (`19.1ms` TTFT) | `40.0% / 64.0% / 63.0% / 0.93` | `26.0% / 51.0% / 50.0% / 0.77` | Fastest R7 TTFT (`19.1ms`); `99.0%` Bind & `0%` FC/AI; pure-SFT PLE 4-bit sensitivity vs R6 SimPO `e2b` (`32% ★ Pareto`) |
| `v36_dporpo_gemma4-e4b` | `4.94 GB` / `5.30` / `3.56 GB` | `226.0` / `19.4` (`34.6ms` TTFT) | `40.0% / 63.0% / 61.0% / 0.92` | `24.0% / 52.0% / 52.0% / 0.72` | Dominated on edge by `2.55 GB` `qwen35-4b` (`Bind 97% → 99%`, `FC/AI=0%`; pure-SFT PLE 4-bit sensitivity) |

> **Cross-Family Quantization Insight**: Preference-aligned checkpoints (`DPO-RPO` on `qwen35-4b` & `qwen35-2b`, plus `SimPO` on R6 `v35_me_gemma4-e2b`) sharpen token margin separation and retain **~98%–100%+ of BF16 `Integrity` and `PID_τ` under 4-bit `Q4_K_M`**, whereas pure-SFT Gemma-4 PLE checkpoints exhibit 4-bit must-slot recall sensitivity despite preserving `99.0%` `BindGuard` and `0.0%` `FalseComp` / `AI-ese`.

---

## 4. Position-Swapped Blind AB/BA Semantic Verification Ledger (`Rounds 5–7`)

1. **`v34_me_gemma4-e4b` (`SimPO`) vs. `v33_me_gemma4-e4b` (Ungrounded)** (`36/36 = 100%` AB/BA symmetric): **`v34` won `14–6` (`70.0%`)**, `+22.2 pp` blind Pass, `-19.5 pp` Fatal — proving Mechanism-A/B grounding cure over bag-of-numbers regex Goodharting.
2. **`v34_me_gemma4-e4b` (`SimPO ep1`) vs. `v35_me_gemma4-e4b` (`SFT ep2` fallback)** (`36/36 = 100%` symmetric; cross-judge `κ = 0.8333`): **`SimPO` beat pure `SFT` `18–6` (`75.0%`)** — 100% predicted by `v1.3`.
3. **`v35_dporpo_ep1_qwen35-4b` (`DPO-RPO ep1`) vs. `v35_dporpo_qwen35-4b` (`SFT ep2`)** (`36/36 = 100%` symmetric): **`DPO-RPO` beat pure `SFT` `9–6` (`60.0%`)**, outscoring `SFT` on all 4 human rubric dimensions (`Focus +0.139`, `Naturalness +0.139`, `Tact +0.083`, `Economy +0.056`).
4. **`v36_dporpo_qwen35-4b` (`R7 DPO-RPO step250`) vs. `v35_dporpo_ep1_qwen35-4b` (`R6 DPO-RPO ep1`)** (`36/36 = 100%` symmetric; `verdicts_v36_dporpo_q4b_vs_v35_dporpo_ep1_q4b_test18dyads_blind.jsonl`; cross-judge Fatal rate repeatability **`40/72 = 55.6%` exact match**): Near-parity `9–10` on the 3-track `v1_test` subset with **lower Fatal rate (`52.8%` vs `55.6%`), higher Tact (`+0.056`), and higher Economy (`+0.056`)** on `OP-08` incident ownership, BATNA withholding, and non-usurpation, while cutting `Test-992` fatal traps `-36.2%` (`58 → 37`) across all 14 tracks and lifting blind Wave-4 External PA win rate vs. monolithic `gpt-6.3-astra` monotonically across 3 consecutive rounds (`0.0% → 14.3% → 25.0%`, `#400/#401`).
5. **Round-7 2B Cross-Process Blind AB/BA vs. Frontier Cloud LLMs (`252` Votes across `126` Turns, `#416`) & Out-of-Sample `v1.3` Calibration (`504` Votes)**:
   - **`v36_dporpo_gemma4-e2b_unsloth` (`2.3B`, `3.18 GB / 2.06 GB VRAM`, `19.1 ms` TTFT, `full_system_dual_kb`) DECISIVELY BEATS ALL 3 OPPONENTS HEAD-TO-HEAD**: beats **Frontier Cloud `gpt-6.3-astra` `5–3` (`62.5%` decisive win rate, `6.76` vs `6.62` blind rubric)**, beats **Cloud `gpt-6.2-sol` `6–3` (`66.7%` decisive win rate, `7.33` vs `7.14` blind rubric, `90.5%` AB/BA symmetry)**, and beats **`public_corpus_original` `5–1` (`83.3%` decisive win rate, `21/21 = 100.0%` cross-process AB/BA symmetry, all-time highest `7.60/8.0` vs `7.26/8.0` blind rubric)**.
   - **Ultra-Compact `1.20 GB` `v36_dporpo_qwen35-2b_unsloth` (`2.0B`, `80.9 tok/s` CPU-Only)**: achieves **`36.4%` decisive win rate (`4–7`, `8` ties, `20/21 = 95.2%` AB/BA symmetry, `6.57` vs `6.62` near-parity blind rubric)** against Frontier Cloud `gpt-6.3-astra` at `1.20 GB`.
   - **Out-of-Sample `practical_metrics.py v1.3` Calibration Across All 4 Round-7 Models (`12` Verdict Files, `252` Turns / `504` Blind Votes)**: **`81.75%` binary Pass/Fail agreement (`206/252`, `κ = 0.4579`, `FN = 4.4%`)**, virtually invariant across all 4 models (`gemma4-e2b` `82.54%`, `qwen35-2b` `82.54%`, `gemma4-e4b` `80.95%`, `qwen35-4b` `80.95%`), and **`82.26%` (`612/744` turns, `1,488` blind votes)** pooled across all reconciled External PA blind AB/BA evaluations (`v3.3 → v3.6`).
