# Complete Cross-Generation External PA Reply-Transformation Report (`224` Corpora, `89,600` Turns) Under Locked `practical_metrics.py v1.3`

- **Metric Version**: `evaluation/practical_metrics.py v1.3` + `evaluation/binding_guard.py v1.0` (Gate #3 locked PASS `#264`: `100.000%` Gold-1232 invariance, `18/18` adversarial PASS, `κ = 0.8868` in-sample / `κ = 0.7233` Round-6 `v35` out-of-sample / `κ = 0.635` pooled `708`-vote calibration).
- **Scope**: `16` Talkers (`v3.0 2B → v3.2 4B → v3.3 4B → v3.4 4B → Round-6 v3.5 2B & 4B → Round-7 v3.6 2B & 4B`) × `7` Original Agents × `2` Modes = **`224` corpora (`89,600` rewritten turns)** across all `7` untouched Tier-1 external PA benchmarks.

---

## 1. Unified Talker Leaderboard (`full_system_dual_kb`, `2,800` Turns / Talker)

| Talker Model | Family / Gen | `v1.3` InvPass ↑ | AncRec ↑ | AncPrec ↑ | BindGuard ↑ (Fail ↓) | `v1.3` TruncFail ↓ (Rate) | ValidCR ↑ | Glance Fit ↑ | Zero-AI/MD ↑ | `PID_τ` ↑ | Pass-2 Calls |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v36_dporpo_gemma4-e2b_unsloth` | Gemma-4 E2B (`R7 v3.6 2B`) | **81.8%** | 95.2% | 99.9% | **99.93%** (2) | 220 (7.9%) | 21.0% | 81.6% | 99.9% | **1.38** | 287 |
| `v36_dporpo_qwen35-2b_unsloth` | Qwen3.5-2B (`R7 v3.6 DPO-RPO 2B`) | **81.0%** | 93.3% | 99.8% | **99.79%** (6) | 233 (8.3%) | 24.7% | 86.0% | 100.0% | **1.37** | 324 |
| `v36_dporpo_gemma4-e4b_unsloth` | Gemma-4 E4B (`R7 v3.6 4B`) | **83.3%** | 95.3% | 99.9% | **99.93%** (2) | 238 (8.5%) | 19.7% | 80.7% | 100.0% | **1.38** | 324 |
| `v36_dporpo_qwen35-4b_unsloth` | Qwen3.5-4B (`R7 v3.6 DPO-RPO 4B`) | **82.4%** | 94.3% | 99.9% | **99.89%** (3) | 287 (10.2%) | 21.9% | 86.5% | 100.0% | **1.42** | 305 |
| `v35_dporpo_ep1_qwen35-4b_ablation` | Qwen3.5-4B (`v3.5 DPO-RPO ep1`) | **81.9%** | 95.0% | 99.9% | **99.89%** (3) | 300 (10.7%) | 24.0% | 87.7% | 100.0% | **1.42** | 294 |
| `v35_me_gemma4-e4b_unsloth` | Gemma-4 E4B (`v3.5` + `4B-1/2`) | **74.6%** | 92.5% | 99.9% | **99.89%** (3) | 434 (15.5%) | 23.5% | 90.6% | 99.9% | **1.33** | 235 |
| `v35_dporpo_qwen35-4b_unsloth` | Qwen3.5-4B (`v3.5 SFT` + `4B-1/2`) | **79.1%** | 94.1% | 99.9% | **99.96%** (1) | 381 (13.6%) | 22.3% | 90.2% | 99.9% | **1.41** | 294 |
| `v35_me_gemma4-e2b_unsloth` | Gemma-4 E2B (`v3.5 2B` + `4B-1/2`) | **83.5%** | 95.6% | 99.8% | **99.96%** (1) | 240 (8.6%) | 17.9% | 80.2% | 100.0% | **1.39** | 110 |
| `v35_me_qwen35-2b_unsloth` | Qwen3.5-2B (`v3.5 2B` + `4B-1/2`) | **75.4%** | 91.2% | 99.7% | **99.82%** (5) | 345 (12.3%) | 26.0% | 92.0% | 100.0% | **1.34** | 168 |
| `v34_me_gemma4-e4b_unsloth` | Gemma-4 E4B (`v3.4`) | **77.8%** | 93.9% | 99.9% | **99.96%** (1) | 427 (15.2%) | 16.3% | 85.1% | 96.0% | **1.34** | 272 |
| `v34_me_qwen35-4b_unsloth` | Qwen3.5-4B (`v3.4`) | **72.3%** | 92.1% | 100.0% | **99.96%** (1) | 608 (21.7%) | 18.5% | 93.6% | 96.0% | **1.33** | 380 |
| `v33_me_gemma4-e4b_unsloth` | Gemma-4 E4B (`v3.3`) | **68.9%** | 92.9% | 99.5% | **99.71%** (8) | 595 (21.2%) | 21.6% | 93.0% | 96.1% | **1.31** | 454 |
| `v32_me_gemma4-e4b_unsloth` | Gemma-4 E4B (`v3.2`) | **68.7%** | 93.1% | 99.4% | **99.32%** (19) | 593 (21.2%) | 25.2% | 94.9% | 97.5% | **1.30** | 492 |
| `v32_me_qwen35-4b_unsloth` | Qwen3.5-4B (`v3.2`) | **68.9%** | 92.9% | 99.3% | **99.68%** (9) | 609 (21.8%) | 22.8% | 96.8% | 96.8% | **1.25** | 410 |
| `v3_fast_gemma4-e2b_unsloth` | Gemma-4 E2B (`v3.0 2B`) | **73.3%** | 95.0% | 96.0% | **95.71%** (120) | 297 (10.6%) | 19.8% | 82.5% | 97.9% | **1.15** | 315 |
| `v3_fast_qwen35-2b_unsloth` | Qwen3.5-2B (`v3.0 2B`) | **65.7%** | 91.3% | 97.8% | **97.75%** (63) | 509 (18.2%) | 24.5% | 96.2% | 98.2% | **1.11** | 455 |

## 2. System Architecture Ablation: `bare_talker` vs `full_system_dual_kb` (`4B-1/4B-2` + `v1.3` Pass-2 + `#277` Micro-Repair)

| Talker Model | Bare `v1.3` InvPass | Dual-KB `v1.3` InvPass | Δ InvPass | Bare TruncFail | Dual-KB TruncFail | Δ TruncFail | Bare BindFail | Dual-KB BindFail | Bare `PID_τ` | Dual-KB `PID_τ` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v36_dporpo_gemma4-e2b_unsloth` | 75.1% | **81.8%** | +6.7 pp | 406 | **220** | -186 | 3 | **2** | 1.29 | **1.38** |
| `v36_dporpo_qwen35-2b_unsloth` | 74.6% | **81.0%** | +6.5 pp | 389 | **233** | -156 | 5 | **6** | 1.28 | **1.37** |
| `v36_dporpo_gemma4-e4b_unsloth` | 75.8% | **83.3%** | +7.5 pp | 430 | **238** | -192 | 1 | **2** | 1.30 | **1.38** |
| `v36_dporpo_qwen35-4b_unsloth` | 74.0% | **82.4%** | +8.4 pp | 464 | **287** | -177 | 2 | **3** | 1.30 | **1.42** |
| `v35_dporpo_ep1_qwen35-4b_ablation` | 74.2% | **81.9%** | +7.6 pp | 493 | **300** | -193 | 2 | **3** | 1.32 | **1.42** |
| `v35_me_gemma4-e4b_unsloth` | 70.1% | **74.6%** | +4.4 pp | 570 | **434** | -136 | 2 | **3** | 1.23 | **1.33** |
| `v35_dporpo_qwen35-4b_unsloth` | 70.8% | **79.1%** | +8.2 pp | 588 | **381** | -207 | 3 | **1** | 1.28 | **1.41** |
| `v35_me_gemma4-e2b_unsloth` | 79.6% | **83.5%** | +3.9 pp | 341 | **240** | -101 | 2 | **1** | 1.31 | **1.39** |
| `v35_me_qwen35-2b_unsloth` | 69.9% | **75.4%** | +5.6 pp | 496 | **345** | -151 | 4 | **5** | 1.26 | **1.34** |
| `v34_me_gemma4-e4b_unsloth` | 78.0% | **77.8%** | -0.3 pp | 416 | **427** | +11 | 1 | **1** | 1.31 | **1.34** |
| `v34_me_qwen35-4b_unsloth` | 67.3% | **72.3%** | +5.0 pp | 681 | **608** | -73 | 0 | **1** | 1.20 | **1.33** |
| `v33_me_gemma4-e4b_unsloth` | 62.1% | **68.9%** | +6.9 pp | 628 | **595** | -33 | 9 | **8** | 1.13 | **1.31** |
| `v32_me_gemma4-e4b_unsloth` | 62.7% | **68.7%** | +6.0 pp | 645 | **593** | -52 | 11 | **19** | 1.17 | **1.30** |
| `v32_me_qwen35-4b_unsloth` | 63.4% | **68.9%** | +5.5 pp | 665 | **609** | -56 | 3 | **9** | 1.12 | **1.25** |
| `v3_fast_gemma4-e2b_unsloth` | 72.9% | **73.3%** | +0.4 pp | 286 | **297** | +11 | 36 | **120** | 1.11 | **1.15** |
| `v3_fast_qwen35-2b_unsloth` | 62.1% | **65.7%** | +3.6 pp | 600 | **509** | -91 | 12 | **63** | 1.08 | **1.11** |

## 3. Frontier & Public Corpus Transformation Matrix (`full_system_dual_kb`)

| Talker Model | `public_corpus_original` InvPass / BindFail / TruncFail / `PID_τ` | `gpt-6.2-sol` InvPass / BindFail / TruncFail / `PID_τ` | `gpt-6.3-astra` InvPass / BindFail / TruncFail / `PID_τ` |
| --- | :---: | :---: | :---: |
| `v36_dporpo_gemma4-e2b_unsloth` | **95.0%** / 0B / 7T / 1.62 | **86.0%** / 0B / 24T / 1.60 | **81.8%** / 0B / 38T / 1.42 |
| `v36_dporpo_qwen35-2b_unsloth` | **94.5%** / 0B / 3T / 1.60 | **83.5%** / 0B / 29T / 1.49 | **78.0%** / 0B / 41T / 1.39 |
| `v36_dporpo_gemma4-e4b_unsloth` | **95.2%** / 0B / 6T / 1.54 | **86.2%** / 0B / 30T / 1.58 | **83.0%** / 0B / 33T / 1.42 |
| `v36_dporpo_qwen35-4b_unsloth` | **94.5%** / 0B / 8T / 1.56 | **87.0%** / 0B / 33T / 1.60 | **80.0%** / 0B / 44T / 1.42 |
| `v35_dporpo_ep1_qwen35-4b_ablation` | **96.0%** / 1B / 6T / 1.62 | **86.5%** / 0B / 34T / 1.59 | **80.2%** / 0B / 48T / 1.43 |
| `v35_me_gemma4-e4b_unsloth` | **93.8%** / 0B / 9T / 1.55 | **77.8%** / 0B / 54T / 1.54 | **72.2%** / 0B / 71T / 1.32 |
| `v35_dporpo_qwen35-4b_unsloth` | **95.0%** / 0B / 9T / 1.60 | **84.5%** / 0B / 47T / 1.60 | **77.2%** / 0B / 58T / 1.41 |
| `v35_me_gemma4-e2b_unsloth` | **95.5%** / 0B / 4T / 1.56 | **90.8%** / 0B / 20T / 1.62 | **84.2%** / 0B / 38T / 1.42 |
| `v35_me_qwen35-2b_unsloth` | **91.5%** / 1B / 5T / 1.50 | **79.5%** / 0B / 41T / 1.51 | **74.2%** / 0B / 51T / 1.38 |
| `v34_me_gemma4-e4b_unsloth` | **95.0%** / 0B / 6T / 1.54 | **83.0%** / 0B / 56T / 1.59 | **77.5%** / 0B / 68T / 1.41 |
| `v34_me_qwen35-4b_unsloth` | **92.2%** / 0B / 16T / 1.56 | **77.2%** / 0B / 77T / 1.55 | **70.2%** / 0B / 92T / 1.39 |
| `v33_me_gemma4-e4b_unsloth` | **89.8%** / 3B / 10T / 1.56 | **70.8%** / 2B / 70T / 1.49 | **65.5%** / 0B / 94T / 1.34 |
| `v32_me_gemma4-e4b_unsloth` | **90.2%** / 3B / 6T / 1.57 | **70.0%** / 3B / 73T / 1.46 | **64.5%** / 1B / 100T / 1.34 |
| `v32_me_qwen35-4b_unsloth` | **89.0%** / 1B / 13T / 1.47 | **75.5%** / 0B / 69T / 1.49 | **64.5%** / 2B / 109T / 1.27 |
| `v3_fast_gemma4-e2b_unsloth` | **81.2%** / 26B / 6T / 1.27 | **78.0%** / 15B / 22T / 1.28 | **73.5%** / 14B / 41T / 1.21 |
| `v3_fast_qwen35-2b_unsloth` | **86.2%** / 6B / 7T / 1.38 | **69.5%** / 11B / 54T / 1.25 | **59.8%** / 8B / 95T / 1.11 |

## 4. Per-Benchmark Breakdown (`full_system_dual_kb`, `v1.3` InvPass / TruncFail / BindFail)

| Talker Model | `chmap_test_pa_zh` | `crosswoz_test_zh` | `dianjin_csconv_test_zh` | `glaive_fc_v2_pa_en` | `multiwoz22_test_en` | `personamem_v2_bench_en` | `toolace_pa_en` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v36_dporpo_gemma4-e2b_unsloth` | 76.7% (41T/0B) | 83.5% (12T/0B) | 95.3% (4T/0B) | 85.2% (27T/0B) | 89.2% (19T/1B) | 68.2% (59T/0B) | 69.3% (58T/1B) |
| `v36_dporpo_qwen35-2b_unsloth` | 70.5% (52T/0B) | 88.0% (9T/0B) | 95.7% (1T/0B) | 89.9% (14T/0B) | 95.6% (4T/1B) | 51.1% (101T/0B) | 68.8% (52T/5B) |
| `v36_dporpo_gemma4-e4b_unsloth` | 71.9% (60T/0B) | 83.3% (22T/0B) | 96.1% (10T/0B) | 90.6% (20T/0B) | 94.9% (13T/0B) | 70.2% (57T/0B) | 73.5% (56T/2B) |
| `v36_dporpo_qwen35-4b_unsloth` | 74.8% (50T/0B) | 94.1% (3T/0B) | 98.0% (2T/1B) | 88.8% (20T/0B) | 94.3% (13T/1B) | 46.0% (137T/0B) | 69.6% (62T/1B) |
| `v35_dporpo_ep1_qwen35-4b_ablation` | 64.8% (79T/0B) | 92.0% (6T/0B) | 97.4% (1T/2B) | 88.6% (21T/0B) | 94.9% (12T/0B) | 51.4% (131T/0B) | 75.6% (50T/1B) |
| `v35_me_gemma4-e4b_unsloth` | 46.0% (151T/0B) | 83.7% (25T/0B) | 91.6% (8T/0B) | 89.1% (19T/0B) | 90.8% (21T/0B) | 46.4% (136T/0B) | 67.8% (74T/3B) |
| `v35_dporpo_qwen35-4b_unsloth` | 60.7% (103T/0B) | 89.6% (13T/0B) | 97.5% (4T/0B) | 87.5% (23T/0B) | 93.3% (12T/1B) | 40.3% (169T/0B) | 73.8% (57T/0B) |
| `v35_me_gemma4-e2b_unsloth` | 67.9% (83T/0B) | 88.0% (11T/0B) | 95.9% (2T/0B) | 88.8% (16T/0B) | 90.5% (14T/0B) | 73.3% (67T/0B) | 76.6% (47T/1B) |
| `v35_me_qwen35-2b_unsloth` | 48.1% (114T/0B) | 83.1% (10T/0B) | 93.5% (2T/2B) | 87.5% (19T/0B) | 94.0% (11T/1B) | 48.6% (124T/0B) | 67.3% (65T/2B) |
| `v34_me_gemma4-e4b_unsloth` | 51.7% (146T/0B) | 85.9% (22T/0B) | 95.3% (8T/0B) | 87.0% (29T/0B) | 94.3% (13T/0B) | 49.8% (141T/0B) | 73.5% (68T/1B) |
| `v34_me_qwen35-4b_unsloth` | 52.1% (181T/0B) | 88.8% (22T/0B) | 95.7% (9T/0B) | 77.1% (52T/0B) | 89.8% (25T/0B) | 27.3% (214T/0B) | 61.3% (105T/1B) |
| `v33_me_gemma4-e4b_unsloth` | 37.9% (200T/0B) | 77.5% (43T/0B) | 88.4% (11T/4B) | 79.7% (47T/0B) | 90.2% (22T/2B) | 31.4% (194T/0B) | 69.6% (78T/2B) |
| `v32_me_gemma4-e4b_unsloth` | 35.5% (221T/0B) | 79.2% (32T/0B) | 85.3% (16T/14B) | 82.1% (39T/0B) | 88.9% (24T/3B) | 32.4% (196T/0B) | 70.4% (65T/2B) |
| `v32_me_qwen35-4b_unsloth` | 39.3% (198T/0B) | 87.4% (17T/0B) | 93.5% (5T/4B) | 74.6% (53T/0B) | 90.2% (18T/1B) | 30.8% (202T/0B) | 54.5% (116T/4B) |
| `v3_fast_gemma4-e2b_unsloth` | 82.9% (28T/0B) | 75.3% (33T/1B) | 67.3% (3T/110B) | 84.7% (39T/0B) | 85.4% (24T/4B) | 65.4% (79T/0B) | 53.0% (91T/5B) |
| `v3_fast_qwen35-2b_unsloth` | 41.4% (130T/0B) | 78.2% (31T/2B) | 80.2% (3T/51B) | 76.6% (60T/0B) | 89.8% (16T/3B) | 35.6% (173T/0B) | 51.7% (96T/7B) |
