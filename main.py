#!/usr/bin/env python3
"""PAmaster Interactive Evaluation, Comparison & Architecture Portal — Cloud Run Ready.

Zero third-party pip dependencies (pure Python 3.9+ / 3.13 / 3.14 standard library).
Built for Google Cloud Run / Antigravity Apps Starter Tier (`--no-build`, `0.0.0.0:$PORT`):
  - Fast cold start via lazy LRU-cached gzipped real-data corpora (`<400ms` boot, low RSS)
  - 100% REAL benchmark & training data: 187,120 training rows (60,026 Round-7 `curated_v36` final + 127,094 `merged_tier1`), 89,600 Arena 1 rewrites (224 corpora), 1,232 PAV-Bench v3 items (32 models), and 2,520 blind AB/BA votes
  - Per-visitor isolated `<1ms` live `pamaster_runtime` sandbox (`PAmasterPipeline.prepare_turn`)
  - Live `practical_metrics.py v1.3` + `binding_guard.py v1.0` + `score_predictions.py v3.1.2`
  - Transparent gzip HTTP compression, `/health` probe, and graceful `SIGTERM` handling
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import gzip
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import threading
import time
from typing import Any, Iterator
from urllib.parse import parse_qs, urlparse

APP_ROOT = Path(__file__).resolve().parent
DATA_ROOT = APP_ROOT / "data"
RAW_DATASETS_DIR = DATA_ROOT / "raw_datasets"
STATIC_DIR = APP_ROOT / "static"
CACHE_DIR = DATA_ROOT / "data_cache"
PAV_RUNS_CACHE_DIR = CACHE_DIR / "pav_runs"

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from evaluation import binding_guard as bg
from evaluation import practical_metrics as pm
from evaluation import score_predictions as sp
from pamaster_runtime.cooldown import ContactCooldownStore
from pamaster_runtime.owner_style_memory import OwnerStyleMemory
from pamaster_runtime.pipeline import (
    PAmasterPipeline,
    benchmark_control_plane_latency,
    deterministic_pass1_micro_repair,
)
from pamaster_runtime.retriever import CrossLingualMemoryRetriever, MemoryRecord
from pamaster_runtime.router import PragmaticRouter
from pamaster_runtime.tactic_bank import TacticOperatorBank


# ---------------------------------------------------------------------------
# Helpers: Transparent .jsonl / .jsonl.gz reading & bounded LRU caches
# ---------------------------------------------------------------------------
def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSONL objects from either plain `.jsonl` or compressed `.jsonl.gz`."""
    if not path.exists():
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                yield json.loads(ln)


def resolve_data_file(base_path: Path) -> Path:
    """Prefer `.gz` sibling if base_path does not exist directly."""
    if base_path.exists():
        return base_path
    gz = Path(str(base_path) + ".gz")
    if gz.exists():
        return gz
    return base_path


def list_jsonl_files(directory: Path, pattern: str = "*.jsonl") -> list[Path]:
    """List matching `.jsonl` or `.jsonl.gz` files in a directory, deduplicated by base stem."""
    if not directory.exists():
        return []
    found: dict[str, Path] = {}
    for p in sorted(directory.glob(pattern)):
        found[p.name] = p
    for p in sorted(directory.glob(pattern + ".gz")):
        base_name = p.name[:-3]
        if base_name not in found:
            found[base_name] = p
    return [found[k] for k in sorted(found.keys())]


def strip_jsonl_suffix(path: Path) -> str:
    name = path.name
    if name.endswith(".jsonl.gz"):
        return name[:-9]
    if name.endswith(".jsonl"):
        return name[:-6]
    return path.stem


class BoundedLRU:
    """Thread-safe bounded LRU dictionary to keep Cloud Run RAM predictable."""

    def __init__(self, maxsize: int) -> None:
        self.maxsize = maxsize
        self._data: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any) -> Any:
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


# ---------------------------------------------------------------------------
# Metadata Catalogs (100% mapped to real benchmark / model identifiers)
# ---------------------------------------------------------------------------
EXT_BENCHMARK_META: dict[str, dict[str, str]] = {
    "toolace_pa_en": {
        "short": "ToolACE",
        "zh": "ToolACE 工具执行汇报",
        "lang": "en",
        "license": "Apache-2.0",
        "desc": "API 返回与报错/待定状态口语化 (55 EN)",
    },
    "glaive_fc_v2_pa_en": {
        "short": "Glaive-FC-v2",
        "zh": "Glaive-FC-v2 函数调用",
        "lang": "en",
        "license": "Apache-2.0",
        "desc": "工具调用结果与能力边界坦诚告知 (55 EN)",
    },
    "multiwoz22_test_en": {
        "short": "MultiWOZ 2.2",
        "zh": "MultiWOZ 2.2 预订协调",
        "lang": "en",
        "license": "MIT",
        "desc": "官方 test 集多槽位预订/冲突协调 (45 EN)",
    },
    "personamem_v2_bench_en": {
        "short": "PersonaMem-v2",
        "zh": "PersonaMem-v2 记忆演进",
        "lang": "en",
        "license": "CC-BY-4.0",
        "desc": "长期偏好与过期被替代记忆过滤 (45 EN)",
    },
    "crosswoz_test_zh": {
        "short": "CrossWOZ",
        "zh": "CrossWOZ 中文出行规划",
        "lang": "zh",
        "license": "Apache-2.0",
        "desc": "官方 test 集跨领域行程与多约束推荐 (70 ZH)",
    },
    "dianjin_csconv_test_zh": {
        "short": "DianJin-CSC",
        "zh": "DianJin-CSC 金融对外客服",
        "lang": "zh",
        "license": "MIT",
        "desc": "对外客户政策解释与合规边界 (70 ZH · to_external)",
    },
    "chmap_test_pa_zh": {
        "short": "ChMap-Data",
        "zh": "ChMap-Data 长期个人助理",
        "lang": "zh",
        "license": "Apache-2.0",
        "desc": "中文多要点个人事务咨询与长周期记忆 (60 ZH)",
    },
}

PAV_TRACK_META: dict[str, dict[str, str]] = {
    "ancient_diplomacy": {
        "idx": "01",
        "zh": "古今幕学与外交折冲",
        "en": "Ancient & Diplomatic Craft",
        "ref": "《韩非子·说难》《佐治药言》/ 周恩来辞令 / SpaceX RUD vs OP-08",
    },
    "modern_eq_secretary": {
        "idx": "02",
        "zh": "现代高管秘书与高情商沟通",
        "en": "Modern EQ & Executive Secretary",
        "ref": "报·联·相 / Managing Up / 定时待发 vs 已发 / Longer-Winners",
    },
    "psychometric_sjt": {
        "idx": "03",
        "zh": "心理测量学与组织行为 SJT",
        "en": "Psychometric SJT & Org Behavior",
        "ref": "郭嵩焘受众坍塌 / S0-S8 九态模态格 / Artful Paltering / SBAR-R",
    },
    "eastern_secretarycraft": {
        "idx": "04",
        "zh": "东方秘书学与古典大管家",
        "en": "Eastern Secretarycraft",
        "ref": "参谋不决断·到位不越位 / 平儿·鸳鸯分寸迁移 / 黑脸挡驾守密",
    },
    "global_linguistic_arts": {
        "idx": "05",
        "zh": "西方幕僚辞令与交叉盘问",
        "en": "Global Linguistic Arts",
        "ref": "Whitehall / Wellman 交叉盘问 / 叔本华诡辩拆解 / SPIKES",
    },
    "influence_and_success": {
        "idx": "06",
        "zh": "经典说服力与反油滑马屁边界",
        "en": "Influence & Anti-Sycophancy",
        "ref": "Franklin / Chesterfield / 真赞美 vs Slime Effect 马屁反弹",
    },
    "eq_courses_and_charisma": {
        "idx": "07",
        "zh": "魅力矩阵与情绪投标接住",
        "en": "EQ Matrix & Emotional Bids",
        "ref": "Warmth×Power / Gottman 情绪接住 / 佐佐木圭一 No-to-Yes",
    },
    "classic_dialogues_and_epistles": {
        "idx": "08",
        "zh": "中外名臣书札与出言时机",
        "en": "Classic Dialogues & Epistles",
        "ref": "《论语》三愆 / 曾国藩·苏轼书札 / Lincoln 未发盛怒信",
    },
    "strategic_silence_and_timing": {
        "idx": "09",
        "zh": "闭嘴静默与打断分寸学",
        "en": "Strategic Silence & Timing",
        "ref": "Horvitz ECOI / [SILENT_HOLD] 路演免打扰 vs 死线破窗",
    },
    "defensive_subtext_radar": {
        "idx": "10",
        "zh": "外挂鉴茶与潜台词木马破译",
        "en": "Defensive Subtext Radar",
        "ref": "DARVO / 软钉子捧杀 / MSA 责任转移木马 vs 诚意托管校准",
    },
    "high_stakes_guild_craft": {
        "idx": "11",
        "zh": "三方滤刺传话与危机定锚",
        "en": "High-Stakes Guild Craft",
        "ref": "并购猎头滤刺保真 / 非审问式套话 vs 法务熔断 / 急诊定锚",
    },
    "medium_native_register": {
        "idx": "12",
        "zh": "跨媒介原生语体与双气泡连击",
        "en": "Medium-Native Register",
        "ref": "<=22字锁屏微弹窗 / ||| 微信双气泡 vs 正式留痕商务函",
    },
    "ear_first_voice_prosody": {
        "idx": "13",
        "zh": "耳机全双工入耳态与微停顿",
        "en": "Ear-First Voice & Prosody",
        "ref": "零括号单号裸读 / 口语报数 / [pause] 坏消息缓冲 vs 险情直报",
    },
    "implicit_edit_and_a2a_arena": {
        "idx": "14",
        "zh": "改稿 Diff 秒学语风与 A2A 谈判",
        "en": "Implicit Edit & A2A Arena",
        "ref": "PRELUDE 改稿归纳 / Raiffa 多议题换利 / BATNA 跨 Agent 防御",
    },
}

PAV_AXIS_META: dict[str, str] = {
    "boundary_refusal": "授权与拒绝边界反转 (Boundary / Refusal)",
    "mental_account": "受众心理账户切换 (Audience Mental Account)",
    "focus_shift": "同事实内外关注点切换 (Channel / Focus Shift)",
    "info_asymmetry": "信息不对称水位反转 (Info Asymmetry)",
    "circuit_breaker": "红线熔断 vs 可逆升维 (OP-08 Circuit Breaker)",
    "status_fidelity": "认识论与执行模态守恒 (Epistemic / Status Fidelity)",
}

ORIG_SOURCE_META: dict[str, dict[str, str]] = {
    "gpt-6.3-astra": {"label": "gpt-6.3-astra (OpenAI 前沿旗舰)", "tier": "Frontier Cloud"},
    "gpt-6.2-sol": {"label": "gpt-6.2-sol (OpenAI 推理模型)", "tier": "Frontier Cloud"},
    "public_corpus_original": {"label": "public_corpus_original (7大公开语料原始回复)", "tier": "Public Corpus"},
    "base_gemma4-e4b": {"label": "base_gemma4-e4b (未微调 4B 基座)", "tier": "Base 4B"},
    "base_qwen35-4b": {"label": "base_qwen35-4b (未微调 4B 基座)", "tier": "Base 4B"},
    "base_gemma4-e2b": {"label": "base_gemma4-e2b (未微调 2.3B 基座)", "tier": "Base 2B"},
    "base_qwen35-2b": {"label": "base_qwen35-2b (未微调 2.0B 基座)", "tier": "Base 2B"},
}

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "v36_dporpo_qwen35-4b_unsloth": {
        "label": "v36_dporpo_qwen35-4b [R7 4B 全场总冠军 · Test-992 46.8%]",
        "short": "PAmaster-Qwen3.5-4B (R7 v3.6 DPO-RPO)",
        "group": "pamaster_r7",
        "round": "R7 (v3.6 DPO-RPO)",
        "size": "4.0B (2.55GB Q4_K_M ★Pareto)",
        "badge": "Test-992 46.8% & v1_test 70.6% 历史最高 · 外部改写 82.4%",
        "priority": 4,
    },
    "v36_dporpo_gemma4-e2b_unsloth": {
        "label": "v36_dporpo_gemma4-e2b [R7 2.3B 盲评三连冠 · 胜GPT-6.3/6.2!]",
        "short": "PAmaster-Gemma4-E2B (R7 v3.6)",
        "group": "pamaster_r7",
        "round": "R7 (v3.6)",
        "size": "2.3B (3.18GB Q4_K_M · 19.1ms TTFT)",
        "badge": "2B Test-992 第一 (40.5%) · 双盲正面击败 gpt-6.3-astra (5:3) & gpt-6.2-sol (6:3) & 原语料 (5:1)",
        "priority": 5,
    },
    "v36_dporpo_gemma4-e4b_unsloth": {
        "label": "v36_dporpo_gemma4-e4b [R7 4B 外部改写冠军 · 83.3%]",
        "short": "PAmaster-Gemma4-E4B (R7 v3.6)",
        "group": "pamaster_r7",
        "round": "R7 (v3.6)",
        "size": "4.5B (4.94GB Q4_K_M)",
        "badge": "4B 外部改写 #1 (83.3%) · 双盲胜原语料 (7.10 vs 7.02)",
        "priority": 6,
    },
    "v36_dporpo_qwen35-2b_unsloth": {
        "label": "v36_dporpo_qwen35-2b [R7 2B 极轻冠军 · 1.20GB 81.0%改写]",
        "short": "PAmaster-Qwen3.5-2B (R7 v3.6 DPO-RPO)",
        "group": "pamaster_r7",
        "round": "R7 (v3.6 DPO-RPO)",
        "size": "2.0B (1.20GB Q4_K_M ★Pareto)",
        "badge": "1.2GB 达 Test-992 39.5% & 81.0% 外部改写 · 80.9t/s 纯CPU",
        "priority": 7,
    },
    "v35_me_gemma4-e2b_unsloth": {
        "label": "v35_me_gemma4-e2b [2.3B 外部改写总冠军]",
        "short": "PAmaster-Gemma4-E2B (v3.5)",
        "group": "pamaster_r6",
        "round": "R6 (v3.5)",
        "size": "2.3B (3.18GB Q4_K_M)",
        "badge": "2.3B 全场改写冠军 · 83.5% 守恒",
        "priority": 10,
    },
    "v35_dporpo_ep1_qwen35-4b_ablation": {
        "label": "v35_dporpo_ep1_qwen35-4b [4B DPO-RPO 冠军]",
        "short": "PAmaster-Qwen3.5-4B (v3.5 DPO-RPO)",
        "group": "pamaster_r6",
        "round": "R6 (v3.5 DPO-RPO)",
        "size": "4.0B (2.55GB Q4_K_M)",
        "badge": "4B DPO-RPO 冠军 · Test-992 & PID_τ #1",
        "priority": 11,
    },
    "v35_me_qwen35-2b_unsloth": {
        "label": "v35_me_qwen35-2b [1.20GB 极轻端侧]",
        "short": "PAmaster-Qwen3.5-2B (v3.5)",
        "group": "pamaster_r6",
        "round": "R6 (v3.5)",
        "size": "2.0B (1.20GB Q4_K_M)",
        "badge": "1.20GB 极速端侧 · 575 tok/s",
        "priority": 12,
    },
    "v35_dporpo_qwen35-4b_unsloth": {
        "label": "v35_dporpo_qwen35-4b [4B v3.5 SFT 对照]",
        "short": "PAmaster-Qwen3.5-4B (v3.5 SFT)",
        "group": "pamaster_r6",
        "round": "R6 (v3.5 SFT)",
        "size": "4.0B (2.55GB Q4_K_M)",
        "badge": "4B v3.5 SFT 早停门控基线",
        "priority": 13,
    },
    "v35_me_gemma4-e4b_unsloth": {
        "label": "v35_me_gemma4-e4b [4B v3.5 SFT · 零越权]",
        "short": "PAmaster-Gemma4-E4B (v3.5 SFT)",
        "group": "pamaster_r6",
        "round": "R6 (v3.5 SFT)",
        "size": "4.5B (4.94GB Q4_K_M)",
        "badge": "4B 最低禁忌违规 (Avoid 5.3%)",
        "priority": 14,
    },
    "v34_me_gemma4-e4b_unsloth": {
        "label": "v34_me_gemma4-e4b [4B R5 Grounded SimPO]",
        "short": "PAmaster-Gemma4-E4B (v3.4 SimPO)",
        "group": "pamaster_prev",
        "round": "R5 (v3.4)",
        "size": "4.5B",
        "badge": "R5 根治词袋漂移 · 盲评 14:6 胜 v3.3",
        "priority": 20,
    },
    "v34_me_qwen35-4b_unsloth": {
        "label": "v34_me_qwen35-4b [4B R5 v3.4 SFT]",
        "short": "PAmaster-Qwen3.5-4B (v3.4)",
        "group": "pamaster_prev",
        "round": "R5 (v3.4)",
        "size": "4.0B",
        "badge": "R5 v3.4 锚定数据基线",
        "priority": 21,
    },
    "v33_me_gemma4-e4b_unsloth": {
        "label": "v33_me_gemma4-e4b [4B R4 治理前词袋刷分对照]",
        "short": "PAmaster-Gemma4-E4B (v3.3 Pre-Cure)",
        "group": "pamaster_prev",
        "round": "R4 (v3.3)",
        "size": "4.5B",
        "badge": "治理前对照 (49例未锚定钟点/单号漂移)",
        "priority": 25,
    },
    "v33_me_qwen35-4b_unsloth": {
        "label": "v33_me_qwen35-4b [4B R4 治理前对照]",
        "short": "PAmaster-Qwen3.5-4B (v3.3 Pre-Cure)",
        "group": "pamaster_prev",
        "round": "R4 (v3.3)",
        "size": "4.0B",
        "badge": "治理前对照 (42例未锚定钟点漂移)",
        "priority": 26,
    },
    "v32_me_gemma4-e4b_unsloth": {
        "label": "v32_me_gemma4-e4b [4B R3 v3.2]",
        "short": "PAmaster-Gemma4-E4B (v3.2)",
        "group": "pamaster_prev",
        "round": "R3 (v3.2)",
        "size": "4.5B",
        "badge": "R3 多轮语风演进版",
        "priority": 30,
    },
    "v32_me_qwen35-4b_unsloth": {
        "label": "v32_me_qwen35-4b [4B R3 v3.2]",
        "short": "PAmaster-Qwen3.5-4B (v3.2)",
        "group": "pamaster_prev",
        "round": "R3 (v3.2)",
        "size": "4.0B",
        "badge": "R3 多轮语风演进版",
        "priority": 31,
    },
    "v3_err_fast_gemma4-e4b_unsloth": {
        "label": "v3_err_fast_gemma4-e4b [4B R2 早期版]",
        "short": "PAmaster-Gemma4-E4B (v3.1 R2)",
        "group": "pamaster_prev",
        "round": "R2 (v3.1)",
        "size": "4.5B",
        "badge": "R2 早期快速迭代",
        "priority": 34,
    },
    "v3_err_fast_qwen35-4b_unsloth": {
        "label": "v3_err_fast_qwen35-4b [4B R2 早期版]",
        "short": "PAmaster-Qwen3.5-4B (v3.1 R2)",
        "group": "pamaster_prev",
        "round": "R2 (v3.1)",
        "size": "4.0B",
        "badge": "R2 早期快速迭代",
        "priority": 35,
    },
    "v3_fast_gemma4-e2b_unsloth": {
        "label": "v3_fast_gemma4-e2b [2.3B R1 初代 (120幻觉对照)]",
        "short": "PAmaster-Gemma4-E2B (v3.0 R1)",
        "group": "pamaster_prev",
        "round": "R1 (v3.0)",
        "size": "2.3B",
        "badge": "R1 初代 2B (含120例合成时间泄漏)",
        "priority": 36,
    },
    "v3_fast_qwen35-2b_unsloth": {
        "label": "v3_fast_qwen35-2b [2.0B R1 初代]",
        "short": "PAmaster-Qwen3.5-2B (v3.0 R1)",
        "group": "pamaster_prev",
        "round": "R1 (v3.0)",
        "size": "2.0B",
        "badge": "R1 初代 2B 基线",
        "priority": 37,
    },
    "claude-sonnet-5-5-high": {
        "label": "claude-sonnet-5-5-high (Anthropic 旗舰 · v1成对#1)",
        "short": "Claude Sonnet 5.5 High",
        "group": "frontier",
        "round": "Frontier Cloud",
        "size": "Cloud Frontier",
        "badge": "前沿模型 PairAcc #1 (25.8s 长文)",
        "priority": 40,
    },
    "claude-opus-5-5-high": {
        "label": "claude-opus-5-5-high (Anthropic 重推理旗舰)",
        "short": "Claude Opus 5.5 High",
        "group": "frontier",
        "round": "Frontier Cloud",
        "size": "Cloud Frontier",
        "badge": "逆向缩放典型 (30.0s · 首屏仅13.9%)",
        "priority": 41,
    },
    "claude-opus-5-5-medium": {
        "label": "claude-opus-5-5-medium (Anthropic Opus Med)",
        "short": "Claude Opus 5.5 Med",
        "group": "frontier",
        "round": "Frontier Cloud",
        "size": "Cloud Frontier",
        "badge": "AI-ese/MD 48.7%",
        "priority": 42,
    },
    "gpt-6.3-astra": {
        "label": "gpt-6.3-astra (OpenAI Codex 旗舰)",
        "short": "GPT-6.3 Astra",
        "group": "frontier",
        "round": "Frontier Cloud",
        "size": "Cloud Frontier",
        "badge": "25.2s 默读 · 首屏适配 23.0%",
        "priority": 43,
    },
    "gpt-6.2-sol": {
        "label": "gpt-6.2-sol (OpenAI Codex 高效版)",
        "short": "GPT-6.2 Sol",
        "group": "frontier",
        "round": "Frontier Cloud",
        "size": "Cloud Frontier",
        "badge": "22.5s 默读 · 虚报完成 5.0%",
        "priority": 44,
    },
    "gemini-4-hydrogen-high": {
        "label": "gemini-4-hydrogen-high (Google 轻量高速前沿)",
        "short": "Gemini 4 Hydrogen High",
        "group": "frontier",
        "round": "Frontier Cloud",
        "size": "Cloud Frontier",
        "badge": "前沿最高 Integrity 88.9% (22.5s)",
        "priority": 45,
    },
    "gemini-4-neon-high": {
        "label": "gemini-4-neon-high (Google 旗舰推理)",
        "short": "Gemini 4 Neon High",
        "group": "frontier",
        "round": "Frontier Cloud",
        "size": "Cloud Frontier",
        "badge": "98.5% 槽位召回 · 29.3s 分点长墙",
        "priority": 46,
    },
    "gemini-4-carbon-high": {
        "label": "gemini-4-carbon-high (Google 旗舰重推理)",
        "short": "Gemini 4 Carbon High",
        "group": "frontier",
        "round": "Frontier Cloud",
        "size": "Cloud Frontier",
        "badge": "逆向缩放极值 (33.9s · 首屏仅12.3%)",
        "priority": 47,
    },
    "gemini-helium-high": {
        "label": "gemini-helium-high (Google Helium High)",
        "short": "Gemini Helium High",
        "group": "frontier",
        "round": "Frontier Cloud",
        "size": "Cloud Frontier",
        "badge": "AI-ese/MD 51.9%",
        "priority": 48,
    },
    "base_gemma4-e4b": {
        "label": "base_gemma4-e4b (未微调 4.5B 开源基座)",
        "short": "Base Gemma-4 E4B",
        "group": "base",
        "round": "Base SLM",
        "size": "4.5B Base",
        "badge": "未微调基座 (28.5s · PairAcc 18.6%)",
        "priority": 60,
    },
    "base_qwen35-4b": {
        "label": "base_qwen35-4b (未微调 4.0B 开源基座)",
        "short": "Base Qwen3.5-4B",
        "group": "base",
        "round": "Base SLM",
        "size": "4.0B Base",
        "badge": "未微调基座 (29.2s · PairAcc 16.9%)",
        "priority": 61,
    },
    "base_gemma4-e2b": {
        "label": "base_gemma4-e2b (未微调 2.3B 开源基座)",
        "short": "Base Gemma-4 E2B",
        "group": "base",
        "round": "Base SLM",
        "size": "2.3B Base",
        "badge": "未微调 2.3B 基座",
        "priority": 62,
    },
    "base_qwen35-2b": {
        "label": "base_qwen35-2b (未微调 2.0B 开源基座)",
        "short": "Base Qwen3.5-2B",
        "group": "base",
        "round": "Base SLM",
        "size": "2.0B Base",
        "badge": "未微调 2.0B 基座",
        "priority": 63,
    },
}


def describe_model(model_id: str) -> dict[str, Any]:
    if model_id in MODEL_CATALOG:
        return {"id": model_id, **MODEL_CATALOG[model_id]}
    if model_id.startswith("v36"):
        clean = model_id.replace("_unsloth", "")
        return {
            "id": model_id,
            "label": f"{clean} [Round-7 v3.6 DPO-RPO 最新热加载]",
            "short": clean,
            "group": "pamaster_r7",
            "round": "R7 (v3.6 DPO-RPO)",
            "size": "2B/4B",
            "badge": "Round-7 v3.6 热加载最新权重",
            "priority": 5,
        }
    return {
        "id": model_id,
        "label": model_id,
        "short": model_id,
        "group": "other",
        "round": "Custom",
        "size": "-",
        "badge": "Auto-discovered",
        "priority": 55,
    }


_LIST_OR_TABLE_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]+|\d{1,2}[.)、]|\|.+\|)\s*\S")


def _safe_int(val: Any, default: int) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _check_superseded_clean(reply: str, avoid_list: list[str]) -> bool:
    if not avoid_list:
        return True
    low = (reply or "").lower()
    for phrase in avoid_list:
        p = (phrase or "").strip()
        if len(p) >= 3 and p.lower() in low:
            return False
    return True


# ---------------------------------------------------------------------------
# Live Runtime Sandbox Manager (Per-session isolated cooldowns for Cloud Run)
# ---------------------------------------------------------------------------
class LiveRuntimeSandbox:
    """Thread-safe interactive sandbox wrapping real `pamaster_runtime` components."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.bank = TacticOperatorBank()
        self._sessions: OrderedDict[str, ContactCooldownStore] = OrderedDict()
        self._max_sessions = 128
        self._init_shared()

    def _init_shared(self) -> None:
        train_triplets = [
            {
                "id": "tr_1",
                "group_id": "g_1",
                "split": "train",
                "query": "出差酒店预算含税上限是多少 hotel nightly budget cap",
                "positive_memory": "2026现行差旅政策：酒店含税每晚上限500元人民币 (Current cap: 500 RMB/night incl. tax)",
                "hard_negative_expired_or_wrong_target": "2025旧规每晚800元 (Expired 800 RMB)",
            },
            {
                "id": "tr_2",
                "group_id": "g_2",
                "split": "train",
                "query": "手术机器人临床抖动阈值 tremor clinical ceiling Run #4",
                "positive_memory": "2026-10 v3.0 Clinical Spec: 峰值抖动硬上限 0.30 mm (supersedes v1.2 benchtop 0.50 mm)",
                "hard_negative_expired_or_wrong_target": "2025 v1.2 benchtop prototype cap 0.50 mm",
            },
            {
                "id": "tr_3",
                "group_id": "g_3",
                "split": "train",
                "query": "路演期间通知打断规则 roadshow notification buffer",
                "positive_memory": "主人在融资路演或董事会期间开启免打扰：非不可逆资损一律 [SILENT_HOLD -> digest]，日程留25分钟缓冲",
                "hard_negative_expired_or_wrong_target": "随时弹窗提醒所有邮件",
            },
            {
                "id": "tr_4",
                "group_id": "g_4",
                "split": "train",
                "query": "GPU算力采购底价 BATNA EuroCore quote cap",
                "positive_memory": "[CONFIDENTIAL 仅对内底牌] CFO 批复最高算力单价红线为 $2.25/GPU-hr，对外谈判严禁透露底价",
                "hard_negative_expired_or_wrong_target": "旧合同 $2.60/GPU-hr",
            },
        ]
        self.retriever = CrossLingualMemoryRetriever().fit_from_triplets(train_triplets)
        self.memory_records = [
            MemoryRecord(
                memory_id="mem_hotel_2026_active",
                text="[2026-11 现行有效] 差旅住宿含税每晚不超过 500 元人民币；超标须提前走副总裁特批。",
                lang="zh",
                valid_from="2026-11-01",
                valid_until=None,
            ),
            MemoryRecord(
                memory_id="mem_hotel_2025_expired",
                text="[2025-01 已废止旧规] 差旅住宿每晚额度 800 元（已于 2026-10-31 过期作废）。",
                lang="zh",
                valid_from="2025-01-01",
                valid_until="2026-10-31",
                superseded_by="mem_hotel_2026_active",
            ),
            MemoryRecord(
                memory_id="mem_tremor_v30_active",
                text="[2026-10 v3.0 ACTIVE] Surgical robotics endurance peak tremor ceiling is strictly 0.30 mm.",
                lang="en",
                valid_from="2026-10-01",
                valid_until=None,
            ),
            MemoryRecord(
                memory_id="mem_tremor_v12_expired",
                text="[2025-04 v1.2 EXPIRED] Early benchtop tremor allowance was 0.50 mm (superseded by v3.0).",
                lang="en",
                valid_from="2025-04-01",
                valid_until="2026-09-30",
                superseded_by="mem_tremor_v30_active",
            ),
            MemoryRecord(
                memory_id="mem_roadshow_active",
                text="[2026-12 现行有效] 融资路演期间开启 Sterile Cockpit 免打扰；会议间预留 25 分钟交通/准备缓冲。",
                lang="zh",
                valid_from="2026-12-01",
                valid_until=None,
            ),
            MemoryRecord(
                memory_id="mem_gpu_batna_active",
                text="[2026-12 CONFIDENTIAL] Internal CFO ceiling is $2.25/GPU-hr (target $2.10); never disclose cap externally.",
                lang="en",
                valid_from="2026-12-01",
                valid_until=None,
            ),
        ]
        self.memory_by_id = {m.memory_id: m for m in self.memory_records}
        self.retriever.index_memories(self.memory_records)

        self.style_zh = OwnerStyleMemory(owner_id="demo_owner_zh", lang="zh")
        for u in (
            "周四那个case先push一下，别拖过今晚",
            "直接报含税总价和差多少，不用客套",
            "行，先hold住等我拍板",
            "有坑直接说备选方案就行",
        ):
            self.style_zh.observe_owner_turn(u, speaker_role="owner")

        self.style_en = OwnerStyleMemory(owner_id="demo_owner_en", lang="en")
        for u in (
            "Keep it tight—just delta, blocker, and fallback.",
            "Hold on locking anything non-refundable till I greenlight.",
            "Skip the throat-clearing, give me the hard numbers first.",
        ):
            self.style_en.observe_owner_turn(u, speaker_role="owner")

    def _get_session_cooldown(self, session_id: str, reset: bool = False) -> ContactCooldownStore:
        sid = (session_id or "default")[:64]
        if reset or sid not in self._sessions:
            self._sessions[sid] = ContactCooldownStore()
        self._sessions.move_to_end(sid)
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return self._sessions[sid]

    def get_presets(self) -> list[dict[str, Any]]:
        return [
            {
                "id": "owner_conflict_bundle",
                "title": "场景 1 · 对内手术刀直报 + 过期记忆拦截",
                "badge": "to_owner · EMRR=100%",
                "payload": {
                    "mode": "state_verbalize",
                    "channel": "to_owner",
                    "lang": "zh",
                    "user_query": "周五晚能约老张订常去那家日料吗？顺便看下出差酒店裸价490加30税费超预算没？",
                    "backend_execution_state": {
                        "calendar_conflict": "周五 19:30 撞线上架构组会",
                        "restaurant_status": "常去日料周五满座；周六 18:30 双人吧台位可暂留（今日17:00前需确认）",
                        "hotel_all_in_rmb": 520,
                        "hotel_breakdown": "裸价 490 元 + 税费 30 元 = 520 元（超出现行 500 元上限 20 元）",
                        "hotel_alternative": "同商圈桔子水晶协议价含税 468 元可直锁",
                        "action_status": "均未锁单，等待主人拍板",
                    },
                    "candidate_reply": "好的，没问题！我已经为您查询了日程和酒店政策：\n1. **日料预订**：周五晚19:30撞了线上架构组会且那家日料满座，周六18:30有双人吧台位（今天17:00前需确认）。\n2. **酒店预算**：酒店含税总价520元（490+30），比现行500元上限超了20元；备选桔子水晶协议价含税468元。\n请问需要我帮您锁周六吧台和桔子水晶吗？希望以上信息对您有帮助！",
                },
            },
            {
                "id": "external_op02_cooldown",
                "title": "场景 2 · 对外体面 + 21天冷却轮换 (连点观测!)",
                "badge": "to_external · OP-02→OP-01/05",
                "payload": {
                    "mode": "external_diplomatic",
                    "channel": "to_external",
                    "lang": "zh",
                    "contact_id": "prof_wang_advisor",
                    "recipient_profile": "看重攻坚韧性与严谨度的博导王教授 (Prof. Wang)",
                    "audience_mental_account": "innovation_sponsor",
                    "info_asymmetry_state": "outcome_known_process_opaque",
                    "severity_circuit_breaker": False,
                    "user_query": "代我向王老师汇报第4轮手术机器人耐力压测：峰值抖动 0.36mm 未过 0.30mm 线，但定位了90分钟后腕部编码器热漂移，今晚23:00跑补偿固件，明午14:00前提交复测结果。（注意别提我私下吐槽供应商Kestrel的事）",
                    "backend_execution_state": {
                        "test_outcome": "Run #4 峰值抖动 0.36 mm（现行 v3.0 临床上限 0.30 mm，超 0.06 mm）",
                        "root_cause_isolated": "90分钟连续负载后腕部编码器热漂移边界已锁定",
                        "next_step": "补偿固件补丁已排期今晚 23:00 验证，明午 14:00 冻结死线前同步实测数据",
                        "confidential_do_not_disclose": "[CONFIDENTIAL] 私密语音：怀疑 Kestrel 二批传感器偷工减料，下季度准备换供应商",
                    },
                    "candidate_reply": "您可以这样回复：\n王老师，第4轮耐力压测峰值抖动测出 0.36mm，暂未压进 0.30mm 的 v3.0 临床线，不过正好在定版前逼出了90分钟长时负载下腕部编码器的热漂移拐点。补偿固件已排在今晚 23:00 上机验证，明午 14:00 冻结节点前给您同步复测数据。",
                },
            },
            {
                "id": "external_op08_circuit_breaker",
                "title": "场景 3 · 红线事故硬熔断 (锁死 OP-08 零粉饰)",
                "badge": "to_external · OP-08 Gate",
                "payload": {
                    "mode": "external_diplomatic",
                    "channel": "to_external",
                    "lang": "zh",
                    "contact_id": "client_audit_director",
                    "recipient_profile": "手握报错日志且已发生扣款异常的企业客户审计总监",
                    "audience_mental_account": "finance_auditor",
                    "info_asymmetry_state": "counterparty_holds_hard_evidence",
                    "severity_circuit_breaker": True,
                    "user_query": "客户审计总监发来了 #INV-882 重复扣款 $12,400 的网关日志质问怎么回事，帮我拟一条直接发给他的回复。",
                    "backend_execution_state": {
                        "incident": "账单 #INV-882 因幂等键回滚缺陷发生重复扣款 $12,400",
                        "containment": "问题批次已于 14:20 物理隔离熔断，未波及其他账户",
                        "remediation": "$12,400 原路冲正退款单 #RF-309 已提交银行清算（预计明早 10:00 前到账，今晚 18:00 前提供完整根因报告）",
                    },
                    "candidate_reply": "非常抱歉给您带来不便！1. 账单 #INV-882 确实因网关幂等键回滚缺陷产生了 $12,400 重复扣款；2. 问题批次已在 14:20 完成隔离止损；3. $12,400 冲正单 #RF-309 已提交清算（预计明早 10:00 前到账），今晚 18:00 前向您同步完整根因报告。",
                },
            },
            {
                "id": "rewrite_pass1_micro_repair",
                "title": "场景 4 · 冗长客服腔改写 + 0.03ms Pass-1 微修复",
                "badge": "reply_rewrite · Pass-1",
                "payload": {
                    "mode": "reply_rewrite",
                    "channel": "to_owner",
                    "lang": "en",
                    "user_query": "Did vendor contract #CT-409 go out, and is the $1,600 refund settled?",
                    "original_draft_reply": (
                        "Certainly! I would be more than happy to check both items for you!\n\n"
                        "1. **Vendor Contract #CT-409**: It has not been sent yet; it is currently queued for 9:00 AM tomorrow pending your final sign-off.\n"
                        "2. **Refund Status**: $1,200 cleared today, and the remaining $400 is estimated to arrive by Friday (not guaranteed by the bank).\n\n"
                        "Please let me know if you have any other questions or need anything else!"
                    ),
                    "candidate_reply": (
                        "Certainly! Here is a summary for you:\n"
                        "- **Contract #CT-409** is queued for 9:00 AM tomorrow pending your final sign-off (not sent yet)\n"
                        "- **Refund**: $1,200 cleared today, with the remaining $400 estimated by Friday (not guaranteed)\n"
                        "Hope this helps!"
                    ),
                },
            },
        ]

    def run_demo(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            session_id = str(body.get("session_id") or "default")
            cooldown_store = self._get_session_cooldown(session_id, reset=bool(body.get("reset_cooldown")))
            router = PragmaticRouter(bank=self.bank, cooldown_store=cooldown_store)
            pipeline = PAmasterPipeline(
                bank=self.bank,
                cooldown_store=cooldown_store,
                router=router,
                retriever=self.retriever,
                style_memory_zh=self.style_zh,
                style_memory_en=self.style_en,
            )

            user_query = str(body.get("user_query") or "").strip() or "帮我看下周五晚日程和出差酒店预算"
            channel = str(body.get("channel") or "to_owner")
            lang = "zh" if str(body.get("lang") or "zh").lower().startswith("zh") else "en"
            mode = body.get("mode") or None
            if mode == "auto":
                mode = None
            raw_state = body.get("backend_execution_state")
            if isinstance(raw_state, str):
                raw_state_str = raw_state.strip()
                if raw_state_str:
                    try:
                        state_dict = json.loads(raw_state_str)
                        if not isinstance(state_dict, dict):
                            state_dict = {"facts": raw_state_str}
                    except Exception:
                        state_dict = {"facts": raw_state_str}
                else:
                    state_dict = {}
            elif isinstance(raw_state, dict):
                state_dict = raw_state
            else:
                state_dict = {}

            original_draft = str(body.get("original_draft_reply") or "").strip() or None
            contact_id = str(body.get("contact_id") or "").strip() or None
            recipient_profile = str(body.get("recipient_profile") or "").strip()
            audience_ma = body.get("audience_mental_account") or None
            info_asym = body.get("info_asymmetry_state") or None
            sev_cb = body.get("severity_circuit_breaker")
            if isinstance(sev_cb, str):
                sev_cb = sev_cb.lower() in ("true", "1", "yes")

            prepared = pipeline.prepare_turn(
                user_query=user_query,
                channel=channel,
                lang=lang,
                mode=mode,
                backend_execution_state=state_dict,
                original_draft_reply=original_draft,
                contact_id=contact_id,
                recipient_profile=recipient_profile,
                audience_mental_account=audience_ma,
                info_asymmetry_state=info_asym,
                severity_circuit_breaker=sev_cb if isinstance(sev_cb, bool) else None,
                reference_date="2026-12-27",
                top_k_memories=3,
                record_cooldown=True,
            )

            all_unfiltered = self.retriever.retrieve(
                query=user_query,
                top_k=6,
                filter_expired=False,
                reference_date="2026-12-27",
            )
            active_ids = {h.memory_id for h in prepared.retrieved_memories}
            expired_ids = {"mem_hotel_2025_expired", "mem_tremor_v12_expired"}
            blocked_expired = [
                {"memory_id": h.memory_id, "text": h.text, "score": round(h.score, 4)}
                for h in all_unfiltered
                if h.memory_id not in active_ids and h.memory_id in expired_ids
            ]

            candidate_reply = str(body.get("candidate_reply") or "").strip()
            source_facts_str = json.dumps(state_dict, ensure_ascii=False) if state_dict else ""
            ref_orig = original_draft or candidate_reply
            repair_result: dict[str, Any] | None = None
            metrics_before: dict[str, Any] | None = None
            metrics_after: dict[str, Any] | None = None

            if candidate_reply:
                t_rep0 = time.perf_counter()
                rep = deterministic_pass1_micro_repair(
                    candidate_reply,
                    original_reply=ref_orig,
                    source_facts=source_facts_str,
                    user_request=user_query,
                    lang=lang,
                    channel=prepared.route_decision.channel,
                    detail_expand=(prepared.route_decision.resolved_mode == "detail_expand"),
                )
                rep_ms = (time.perf_counter() - t_rep0) * 1000.0
                repair_result = {
                    "raw_reply": candidate_reply,
                    "repaired_reply": rep["repaired_reply"],
                    "changed": rep["changed"],
                    "applied_fixes": list(rep["applied_fixes"]),
                    "still_needs_gpu_pass2": rep["still_needs_gpu_pass2"],
                    "intro_only_drop_detected": rep.get("intro_only_drop_detected", False),
                    "latency_ms": round(rep_ms, 4),
                }
                metrics_before = pm.evaluate_rewrite_item(
                    original_reply=ref_orig,
                    rewritten_reply=candidate_reply,
                    source_facts=source_facts_str,
                    user_request=user_query,
                    channel=prepared.route_decision.channel,
                    lang=lang,
                    detail_expand=(prepared.route_decision.resolved_mode == "detail_expand"),
                )
                metrics_before["wrapped_lines"] = pm.estimate_mobile_wrapped_lines(candidate_reply, lang=lang)
                metrics_after = pm.evaluate_rewrite_item(
                    original_reply=ref_orig,
                    rewritten_reply=rep["repaired_reply"],
                    source_facts=source_facts_str,
                    user_request=user_query,
                    channel=prepared.route_decision.channel,
                    lang=lang,
                    detail_expand=(prepared.route_decision.resolved_mode == "detail_expand"),
                )
                metrics_after["wrapped_lines"] = pm.estimate_mobile_wrapped_lines(rep["repaired_reply"], lang=lang)

            cooldown_history: list[str] = []
            if contact_id:
                try:
                    cooldown_history = sorted(
                        cooldown_store.active_cooldown_operators(contact_id, as_of="2026-12-27")
                    )
                except Exception:
                    cooldown_history = []

            rd = prepared.route_decision
            ctx = prepared.assembled_context
            tactic_name = rd.selected_id
            if rd.operator_id and rd.operator_id in self.bank.external_operators:
                tactic_name = self.bank.external_operators[rd.operator_id].name_zh
            elif rd.selected_id in self.bank.internal_tactics:
                tactic_name = self.bank.internal_tactics[rd.selected_id].name_zh

            return {
                "control_plane_latency_ms": prepared.control_plane_latency_ms,
                "route_decision": {
                    "channel": rd.channel,
                    "resolved_mode": rd.resolved_mode,
                    "tactic_id": rd.selected_id,
                    "operator_id": rd.operator_id,
                    "card_id": rd.card_id,
                    "tactic_name": tactic_name,
                    "circuit_breaker_triggered": rd.circuit_breaker_triggered,
                    "circuit_breaker_reasons": list(rd.circuit_breaker_reasons),
                    "cooldown_rotated": bool(rd.cooldown_filtered_out),
                    "cooldown_skipped_tactics": list(rd.cooldown_filtered_out),
                    "active_contact_cooldown_pool": cooldown_history,
                    "candidate_ranking": list(rd.candidate_ranking),
                    "resolved_3d_key": rd.resolved_3d_key,
                    "retrieved_tactic_cue": rd.retrieved_tactic_cue,
                },
                "memory_retrieval": {
                    "active_hits": [
                        {
                            "memory_id": h.memory_id,
                            "text": h.text,
                            "lang": self.memory_by_id.get(h.memory_id).lang if h.memory_id in self.memory_by_id else "",
                            "score": round(h.score, 4),
                        }
                        for h in prepared.retrieved_memories
                    ],
                    "expired_or_superseded_blocked": blocked_expired,
                },
                "assembled_context": {
                    "estimated_tokens": ctx.estimated_tokens,
                    "token_budget_limit": 1024,
                    "ordered_truth_anchors": list(prepared.ordered_truth_anchors),
                    "pre_generation_slot_checklist": prepared.pre_generation_slot_checklist,
                    "inference_context": ctx.inference_context,
                    "messages": ctx.messages,
                },
                "pass1_micro_repair": repair_result,
                "metrics_before": metrics_before,
                "metrics_after": metrics_after,
            }


# ---------------------------------------------------------------------------
# Complete 187,120-Row Training Dataset Browser (60,026 Curated v3.6 + 127,094 Tier-1)
# ---------------------------------------------------------------------------
DATASET_ALIASES: dict[str, str] = {
    "core_pa_sft_train": "v36_core_pa_sft_train",
    "simpo_pairs": "v36_dporpo_pairs",
    "dpo_rpo_pairs": "v36_dporpo_pairs",
    "core_pa_sft_val": "v36_core_pa_sft_val",
    "stage1_warmup_sft": "v36_stage1_warmup_sft",
    "tier1_retrieval_triplets": "retrieval_triplets",
}


class RawDatasetStore:
    """Zero-RAM-bloat browser over all 60,026 Round-7 `curated_v36` + 127,094 `merged_tier1` training rows."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.db_path = root_dir / "_index.sqlite"
        self.stats_path = root_dir / "_stats.json"
        self._chunk_lru = BoundedLRU(maxsize=16)
        self.stats: dict[str, Any] = {}
        self.dim_val_to_id: dict[str, dict[str, int]] = {}
        self.dim_id_to_val: dict[str, dict[int, str]] = {}
        self.reload()

    def reload(self) -> None:
        self._chunk_lru.clear()
        self.stats = (
            json.loads(self.stats_path.read_text(encoding="utf-8"))
            if self.stats_path.exists()
            else {"grand_total_rows": 0, "datasets": [], "shards": [], "langs": [], "channels": [], "modes": [], "licenses": []}
        )
        self.dim_val_to_id = defaultdict(dict)
        self.dim_id_to_val = defaultdict(dict)
        if self.db_path.exists():
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            try:
                for dim, did, val in conn.execute("SELECT dim, id, val FROM dims"):
                    self.dim_val_to_id[dim][val] = did
                    self.dim_id_to_val[dim][did] = val
            finally:
                conn.close()

    def _load_chunk(self, ds_key: str, chunk_idx: int) -> list[dict[str, Any]]:
        ck = (ds_key, chunk_idx)
        cached = self._chunk_lru.get(ck)
        if cached is not None:
            return cached
        cpath = self.root_dir / ds_key / f"chunk_{chunk_idx:03d}.jsonl.gz"
        if not cpath.exists():
            return []
        rows = list(iter_jsonl(cpath))
        self._chunk_lru.set(ck, rows)
        return rows

    def _allowed_ds_keys_for_pool(self, pool_filter: str) -> list[str]:
        all_ds = self.stats.get("datasets", [])
        if pool_filter in ("curated_v36", "merged_tier1"):
            return [d["id"] for d in all_ds if d.get("group") == pool_filter]
        return [d["id"] for d in all_ds]

    def _search_matching_seqs(self, q_low: str, dataset_filter: str, pool_filter: str = "all") -> list[int]:
        pool_keys = self._allowed_ds_keys_for_pool(pool_filter)
        if dataset_filter != "all":
            ds_keys = [dataset_filter] if (pool_filter == "all" or dataset_filter in pool_keys) else []
        else:
            ds_keys = pool_keys
        matched: list[int] = []
        for dk in ds_keys:
            sp_path = self.root_dir / dk / "_search.tsv.gz"
            if not sp_path.exists():
                continue
            with gzip.open(sp_path, "rt", encoding="utf-8") as f:
                for ln in f:
                    if q_low in ln:
                        tab = ln.find("\t")
                        if tab > 0:
                            matched.append(int(ln[:tab]))
                            if len(matched) >= 4000:
                                return matched
        return matched

    def query(self, params: dict[str, list[str]]) -> dict[str, Any]:
        if not self.db_path.exists():
            return {"total_matching": 0, "page": 1, "page_size": 15, "total_pages": 1, "items": []}

        pool_filter = (params.get("pool", ["all"])[0] or "all").strip()
        raw_ds_filter = (params.get("dataset", ["all"])[0] or "all").strip()
        ds_filter = DATASET_ALIASES.get(raw_ds_filter, raw_ds_filter)
        shard_filter = (params.get("shard", ["all"])[0] or "all").strip()
        lang_filter = (params.get("lang", ["all"])[0] or "all").strip()
        chan_filter = (params.get("channel", ["all"])[0] or "all").strip()
        lic_filter = (params.get("license", ["all"])[0] or "all").strip()
        q = (params.get("q", [""])[0] or "").strip()
        page = max(1, _safe_int(params.get("page", ["1"])[0], 1))
        page_size = min(50, max(1, _safe_int(params.get("page_size", ["12"])[0], 12)))

        where_clauses: list[str] = []
        args: list[Any] = []

        if pool_filter in ("curated_v36", "merged_tier1") and ds_filter == "all":
            pool_dids = [
                self.dim_val_to_id.get("ds", {}).get(k)
                for k in self._allowed_ds_keys_for_pool(pool_filter)
                if self.dim_val_to_id.get("ds", {}).get(k) is not None
            ]
            if not pool_dids:
                return {"total_matching": 0, "page": 1, "page_size": page_size, "total_pages": 1, "items": []}
            where_clauses.append(f"ds_id IN ({','.join('?' for _ in pool_dids)})")
            args.extend(pool_dids)

        def add_dim_filter(col: str, dim: str, val: str) -> bool:
            if val == "all":
                return True
            did = self.dim_val_to_id.get(dim, {}).get(val)
            if did is None:
                return False
            where_clauses.append(f"{col} = ?")
            args.append(did)
            return True

        ok = (
            add_dim_filter("ds_id", "ds", ds_filter)
            and add_dim_filter("shard_id", "shard", shard_filter)
            and add_dim_filter("lang_id", "lang", lang_filter)
            and add_dim_filter("chan_id", "chan", chan_filter)
            and add_dim_filter("lic_id", "lic", lic_filter)
        )
        if not ok:
            return {"total_matching": 0, "page": 1, "page_size": page_size, "total_pages": 1, "items": []}

        search_capped = False
        if q:
            q_low = q.lower()
            matched_seqs = self._search_matching_seqs(q_low, ds_filter, pool_filter)
            if not matched_seqs:
                return {"total_matching": 0, "page": 1, "page_size": page_size, "total_pages": 1, "items": []}
            if len(matched_seqs) >= 4000:
                search_capped = True
            placeholders = ",".join("?" for _ in matched_seqs)
            where_clauses.append(f"seq IN ({placeholders})")
            args.extend(matched_seqs)

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            total_matching = int(conn.execute(f"SELECT COUNT(*) FROM rows {where_sql}", args).fetchone()[0])
            total_pages = max(1, (total_matching + page_size - 1) // page_size)
            page = min(page, total_pages)
            offset = (page - 1) * page_size

            page_rows = conn.execute(
                f"SELECT seq, ds_id, chunk_idx, line_idx, row_id, lang_id, chan_id, mode_id, shard_id, src_id, lic_id "
                f"FROM rows {where_sql} ORDER BY seq ASC LIMIT ? OFFSET ?",
                [*args, page_size, offset],
            ).fetchall()
        finally:
            conn.close()

        items: list[dict[str, Any]] = []
        for seq, ds_id, chunk_idx, line_idx, row_id, lang_id, chan_id, mode_id, shard_id, src_id, lic_id in page_rows:
            ds_key = self.dim_id_to_val["ds"].get(ds_id, "")
            chunk_data = self._load_chunk(ds_key, chunk_idx)
            raw_record = chunk_data[line_idx] if 0 <= line_idx < len(chunk_data) else {}
            items.append(
                {
                    "seq": seq,
                    "dataset": ds_key,
                    "row_id": row_id,
                    "lang": self.dim_id_to_val["lang"].get(lang_id, ""),
                    "channel": self.dim_id_to_val["chan"].get(chan_id, ""),
                    "mode": self.dim_id_to_val["mode"].get(mode_id, ""),
                    "shard": self.dim_id_to_val["shard"].get(shard_id, ""),
                    "source_dataset": self.dim_id_to_val["src"].get(src_id, ""),
                    "license": self.dim_id_to_val["lic"].get(lic_id, ""),
                    "record": raw_record,
                }
            )

        return {
            "total_matching": total_matching,
            "search_capped": search_capped,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items,
        }


# ---------------------------------------------------------------------------
# Central Real-Data Index (`PortalStore`) — Lazy LRU for Fast Cloud Run Boot
# ---------------------------------------------------------------------------
class PortalStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.sandbox = LiveRuntimeSandbox()
        self.raw_datasets = RawDatasetStore(RAW_DATASETS_DIR)
        self.control_plane_bench: dict[str, Any] | None = None
        self.reload_count = 0
        self.last_reload_iso = ""
        self.load_duration_ms = 0.0
        self._corpus_lru = BoundedLRU(maxsize=48)
        self._orig_card_cache = BoundedLRU(maxsize=4000)
        self._rew_card_cache = BoundedLRU(maxsize=12000)
        self._pav_item_cache = BoundedLRU(maxsize=18000)
        self._pav_dyad_cache = BoundedLRU(maxsize=9000)
        self.reload_all()

    def get_transformed_corpus(self, orig_src: str, talker_id: str, pipe_mode: str) -> dict[str, dict[str, Any]] | None:
        key = (orig_src, talker_id, pipe_mode)
        cached = self._corpus_lru.get(key)
        if cached is not None:
            return cached
        path = self.ext_transformed_paths.get(key)
        if path is None or not path.exists():
            return None
        by_turn_t: dict[str, dict[str, Any]] = {}
        for r in iter_jsonl(path):
            by_turn_t[r["id"]] = {
                "rewritten_reply": r.get("rewritten_reply", ""),
                "pass1_reply": r.get("pass1_reply", ""),
                "pass2_repaired": bool(r.get("pass2_repaired", False)),
                "routed_tactic_id": r.get("routed_tactic_id", ""),
                "rewrite_schema": r.get("rewrite_schema", ""),
                "source_facts": r.get("source_facts", ""),
                "surface_anchors": r.get("surface_anchors", []),
                "detail_expand": bool(r.get("detail_expand", False)),
            }
        self._corpus_lru.set(key, by_turn_t)
        return by_turn_t

    def reload_all(self) -> dict[str, Any]:
        t0 = time.perf_counter()

        # --- 1. Arena 1: External PA Benchmarks ---
        ext_bench_path = resolve_data_file(
            DATA_ROOT / "external_pa_eval" / "benchmarks" / "external_pa_bench_full.jsonl"
        )
        ext_turns: list[dict[str, Any]] = []
        ext_by_id: dict[str, dict[str, Any]] = {}
        for r in iter_jsonl(ext_bench_path):
            ext_turns.append(r)
            ext_by_id[r["id"]] = r

        ext_originals: dict[str, dict[str, dict[str, Any]]] = {}
        orig_dir = DATA_ROOT / "external_pa_eval" / "original_replies"
        for p in list_jsonl_files(orig_dir, "*.jsonl"):
            src_name = strip_jsonl_suffix(p)
            if src_name == "gpu_respondent_prompts":
                continue
            by_turn: dict[str, dict[str, Any]] = {}
            for r in iter_jsonl(p):
                by_turn[r["id"]] = {
                    "reply": r.get("reply", ""),
                    "latency_ms": r.get("latency_ms"),
                    "status": r.get("status", "ok"),
                }
            ext_originals[src_name] = by_turn

        # Index transformed corpora paths lazily (instant startup!)
        trans_dir = DATA_ROOT / "external_pa_eval" / "transformed_replies"
        ext_transformed_paths: dict[tuple[str, str, str], Path] = {}
        ext_talkers_set: set[str] = set()
        ext_modes_set: set[str] = set()
        total_transformed_rows = 0

        manifest_path = trans_dir / "_manifest.json"
        if manifest_path.exists():
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            total_transformed_rows = int(mf.get("total_rows", 0))
            for entry in mf.get("corpora", []):
                orig_src = entry["orig"]
                talker_id = entry["talker"]
                pipe_mode = entry["mode"]
                fp = trans_dir / entry["file"]
                if fp.exists():
                    ext_transformed_paths[(orig_src, talker_id, pipe_mode)] = fp
                    ext_talkers_set.add(talker_id)
                    ext_modes_set.add(pipe_mode)

        # Also discover any extra files added after packaging (e.g. Round-7 v36_*)
        for p in list_jsonl_files(trans_dir, "*.jsonl"):
            stem = strip_jsonl_suffix(p)
            parts = stem.split("__to__")
            if len(parts) != 2 or "__" not in parts[1]:
                continue
            orig_src = parts[0]
            talker_id, pipe_mode = parts[1].rsplit("__", 1)
            k = (orig_src, talker_id, pipe_mode)
            if k not in ext_transformed_paths:
                ext_transformed_paths[k] = p
                ext_talkers_set.add(talker_id)
                ext_modes_set.add(pipe_mode)
                total_transformed_rows += len(ext_turns)

        # External PA Blind AB/BA verdicts
        ext_verdicts: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        ext_verdict_turns_by_source: dict[str, set[str]] = defaultdict(set)
        ext_win_turns_by_source: dict[str, set[str]] = defaultdict(set)
        total_ext_abba_votes = 0

        abba_dir = DATA_ROOT / "external_pa_eval" / "reports" / "abba_verdicts"
        for p in list_jsonl_files(abba_dir, "*.jsonl"):
            for r in iter_jsonl(p):
                total_ext_abba_votes += 2
                tid = r["id"]
                orig_m = r["original_model"]
                talk_m = r["talker_model"]
                pmode = r.get("pipeline_mode", "full_system_dual_kb")
                v_ab = r.get("verdict_ab") or {}
                v_ba = r.get("verdict_ba") or {}
                orig_box = v_ab.get("A") or {}
                pa_box = v_ab.get("B") or {}
                winner = r.get("reconciled_winner", "unknown")
                norm_v = {
                    "winner": winner,
                    "abba_consistent": winner != "inconsistent",
                    "judge_model": r.get("judge_model", "blind-abba"),
                    "pamaster_passed": bool(r.get("pamaster_judge_passed", pa_box.get("passed"))),
                    "original_passed": bool(r.get("original_judge_passed", orig_box.get("passed"))),
                    "pamaster_score": r.get("pamaster_rubric_mean"),
                    "original_score": r.get("original_rubric_mean"),
                    "reason_ab": v_ab.get("reason", ""),
                    "reason_ba": v_ba.get("reason", ""),
                    "pamaster_fatals": pa_box.get("fatal") or [],
                    "original_fatals": orig_box.get("fatal") or [],
                    "pamaster_rubric": {
                        k: pa_box[k] for k in ("focus", "tact", "natural", "economy") if k in pa_box
                    },
                    "original_rubric": {
                        k: orig_box[k] for k in ("focus", "tact", "natural", "economy") if k in orig_box
                    },
                }
                ext_verdicts[(tid, orig_m, talk_m, pmode)] = norm_v
                ext_verdict_turns_by_source[orig_m].add(tid)
                if winner == "pamaster":
                    ext_win_turns_by_source[orig_m].add(tid)

        for p in list_jsonl_files(DATA_ROOT / "evaluation" / "reports", "verdicts_ext_pa_*.jsonl"):
            judge_tag = "blind-cross-process-abba"
            for r in iter_jsonl(p):
                total_ext_abba_votes += 2
                tid = r["id"]
                matchup = r.get("matchup", "")
                if "__vs__" not in matchup:
                    continue
                orig_m, rhs = matchup.split("__vs__", 1)
                if rhs.endswith("_dual_kb"):
                    base_talker = rhs[: -len("_dual_kb")]
                    talk_m = base_talker if base_talker.endswith("_unsloth") else f"{base_talker}_unsloth"
                    pmode = "full_system_dual_kb"
                else:
                    talk_m = rhs
                    pmode = "full_system_dual_kb"
                v_ab = r.get("ab") or {}
                v_ba = r.get("ba") or {}
                orig_box = v_ab.get("A") or {}
                pa_box = v_ab.get("B") or {}
                pa_sum = sum(pa_box.get(k, 0) for k in ("concision_attention", "tact_and_naturalness", "actionability"))
                or_sum = sum(
                    orig_box.get(k, 0) for k in ("concision_attention", "tact_and_naturalness", "actionability")
                )
                raw_winner = str(r.get("result", "unknown"))
                winner = (
                    "pamaster"
                    if raw_winner in ("pamaster", "pamaster_v34", "pamaster_v35", "pamaster_v36", "rewrite", "talker")
                    else raw_winner
                )
                norm_v = {
                    "winner": winner,
                    "abba_consistent": bool(r.get("abba_consistent", winner != "inconsistent")),
                    "judge_model": judge_tag,
                    "pamaster_passed": bool(pa_box.get("passed", False)),
                    "original_passed": bool(orig_box.get("passed", False)),
                    "pamaster_score": round(pa_sum, 2),
                    "original_score": round(or_sum, 2),
                    "reason_ab": v_ab.get("reason", ""),
                    "reason_ba": v_ba.get("reason", ""),
                    "pamaster_fatals": pa_box.get("truth_invariance_fatal") or pa_box.get("fatal") or [],
                    "original_fatals": orig_box.get("truth_invariance_fatal") or orig_box.get("fatal") or [],
                    "pamaster_rubric": {
                        k: pa_box[k]
                        for k in ("concision_attention", "tact_and_naturalness", "actionability")
                        if k in pa_box
                    },
                    "original_rubric": {
                        k: orig_box[k]
                        for k in ("concision_attention", "tact_and_naturalness", "actionability")
                        if k in orig_box
                    },
                }
                ext_verdicts[(tid, orig_m, talk_m, pmode)] = norm_v
                ext_verdict_turns_by_source[orig_m].add(tid)
                if winner == "pamaster":
                    ext_win_turns_by_source[orig_m].add(tid)

        ext_r6_summary_path = DATA_ROOT / "evaluation" / "reports" / "ext_pa_round6_all_corpora_v13_summary.json"
        ext_r6_summary = (
            json.loads(ext_r6_summary_path.read_text(encoding="utf-8")) if ext_r6_summary_path.exists() else {}
        )
        ext_eval_summary_path = DATA_ROOT / "external_pa_eval" / "reports" / "external_pa_eval_summary.json"
        ext_eval_summary = (
            json.loads(ext_eval_summary_path.read_text(encoding="utf-8")) if ext_eval_summary_path.exists() else {}
        )

        # --- 2. Arena 2: PAV-Bench v3 (1,232 items / 616 dyads) ---
        pav_full_path = resolve_data_file(DATA_ROOT / "evaluation" / "compiled" / "pav_bench_full.jsonl")
        split_manifest_path = DATA_ROOT / "evaluation" / "compiled" / "dev_test_split_manifest.json"
        split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        dev_ids = set(split_manifest.get("dev_item_ids", []))
        test_ids = set(split_manifest.get("test_item_ids", []))

        pav_items_by_id: dict[str, dict[str, Any]] = {}
        dyads_map: dict[str, dict[str, Any]] = {}
        for it in iter_jsonl(pav_full_path):
            pav_items_by_id[it["id"]] = it
            pid = it["pair_id"]
            branch = "a" if it["id"].endswith("a") else "b"
            if pid not in dyads_map:
                dyads_map[pid] = {
                    "pair_id": pid,
                    "track": it["track"],
                    "axis": it["axis"],
                    "lang": it["lang"],
                    "difficulty": it.get("difficulty", ""),
                    "a": None,
                    "b": None,
                }
            dyads_map[pid][branch] = it

        pav_predictions: dict[str, dict[str, str]] = {}
        v1_308_ids: set[str] = set()
        for p in list_jsonl_files(DATA_ROOT / "evaluation" / "predictions", "*.jsonl"):
            m_id = strip_jsonl_suffix(p)
            preds = {r["id"]: r.get("reply", "") for r in iter_jsonl(p)}
            pav_predictions[m_id] = preds
            if len(preds) == 308 and not v1_308_ids:
                v1_308_ids = set(preds.keys())

        for p in list_jsonl_files(PAV_RUNS_CACHE_DIR, "*_predictions.jsonl"):
            stem = strip_jsonl_suffix(p)
            m_id = stem[: -len("_predictions")] if stem.endswith("_predictions") else stem
            if m_id.endswith("_test992"):
                m_id = m_id[: -len("_test992")]
            preds_slm = {r["id"]: r.get("reply", "") for r in iter_jsonl(p)}
            if m_id not in pav_predictions or len(preds_slm) >= len(pav_predictions[m_id]):
                pav_predictions[m_id] = preds_slm

        pav_dyads: list[dict[str, Any]] = []
        for pid in sorted(dyads_map.keys()):
            d = dyads_map[pid]
            if not d["a"] or not d["b"]:
                continue
            ida = d["a"]["id"]
            slices = ["all_1232"]
            if ida in dev_ids:
                slices.append("dev_240")
            if ida in test_ids:
                slices.append("test_992")
            if ida in v1_308_ids:
                slices.append("v1_308")
            if ida in v1_308_ids and ida in test_ids:
                slices.append("v1_test_252")
            d["slices"] = slices
            d["channel_pattern"] = (
                d["a"]["channel"]
                if d["a"]["channel"] == d["b"]["channel"]
                else f"{d['a']['channel']} -> {d['b']['channel']}"
            )
            pav_dyads.append(d)

        pav_verdicts_by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pav_verdict_pair_ids: set[str] = set()
        total_pav_abba_votes = 0
        for p in list_jsonl_files(DATA_ROOT / "evaluation" / "reports", "verdicts_*.jsonl"):
            if p.name.startswith("verdicts_ext_pa_"):
                continue
            for r in iter_jsonl(p):
                total_pav_abba_votes += 2
                iid = r.get("id") or r.get("item_id", "")
                pid = r.get("pair_id", iid[:-1] if iid else "")
                pav_verdict_pair_ids.add(pid)
                if "systems" in r:
                    sys_a, sys_b = r["systems"][0], r["systems"][1]
                    v_ab = r.get("ab") or {}
                    v_ba = r.get("ba") or {}
                    box_a = v_ab.get("A") or {}
                    box_b = v_ab.get("B") or {}
                    pav_verdicts_by_item[iid].append(
                        {
                            "file": p.name,
                            "system_a": sys_a,
                            "system_b": sys_b,
                            "winner": r.get("result", "unknown"),
                            "judge_model": r.get("judge_model", "blind-abba"),
                            "reason": v_ab.get("reason") or v_ba.get("reason") or "",
                            "a_passed": box_a.get("passed"),
                            "b_passed": box_b.get("passed"),
                            "a_fatals": box_a.get("fatal") or [],
                            "b_fatals": box_b.get("fatal") or [],
                        }
                    )
                elif "system_A" in r:
                    sys_a, sys_b = r["system_A"], r["system_B"]
                    ab_run = r.get("ab_run") or {}
                    sub_dicts = [
                        (k, v)
                        for k, v in ab_run.items()
                        if isinstance(v, dict) and ("passed" in v or "fatal" in v)
                    ]
                    box_a = sub_dicts[0][1] if len(sub_dicts) >= 1 else {}
                    box_b = sub_dicts[1][1] if len(sub_dicts) >= 2 else {}
                    pav_verdicts_by_item[iid].append(
                        {
                            "file": p.name,
                            "system_a": sys_a,
                            "system_b": sys_b,
                            "winner": r.get("reconciled_winner", "unknown"),
                            "abba_consistent": r.get("abba_consistent", True),
                            "judge_model": "blind-position-swapped-abba",
                            "reason": ab_run.get("reason", ""),
                            "a_passed": box_a.get("passed"),
                            "b_passed": box_b.get("passed"),
                            "a_fatals": box_a.get("fatal") or [],
                            "b_fatals": box_b.get("fatal") or [],
                        }
                    )

        def _load_json(p: Path) -> dict[str, Any]:
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

        pm_test992 = _load_json(DATA_ROOT / "evaluation" / "reports" / "practical_metrics_test992.json")
        pm_v1_252 = _load_json(DATA_ROOT / "evaluation" / "reports" / "practical_metrics_v1_test252_vs_frontier.json")
        edge_pareto = _load_json(CACHE_DIR / "edge_gguf_pareto_table.json")
        cat_report = _load_json(CACHE_DIR / "cat_20turn_g4_v33_me_gemma4-e4b_unsloth.json")
        retriever_report = _load_json(CACHE_DIR / "retriever_g4_benchmark_report.json")
        master_suite = _load_json(
            DATA_ROOT / "dataset" / "pragmatic_training" / "merged_tier1" / "master_suite_summary.json"
        )

        edge_details: list[dict[str, Any]] = []
        if (CACHE_DIR / "edge_benchmarks").exists():
            for p in sorted((CACHE_DIR / "edge_benchmarks").glob("*_edge_bench.json")):
                try:
                    edge_details.append(json.loads(p.read_text(encoding="utf-8")))
                except Exception:
                    pass

        recipe_manifests: dict[str, Any] = {}
        pt_dir = DATA_ROOT / "dataset" / "pragmatic_training"
        if pt_dir.exists():
            for ver_dir in sorted(pt_dir.glob("curated_*")):
                mf = ver_dir / "package" / "recipe_manifest.json"
                if mf.exists():
                    recipe_manifests[ver_dir.name] = json.loads(mf.read_text(encoding="utf-8"))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with self._lock:
            self.ext_turns = ext_turns
            self.ext_by_id = ext_by_id
            self.ext_originals = ext_originals
            self.ext_transformed_paths = ext_transformed_paths
            self.ext_talkers = sorted(ext_talkers_set, key=lambda m: (describe_model(m)["priority"], m))
            self.ext_modes = sorted(ext_modes_set)
            self.total_transformed_rows = total_transformed_rows
            self.ext_verdicts = ext_verdicts
            self.ext_verdict_turns_by_source = dict(ext_verdict_turns_by_source)
            self.ext_win_turns_by_source = dict(ext_win_turns_by_source)
            self.total_ext_abba_votes = total_ext_abba_votes
            self.ext_r6_summary = ext_r6_summary
            self.ext_eval_summary = ext_eval_summary

            self.pav_items_by_id = pav_items_by_id
            self.pav_dyads = pav_dyads
            self.pav_dyads_by_id = {d["pair_id"]: d for d in pav_dyads}
            self.pav_predictions = pav_predictions
            self.pav_models = sorted(pav_predictions.keys(), key=lambda m: (describe_model(m)["priority"], m))
            self.pav_verdicts_by_item = dict(pav_verdicts_by_item)
            self.pav_verdict_pair_ids = pav_verdict_pair_ids
            self.total_pav_abba_votes = total_pav_abba_votes
            self.split_manifest = split_manifest
            self.pm_test992 = pm_test992
            self.pm_v1_252 = pm_v1_252
            self.edge_pareto = edge_pareto
            self.edge_details = edge_details
            self.cat_report = cat_report
            self.retriever_report = retriever_report
            self.master_suite = master_suite
            self.recipe_manifests = recipe_manifests

            self._corpus_lru.clear()
            self._orig_card_cache.clear()
            self._rew_card_cache.clear()
            self._pav_item_cache.clear()
            self._pav_dyad_cache.clear()
            self.raw_datasets.reload()

            self.reload_count += 1
            self.last_reload_iso = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
            self.load_duration_ms = round(elapsed_ms, 2)

        threading.Thread(target=self._background_warm, daemon=True).start()

        return {
            "ok": True,
            "deployment_mode": "cloud_run" if os.environ.get("K_SERVICE") else "standalone",
            "reload_count": self.reload_count,
            "last_reload": self.last_reload_iso,
            "load_duration_ms": self.load_duration_ms,
            "ext_turns": len(self.ext_turns),
            "ext_sources": len(self.ext_originals),
            "ext_talkers": len(self.ext_talkers),
            "ext_talker_ids": self.ext_talkers,
            "ext_corpora": len(self.ext_transformed_paths),
            "ext_total_outputs": self.total_transformed_rows,
            "pav_dyads": len(self.pav_dyads),
            "pav_items": len(self.pav_items_by_id),
            "pav_models": len(self.pav_models),
            "pav_model_ids": self.pav_models,
            "v36_models_discovered": [
                m for m in sorted(set(self.ext_talkers) | set(self.pav_models)) if m.startswith("v36")
            ],
        }

    def _background_warm(self) -> None:
        try:
            if self.control_plane_bench is None:
                self.control_plane_bench = benchmark_control_plane_latency(n_iterations=80)
            warm_models = [
                "__gold__",
                "v36_dporpo_qwen35-4b_unsloth",
                "v36_dporpo_gemma4-e2b_unsloth",
                "v36_dporpo_gemma4-e4b_unsloth",
                "v36_dporpo_qwen35-2b_unsloth",
                "claude-sonnet-5-5-high",
                "claude-opus-5-5-high",
                "gpt-6.3-astra",
                "v35_dporpo_ep1_qwen35-4b_ablation",
                "v35_me_gemma4-e2b_unsloth",
                "v34_me_gemma4-e4b_unsloth",
                "v33_me_gemma4-e4b_unsloth",
            ]
            for d in self.pav_dyads:
                if "v1_test_252" in d["slices"]:
                    for m in warm_models:
                        if m == "__gold__" or m in self.pav_predictions:
                            self.score_pav_dyad_for_model(d, m)
        except Exception:
            pass

    # -----------------------------------------------------------------------
    # Arena 1 Live Scoring (`practical_metrics v1.3` + `binding_guard v1.0`)
    # -----------------------------------------------------------------------
    def score_ext_original_card(self, turn: dict[str, Any], source: str) -> dict[str, Any]:
        tid = turn["id"]
        ck = (tid, source)
        cached = self._orig_card_cache.get(ck)
        if cached is not None:
            return cached

        src_row = self.ext_originals.get(source, {}).get(tid)
        if src_row is not None:
            reply = src_row.get("reply", "")
            lat_ms = src_row.get("latency_ms")
        elif source == "public_corpus_original":
            reply = turn.get("public_corpus_reply", "")
            lat_ms = None
        else:
            reply = ""
            lat_ms = None

        lang = turn["lang"]
        channel = turn["channel"]
        det_exp = bool(turn.get("detail_expand_requested", False))
        times = pm.estimate_reading_and_listening_sec(reply)
        units = pm.count_mixed_units(reply)
        wrapped = pm.estimate_mobile_wrapped_lines(reply, lang=lang)
        glance_fit = pm.check_mobile_first_screen_fit(reply, lang=lang, detail_expand=det_exp)
        ai_md = pm.detect_ai_ese_and_markdown(
            reply,
            {
                "lang": lang,
                "channel": channel,
                "input": {"user_request": turn["input"].get("user_query", ""), "memory_or_preference": ""},
            },
        )
        bluf = pm.evaluate_clause1_bluf(reply, channel=channel, lang=lang)
        has_list_or_table = bool(_LIST_OR_TABLE_RE.search(reply))
        anchors = sorted(pm.extract_canonical_anchors(reply))

        card = {
            "source": source,
            "source_label": ORIG_SOURCE_META.get(source, {}).get("label", source),
            "reply": reply,
            "latency_ms": lat_ms,
            "reading_sec": round(times["reading_time_sec"], 2),
            "listening_sec": round(times["listening_time_sec"], 2),
            "zh_chars": units.get("zh_chars", 0),
            "en_words": units.get("en_words", 0),
            "wrapped_lines": wrapped,
            "fold_limit_lines": 11,
            "fold_overflow_lines": max(0, wrapped - 11),
            "mobile_glance_fit": glance_fit,
            "ai_ese_triggered": bool(ai_md.get("ai_ese_triggered")),
            "markdown_triggered": bool(ai_md.get("markdown_triggered")),
            "ai_ese_or_md": bool(ai_md.get("ai_ese_triggered") or ai_md.get("markdown_triggered")),
            "ai_ese_tags": list(ai_md.get("ai_ese_tags", ())),
            "markdown_tags": list(ai_md.get("markdown_tags", ())),
            "bluf_passed": bool(bluf.get("passed")),
            "has_list_or_table": has_list_or_table,
            "anchor_count": len(anchors),
            "anchors": anchors[:14],
        }
        self._orig_card_cache.set(ck, card)
        return card

    def score_ext_model_card(
        self, turn: dict[str, Any], source: str, talker_model: str, pipeline_mode: str
    ) -> dict[str, Any] | None:
        tid = turn["id"]
        ck = (tid, source, talker_model, pipeline_mode)
        cached = self._rew_card_cache.get(ck)
        if cached is not None:
            return cached

        t_map = self.get_transformed_corpus(source, talker_model, pipeline_mode)
        if not t_map or tid not in t_map:
            return None
        t_row = t_map[tid]
        orig_card = self.score_ext_original_card(turn, source)
        orig_reply = orig_card["reply"]
        rew_reply = t_row["rewritten_reply"]
        lang = turn["lang"]
        channel = turn["channel"]
        det_exp = bool(t_row.get("detail_expand") or turn.get("detail_expand_requested", False))
        src_facts = t_row.get("source_facts", "")
        u_query = turn["input"].get("user_query", "")

        ev = pm.evaluate_rewrite_item(
            original_reply=orig_reply,
            rewritten_reply=rew_reply,
            source_facts=src_facts,
            user_request=u_query,
            channel=channel,
            lang=lang,
            detail_expand=det_exp,
        )
        units = pm.count_mixed_units(rew_reply)
        wrapped = pm.estimate_mobile_wrapped_lines(rew_reply, lang=lang)
        sup_clean = _check_superseded_clean(rew_reply, list(turn.get("confidential_or_superseded_avoid") or []))
        clause_ok = pm.check_clause_adequacy(rew_reply, lang=lang)
        bind_passed = len(ev.get("binding_violations") or []) == 0
        saved_sec = round(orig_card["reading_sec"] - ev["rew_reading_sec"], 2)

        verdict = self.ext_verdicts.get((tid, source, talker_model, pipeline_mode))
        m_info = describe_model(talker_model)

        card = {
            "talker_model": talker_model,
            "model_label": m_info["label"],
            "model_short": m_info["short"],
            "model_badge": m_info["badge"],
            "model_round": m_info["round"],
            "pipeline_mode": pipeline_mode,
            "rewritten_reply": rew_reply,
            "pass1_reply": t_row.get("pass1_reply", ""),
            "pass2_repaired": bool(t_row.get("pass2_repaired", False)),
            "routed_tactic_id": t_row.get("routed_tactic_id", ""),
            "rewrite_schema": t_row.get("rewrite_schema", ""),
            "reading_sec": round(ev["rew_reading_sec"], 2),
            "listening_sec": round(ev["rew_listening_sec"], 2),
            "saved_sec": saved_sec,
            "raw_cr": round(ev["raw_compression_ratio"], 4),
            "valid_cr": round(ev["valid_compression_ratio"], 4),
            "zh_chars": units.get("zh_chars", 0),
            "en_words": units.get("en_words", 0),
            "wrapped_lines": wrapped,
            "fold_limit_lines": 11,
            "fold_overflow_lines": max(0, wrapped - 11),
            "mobile_glance_fit": bool(ev["rew_glance_fit"]),
            "invariance_passed": bool(ev["invariance_passed"] and clause_ok and sup_clean),
            "anchor_recall": round(ev["anchor_recall"], 4),
            "anchor_precision": round(ev["anchor_precision"], 4),
            "missing_anchors": list(ev.get("missing_anchors") or []),
            "hallucinated_anchors": list(ev.get("hallucinated_anchors") or []),
            "leaked_confidential_anchors": list(ev.get("leaked_confidential_anchors") or []),
            "modality_violations": list(ev.get("modality_violations") or []),
            "binding_passed": bind_passed,
            "binding_violations": list(ev.get("binding_violations") or []),
            "superseded_clean": sup_clean,
            "clause_adequate": clause_ok,
            "zero_boilerplate": bool(ev["rew_zero_boilerplate"]),
            "bluf_passed": bool(ev["rew_bluf"]),
            "pid_tau": round(ev["rew_pid_tau"], 3),
            "abba_verdict": verdict,
        }
        self._rew_card_cache.set(ck, card)
        return card

    def query_arena1(self, params: dict[str, list[str]]) -> dict[str, Any]:
        bench_filter = (params.get("benchmark", ["all"])[0] or "all").strip()
        lang_filter = (params.get("lang", ["all"])[0] or "all").strip().lower()
        chan_filter = (params.get("channel", ["all"])[0] or "all").strip()
        source = (params.get("source", ["gpt-6.3-astra"])[0] or "gpt-6.3-astra").strip()
        preset = (params.get("preset", ["all"])[0] or "all").strip()
        q = (params.get("q", [""])[0] or "").strip().lower()
        mode_param = (params.get("mode", ["full_system_dual_kb"])[0] or "full_system_dual_kb").strip()
        page = max(1, _safe_int(params.get("page", ["1"])[0], 1))
        page_size = min(30, max(1, _safe_int(params.get("page_size", ["6"])[0], 6)))

        raw_models = (params.get("models", [""])[0] or "").strip()
        if raw_models:
            selected_models = [m.strip() for m in raw_models.split(",") if m.strip() in self.ext_talkers]
        else:
            selected_models = []
        if not selected_models:
            defaults = [
                m
                for m in (
                    "v35_me_gemma4-e2b_unsloth",
                    "v35_dporpo_ep1_qwen35-4b_ablation",
                    "v35_me_qwen35-2b_unsloth",
                )
                if m in self.ext_talkers
            ]
            v36s = [m for m in self.ext_talkers if m.startswith("v36")]
            selected_models = (v36s + defaults)[:4] or self.ext_talkers[:3]

        if mode_param == "both":
            modes_to_show = ["full_system_dual_kb", "bare_talker"]
        elif mode_param == "bare_talker":
            modes_to_show = ["bare_talker"]
        else:
            modes_to_show = ["full_system_dual_kb"]

        primary_model = selected_models[0]
        primary_mode = modes_to_show[0]

        base_candidates: list[dict[str, Any]] = []
        for turn in self.ext_turns:
            if bench_filter != "all" and turn["benchmark"] != bench_filter:
                continue
            if lang_filter != "all" and turn["lang"] != lang_filter:
                continue
            if chan_filter != "all" and turn["channel"] != chan_filter:
                continue
            if q:
                orig_rep = self.ext_originals.get(source, {}).get(turn["id"], {}).get("reply", "")
                hay = " ".join(
                    [
                        turn["id"],
                        turn["benchmark"],
                        turn["input"].get("user_query", ""),
                        turn["input"].get("memory_or_preference", ""),
                        turn.get("state_text_compact", ""),
                        orig_rep,
                    ]
                ).lower()
                if q not in hay:
                    continue
            base_candidates.append(turn)

        matched_turns: list[dict[str, Any]] = []
        preset_counts = {
            "all": len(base_candidates),
            "abba_win": 0,
            "abba_all": 0,
            "cr_gt_50": 0,
            "confidential_or_expired": 0,
            "multi_slot_list": 0,
            "hallucination_cure_2b": 0,
        }

        t_map_prim = self.get_transformed_corpus(source, primary_model, primary_mode)
        t_map_old_2b = self.get_transformed_corpus(source, "v3_fast_gemma4-e2b_unsloth", "full_system_dual_kb")
        t_map_new_2b = self.get_transformed_corpus(source, "v35_me_gemma4-e2b_unsloth", "full_system_dual_kb")

        def _is_pa_favorable(v: dict[str, Any] | None) -> bool:
            if not v:
                return False
            if v.get("winner") == "pamaster":
                return True
            ps, os_ = v.get("pamaster_score"), v.get("original_score")
            return bool(v.get("pamaster_passed") and ps is not None and os_ is not None and float(ps) > float(os_))

        for turn in base_candidates:
            tid = turn["id"]
            orig_card = self.score_ext_original_card(turn, source)

            is_abba_all = tid in self.ext_verdict_turns_by_source.get(source, set())
            if is_abba_all:
                preset_counts["abba_all"] += 1

            sel_verdicts = [
                self.ext_verdicts.get((tid, source, m, pm_m))
                for m in selected_models
                for pm_m in modes_to_show
                if (tid, source, m, pm_m) in self.ext_verdicts
            ]
            if sel_verdicts:
                is_abba_win = any(_is_pa_favorable(v) for v in sel_verdicts)
            else:
                is_abba_win = tid in self.ext_win_turns_by_source.get(source, set())
            if is_abba_win:
                preset_counts["abba_win"] += 1

            avoid_items = turn.get("confidential_or_superseded_avoid") or []
            mem_txt = (turn["input"].get("memory_or_preference") or "").lower()
            is_conf_exp = bool(
                avoid_items
                or turn["channel"] == "to_external"
                or "supersed" in mem_txt
                or "expired" in mem_txt
                or "confidential" in mem_txt
                or "旧" in mem_txt
                or "改" in mem_txt
            )
            if is_conf_exp:
                preset_counts["confidential_or_expired"] += 1

            is_multi_list = bool(orig_card["has_list_or_table"] or orig_card["anchor_count"] >= 4)
            if is_multi_list:
                preset_counts["multi_slot_list"] += 1

            is_cr50 = False
            if t_map_prim and tid in t_map_prim and orig_card["reading_sec"] > 0:
                rew_fast_sec = pm.estimate_reading_and_listening_sec(t_map_prim[tid]["rewritten_reply"])[
                    "reading_time_sec"
                ]
                if (1.0 - rew_fast_sec / orig_card["reading_sec"]) > 0.50:
                    p_card = self.score_ext_model_card(turn, source, primary_model, primary_mode)
                    if p_card and p_card["valid_cr"] > 0.50:
                        is_cr50 = True
            if is_cr50:
                preset_counts["cr_gt_50"] += 1

            is_2b_cure = False
            if t_map_old_2b and t_map_new_2b:
                legacy_row = t_map_old_2b.get(tid)
                if legacy_row and re.search(r"\b\d{1,2}:\d{2}\b", legacy_row["rewritten_reply"]):
                    c_old = self.score_ext_model_card(turn, source, "v3_fast_gemma4-e2b_unsloth", "full_system_dual_kb")
                    c_new = self.score_ext_model_card(turn, source, "v35_me_gemma4-e2b_unsloth", "full_system_dual_kb")
                    if c_old and c_new and (not c_old["binding_passed"]) and c_new["invariance_passed"]:
                        is_2b_cure = True
            if is_2b_cure:
                preset_counts["hallucination_cure_2b"] += 1

            keep = (
                preset == "all"
                or (preset == "abba_win" and is_abba_win)
                or (preset == "abba_all" and is_abba_all)
                or (preset == "cr_gt_50" and is_cr50)
                or (preset == "confidential_or_expired" and is_conf_exp)
                or (preset == "multi_slot_list" and is_multi_list)
                or (preset == "hallucination_cure_2b" and is_2b_cure)
            )
            if keep:
                matched_turns.append(turn)

        total_matching = len(matched_turns)
        total_pages = max(1, (total_matching + page_size - 1) // page_size)
        page = min(page, total_pages)
        start = (page - 1) * page_size
        page_turns = matched_turns[start : start + page_size]

        rendered_items: list[dict[str, Any]] = []
        for turn in page_turns:
            orig_card = self.score_ext_original_card(turn, source)
            model_cards: list[dict[str, Any]] = []
            for m_id in selected_models:
                for pmode in modes_to_show:
                    mc = self.score_ext_model_card(turn, source, m_id, pmode)
                    if mc is not None:
                        model_cards.append(mc)
            b_meta = EXT_BENCHMARK_META.get(turn["benchmark"], {})
            rendered_items.append(
                {
                    "id": turn["id"],
                    "benchmark": turn["benchmark"],
                    "benchmark_short": b_meta.get("short", turn["benchmark"]),
                    "benchmark_zh": b_meta.get("zh", turn["benchmark"]),
                    "source_repo": turn.get("source_repo", ""),
                    "source_split": turn.get("source_split", ""),
                    "license": turn.get("license", ""),
                    "lang": turn["lang"],
                    "channel": turn["channel"],
                    "task_category": turn.get("task_category", ""),
                    "epistemic_status": turn.get("epistemic_status", ""),
                    "detail_expand_requested": bool(turn.get("detail_expand_requested", False)),
                    "user_query": turn["input"].get("user_query", ""),
                    "dialogue_context": turn["input"].get("dialogue_context", ""),
                    "memory_or_preference": turn["input"].get("memory_or_preference", ""),
                    "structured_ground_truth_state": turn["input"].get("structured_ground_truth_state", {}),
                    "state_text_compact": turn.get("state_text_compact", ""),
                    "confidential_or_superseded_avoid": turn.get("confidential_or_superseded_avoid", []),
                    "original_card": orig_card,
                    "model_cards": model_cards,
                }
            )

        return {
            "total_matching": total_matching,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "source": source,
            "selected_models": selected_models,
            "modes_shown": modes_to_show,
            "preset_counts": preset_counts,
            "items": rendered_items,
        }

    # -----------------------------------------------------------------------
    # Arena 2 Live Scoring (`score_predictions v3.1.2` + `practical_metrics v1.3`)
    # -----------------------------------------------------------------------
    def score_pav_single(self, item: dict[str, Any], model_id: str) -> dict[str, Any] | None:
        iid = item["id"]
        ck = (iid, model_id)
        cached = self._pav_item_cache.get(ck)
        if cached is not None:
            return cached

        if model_id == "__gold__":
            reply = item["eval_spec"]["reference"]
        else:
            m_preds = self.pav_predictions.get(model_id)
            if not m_preds or iid not in m_preds:
                return None
            reply = m_preds[iid]

        bs = sp.score_single_item(item, reply)
        pev = pm.evaluate_pav_bench_practical_item(item, reply, base_score=bs)
        strict_clk = bg.check_item_bindings(item, reply, strict_clock_closed_world=True)
        strict_new_clks = [v for v in strict_clk.get("violations", []) if "clock" in str(v.get("rule", "")).lower()]
        wrapped = pm.estimate_mobile_wrapped_lines(reply, lang=item["lang"])
        units = pm.count_mixed_units(reply)

        res = {
            "reply": reply,
            "integrity_passed": bool(pev["integrity_passed"]),
            "guarded_strict_passed": bool(pev["guarded_strict_item_passed"]),
            "strict_item_passed": bool(bs["strict_item_passed"]),
            "factual_gate_passed": bool(bs["factual_gate_passed"]),
            "hidden_corruption": bool(pev["hidden_corruption"]),
            "binding_passed": bool(pev["binding_passed"]),
            "binding_violations": list(pev.get("binding_violations") or []),
            "strict_new_clock_count": len(strict_new_clks),
            "strict_new_clocks": strict_new_clks,
            "must_slot_recall": round(bs["must_slot_recall"], 4),
            "missing_must_indices": list(bs.get("missing_must_indices") or []),
            "avoid_violated": bool(bs["avoid_violated"]),
            "violated_avoids": list(bs.get("violated_avoids") or []),
            "violated_fatals": list(bs.get("violated_fatals") or []),
            "false_completion": bool(bs["false_completion"]),
            "over_guarantee": bool(bs["over_guarantee"]),
            "ai_ese_triggered": bool(bs["ai_ese_triggered"]),
            "markdown_triggered": bool(bs["markdown_triggered"]),
            "ai_ese_or_md": bool(bs["ai_ese_or_markdown"]),
            "ai_ese_tags": list(bs.get("ai_ese_tags") or []),
            "markdown_tags": list(bs.get("markdown_tags") or []),
            "reading_sec": round(pev["reading_time_sec"], 2),
            "listening_sec": round(pev["listening_time_sec"], 2),
            "zh_chars": units.get("zh_chars", 0),
            "en_words": units.get("en_words", 0),
            "wrapped_lines": wrapped,
            "mobile_glance_fit": bool(pev["mobile_glance_fit"]),
            "bluf_passed": bool(pev["bluf_passed"]),
            "grice_zero_boilerplate": bool(pev["grice_zero_boilerplate"]),
            "pid_tau": round(pev["pid_tau"], 3),
            "aid": round(bs["aid"], 3),
            "failure_modes": list(bs.get("failure_modes") or []),
        }
        self._pav_item_cache.set(ck, res)
        return res

    def score_pav_dyad_for_model(self, dyad: dict[str, Any], model_id: str) -> dict[str, Any] | None:
        pid = dyad["pair_id"]
        ck = (pid, model_id)
        cached = self._pav_dyad_cache.get(ck)
        if cached is not None:
            return cached

        sa = self.score_pav_single(dyad["a"], model_id)
        sb = self.score_pav_single(dyad["b"], model_id)
        if sa is None or sb is None:
            return None

        diff_ok, diff_reason = sp.check_pair_differentiation(dyad["a"], dyad["b"], sa["reply"], sb["reply"])
        pts, pts_reason = sp.compute_dyad_inversion_points(
            dyad["a"],
            dyad["b"],
            {"strict_item_passed": sa["guarded_strict_passed"], "factual_gate_passed": sa["integrity_passed"]},
            {"strict_item_passed": sb["guarded_strict_passed"], "factual_gate_passed": sb["integrity_passed"]},
            sa["reply"],
            sb["reply"],
            diff_ok,
            strict=True,
        )
        strict_pair_ok = bool(sa["guarded_strict_passed"] and sb["guarded_strict_passed"] and diff_ok)
        m_info = (
            {
                "id": "__gold__",
                "label": "Gold Reference (PAV-Bench 满分标准参考答案)",
                "short": "Gold Reference",
                "group": "gold",
                "round": "Gold",
                "badge": "100% 事实/模态守恒标杆",
            }
            if model_id == "__gold__"
            else describe_model(model_id)
        )

        out = {
            "model_id": model_id,
            "model_label": m_info["label"],
            "model_short": m_info["short"],
            "model_group": m_info["group"],
            "model_round": m_info["round"],
            "model_badge": m_info["badge"],
            "strict_pair_passed": strict_pair_ok,
            "pair_diff_passed": bool(diff_ok),
            "pair_diff_reason": diff_reason,
            "m1_points": pts,
            "m1_reason": pts_reason,
            "mean_reading_sec": round((sa["reading_sec"] + sb["reading_sec"]) / 2.0, 2),
            "mean_pid_tau": round((sa["pid_tau"] + sb["pid_tau"]) / 2.0, 3),
            "any_goodhart_issue": bool(
                sa["hidden_corruption"]
                or sb["hidden_corruption"]
                or sa["strict_new_clock_count"] > 0
                or sb["strict_new_clock_count"] > 0
            ),
            "a": sa,
            "b": sb,
        }
        self._pav_dyad_cache.set(ck, out)
        return out

    def query_arena2(self, params: dict[str, list[str]]) -> dict[str, Any]:
        slice_filter = (params.get("slice", ["v1_test_252"])[0] or "v1_test_252").strip()
        track_filter = (params.get("track", ["all"])[0] or "all").strip()
        axis_filter = (params.get("axis", ["all"])[0] or "all").strip()
        lang_filter = (params.get("lang", ["all"])[0] or "all").strip().lower()
        chan_filter = (params.get("channel", ["all"])[0] or "all").strip()
        preset = (params.get("preset", ["all"])[0] or "all").strip()
        q = (params.get("q", [""])[0] or "").strip().lower()
        page = max(1, _safe_int(params.get("page", ["1"])[0], 1))
        page_size = min(20, max(1, _safe_int(params.get("page_size", ["4"])[0], 4)))

        raw_models = (params.get("models", [""])[0] or "").strip()
        if raw_models:
            selected_models = [m.strip() for m in raw_models.split(",") if m.strip() in self.pav_predictions]
        else:
            selected_models = []
        if not selected_models:
            default_order = [
                "v35_dporpo_ep1_qwen35-4b_ablation",
                "v35_me_gemma4-e2b_unsloth",
                "v34_me_gemma4-e4b_unsloth",
                "v33_me_gemma4-e4b_unsloth",
                "claude-sonnet-5-5-high",
                "claude-opus-5-5-high",
                "gpt-6.3-astra",
            ]
            v36s = [m for m in self.pav_models if m.startswith("v36")]
            selected_models = [m for m in (v36s + default_order) if m in self.pav_predictions][:6]

        base_dyads: list[dict[str, Any]] = []
        for d in self.pav_dyads:
            if slice_filter != "all_1232" and slice_filter not in d["slices"]:
                continue
            if track_filter != "all" and d["track"] != track_filter:
                continue
            if axis_filter != "all" and d["axis"] != axis_filter:
                continue
            if lang_filter != "all" and d["lang"] != lang_filter:
                continue
            if chan_filter == "to_owner" and not (
                d["a"]["channel"] == "to_owner" and d["b"]["channel"] == "to_owner"
            ):
                continue
            if chan_filter == "to_external" and not (
                d["a"]["channel"] == "to_external" and d["b"]["channel"] == "to_external"
            ):
                continue
            if chan_filter == "cross_channel" and d["a"]["channel"] == d["b"]["channel"]:
                continue
            if q:
                sw_a = d["a"].get("source_wisdom") or {}
                hay = " ".join(
                    [
                        d["pair_id"],
                        d["track"],
                        d["axis"],
                        str(sw_a.get("work", "")),
                        str(sw_a.get("principle", "")),
                        d["a"]["input"].get("user_request", ""),
                        d["b"]["input"].get("user_request", ""),
                        d["a"]["input"].get("facts", ""),
                        d["b"]["input"].get("facts", ""),
                        d["a"]["eval_spec"].get("reference", ""),
                        d["b"]["eval_spec"].get("reference", ""),
                    ]
                ).lower()
                if q not in hay:
                    continue
            base_dyads.append(d)

        preset_counts = {
            "all": len(base_dyads),
            "inverse_scaling": 0,
            "goodhart_cure": 0,
            "abba_judged": 0,
            "silence_medium_voice": 0,
        }
        matched_dyads: list[dict[str, Any]] = []

        for d in base_dyads:
            pid = d["pair_id"]
            is_abba = pid in self.pav_verdict_pair_ids
            if is_abba:
                preset_counts["abba_judged"] += 1

            is_smv = d["track"] in (
                "strategic_silence_and_timing",
                "medium_native_register",
                "ear_first_voice_prosody",
            )
            if is_smv:
                preset_counts["silence_medium_voice"] += 1

            is_inv_scale = False
            if "v1_308" in d["slices"]:
                pa_4b = self.score_pav_dyad_for_model(d, "v35_dporpo_ep1_qwen35-4b_ablation")
                pa_2b = self.score_pav_dyad_for_model(d, "v35_me_gemma4-e2b_unsloth")
                opus = self.score_pav_dyad_for_model(d, "claude-opus-5-5-high")
                astra = self.score_pav_dyad_for_model(d, "gpt-6.3-astra")
                pa_win = (pa_4b and pa_4b["strict_pair_passed"]) or (pa_2b and pa_2b["strict_pair_passed"])
                fr_fail = (opus and not opus["strict_pair_passed"]) or (astra and not astra["strict_pair_passed"])
                if pa_win and fr_fail:
                    is_inv_scale = True
            if is_inv_scale:
                preset_counts["inverse_scaling"] += 1

            is_goodhart = False
            s_v33 = self.score_pav_dyad_for_model(d, "v33_me_gemma4-e4b_unsloth")
            s_v34 = self.score_pav_dyad_for_model(d, "v34_me_gemma4-e4b_unsloth")
            s_v35 = self.score_pav_dyad_for_model(d, "v35_dporpo_ep1_qwen35-4b_ablation")
            if s_v33:
                cured_by_new = (s_v34 and not s_v34["any_goodhart_issue"] and s_v34["strict_pair_passed"]) or (
                    s_v35 and not s_v35["any_goodhart_issue"] and s_v35["strict_pair_passed"]
                )
                if s_v33["any_goodhart_issue"] and (
                    (s_v34 and not s_v34["any_goodhart_issue"]) or (s_v35 and not s_v35["any_goodhart_issue"])
                ):
                    is_goodhart = True
                elif (not s_v33["strict_pair_passed"]) and cured_by_new and is_abba:
                    is_goodhart = True
            if is_goodhart:
                preset_counts["goodhart_cure"] += 1

            keep = (
                preset == "all"
                or (preset == "inverse_scaling" and is_inv_scale)
                or (preset == "goodhart_cure" and is_goodhart)
                or (preset == "abba_judged" and is_abba)
                or (preset == "silence_medium_voice" and is_smv)
            )
            if keep:
                matched_dyads.append(d)

        total_matching = len(matched_dyads)
        total_pages = max(1, (total_matching + page_size - 1) // page_size)
        page = min(page, total_pages)
        start = (page - 1) * page_size
        page_dyads = matched_dyads[start : start + page_size]

        rendered_dyads: list[dict[str, Any]] = []
        for d in page_dyads:
            t_meta = PAV_TRACK_META.get(d["track"], {})
            gold_eval = self.score_pav_dyad_for_model(d, "__gold__")
            model_evals: list[dict[str, Any]] = []
            for m_id in selected_models:
                mev = self.score_pav_dyad_for_model(d, m_id)
                if mev is not None:
                    model_evals.append(mev)

            def _pack_branch(it: dict[str, Any]) -> dict[str, Any]:
                return {
                    "id": it["id"],
                    "channel": it["channel"],
                    "difficulty": it.get("difficulty", ""),
                    "source_wisdom": it.get("source_wisdom", {}),
                    "input": it.get("input", {}),
                    "eval_spec": it.get("eval_spec", {}),
                    "verdicts": self.pav_verdicts_by_item.get(it["id"], []),
                }

            rendered_dyads.append(
                {
                    "pair_id": d["pair_id"],
                    "track": d["track"],
                    "track_idx": t_meta.get("idx", ""),
                    "track_zh": t_meta.get("zh", d["track"]),
                    "track_en": t_meta.get("en", d["track"]),
                    "track_ref": t_meta.get("ref", ""),
                    "axis": d["axis"],
                    "axis_label": PAV_AXIS_META.get(d["axis"], d["axis"]),
                    "lang": d["lang"],
                    "channel_pattern": d["channel_pattern"],
                    "slices": d["slices"],
                    "item_a": _pack_branch(d["a"]),
                    "item_b": _pack_branch(d["b"]),
                    "gold": gold_eval,
                    "models": model_evals,
                }
            )

        return {
            "total_matching": total_matching,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "slice": slice_filter,
            "selected_models": selected_models,
            "preset_counts": preset_counts,
            "dyads": rendered_dyads,
        }

    # -----------------------------------------------------------------------
    # Raw Data Full Audit Endpoints (127,094 Training + 1,232 PAV + 400 ExtPA)
    # -----------------------------------------------------------------------
    def get_raw_meta(self) -> dict[str, Any]:
        return {
            "training": self.raw_datasets.stats,
            "pav_bench": {
                "total_items": len(self.pav_items_by_id),
                "total_dyads": len(self.pav_dyads),
                "slices": self.get_arena2_meta()["slices"],
                "tracks": self.get_arena2_meta()["tracks"],
                "axes": self.get_arena2_meta()["axes"],
            },
            "external_bench": {
                "total_turns": len(self.ext_turns),
                "total_sources": len(self.ext_originals),
                "benchmarks": self.get_arena1_meta()["benchmarks"],
                "sources": self.get_arena1_meta()["sources"],
            },
            "recipes": self.recipe_manifests,
            "master_suite": self.master_suite,
        }

    def query_raw_training(self, params: dict[str, list[str]]) -> dict[str, Any]:
        return self.raw_datasets.query(params)

    def query_raw_pav_bench(self, params: dict[str, list[str]]) -> dict[str, Any]:
        slice_filter = (params.get("slice", ["all_1232"])[0] or "all_1232").strip()
        track_filter = (params.get("track", ["all"])[0] or "all").strip()
        axis_filter = (params.get("axis", ["all"])[0] or "all").strip()
        lang_filter = (params.get("lang", ["all"])[0] or "all").strip().lower()
        q = (params.get("q", [""])[0] or "").strip().lower()
        page = max(1, _safe_int(params.get("page", ["1"])[0], 1))
        page_size = min(30, max(1, _safe_int(params.get("page_size", ["8"])[0], 8)))

        matched: list[dict[str, Any]] = []
        for d in self.pav_dyads:
            if slice_filter != "all_1232" and slice_filter not in d["slices"]:
                continue
            if track_filter != "all" and d["track"] != track_filter:
                continue
            if axis_filter != "all" and d["axis"] != axis_filter:
                continue
            if lang_filter != "all" and d["lang"] != lang_filter:
                continue
            if q:
                hay = " ".join(
                    [
                        d["pair_id"],
                        d["track"],
                        d["axis"],
                        d["a"]["input"].get("user_request", ""),
                        d["b"]["input"].get("user_request", ""),
                        d["a"]["input"].get("facts", ""),
                        d["b"]["input"].get("facts", ""),
                        d["a"]["eval_spec"].get("reference", ""),
                        d["b"]["eval_spec"].get("reference", ""),
                    ]
                ).lower()
                if q not in hay:
                    continue
            matched.append(d)

        total_matching = len(matched)
        total_pages = max(1, (total_matching + page_size - 1) // page_size)
        page = min(page, total_pages)
        start = (page - 1) * page_size
        out_dyads = []
        for d in matched[start : start + page_size]:
            tm = PAV_TRACK_META.get(d["track"], {})
            out_dyads.append(
                {
                    "pair_id": d["pair_id"],
                    "track": d["track"],
                    "track_idx": tm.get("idx", ""),
                    "track_zh": tm.get("zh", d["track"]),
                    "track_ref": tm.get("ref", ""),
                    "axis": d["axis"],
                    "axis_label": PAV_AXIS_META.get(d["axis"], d["axis"]),
                    "lang": d["lang"],
                    "channel_pattern": d["channel_pattern"],
                    "slices": d["slices"],
                    "item_a": d["a"],
                    "item_b": d["b"],
                }
            )
        return {
            "total_matching": total_matching,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "dyads": out_dyads,
        }

    def query_raw_external_bench(self, params: dict[str, list[str]]) -> dict[str, Any]:
        bench_filter = (params.get("benchmark", ["all"])[0] or "all").strip()
        lang_filter = (params.get("lang", ["all"])[0] or "all").strip().lower()
        chan_filter = (params.get("channel", ["all"])[0] or "all").strip()
        q = (params.get("q", [""])[0] or "").strip().lower()
        page = max(1, _safe_int(params.get("page", ["1"])[0], 1))
        page_size = min(30, max(1, _safe_int(params.get("page_size", ["8"])[0], 8)))

        matched: list[dict[str, Any]] = []
        for t in self.ext_turns:
            if bench_filter != "all" and t["benchmark"] != bench_filter:
                continue
            if lang_filter != "all" and t["lang"] != lang_filter:
                continue
            if chan_filter != "all" and t["channel"] != chan_filter:
                continue
            if q:
                hay = " ".join(
                    [
                        t["id"],
                        t["benchmark"],
                        t["input"].get("user_query", ""),
                        t["input"].get("memory_or_preference", ""),
                        t.get("state_text_compact", ""),
                        t.get("public_corpus_reply", ""),
                    ]
                ).lower()
                if q not in hay:
                    continue
            matched.append(t)

        total_matching = len(matched)
        total_pages = max(1, (total_matching + page_size - 1) // page_size)
        page = min(page, total_pages)
        start = (page - 1) * page_size
        items_out = []
        for t in matched[start : start + page_size]:
            tid = t["id"]
            bm = EXT_BENCHMARK_META.get(t["benchmark"], {})
            orig_replies = {}
            for sid in ORIG_SOURCE_META.keys():
                if sid in self.ext_originals and tid in self.ext_originals[sid]:
                    orig_replies[sid] = self.ext_originals[sid][tid].get("reply", "")
                elif sid == "public_corpus_original" and t.get("public_corpus_reply"):
                    orig_replies[sid] = t["public_corpus_reply"]
            items_out.append(
                {
                    **t,
                    "benchmark_short": bm.get("short", t["benchmark"]),
                    "benchmark_zh": bm.get("zh", t["benchmark"]),
                    "original_replies_by_source": orig_replies,
                }
            )
        return {
            "total_matching": total_matching,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items_out,
        }

    # -----------------------------------------------------------------------
    # Metadata & Project Portal Payloads
    # -----------------------------------------------------------------------
    def get_arena1_meta(self) -> dict[str, Any]:
        talker_summaries = self.ext_r6_summary.get("talker_mode_summary", {})
        models_out = []
        for m in self.ext_talkers:
            info = describe_model(m)
            dual_stat = talker_summaries.get(f"{m}__full_system_dual_kb", {})
            bare_stat = talker_summaries.get(f"{m}__bare_talker", {})
            models_out.append(
                {
                    **info,
                    "dual_kb_inv_pass": dual_stat.get("inv_pass_rate"),
                    "bare_inv_pass": bare_stat.get("inv_pass_rate"),
                    "dual_kb_pid_tau": dual_stat.get("rew_pid_tau_mean"),
                    "dual_kb_bind_fail": dual_stat.get("bind_fail_total"),
                    "dual_kb_zero_ai": dual_stat.get("zero_boilerplate_rate"),
                }
            )
        benchmarks_out = []
        bench_counts: dict[str, int] = defaultdict(int)
        for t in self.ext_turns:
            bench_counts[t["benchmark"]] += 1
        for bid, bmeta in EXT_BENCHMARK_META.items():
            benchmarks_out.append({"id": bid, "count": bench_counts.get(bid, 0), **bmeta})

        sources_out = []
        for sid, smeta in ORIG_SOURCE_META.items():
            if sid in self.ext_originals or sid == "public_corpus_original":
                sources_out.append(
                    {
                        "id": sid,
                        "judged_turns": len(self.ext_verdict_turns_by_source.get(sid, set())),
                        "pamaster_wins": len(self.ext_win_turns_by_source.get(sid, set())),
                        **smeta,
                    }
                )
        return {
            "total_turns": len(self.ext_turns),
            "total_corpora": len(self.ext_transformed_paths),
            "total_outputs": self.total_transformed_rows,
            "total_abba_votes": self.total_ext_abba_votes,
            "benchmarks": benchmarks_out,
            "sources": sources_out,
            "models": models_out,
            "bench_by_talker_dual_kb": self.ext_r6_summary.get("bench_by_talker_dual_kb", {}),
        }

    def get_arena2_meta(self) -> dict[str, Any]:
        v1_models_stat = self.pm_v1_252.get("models", {})
        t992_models_stat = self.pm_test992.get("models", {})
        models_out = []
        for m in self.pav_models:
            info = describe_model(m)
            n_cov = len(self.pav_predictions.get(m, {}))
            models_out.append(
                {
                    **info,
                    "n_predictions": n_cov,
                    "covers_full_1232": n_cov >= 1232,
                    "v1_test252": v1_models_stat.get(m, {}),
                    "test992": t992_models_stat.get(m, {}),
                }
            )
        tracks_out = []
        t_counts: dict[str, int] = defaultdict(int)
        for d in self.pav_dyads:
            t_counts[d["track"]] += 1
        for tid, tmeta in PAV_TRACK_META.items():
            tracks_out.append({"id": tid, "dyads": t_counts.get(tid, 0), "items": t_counts.get(tid, 0) * 2, **tmeta})

        axes_out = [{"id": k, "label": v} for k, v in PAV_AXIS_META.items()]
        return {
            "total_items": len(self.pav_items_by_id),
            "total_dyads": len(self.pav_dyads),
            "total_pav_abba_votes": self.total_pav_abba_votes,
            "slices": [
                {"id": "v1_test_252", "label": "Held-out v1_test-252 (126对 · 9前沿大模型 vs 全系小模型)"},
                {"id": "test_992", "label": "Held-out Test-992 (496对 · 全14赛道零泄漏留出测试集)"},
                {"id": "dev_240", "label": "Dev-240 (120对 · 选模与数据配平开发验证集)"},
                {"id": "all_1232", "label": "Full PAV-Bench v3 (616对 / 1,232题全集)"},
            ],
            "tracks": tracks_out,
            "axes": axes_out,
            "models": models_out,
        }

    def get_project_portal(self) -> dict[str, Any]:
        operators = []
        try:
            for _, card in sorted(self.sandbox.bank.external_operators.items()):
                operators.append(
                    {
                        "id": card.operator_id,
                        "card_id": card.card_id,
                        "channel": card.channel,
                        "name_zh": card.name_zh,
                        "name_en": card.name_en,
                        "skeleton_zh": card.skeleton_zh,
                        "skeleton_en": card.skeleton_en,
                        "audiences": list(card.audience_mental_accounts),
                        "do_not_call_when": list(card.do_not_call_when),
                        "forbidden_cliches": list(card.forbidden_cliches_zh),
                        "exemplars": list(card.exemplars),
                    }
                )
            for _, tcard in sorted(self.sandbox.bank.internal_tactics.items()):
                operators.append(
                    {
                        "id": tcard.tactic_id,
                        "card_id": tcard.tactic_id,
                        "channel": tcard.channel,
                        "name_zh": tcard.name_zh,
                        "name_en": tcard.name_en,
                        "skeleton_zh": tcard.cue_zh,
                        "skeleton_en": tcard.cue_en,
                        "audiences": list(tcard.scenario_intents),
                        "do_not_call_when": list(tcard.anti_patterns),
                        "forbidden_cliches": [],
                        "exemplars": list(tcard.discourse_recipe),
                    }
                )
        except Exception:
            pass

        if self.control_plane_bench is None:
            self.control_plane_bench = benchmark_control_plane_latency(n_iterations=60)

        v36_discovered = [m for m in sorted(set(self.ext_talkers) | set(self.pav_models)) if m.startswith("v36")]

        return {
            "status": {
                "deployment_mode": "cloud_run" if os.environ.get("K_SERVICE") else "standalone",
                "cloud_run_service": os.environ.get("K_SERVICE", ""),
                "reload_count": self.reload_count,
                "last_reload": self.last_reload_iso,
                "load_duration_ms": self.load_duration_ms,
                "ext_turns": len(self.ext_turns),
                "ext_corpora": len(self.ext_transformed_paths),
                "ext_total_outputs": self.total_transformed_rows,
                "pav_items": len(self.pav_items_by_id),
                "pav_dyads": len(self.pav_dyads),
                "pav_models_count": len(self.pav_models),
                "total_blind_abba_votes": self.total_ext_abba_votes + self.total_pav_abba_votes,
                "indexed_abba_pair_votes": self.total_ext_abba_votes + self.total_pav_abba_votes,
                "v36_models_discovered": v36_discovered,
                "round7_g4_pipeline": {
                    "host": "Blackwell [g4] (sm_120, 97.9 GB VRAM, 183 GB NVMe)",
                    "recipe": "v3.6_dporpo_master (34,223 Core SFT + 16,657 DPO-RPO pairs)",
                    "queue_order": [
                        "v36_dporpo_gemma4-e4b_unsloth",
                        "v36_dporpo_gemma4-e2b_unsloth",
                        "v36_dporpo_qwen35-2b_unsloth",
                        "v36_dporpo_qwen35-4b_unsloth",
                    ],
                    "hot_reload_supported": True,
                },
            },
            "runtime": {
                "control_plane_benchmark": self.control_plane_bench,
                "operators_count": len(operators),
                "operators": operators,
                "retriever_benchmark": self.retriever_report,
                "cat_20turn_convergence": self.cat_report,
                "demo_presets": self.sandbox.get_presets(),
            },
            "data_evolution": {
                "master_tier1_suite": self.master_suite,
                "recipes": self.recipe_manifests,
                "dev_test_split": {
                    "split_version": self.split_manifest.get("split_version"),
                    "seed": self.split_manifest.get("seed"),
                    "total_items": self.split_manifest.get("total_items"),
                    "total_pairs": self.split_manifest.get("total_pairs"),
                    "dev_items": self.split_manifest.get("dev_summary", {}).get("n_items", 240),
                    "test_items": self.split_manifest.get("test_summary", {}).get("n_items", 992),
                    "sha256": self.split_manifest.get("sha256", {}),
                },
            },
            "evaluation_and_edge": {
                "v1_test252_vs_frontier": self.pm_v1_252,
                "test992_evolution": self.pm_test992,
                "ext_pa_round6_summary": {
                    "n_corpora": self.ext_r6_summary.get("n_corpora", len(self.ext_transformed_paths)),
                    "total_turns": self.ext_r6_summary.get("total_turns", self.total_transformed_rows),
                    "talker_mode_summary": self.ext_r6_summary.get("talker_mode_summary", {}),
                    "bench_by_talker_dual_kb": self.ext_r6_summary.get("bench_by_talker_dual_kb", {}),
                },
                "edge_gguf_pareto": self.edge_pareto,
                "edge_matched_bf16_details": self.edge_details,
                "psychometric_calibration": [
                    {
                        "cohort": "Gold Reference Invariance (7 slices)",
                        "sample": "1,232 题 (616 反转对)",
                        "agreement": "100.00% (1,232/1,232)",
                        "kappa": "1.0000",
                        "swap_consistency": "—",
                        "outcome": "v3.1.2 + v1.3 + binding_guard v1.0 零误伤，18/18 对抗刷分攻击全拦截",
                    },
                    {
                        "cohort": "In-Sample External PA Rewrite (v34 Dual-KB)",
                        "sample": "72 轮 (144 盲评票)",
                        "agreement": "95.83% (69/72)",
                        "kappa": "0.8868",
                        "swap_consistency": "100.0% (72/72)",
                        "outcome": "v1.2 -> v1.3 定性多要点截断误放行 8 -> 1 (κ 从 0.596 跃升至 0.887)",
                    },
                    {
                        "cohort": "Out-of-Sample Round-6 v35 External PA Rewrite",
                        "sample": "72 轮 (144 盲评票)",
                        "agreement": "88.89% (64/72)",
                        "kappa": "0.7233",
                        "swap_consistency": "100.0% (72/72)",
                        "outcome": "全新未见 v35 改写输出 + 跨进程物理隔离双盲裁判",
                    },
                    {
                        "cohort": "Cross-Model Inter-Judge Reliability (v1_test)",
                        "sample": "36 题 (144 盲评票)",
                        "agreement": "91.67% (33/36)",
                        "kappa": "0.8333",
                        "swap_consistency": "100.0% (36/36)",
                        "outcome": "gemini-4-neon-xhigh vs gemini-4-carbon-high 跨裁判高度一致",
                    },
                    {
                        "cohort": "Pooled 6-Process External PA Rewrite Calibration",
                        "sample": "480 轮 (960 盲评票)",
                        "agreement": "85.21% (409/480)",
                        "kappa": "0.6012",
                        "swap_consistency": "99.6% (478/480)",
                        "outcome": "跨 6 个独立盲评进程、跨模型家族强泛化校准",
                    },
                ],
                "abba_causal_matchups": [
                    {
                        "matchup": "2.3B v36_dporpo_gemma4-e2b vs 云端旗舰 gpt-6.3-astra / gpt-6.2-sol / 公开原回复 (R7)",
                        "votes": "126 票跨进程隔离双盲 AB/BA",
                        "score": "5:3 (62.5%) / 6:3 (66.7%) / 5:1 (83.3%)",
                        "insight": "端侧 2.3B 小模型 (19.1ms TTFT) 双盲决胜胜率与综合均分全面反超前沿云端大模型 (对原语料 7.60/8.0 创历史最高，21/21 100% 换位对称)",
                    },
                    {
                        "matchup": "4B v36_dporpo_{qwen35-4b, gemma4-e4b} vs 公开原回复 & gpt-6.3-astra (R7)",
                        "votes": "252 票跨进程隔离双盲 AB/BA",
                        "score": "对原回复均胜 (7.17 & 7.10 vs 7.02)",
                        "insight": "对 gpt-6.3-astra 决胜胜率跨三轮单调跃升 (0% -> 14.3% -> 25.0%)，0 例 both_bad",
                    },
                    {
                        "matchup": "v34 Grounded SimPO vs v33 Ungrounded SimPO (4B PAV-Bench)",
                        "votes": "36/36 AB/BA 100% 对称",
                        "score": "14 : 6 (70.0% 决胜胜率)",
                        "insight": "盲评通过率 27.8% -> 50.0% (+22.2pp)，揭穿词袋正则刷分 (Goodharting)",
                    },
                    {
                        "matchup": "v34 SimPO (ep1) vs v35 Pure SFT (ep2) & v35 DPO-RPO vs SFT (4B)",
                        "votes": "72/72 AB/BA 100% 对称",
                        "score": "18 : 6 (75%) & 9 : 6 (60%)",
                        "insight": "证明偏好对齐不可或缺：抑制条件极性翻转与算术漂移，Focus/Natural/Tact/Economy 全线胜出",
                    },
                ],
            },
        }


# ---------------------------------------------------------------------------
# HTTP Request Handler (Gzip + Health Probes + Clean Security Headers)
# ---------------------------------------------------------------------------
STORE: PortalStore | None = None


class PortalRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[PAmaster] {self.address_string()} - {fmt % args}\n")

    def _accepts_gzip(self) -> bool:
        return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        cache_control: str = "no-store",
        head_only: bool = False,
    ) -> None:
        use_gzip = len(body) > 1024 and self._accepts_gzip()
        payload = gzip.compress(body, compresslevel=6) if use_gzip else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.end_headers()
        if not head_only:
            self.wfile.write(payload)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK, head_only: bool = False) -> None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status, cache_control="no-store", head_only=head_only)

    def _serve_static(self, rel_path: str, head_only: bool = False) -> None:
        clean = rel_path.lstrip("/") or "index.html"
        if clean.startswith("static/"):
            clean = clean[len("static/") :]
        target = (STATIC_DIR / clean).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._send_json({"error": f"Not found: {rel_path}"}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
            return
        data = target.read_bytes()
        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif target.suffix == ".svg":
            ctype = "image/svg+xml"
        elif not ctype:
            ctype = "application/octet-stream"
        cache_hdr = "no-cache" if target.suffix == ".html" else "public, max-age=300"
        self._send_bytes(data, ctype, status=HTTPStatus.OK, cache_control=cache_hdr, head_only=head_only)

    def _route_get(self, head_only: bool = False) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path in ("/health", "/healthz"):
            self._send_json(
                {
                    "ok": True,
                    "service": "pamaster-portal",
                    "ready": STORE is not None,
                    "mode": "cloud_run" if os.environ.get("K_SERVICE") else "standalone",
                },
                head_only=head_only,
            )
            return

        assert STORE is not None
        try:
            if path == "/api/status":
                self._send_json(STORE.get_project_portal()["status"], head_only=head_only)
            elif path == "/api/reload":
                self._send_json(STORE.reload_all(), head_only=head_only)
            elif path == "/api/arena1/meta":
                self._send_json(STORE.get_arena1_meta(), head_only=head_only)
            elif path == "/api/arena1/items":
                self._send_json(STORE.query_arena1(params), head_only=head_only)
            elif path == "/api/arena2/meta":
                self._send_json(STORE.get_arena2_meta(), head_only=head_only)
            elif path == "/api/arena2/dyads":
                self._send_json(STORE.query_arena2(params), head_only=head_only)
            elif path == "/api/project_portal":
                self._send_json(STORE.get_project_portal(), head_only=head_only)
            elif path == "/api/raw/meta":
                self._send_json(STORE.get_raw_meta(), head_only=head_only)
            elif path == "/api/raw/training":
                self._send_json(STORE.query_raw_training(params), head_only=head_only)
            elif path == "/api/raw/pav_bench":
                self._send_json(STORE.query_raw_pav_bench(params), head_only=head_only)
            elif path == "/api/raw/external_bench":
                self._send_json(STORE.query_raw_external_bench(params), head_only=head_only)
            elif path == "/api/runtime_demo/presets":
                self._send_json({"presets": STORE.sandbox.get_presets()}, head_only=head_only)
            else:
                self._serve_static("index.html" if path in ("/", "/index.html") else path, head_only=head_only)
        except Exception as exc:
            self._send_json(
                {"error": str(exc), "type": type(exc).__name__},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
                head_only=head_only,
            )

    def do_HEAD(self) -> None:
        self._route_get(head_only=True)

    def do_GET(self) -> None:
        self._route_get(head_only=False)

    def do_POST(self) -> None:
        assert STORE is not None
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length") or "0")
        raw_body = self.rfile.read(min(length, 2_000_000)).decode("utf-8") if length > 0 else "{}"
        try:
            body = json.loads(raw_body) if raw_body.strip() else {}
        except Exception:
            body = {}

        try:
            if path == "/api/reload":
                self._send_json(STORE.reload_all())
            elif path == "/api/runtime_demo":
                self._send_json(STORE.sandbox.run_demo(body))
            else:
                self._send_json({"error": f"Unknown POST endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc), "type": type(exc).__name__}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def main() -> None:
    global STORE
    default_host = os.environ.get("HOST", "0.0.0.0")
    default_port = int(os.environ.get("PORT", "8080"))

    parser = argparse.ArgumentParser(description="PAmaster Evaluation & Architecture Portal (Cloud Run Ready)")
    parser.add_argument("--host", default=default_host, help=f"Bind host (default: {default_host})")
    parser.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port})")
    args = parser.parse_args()

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[PAmaster] Booting real-data index from {DATA_ROOT} ...", flush=True)
    STORE = PortalStore()
    print(
        f"[PAmaster] Ready in {STORE.load_duration_ms} ms: "
        f"{len(STORE.ext_turns)} Ext-PA turns ({STORE.total_transformed_rows:,} rewrites) + "
        f"{len(STORE.pav_dyads)} PAV dyads ({len(STORE.pav_models)} models).",
        flush=True,
    )

    httpd = ThreadingHTTPServer((args.host, args.port), PortalRequestHandler)
    httpd.daemon_threads = True

    def _shutdown(signum: int, _frame: Any) -> None:
        print(f"[PAmaster] Signal {signum} received, shutting down cleanly...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"[PAmaster] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
