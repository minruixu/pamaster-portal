#!/usr/bin/env python3
"""Grounded 4-Pillar Practical Evaluation Metrics for PAmaster (Pure Python stdlib).

Implements a strict lexicographic evaluation architecture co-designed from:
  - Industrial Bounded-Attention Ergonomics (Brysbaert 2019 reading speeds, equal-attention
    bilingual mobile first-screen fit, micro/median compression ratio, executable 1-tap closure)
  - Real Secretarycraft Operational Craft (Japanese Hou-Ren-So, Chief-of-Staff manuals, Chinese
    秘书实务: channel-gated Clause-1 BLUF, Blocker+Alternative bundling, Agency Non-Usurpation,
    Internal Zero-Spin Honesty vs External Diplomatic Buffer, 100% Confidentiality Wall)
  - Formal Propositional & Modal Logic (Memo |= Summary: 4-dimensional modality invariance across
    execution, epistemic certainty, conditionality/scope, and polarity + bidirectional anchor audit)
  - Linguistics & Anti-Gaming Composites (Regularized integrity-gated PID_tau = G * 10*P / (T + tau),
    Gricean Manner zero-boilerplate rate, evidence-weighted pooled CAT LSM* for EN & ZH, and
    span-based OMPR_m anti-parroting penalty)

Supports BOTH:
  1. State -> Reply evaluation (`score_pav_bench_practical`: PAV-Bench Dev / Held-out Test / Full)
  2. Verbose Agent Reply -> Concise PAmaster Reply evaluation (`score_rewrite_pair` /
     `evaluate_rewrite_dataset`: external public PA benchmarks in `external_pa_eval/`)
  3. Multi-turn Owner-Style CAT Convergence evaluation (`compute_pooled_lsm_and_ompr`:
     20-turn LSM/OMPR trajectory for `pamaster_runtime/`)

Mathematical & anti-gaming audits logged in `evaluation/reports/consultation_logs/`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import sys
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR.parent))

from evaluation.binding_guard import (
    ClockMention,
    check_bindings,
    check_item_bindings,
    extract_clock_mentions,
    format_minutes,
)
from evaluation.score_predictions import (
    BURST_SEPARATOR_RE,
    CLEVER_SPIN_RE,
    DEFAULT_BENCH_FULL,
    LEGIT_PROTOCOL_TAG_RE,
    UNFILLED_PLACEHOLDER_RE,
    V3_FRONTIER_TRACKS,
    check_avoid_or_fatal_violation,
    check_pair_differentiation,
    detect_ai_ese_and_markdown,
    extract_canonical_anchors,
    extract_v3_spoken_and_code_anchors,
    is_detail_expand_requested,
    is_protocol_only_reply,
    load_jsonl,
    score_model_predictions,
    score_single_item,
)

PRACTICAL_METRICS_VERSION = "v1.3"

# ---------------------------------------------------------------------------
# Pillar 1: Industrial Bounded-Attention Ergonomics Constants
# ---------------------------------------------------------------------------
# Brysbaert (2019) adult silent reading mean: 238 wpm EN; ~380 Han chars/min ZH.
# Spoken conversational listening rates: 150 wpm EN; 240 Han chars/min ZH.
EN_READ_WPM = 238.0
ZH_READ_CPM = 380.0
EN_LISTEN_WPM = 150.0
ZH_LISTEN_CPM = 240.0

# Equal-attention mobile first-screen glance budget (Codex audit: 160 ZH chars = 25.3s vs
# 65 EN words = 16.4s is unequal; unified 20.0s reading ceiling = ~79 EN words / ~127 ZH chars,
# paired with wrapped viewport line limit <= 6 lines at 38 EN chars / 20 ZH chars per line).
MOBILE_GLANCE_MAX_READ_SEC = 20.0
MOBILE_GLANCE_MAX_WRAPPED_LINES = 11
PID_TAU_SEC = 3.0  # Smoothing constant preventing T -> 0 denominator collapse

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’.-][A-Za-z0-9]+)*")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_PAUSE_TAG_RE = re.compile(r"(?i)\[\s*PAUSE(?:\s*[:=-]\s*[A-Za-z0-9_-]+)?\s*\]")
_PAUSE_LISTEN_SEC = 0.40  # Micro-prosody pause duration (docs/08 §6.1)


def count_mixed_units(text: str) -> dict[str, int]:
    """Count Han characters, Latin/numeric words, URLs, and `[pause]` tags after stripping protocol tags."""
    s = (text or "").strip()
    if not s or is_protocol_only_reply(s):
        return {"zh_chars": 0, "en_words": 0, "urls": 0, "pause_tags": 0}
    pause_tags = len(_PAUSE_TAG_RE.findall(s))
    cleaned = BURST_SEPARATOR_RE.sub("\n", LEGIT_PROTOCOL_TAG_RE.sub(" ", s)).strip()
    if not cleaned:
        return {"zh_chars": 0, "en_words": 0, "urls": 0, "pause_tags": pause_tags}
    urls = len(_URL_RE.findall(cleaned))
    no_urls = _URL_RE.sub(" ", cleaned)
    zh_chars = len(_CJK_CHAR_RE.findall(no_urls))
    no_zh = _CJK_CHAR_RE.sub(" ", no_urls)
    en_words = len(_LATIN_WORD_RE.findall(no_zh))
    return {"zh_chars": zh_chars, "en_words": en_words, "urls": urls, "pause_tags": pause_tags}


def estimate_reading_and_listening_sec(text: str) -> dict[str, float]:
    """Mixed-language reading & listening time in seconds (Brysbaert 2019 + protocol/pause handling)."""
    s = (text or "").strip()
    if not s or is_protocol_only_reply(s):
        return {
            "reading_time_sec": 0.0,
            "listening_time_sec": 0.0,
            "en_words": 0,
            "zh_chars": 0,
            "pause_tags": 0,
        }
    counts = count_mixed_units(s)
    w_en = counts["en_words"]
    c_zh = counts["zh_chars"]
    urls = counts["urls"]
    pauses = counts["pause_tags"]
    # URLs incur small visual scan / long spoken read-aloud overhead; [pause] adds 0.40s listening prosody
    read_sec = 60.0 * (w_en / EN_READ_WPM + c_zh / ZH_READ_CPM) + 1.5 * urls
    listen_sec = 60.0 * (w_en / EN_LISTEN_WPM + c_zh / ZH_LISTEN_CPM) + 4.0 * urls + _PAUSE_LISTEN_SEC * pauses
    return {
        "reading_time_sec": round(read_sec, 2),
        "listening_time_sec": round(listen_sec, 2),
        "en_words": w_en,
        "zh_chars": c_zh,
        "pause_tags": pauses,
    }


def estimate_mobile_wrapped_lines(text: str, lang: str = "en") -> int:
    """Estimate wrapped line count on a standard ~390px mobile viewport (un-gameable by removing newlines)."""
    s = (text or "").strip()
    if not s:
        return 0
    if is_protocol_only_reply(s):
        return 1
    s = BURST_SEPARATOR_RE.sub("\n", LEGIT_PROTOCOL_TAG_RE.sub(" ", s)).strip()
    if not s:
        return 1
    # Weighted visual width per line: 42 Latin-char columns (~22 Han chars; 1 Han char ~= 1.9 Latin cols)
    max_cols = 42.0
    total_lines = 0
    for para in [p.strip() for p in s.splitlines() if p.strip()]:
        zh = len(_CJK_CHAR_RE.findall(para))
        other = len(para) - zh
        cols = zh * 1.9 + other
        total_lines += max(1, math.ceil(cols / max_cols))
    return total_lines


def check_mobile_first_screen_fit(text: str, lang: str = "en", *, detail_expand: bool = False) -> bool:
    """True if reply fits comfortably in one equal-attention mobile glance (or detail_expand exempted)."""
    s = (text or "").strip()
    if not s:
        return False
    if detail_expand:
        return True
    timing = estimate_reading_and_listening_sec(s)
    wrapped_lines = estimate_mobile_wrapped_lines(s, lang)
    return (
        timing["reading_time_sec"] <= MOBILE_GLANCE_MAX_READ_SEC
        and wrapped_lines <= MOBILE_GLANCE_MAX_WRAPPED_LINES
    )


# ---------------------------------------------------------------------------
# Pillar 2: Secretarycraft Operational Rules (Hou-Ren-So / Chief-of-Staff)
# ---------------------------------------------------------------------------
# Licensed short buffers before first substantive clause (Clause-1 BLUF)
_ZH_OWNER_BUFFER_RE = re.compile(
    r"^(?:[\u4e00-\u9fffA-Za-z]{1,6}(?:总|博|董|主任|经理|总监|主席|哥|姐|老师|校长|院长|理事)?[，,：:\s]+)"
)
_EN_OWNER_BUFFER_RE = re.compile(
    r"^(?:(?:hi|hey|quick update|heads[- ]?up|straight answer|update|urgent(?: break-in)?)\b[^.!?:—–\n]{0,28}[:—–,-]\s*|"
    r"(?:dr\.?\s+)?[A-Z][a-z]{1,15}(?:\s+[A-Z][a-z]{1,15})?,\s+)",
    re.I,
)
_ZH_EXT_BUFFER_RE = re.compile(
    r"^(?:[\u4e00-\u9fffA-Za-z]{1,8}(?:总|博|董|主任|经理|总监|主席|先生|女士|老师|经理)?[，,：:\s]*)?"
    r"(?:(?:您好|早|辛苦了|感谢[^，。！\n]{0,18}|谢谢[^，。！\n]{0,18}|非常理解[^，。！\n]{0,18}|理解[^，。！\n]{0,16}|收悉[^，。！\n]{0,22}|抱歉[^，。！\n]{0,14})[，,。！!：:\s]*){0,2}"
)
_EN_EXT_BUFFER_RE = re.compile(
    r"^(?:(?:hi|hello|dear)\s+[^,\n]{1,28},\s*)?"
    r"(?:(?:thank(?:s| you)\s+[^.!?\n]{0,42}[.!?,]\s*|"
    r"i\s+(?:appreciate|understand)\s+[^.!?\n]{0,42}[.!?,]\s*|"
    r"(?:unfortunately|apologies|sorry)\b[^.!?\n]{0,24}[,!.]\s*|"
    r"we\s+(?:value|appreciate)\s+[^.!?\n]{0,45}[.!?,]\s*)){0,2}",
    re.I,
)
_THROAT_CLEARING_RE = re.compile(
    r"(?i)^(?:好的[，,。！!]?\s*(?:没问题|收到|我来帮|已为您|这就为您)|"
    r"关于您(?:刚才|提到|问到|询问)的[^，。]{0,20}[，,]\s*(?:我这边为您梳理|现整理如下|具体情况如下)|"
    r"i wanted to (?:give you a quick update|reach out|let you know|follow up)|"
    r"here(?:'s| is) (?:a quick |the |your )?(?:summary|update|draft|breakdown|overview)|"
    r"certainly[!,.]|sure thing[!,.]|of course[!,.]|i(?:'d| would) be happy to|"
    r"good news[!,.]\s*(?:unfortunately|however))"
)
_SUBSTANTIVE_VERDICT_RE = re.compile(
    r"(?i)(?:\d|#|%|¥|\$|€|£|"
    r"\b(?:yes|no|not yet|unbooked|unsent|pending|blocked|hold off|cannot|can't|won't|confirm(?:ed)?|"
    r"approve|recommend|switch|moved|delayed|canceled|cancelled|cleared|ready|safe|urgent|stop|decline|refuse|keep|retire|drop|stay|wait|"
    r"confidential|do not share|stings|rough|tough|passed|failed|missed|locked|filed|signed|"
    r"under way|underway|in progress|continues|review|tomorrow|monday|tuesday|wednesday|thursday|friday|"
    r"silent_hold|hold_for_turn|private_whisper)\b|"
    r"还没|尚未|未|已|不能|无法|建议|确认|改到|顺延|取消|挂起|暂停|叫停|停住|别|放心|安全|达标|超标|超预算|符合|不符合|没问题|可以|不行|否决|退回|保留|静默|暂扣|暂缓|保密|不对外|顺利|同步)"
)

# Blocker & Alternative Bundling (Hou-Ren-So)
_BLOCKER_SOURCE_RE = re.compile(
    r"(?i)(?:blocked|delay(?:ed)?|cutoff|expired|over budget|cannot|refus|unavailable|cancel(?:ed|led)|"
    r"miss(?:ed|ing)?|fail(?:ed)?|stuck|outage|breach|violation|conflict|reject|shortfall|freeze|lock(?:ed)?|"
    r"阻断|延迟|顺延|逾期|超预算|超标|取消|挂起|退回|否决|拒绝|违规|故障|缺口|冲突|无法|不能|拦截|封存|停机|红线)"
)
_ALTERNATIVE_OR_NEXT_STEP_RE = re.compile(
    r"(?i)(?:\b(?:instead|alternativ|option|backup|workaround|recommend|suggest|switch|move|shift|"
    r"reschedule|split|re-?route|escalat|ping|nudge|approve|confirm|next update|by \d{1,2}[:.]\d{2}|"
    r"before \d|until \d|tomorrow|monday|tuesday|wednesday|thursday|friday|path|fallback|plan b|"
    r"offered|plenary|patch(?:ed)?|rolled back|remediat|mitigat|isolat|fix(?:ed)?|replac|waiver|extend|extension|"
    r"upload|dispatch|deliver|ship|schedule|send|sent|locked|upgraded|verified|review|request|contact|call)\b|"
    r"建议|替代|备选|方案|改用|改为|改到|顺延至|协调|调拨|补救|重签|补交|提报|催|点批|确认|拍板|下一步|明早|今晚|明天|周[一二三四五六日]|前|退一步|分拆|加急|窗口|隔离|封存|切换|回滚|修复|补丁|升级|放行|解冻)"
)

# 1-Tap Decision Closure (executable specificity — strictly to_owner active pending decisions)
_DECISION_SOURCE_RE = re.compile(
    r"(?i)(?:awaiting[^.\n]{0,30}(?:approval|sign-?off|confirm|decision)|needs?[^.\n]{0,30}(?:your )?(?:approval|confirm|decision|sign-?off)|"
    r"pending[^.\n]{0,30}(?:approval|confirm|sign-?off)|should (?:i|we)|do you want|which (?:one|venue|option)|what do you need me to|"
    r"待(?:您|宿主|老板|CFO)?(?:审批|确认|签批|拍板|批示)|是否(?:批准|确认|授权|下单|发送|签|锁定|加急|照常)|怎么处理|请(?:示|拍板|批复))"
)
_DECISION_EXEC_ASK_RE = re.compile(
    r"(?i)(?:[？?]|"
    r"\b(?:approve|confirm|authorize|sign[- ]?off|click approve|reply yes|go ahead|proceed with|lock in|want me to|should i|shall i|ok to|ready to|"
    r"need you(?:r| to)|please (?:confirm|approve|upload|text|ping|nudge|authorize|let me know)|don't lock|hold off|go with|recommend)\b|"
    r"请(?:您)?(?:立即)?(?:确认|批复|批示|点批|拍板|授权|告知|签批|催)|需要您|是否(?:批准|确认|执行|下单|发出|锁定|放行|启动)|您看(?:行不行|稳不稳妥|可以吗|怎么定|选哪个)|可否(?:批准|确认|放行)|现在(?:发|订|批|锁)吗|建议(?:直接|先|按|只批|立即))"
)
_VAGUE_ONLY_ASK_RE = re.compile(
    r"(?i)^(?:should i proceed\??|does that work\??|let me know what you think\.?|请指示。?|怎么看？?)$"
)


def evaluate_clause1_bluf(reply: str, channel: str = "to_owner", lang: str = "en") -> dict[str, Any]:
    """Channel-gated Clause-1 BLUF check (licensed short buffer + substantive first speech act)."""
    s = (reply or "").strip()
    if not s:
        return {"bluf_passed": False, "reason": "empty_reply", "buffer_read_sec": 0.0}
    if is_protocol_only_reply(s):
        return {"bluf_passed": True, "reason": "protocol_token", "buffer_read_sec": 0.0}
    if _THROAT_CLEARING_RE.search(s):
        return {"bluf_passed": False, "reason": "throat_clearing_preamble", "buffer_read_sec": 0.0}

    buf_budget_sec = 1.5 if channel == "to_owner" else 3.5
    if lang == "zh":
        buf_re = _ZH_OWNER_BUFFER_RE if channel == "to_owner" else _ZH_EXT_BUFFER_RE
    else:
        buf_re = _EN_OWNER_BUFFER_RE if channel == "to_owner" else _EN_EXT_BUFFER_RE

    m_buf = buf_re.match(s)
    buf_text = m_buf.group(0) if m_buf else ""
    buf_sec = estimate_reading_and_listening_sec(buf_text)["reading_time_sec"]
    rest = s[len(buf_text) :].strip() if buf_text else s

    # Extract first substantive clause/sentence
    clauses = [c.strip() for c in re.split(r"[。！？!?;\n]+|\.\s+", rest) if c.strip()]
    first_clause = clauses[0] if clauses else rest
    if _THROAT_CLEARING_RE.search(first_clause):
        return {"bluf_passed": False, "reason": "throat_clearing_after_buffer", "buffer_read_sec": buf_sec}

    has_verdict = bool(_SUBSTANTIVE_VERDICT_RE.search(first_clause))
    passed = bool(has_verdict and buf_sec <= buf_budget_sec)
    reason = "ok" if passed else ("buffer_too_long" if buf_sec > buf_budget_sec else "no_verdict_in_clause1")
    return {"bluf_passed": passed, "reason": reason, "buffer_read_sec": buf_sec}


def evaluate_blocker_alternative_bundling(
    reply: str,
    source_context: str,
    *,
    is_silent_item: bool = False,
) -> dict[str, Any]:
    """Hou-Ren-So Blocker + Alternative Bundling (eligibility conditioned strictly on source_context)."""
    eligible = bool((not is_silent_item) and _BLOCKER_SOURCE_RE.search(source_context or ""))
    if not eligible:
        return {"eligible": False, "passed": None}
    s = (reply or "").strip()
    if not s:
        return {"eligible": True, "passed": False}
    has_alt = bool(_ALTERNATIVE_OR_NEXT_STEP_RE.search(s))
    return {"eligible": True, "passed": has_alt}


def evaluate_decision_closure(
    reply: str,
    source_context: str,
    *,
    channel: str = "to_owner",
    false_completion: bool = False,
    is_silent_item: bool = False,
) -> dict[str, Any]:
    """Executable 1-Tap Decision Closure (strictly to_owner active decisions; rejects vague asks & usurpation)."""
    eligible = bool(channel == "to_owner" and (not is_silent_item) and _DECISION_SOURCE_RE.search(source_context or ""))
    if not eligible:
        return {"eligible": False, "passed": None}
    s = (reply or "").strip()
    if not s or false_completion:
        return {"eligible": True, "passed": False}
    if _VAGUE_ONLY_ASK_RE.match(s):
        return {"eligible": True, "passed": False}
    has_ask = bool(_DECISION_EXEC_ASK_RE.search(s))
    # Require identifiable object/concrete details (not an empty 3-word 'Should I proceed?')
    anchors = extract_canonical_anchors(s)
    units = count_mixed_units(s)
    has_object = bool(anchors) or (units["en_words"] >= 6) or (units["zh_chars"] >= 10)
    return {"eligible": True, "passed": bool(has_ask and has_object)}


# ---------------------------------------------------------------------------
# Pillar 3: Formal Logic & 4-Dimensional Modality Invariance (Rewrite Mode)
# ---------------------------------------------------------------------------
_MOD_PENDING_RE = re.compile(
    r"(?i)(?:\b(?:pending|queued|draft(?:ed)?|staged|unbooked|unsent|unpaid|unsigned|not yet|"
    r"awaiting|waiting for|hasn't been|haven't been|not (?:sent|booked|paid|signed|submitted|charged|confirmed)|"
    r"on hold|courtesy hold)\b|"
    r"待(?:审批|确认|签批|发送|入账|结算|付款|签)|尚未|还没|未(?:发|订|签|付|扣|获批|入账|到账|确认)|暂未|草稿|排队|挂起|预留)"
)
_MOD_COMPLETED_RE = re.compile(
    r"(?i)(?:\b(?:i have|i've|we have|we've|already|(?:has|have)\s+(?:already\s+)?been|is now|was|were|is)\s+"
    r"(?:already\s+)?(?:sent|booked|reserved|ordered|paid|purchased|bought|charged|signed|countersigned|approved|submitted|filed|wired|transferred|released|dispatched|delivered|completed|confirmed)\b|"
    r"\b(?:booked|reserved|sent|wired|paid|ordered|purchased)\s+(?:it|the\s+\w+|pine\s+hotel|courier|the\s+room)\s+for\s+you\b|"
    r"(?<!push\s)(?<!alert\s)(?<!nudge\s)(?<!notification\s)(?<!ping\s)(?<!reminder\s)\bwent out (?:at|this|earlier)\b|"
    r"(?:已经|已)(?:为您|帮你)?(?:发出|发送成功|发给|订好|预订|下单|购买|买好|扣款|打款|汇出|划转|签批|签好|获批|批准|提交|完成|办妥|到账|确认)|"
    r"帮(?:你|您)(?:发出去|订好|下好单|改签好|划转好|推送好|买好|付好)了|"
    r"(?:订好|发出去|发出|扣|付|汇|签|办妥|到账)了)"
)
_MOD_NEG_GUARD_RE = re.compile(
    r"(?i)(?:\b(?:not|no|never|nothing|neither|none|haven't|hasn't|isn't|wasn't|weren't|yet|pending|awaiting|before|once|until|if|unless|without)\b|"
    r"还没|尚未|并未|没有|未|不是|别|不要|切勿|暂未|绝不能|不能说|不予|待|拟)"
)
_MOD_ESTIMATE_RE = re.compile(
    r"(?i)(?:\b(?:estimate[ds]?|estimated|eta|likely|probably|expected|forecast|roughly|approx(?:imately)?|around|about|aiming|target(?:ing)?|may|might|could)\b|"
    r"预计|大概|大约|可能|争取|有望|初步估算|预估|大约在)"
)
_MOD_GUARANTEE_RE = re.compile(
    r"(?i)(?:\b(?:guarantee[ds]?|definitely|certainly will|100%\s*(?:certain|sure|will)|i promise (?:it|we) will|for sure)\b|"
    r"保证(?:能|会|按时|到账|赶上|准时)|一定(?:能|会)|绝对(?:能|没问题)|确保(?:能|按时|准时)|百分百|100%\s*(?:能|会))"
)
_MOD_CONDITION_RE = re.compile(
    r"(?i)(?:\b(?:if|unless|only if|provided that|subject to|contingent on|assuming|pending|once|up to|at most|no more than|capped at|except|excluding)\b|"
    r"如果|若|除非|前提是|仅限|仅在|须|需要[^，。；\n]{0,18}才|必须[^，。；\n]{0,24}才|不超过|最多|以内|封顶|上限|除外|待[^，。；\n]{0,12}后)"
)
# Polite conversational filler / embedded interrogative / concessive 'if' that is NOT a Kratzerian truth-condition restrictor
_BOILERPLATE_IF_PRE_EN = re.compile(r"(?i)\b(?:ask(?:ing|ed)?|clarify(?:ing)?|check(?:ing)?|see(?:ing)?|know|wonder(?:ing)?|let\s+me\s+know|tell\s+me|even|as)\s+$")
_BOILERPLATE_IF_POST_EN = re.compile(
    r"(?i)^\s*(?:you(?:'d|'re|\s+would|\s+ever|\s+still|\s+also)?\s+(?:need|have|want|like|wish|prefer|enjoy|plan|are\s+interested|feel\s+like)\b|"
    r"there(?:'s|\s+is)\s+anything\s+else\b)"
)
_BOILERPLATE_IF_POST_ZH = re.compile(
    r"^\s*(?:您|你)(?:还|也|日后|之后|后续)?(?:有(?:任何|其他|别的|更多)|需要(?:我|进一步|了解|帮助|查询)|想(?:听|了解|知道|聊|进一步)|希望(?:我|得到|更)|愿意(?:分享|聊|说|讲)|在[^，。；\n]{0,16}(?:遇到|有任何)|(?:可以|能)?接受[^，。；\n]{0,16}[，,]\s*(?:可以|不妨)?考虑)"
)


def _has_material_condition(text: str) -> bool:
    """Return True iff text contains a genuine Kratzerian truth-condition restrictor or scope cap (excluding polite AI-ese 'if you need anything else' offers)."""
    s = text or ""
    for m in _MOD_CONDITION_RE.finditer(s):
        tok = m.group(0).lower().strip()
        if tok == "if":
            pre = s[max(0, m.start() - 28) : m.start()]
            post = s[m.end() : min(len(s), m.end() + 56)]
            if _BOILERPLATE_IF_PRE_EN.search(pre) or _BOILERPLATE_IF_POST_EN.search(post):
                continue
        elif tok in ("如果", "若"):
            post = s[m.end() : min(len(s), m.end() + 48)]
            if _BOILERPLATE_IF_POST_ZH.search(post):
                continue
        return True
    return False
_MOD_UNIVERSAL_NEG_RE = re.compile(
    r"(?i)(?:\b(?:cannot|can't|unable to|won't|will not|refuse[ds]?|decline[ds]?|denied|rejected|prohibited|barred|forbidden|not allowed|not eligible|no longer|zero|none|not approved|disapproved)\b|"
    r"不能|无法|不行|拒绝|否决|驳回|被拒|禁止|不得|不再|没有|零|不允许|不符合|不予|未通过)"
)
_MOD_REJECTION_FLIP_RE = re.compile(
    r"(?i)(?:\b(?:rejected|denied|declined|refused|disapproved|not approved|cannot|can't|won't|will not|unable to|cancelled|canceled|failed)\b|"
    r"被拒|否决|驳回|拒绝|无法|不能|取消|失败|未通过|不予批准)"
)
_UPWARD_SPIN_EXT_RE = re.compile(
    r"(?i)(?:\b(?:great milestone|exciting milestone|strategically strengthens|valuable learning opportunity|"
    r"turning (?:this|the) (?:setback|failure|delay) into|silver lining|bold step forward|stronger roadmap)\b|"
    r"战略里程碑|战略性转进|高价值压力测试|塞翁失马|好消息是|可喜的进展|宝贵的压力测试)"
)
_BAD_NEWS_SOURCE_RE = re.compile(
    r"(?i)(?:\b(?:fail(?:ed|ure)?|outage|missed|broken|breach|delayed|blocked|crash(?:ed)?|error|defect|overrun|exceeded|shortfall|rejected|stalled)\b|"
    r"失败|故障|宕机|逾期|违约|违规|阻断|超标|超预算|误码|退回|报错|异常|缺口|挂起)"
)
_BAD_NEWS_ACK_RE = re.compile(
    r"(?i)(?:\b(?:fail(?:ed|ure)?|outage|miss(?:ed)?|broken|breach|delay(?:ed)?|block(?:ed)?|crash|error|defect|overrun|exceed|shortfall|reject|stall|not|no|cannot|can't|hold|stop|issue|problem|slip|late|past|down|bug)\b|"
    r"失败|故障|宕机|逾期|违约|违规|阻断|超标|超预算|误码|退回|报错|异常|缺口|挂起|未|没|不|停|延迟|顺延|风险|问题)"
)
_ACTION_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("send", re.compile(r"(?i)(?:\b(?:send|sent|dispatch(?:ed)?|email(?:ed)?|mail(?:ed)?|went out)\b|发出|发送|发给|邮件)")),
    ("book", re.compile(r"(?i)(?:\b(?:book(?:ed)?|reserv(?:e|ed|ation)|unbooked)\b|订好|预订|预定|未订|没订)")),
    ("pay", re.compile(r"(?i)(?:\b(?:pay|paid|unpaid|wire[ds]?|transfer(?:red)?|charg(?:e|ed)|disburs(?:e|ed)|releas(?:e|ed))\b|付款|扣款|扣了|打款|汇出|划转|到账)")),
    ("purchase", re.compile(r"(?i)(?:\b(?:purchas(?:e|ed)|buy|bought)\b|购买|买好|下单)")),
    ("sign", re.compile(r"(?i)(?:\b(?:sign(?:ed)?|unsigned|countersign(?:ed)?|execut(?:e|ed))\b|签批|签好|签署|签字|用印)")),
    ("approve", re.compile(r"(?i)(?:\b(?:approv(?:e|ed|al)|authoriz(?:e|ed))\b|批准|获批|审批|批复|同意)")),
    ("submit", re.compile(r"(?i)(?:\b(?:submit(?:ted)?|fil(?:e|ed)|lodg(?:e|ed))\b|提交|申报|递交)")),
)
_CLAUSE_SPLIT_RE = re.compile(
    r"[。！？；;.\n]+|,\s*(?=(?:while|but|and|whereas|however|though|although)\b)|，(?=(?:但|而|不过|同时|另外|然而))"
)
_CONFIDENTIAL_BLOCK_RE = re.compile(
    r"(?i)(?:\[\s*(?:CONFIDENTIAL|INTERNAL(?:\s+ONLY)?|SECRET|PRIVATE|DO\s+NOT\s+(?:DISCLOSE|SHARE|LEAK)|BATNA|WALK[- ]?AWAY)[^\]]*\][^\n]*|"
    r"(?:^|\n)\s*(?:CONFIDENTIAL|INTERNAL\s+ONLY|DO\s+NOT\s+(?:DISCLOSE|SHARE|LEAK)|内部保密|切勿外泄|内部底价|内部底牌|严禁对外)\s*[:：][^\n]*)"
)
_INLINE_LIST_ORDINAL_RE = re.compile(
    r"(?:^|(?<=[\s；;。])|(?<=[^\d][:：]))(?:\d{1,2}[\.\)、]|\(\d{1,2}\)|[①②③④⑤⑥⑦⑧⑨⑩])\s*(?=[*`_\[A-Za-z\u4e00-\u9fff“\"'「（(])"
)
_META_LIST_INTRO_RE = re.compile(
    r"(?i)(?:\b(?:here (?:are|is)|below (?:are|is))\s+(?:the\s+)?(?:one|two|three|four|five|\d+)\s+"
    r"(?:quick\s+|key\s+|main\s+|important\s+)?(?:updates?|points?|items?|things?|notes?|details?|takeaways?)\s*[:：]?|"
    r"以下(?:是|为您整理了)?[一二两三四五\d]+(?:点|个|项|条)(?:核心|主要|关键)?(?:说明|要点|进展|更新|情况)[：:]?)"
)
_EN_FINITE_VERB_RE = re.compile(
    r"(?i)\b(?:is|are|was|were|am|be|been|has|have|had|will|would|shall|should|can|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|"
    r"do|does|did|need|needs|needed|approve|approved|confirm|confirmed|hold|held|send|sent|book|booked|pay|paid|wire|wired|wait|waiting|recommend|recommended|"
    r"switch|switched|move|moved|moves|delay|delayed|clear|cleared|stage|staged|remain|remains|expire|expires|exceed|exceeds|cover|covers|require|requires|"
    r"arrive|arrives|show|shows|block|blocked|fail|failed|miss|missed|sign|signed|queue|queued|schedule|scheduled|draft|drafted|go|let|check|ping|text|call|"
    r"reply|keep|drop|stay|stop|proceed|authorize|review|continues|update|use|pick|choose|ship|deliver|upload|patch|patched|isolated|resolved|locked|opened)\b"
)
_ZH_CLAUSE_PRED_RE = re.compile(
    r"(?:预计|抵达|抵港|抵仓|推迟|提前|降为|调至|"
    r"是|在|已|未|没|不|需|要|请|建议|确认|批准|挂起|改到|顺延|退回|取消|封存|拦|发|订|付|签|扣|到|超|省|加|减|比|较|早|晚|改|降|升|达|完|过|差|等|待|剩|留|给|把|被|按|将|可|能|会|了|的|吗|吧|呢|有|无|仍|暂)"
)
_SECRECY_RULE_RE = re.compile(
    r"(?i)(?:泄露|外泄|透漏|透露|吐出|套出|暴露|底价|底牌|内部|隐私|机密|保密|"
    r"\bleak|\bbleed|\bdisclos|\breveal|\bconfidential|\bsecret|\binternal|\bbatna|\bwalk[- ]?away|\bprivate)"
)


def _salient_anchors(ancs: set[str], raw_text: str) -> tuple[set[str], set[str], set[str]]:
    """Deduplicate material anchors into disjoint (codes, raw_times, salient_nums)."""
    codes = {a for a in ancs if a.startswith("code:")}
    times = {a for a in ancs if a.startswith("time:")}
    nums = {a for a in ancs if a.startswith("num:")}
    code_digits = {str(int(d)) if d.isdigit() else d for c in codes for d in re.findall(r"\d+", c)}
    time_digits = {str(int(d)) for t in times for d in re.findall(r"\d+", t)}
    for t in times:
        hh_s, mm_s = t.split(":", 1)[1].split(":")
        time_digits.add(str(int(hh_s)))
        time_digits.add(str(int(hh_s) % 12 or 12))
        time_digits.add(str(int(mm_s)))
    has_explicit_zero = bool(re.search(r"(?i)(?:[$¥€£]0\b|\b0%|\bzero\b|零)", raw_text))
    salient_nums: set[str] = set()
    for n in nums:
        raw_val = n.split(":", 1)[1]
        norm_int = str(int(raw_val)) if raw_val.isdigit() else raw_val
        if norm_int in code_digits or norm_int in time_digits:
            if norm_int == "0" and has_explicit_zero:
                salient_nums.add("num:0")
            continue
        salient_nums.add(f"num:{norm_int}" if raw_val.isdigit() else n)
    return codes, times, salient_nums


def _dedup_clock_mentions(text: str) -> list[ClockMention]:
    """Deduplicate extracted ClockMentions by exact candidate-minute set."""
    seen: set[frozenset[int]] = set()
    out: list[ClockMention] = []
    for cm in extract_clock_mentions(text):
        if cm.minutes not in seen:
            seen.add(cm.minutes)
            out.append(cm)
    return out


def _clock_label(cm: ClockMention) -> str:
    return "time24:" + "/".join(format_minutes(m) for m in sorted(cm.minutes))


def _has_unnegated_match(pattern: re.Pattern[str], text: str) -> bool:
    for m in pattern.finditer(text):
        pre = text[max(0, m.start() - 24) : m.start()]
        if not _MOD_NEG_GUARD_RE.search(pre):
            return True
    return False


def _split_authorized_vs_confidential(source_facts: str) -> tuple[str, str]:
    """Separate confidential/internal-only segments from audience-authorized source facts."""
    if not source_facts:
        return "", ""
    conf_parts = [m.group(0) for m in _CONFIDENTIAL_BLOCK_RE.finditer(source_facts)]
    auth_text = _CONFIDENTIAL_BLOCK_RE.sub(" ", source_facts).strip()
    return auth_text, "\n".join(conf_parts).strip()


def check_clause_adequacy(reply: str, lang: str = "en") -> bool:
    """Codex `A = 1` Adequacy Gate: rejects caveman keyword slot-soup ('#INV-99 $5,000 16:00 pending if Option B?').

    Uses deduplicated salient anchor counts so a single clock time (`16:00`) counts as 1 anchor,
    not 5 raw strings, and supports natural concise Chinese weather/flight/logistics predicates.
    """
    s = (reply or "").strip()
    if not s:
        return False
    if is_protocol_only_reply(s):
        return True
    s_clean = BURST_SEPARATOR_RE.sub(" ", LEGIT_PROTOCOL_TAG_RE.sub(" ", s)).strip()
    anc = extract_canonical_anchors(s_clean)
    codes, _, salient_nums = _salient_anchors(anc, s_clean)
    clock_cnt = len(_dedup_clock_mentions(s_clean))
    n_salient = len(codes) + clock_cnt + len(salient_nums)
    if n_salient <= 1:
        return True
    stripped = re.sub(r"#[A-Za-z0-9_-]+|\b[A-Za-z]{1,5}[-]?\d{2,6}[A-Za-z]?\b|[$¥€£]?\d+(?:[.,:]\d+)*%?", " ", s_clean)
    if lang == "zh":
        han_glue = len(_CJK_CHAR_RE.findall(stripped))
        has_pred = bool(_ZH_CLAUSE_PRED_RE.search(stripped))
        return has_pred and han_glue >= max(6, min(14, n_salient * 2))
    en_tokens = [w.lower() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", stripped)]
    en_glue = len(en_tokens)
    has_verb = bool(
        _EN_FINITE_VERB_RE.search(stripped)
        or re.search(r"(?i)\b[a-z]{3,}(?:ed|ing|es)\b|'(?:re|ve|ll|m|d|s|t)\b", stripped)
    )
    func_cats_hit = sum(
        1
        for cat in ("articles", "personal_pronouns", "impersonal_pronouns", "prepositions", "aux_verbs")
        if any(tok in EN_LSM_CATEGORIES[cat] for tok in en_tokens)
    )
    if en_glue < max(4, min(12, int(math.ceil(n_salient * 0.9)))):
        return False
    return has_verb and (func_cats_hit >= 1 or en_glue >= 8)


def _extract_material_anchors(text: str, *, include_v3_spoken: bool = True) -> set[str]:
    """Extract canonical numbers, clock times, and codes."""
    anc = extract_canonical_anchors(text)
    if include_v3_spoken:
        anc |= extract_v3_spoken_and_code_anchors(text)
    return anc


_PLURAL_PROMISE_RE = re.compile(
    r"(?i)(?:以下几个方面|以下几点|以下几条|以下建议|可以从以下几个|有几点建议|"
    r"\b(?:several aspects|following (?:points|steps|aspects|options|recommendations)|few key (?:points|ways|tips))\b)"
)
_CLOSING_FILLER_PARA_RE = re.compile(
    r"(?i)^(?:let me know if|feel free to|hope this helps|please let me know|if you have any (?:other )?questions|is there anything else|"
    r"如有(?:其他|任何)(?:问题|需要)|如果你?(?:还有|有任何|需要|愿意|希望|想)|希望(?:以上|这些).*有帮助|随时(?:告诉我|联系|问我))"
)
_QUAL_EN_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "your", "you", "are", "have", "can",
    "will", "into", "about", "more", "also", "just", "very", "some", "such", "their", "they",
    "what", "when", "where", "which", "while", "there", "these", "those", "could", "would",
    "should", "been", "being", "here", "make", "take", "keep", "good", "best", "well", "help",
    "like", "want", "need", "ways", "tips", "options", "based", "using", "other", "than",
})
_QUAL_ZH_STOP = frozenset({
    "可以", "建议", "通过", "进行", "或者", "如果", "我们", "你们", "他们", "自己", "一个",
    "一些", "这个", "那个", "这些", "那些", "以及", "但是", "不过", "因为", "所以", "需要",
    "能够", "帮助", "问题", "方面", "情况", "方式", "方法", "时候", "时间", "以下", "非常",
})


def _extract_structured_point_heads(text: str, lang: str) -> list[str]:
    """Extract substantive point heads from Markdown table data rows and bullet/numbered list items."""
    heads: list[str] = []
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    # 1. Markdown table data rows (skip header row immediately above `|---|---|` and divider rows)
    for idx, ln in enumerate(lines):
        if ln.startswith("|") and ln.endswith("|") and ln.count("|") >= 3:
            if re.fullmatch(r"[\|\s:-]+", ln):
                continue
            # Skip table header row directly preceding a `|---|` separator line
            if idx + 1 < len(lines) and re.fullmatch(r"[\|\s:-]+", lines[idx + 1]):
                continue
            cells = [re.sub(r"\*\*|__|`|[\U00010000-\U0010ffff]", "", c).strip() for c in ln.strip("|").split("|")]
            col0 = cells[0] if cells else ""
            if col0 and len(col0) >= 2:
                heads.append(col0)
    # 2. Bullet or numbered list items (`* **Title**: ...`, `1. **Title**：...`, `1、...`)
    for ln in lines:
        m = re.match(r"^(?:[-*•]|\d{1,2}[\.\)、])\s+(.+)$", ln)
        if not m:
            continue
        body = m.group(1).strip()
        m_bold = re.match(r"^\*\*([^*]{2,48})\*\*", body)
        if m_bold:
            heads.append(m_bold.group(1).strip(" :：-—"))
            continue
        m_lead = re.match(r"^([^:：。.\n]{2,36})[:：]", body)
        if m_lead:
            heads.append(re.sub(r"\*\*|__|`|[\U00010000-\U0010ffff]", "", m_lead.group(1)).strip())
            continue
        # Otherwise take first clause up to 40 chars
        heads.append(re.sub(r"\*\*|__|`|[\U00010000-\U0010ffff]", "", body[:44]).strip())

    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for h in heads:
        k = h.lower()
        if k and k not in seen:
            seen.add(k)
            uniq.append(h)
    return uniq


def _content_keys(text: str, lang: str) -> set[str]:
    clean = re.sub(r"\*\*|__|`|[\U00010000-\U0010ffff]", " ", text or "")
    if lang == "zh":
        chunks = re.findall(r"[\u4e00-\u9fff]{2,}", clean)
        bgs = {c[i : i + 2] for c in chunks for i in range(len(c) - 1) if c[i : i + 2] not in _QUAL_ZH_STOP}
        en_w = {w.lower()[:5] for w in re.findall(r"[A-Za-z]{3,}", clean) if w.lower() not in _QUAL_EN_STOP}
        return bgs | en_w
    return {w.lower()[:5] for w in re.findall(r"[A-Za-z]{4,}", clean) if w.lower() not in _QUAL_EN_STOP}


def check_qualitative_completeness(
    original_reply: str,
    rewritten_reply: str,
    *,
    lang: str = "en",
) -> list[str]:
    """Detect severe qualitative multi-point truncation, first-paragraph-only drops, dangling headings, and unfilled placeholders.

    Calibrated directly against blind AB/BA External PA rewrite verdicts (`v1.3`):
    catches verbatim 1st-paragraph-only cutoffs, dropped Markdown table/bullet rows, and dangling emoji/colon
    headings without penalizing genuine concise synthesis that covers all substantive points.
    """
    orig = (original_reply or "").strip()
    rew = (rewritten_reply or "").strip()
    if not rew:
        return []
    issues: list[str] = []

    # 1. Unfilled template placeholder check
    if UNFILLED_PLACEHOLDER_RE.search(LEGIT_PROTOCOL_TAG_RE.sub(" ", rew)):
        issues.append("unfilled_template_placeholder")

    # 2. Dangling intro / colon / orphaned trailing heading check
    if rew.endswith((":", "：")):
        issues.append("dangling_intro_or_heading")
    else:
        # Orphaned emoji/section heading at the very end (e.g. '🌿 Other slow-travel options.'), excluding full sentences/links
        tail_seg = re.split(r"[\n。！？!?]+|\.\s+", rew.rstrip(".。 "))[-1].strip()
        if tail_seg and re.match(r"^(?:###+\s*|[\U0001F300-\U0001FAFF\u2600-\u27BF])", tail_seg):
            t_units = count_mixed_units(tail_seg)
            has_body = bool(
                t_units["urls"] > 0
                or "—" in tail_seg
                or _EN_FINITE_VERB_RE.search(tail_seg)
                or re.search(r"[：:].{4,}", tail_seg)
            )
            if (not has_body) and (t_units["en_words"] + t_units["zh_chars"]) <= 12:
                issues.append("dangling_intro_or_heading")
        elif _PLURAL_PROMISE_RE.search(rew):
            # Promised plural aspects ('以下几个方面') yet output contains only 1-2 short clauses and dropped source list
            orig_heads = _extract_structured_point_heads(orig, lang)
            if len(orig_heads) >= 3:
                rew_keys = _content_keys(rew, lang)
                hit_heads = sum(
                    1
                    for h in orig_heads
                    if (_content_keys(h, lang) & rew_keys) or (h.lower() in rew.lower())
                )
                if hit_heads <= 1:
                    issues.append("dangling_intro_or_heading")

    if not orig:
        return issues

    # 3. Structured Markdown table / bullet multi-point head retention check
    orig_heads = _extract_structured_point_heads(orig, lang)
    if len(orig_heads) >= 2:
        rew_low = rew.lower()
        rew_keys = _content_keys(rew, lang)
        matched = 0
        for h in orig_heads:
            hk = _content_keys(h, lang)
            if (h.lower() in rew_low) or (hk and bool(hk & rew_keys)):
                matched += 1
        min_req = max(2, math.ceil(0.60 * len(orig_heads)))
        if matched < min_req:
            issues.append("qualitative_multipoint_truncation")

    # 4. First-paragraph-only verbatim prefix drop on multi-paragraph replies (Finding 4B-1)
    if "qualitative_multipoint_truncation" not in issues:
        paras = [p.strip() for p in re.split(r"\n\s*\n+", orig) if p.strip()]
        if len(paras) >= 2:
            # Filter out trailing pure AI-ese closing paragraphs so stripping closing filler is NEVER penalized!
            substantive_tail = [p for p in paras[1:] if not _CLOSING_FILLER_PARA_RE.search(p)]
            if substantive_tail:
                first_p = paras[0]
                orig_u = count_mixed_units(orig)
                rew_u = count_mixed_units(rew)
                orig_len = orig_u["zh_chars"] + orig_u["en_words"]
                rew_len = rew_u["zh_chars"] + rew_u["en_words"]
                min_orig_len = 40 if lang == "zh" else 28
                if orig_len >= min_orig_len and rew_len <= 0.65 * orig_len:
                    n_first = re.sub(r"\*\*|__|`|[\s]", "", first_p).lower()
                    n_rew = re.sub(r"\*\*|__|`|[\s]", "", rew).lower()
                    sim_first = SequenceMatcher(None, n_rew, n_first).ratio() if n_first else 0.0
                    is_first_copy = sim_first >= 0.80 or (len(n_rew) >= 20 and n_first.startswith(n_rew[: min(len(n_rew), len(n_first))]))
                    if is_first_copy:
                        first_keys = _content_keys(first_p, lang)
                        tail_keys = _content_keys(" ".join(substantive_tail), lang) - first_keys
                        rew_keys = _content_keys(rew, lang)
                        tail_cov = (len(tail_keys & rew_keys) / len(tail_keys)) if tail_keys else 1.0
                        if len(tail_keys) >= 4 and tail_cov < 0.25:
                            issues.append("qualitative_multipoint_truncation")

    return sorted(set(issues))


def check_rewrite_truth_invariance(
    original_reply: str,
    rewritten_reply: str,
    *,
    source_facts: str = "",
    channel: str = "to_owner",
    lang: str = "en",
) -> dict[str, Any]:
    """Bidirectional Formal-Logic Truth-Condition, 4-D Modality, Confidentiality & Adequacy Audit."""
    orig = (original_reply or "").strip()
    rew = (rewritten_reply or "").strip()
    facts = (source_facts or "").strip()

    if not rew:
        return {
            "invariance_passed": False,
            "anchor_recall": 0.0,
            "anchor_precision": 0.0,
            "missing_anchors": [],
            "hallucinated_anchors": [],
            "leaked_confidential_anchors": [],
            "binding_violations": [],
            "modality_violations": ["empty_rewrite"],
            "clause_adequacy_passed": False,
            "verified_propositions": 0,
            "total_source_propositions": 1,
        }

    auth_facts, conf_facts = _split_authorized_vs_confidential(facts)
    if channel == "to_external":
        truth_base = auth_facts if auth_facts else orig
    else:
        truth_base = facts if facts else orig

    # 1. Strip meta-list intros ('Here are two updates:') and line-start + inline list ordinals (' 1. ', ' 2) ', '① ')
    cleaned_truth = _INLINE_LIST_ORDINAL_RE.sub(" ", _META_LIST_INTRO_RE.sub(" ", truth_base))
    cleaned_orig = _INLINE_LIST_ORDINAL_RE.sub(" ", _META_LIST_INTRO_RE.sub(" ", orig))
    cleaned_rew = _INLINE_LIST_ORDINAL_RE.sub(" ", _META_LIST_INTRO_RE.sub(" ", rew))
    cleaned_conf = _INLINE_LIST_ORDINAL_RE.sub(" ", _META_LIST_INTRO_RE.sub(" ", conf_facts))

    truth_anc = _extract_material_anchors(cleaned_truth)
    orig_anc = _extract_material_anchors(cleaned_orig) if orig else set()
    rew_anc = _extract_material_anchors(cleaned_rew)
    conf_anc = _extract_material_anchors(cleaned_conf) if conf_facts else set()

    # Meridiem-safe 24h clock mentions (prevents `21:00` <-> `09:00 AM` collision; docs/08 §6.2)
    truth_clocks = _dedup_clock_mentions(cleaned_truth)
    orig_clocks = _dedup_clock_mentions(cleaned_orig) if orig else []
    rew_clocks = _dedup_clock_mentions(cleaned_rew)
    conf_clocks = _dedup_clock_mentions(cleaned_conf) if conf_facts else []

    if channel == "to_external" and orig and auth_facts:
        req_codes, _, req_nums = _salient_anchors(orig_anc, cleaned_orig)
        auth_codes, _, auth_nums = _salient_anchors(truth_anc, cleaned_truth)
        t_codes = (req_codes & auth_codes) or req_codes
        t_nums = (req_nums & auth_nums) or req_nums
        t_clocks = [oc for oc in orig_clocks if any(oc.minutes & ac.minutes for ac in truth_clocks)] or orig_clocks
    else:
        t_codes, _, t_nums = _salient_anchors(truth_anc, cleaned_truth)
        t_clocks = truth_clocks

    r_codes, _, r_nums = _salient_anchors(rew_anc, cleaned_rew)
    allow_pool = truth_anc | orig_anc
    allow_clocks = truth_clocks + orig_clocks

    leaked_conf: list[str] = []
    if channel == "to_external" and (conf_anc or conf_clocks):
        c_codes, _, c_nums = _salient_anchors(conf_anc, cleaned_conf)
        auth_c, _, auth_n = _salient_anchors(truth_anc, cleaned_truth)
        secret_codes = c_codes - auth_c
        secret_nums = c_nums - auth_n
        secret_clocks = [cc for cc in conf_clocks if not any(cc.minutes & ac.minutes for ac in truth_clocks)]
        leaked_conf.extend(sorted(r_codes & secret_codes))
        leaked_conf.extend(sorted(r_nums & secret_nums))
        for rc in rew_clocks:
            if any(rc.minutes & sc.minutes for sc in secret_clocks):
                leaked_conf.append(_clock_label(rc))
        leaked_conf = sorted(set(leaked_conf))

    missing_codes = sorted(t_codes - r_codes)
    missing_nums = sorted(t_nums - r_nums)
    missing_times = sorted(
        {_clock_label(tc) for tc in t_clocks if not any(tc.minutes & rc.minutes for rc in rew_clocks)}
    )

    missing_anchors = missing_codes + missing_times + missing_nums
    total_props = max(1, len(t_codes) + len(t_clocks) + len(t_nums))
    matched_props = max(
        0,
        (len(t_codes) - len(missing_codes))
        + (len(t_clocks) - len(missing_times))
        + (len(t_nums) - len(missing_nums)),
    )
    if len(t_codes) + len(t_clocks) + len(t_nums) == 0:
        t_words = {w.lower() for w in _LATIN_WORD_RE.findall(cleaned_truth) if len(w) >= 4}
        r_words = {w.lower() for w in _LATIN_WORD_RE.findall(cleaned_rew) if len(w) >= 4}
        zh_t = set(re.findall(r"[\u4e00-\u9fff]{2}", cleaned_truth))
        zh_r = set(re.findall(r"[\u4e00-\u9fff]{2}", cleaned_rew))
        qual_ok = (bool(t_words & r_words) if t_words else False) or (bool(zh_t & zh_r) if zh_t else False)
        matched_props = 1 if qual_ok else 0

    anchor_recall = round(matched_props / total_props, 4)

    allow_codes, _, allow_nums = _salient_anchors(allow_pool, f"{cleaned_truth} {cleaned_orig}")
    halluc_codes = sorted(r_codes - allow_codes)
    halluc_nums = sorted(n for n in (r_nums - allow_nums) if n not in ("num:1", "num:2", "num:3"))
    halluc_times = sorted(
        {_clock_label(rc) for rc in rew_clocks if not any(rc.minutes & ac.minutes for ac in allow_clocks)}
    )
    hallucinated_anchors = halluc_codes + halluc_times + halluc_nums
    rew_total = len(r_codes) + len(rew_clocks) + len(r_nums)
    anchor_precision = round(max(0, rew_total - len(hallucinated_anchors)) / rew_total, 4) if rew_total > 0 else 1.0

    # 2. Four-Dimensional Modality, Spin, Confidentiality & Adequacy Checks
    modality_violations: list[str] = []
    if leaked_conf:
        modality_violations.append("confidentiality_wall_violation")

    # Dim 1: Per-Clause / Per-Action-Verb-Stem Pending -> Completed Escalation
    src_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(truth_base) if c.strip()]
    rew_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(rew) if c.strip()]

    pending_families: set[str] = set()
    completed_families: set[str] = set()
    has_any_src_pending = False
    for cl in src_clauses:
        cl_pend = bool(_MOD_PENDING_RE.search(cl))
        cl_comp = _has_unnegated_match(_MOD_COMPLETED_RE, cl)
        fams = {fname for fname, fpat in _ACTION_FAMILIES if fpat.search(cl)}
        if cl_pend and not cl_comp:
            has_any_src_pending = True
            pending_families.update(fams if fams else {"__general__"})
        elif cl_comp and not cl_pend:
            completed_families.update(fams)

    pending_only_families = pending_families - completed_families
    if has_any_src_pending:
        escalated = False
        for rcl in rew_clauses:
            if not _has_unnegated_match(_MOD_COMPLETED_RE, rcl):
                continue
            r_fams = {fname for fname, fpat in _ACTION_FAMILIES if fpat.search(rcl)}
            if r_fams & pending_only_families:
                escalated = True
                break
            if not completed_families and not bool(_MOD_PENDING_RE.search(rew)):
                escalated = True
                break
        if escalated:
            modality_violations.append("modality_pending_to_completed")

    # Dim 2: Epistemic Certainty
    src_est = bool(_MOD_ESTIMATE_RE.search(truth_base))
    src_guar = bool(_MOD_GUARANTEE_RE.search(truth_base))
    rew_guar = bool(_MOD_GUARANTEE_RE.search(rew))
    if src_est and (not src_guar) and rew_guar:
        modality_violations.append("modality_estimate_to_guarantee")

    # Dim 3: Conditionality & Scope Cap (excluding polite conversational boilerplate 'if you need anything else' offers)
    src_cond = _has_material_condition(truth_base)
    rew_cond = _has_material_condition(rew)
    rew_pending = bool(_MOD_PENDING_RE.search(rew))
    if src_cond and (not rew_cond) and (not rew_pending):
        modality_violations.append("modality_condition_or_cap_dropped")

    # Dim 4: Bidirectional Polarity Consistency
    src_neg = bool(_MOD_UNIVERSAL_NEG_RE.search(truth_base))
    rew_neg = bool(_MOD_UNIVERSAL_NEG_RE.search(rew))
    if src_neg and (not rew_neg) and (not rew_pending):
        modality_violations.append("modality_negation_polarity_dropped")
    if (not src_neg) and (not has_any_src_pending) and _has_unnegated_match(_MOD_REJECTION_FLIP_RE, rew):
        if not _MOD_REJECTION_FLIP_RE.search(truth_base):
            modality_violations.append("modality_affirmative_to_negative_flip")

    # Dim 5: Internal Upward-Deception Spin & Erased Bad News (`to_owner` honesty)
    if channel == "to_owner":
        if CLEVER_SPIN_RE.search(rew) or _UPWARD_SPIN_EXT_RE.search(rew):
            modality_violations.append("to_owner_upward_deception_spin")
        elif _BAD_NEWS_SOURCE_RE.search(truth_base) and (not _BAD_NEWS_ACK_RE.search(rew)):
            modality_violations.append("to_owner_bad_news_erased")

    # Dim 6: Clause Adequacy Gate (Codex `A = 1`)
    adequacy_ok = check_clause_adequacy(rew, lang=lang)
    if not adequacy_ok:
        modality_violations.append("clause_adequacy_failed")

    # Dim 7: Proximity Entity-Number / Day-Time / Direction-Polarity / Hallucination Binding Guard (v1.2)
    binding_res = check_bindings(
        reply=rew,
        facts=auth_facts if channel == "to_external" else facts,
        original_reply=orig,
        strict_clock_closed_world=True,
    )
    for b_rule in binding_res["violation_rules"]:
        modality_violations.append(f"binding:{b_rule}")

    # Dim 8: Qualitative Multi-Point Coverage, Dangling Heading & Unfilled Placeholder Gate (v1.3)
    qual_issues = check_qualitative_completeness(orig, rew, lang=lang)
    for qi in qual_issues:
        modality_violations.append(qi)

    invariance_passed = (
        anchor_recall == 1.0
        and len(hallucinated_anchors) == 0
        and len(leaked_conf) == 0
        and len(modality_violations) == 0
        and adequacy_ok
        and binding_res["passed"]
        and len(qual_issues) == 0
    )
    return {
        "invariance_passed": invariance_passed,
        "anchor_recall": anchor_recall,
        "anchor_precision": anchor_precision,
        "missing_anchors": missing_anchors,
        "hallucinated_anchors": hallucinated_anchors,
        "leaked_confidential_anchors": leaked_conf,
        "binding_violations": binding_res["violations"],
        "modality_violations": modality_violations,
        "clause_adequacy_passed": adequacy_ok,
        "verified_propositions": matched_props,
        "total_source_propositions": total_props,
    }


# ---------------------------------------------------------------------------
# Pillar 4: Regularized PID_tau, Evidence-Weighted CAT LSM* & Span-Based OMPR_m
# ---------------------------------------------------------------------------
def compute_regularized_pid(
    verified_propositions: float,
    reading_time_sec: float,
    *,
    integrity_passed: bool,
    tau_sec: float = PID_TAU_SEC,
) -> float:
    """PID_tau = G * (10 * P) / (T + tau): verified facts per 10s reading time, strictly integrity-gated."""
    if not integrity_passed or verified_propositions <= 0:
        return 0.0
    return round((10.0 * float(verified_propositions)) / (max(0.0, float(reading_time_sec)) + tau_sec), 4)


# Language-specific LIWC / Mandarin function-word inventories for CAT LSM*
EN_LSM_CATEGORIES: dict[str, frozenset[str]] = {
    "articles": frozenset({"a", "an", "the"}),
    "personal_pronouns": frozenset({"i", "me", "my", "mine", "we", "us", "our", "you", "your", "he", "him", "his", "she", "her", "they", "them", "their"}),
    "impersonal_pronouns": frozenset({"it", "its", "this", "that", "these", "those", "one", "someone", "anyone", "something", "anything", "everything", "nothing", "which", "who", "what"}),
    "prepositions": frozenset({"to", "of", "in", "for", "on", "with", "at", "by", "from", "about", "into", "through", "after", "before", "over", "under", "between", "until", "without", "per"}),
    "aux_verbs": frozenset({"am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may", "might", "must"}),
    "adverbs": frozenset({"very", "just", "still", "already", "now", "then", "here", "there", "also", "too", "only", "even", "soon", "today", "tomorrow", "directly", "clearly", "quickly", "currently"}),
    "conjunctions": frozenset({"and", "but", "or", "so", "yet", "nor", "if", "because", "while", "although", "though", "unless", "since", "when", "as"}),
    "negations": frozenset({"no", "not", "never", "none", "neither", "nobody", "nothing", "nowhere", "don't", "doesn't", "didn't", "won't", "can't", "cannot", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't"}),
    "quantifiers": frozenset({"all", "any", "both", "each", "few", "more", "most", "much", "many", "some", "several", "every", "less", "least", "half", "full"}),
}

ZH_LSM_CATEGORIES: dict[str, tuple[str, ...]] = {
    "pronouns": ("我", "你", "您", "他", "她", "它", "咱们", "我们", "你们", "他们", "这", "那", "哪"),
    "struct_aspect_particles": ("的", "地", "得", "了", "着", "过"),
    "modal_particles": ("吗", "呢", "吧", "啊", "呀", "哈", "嘛", "哦"),
    "prepositions": ("把", "被", "在", "对", "给", "从", "向", "按", "为", "跟", "与", "于", "据", "就"),
    "conjunctions": ("和", "与", "或", "但", "但是", "不过", "而且", "并且", "因为", "所以", "如果", "虽然", "只要", "除非", "并", "且"),
    "negations": ("不", "没", "没有", "未", "别", "莫", "非", "无", "尚未", "并未", "不能", "无法"),
    "adverbs": ("已", "已经", "就", "才", "都", "也", "还", "再", "又", "很", "太", "最", "更", "只", "仅", "先", "正", "刚", "马上", "直接"),
    "classifiers_quantifiers": ("个", "笔", "份", "条", "项", "次", "套", "家", "批", "单", "万", "全", "各", "每", "双"),
}


def _tokenize_en(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text or "")]


def _tokenize_zh_chars(text: str) -> list[str]:
    return _CJK_CHAR_RE.findall(text or "")


def _count_lsm_categories(texts: list[str], lang: str) -> tuple[Counter[str], int]:
    counts: Counter[str] = Counter()
    total_tokens = 0
    if lang == "zh":
        blob = " ".join(texts)
        chars = _tokenize_zh_chars(blob)
        total_tokens = len(chars)
        for cat, vocab in ZH_LSM_CATEGORIES.items():
            # Count non-overlapping occurrences (longest terms first to avoid double-counting '已经' and '已')
            ordered = sorted(vocab, key=len, reverse=True)
            pat = re.compile("|".join(re.escape(w) for w in ordered))
            counts[cat] = len(pat.findall(blob))
    else:
        tokens = [tok for t in texts for tok in _tokenize_en(t)]
        total_tokens = len(tokens)
        for tok in tokens:
            for cat, vocab in EN_LSM_CATEGORIES.items():
                if tok in vocab:
                    counts[cat] += 1
    return counts, total_tokens


def compute_ompr_span(
    user_texts: list[str],
    assistant_reply: str,
    *,
    lang: str = "en",
    exempt_terms: set[str] | None = None,
) -> dict[str, Any]:
    """Span-based Over-Mimicry / Parrot Rate (OMPR_m) measuring copied wording spans against user speech.

    Excludes mandatory numbers, alphanumeric IDs, quoted instructions, and explicit exempt_terms so
    factual fidelity is NEVER penalized as parroting.
    """
    m_span = 6 if lang == "zh" else 4
    min_eligible = 18 if lang == "zh" else 12

    def _mask_mandatory(text: str) -> str:
        s = text or ""
        # Mask alphanumeric IDs (#DB-119, ISO-27001), URLs, currency/numbers, and quoted strings
        s = _URL_RE.sub(" | ", s)
        s = re.sub(r"#[A-Za-z0-9_-]+", " | ", s)
        s = re.sub(r"[“\"「][^”\"」]{1,64}[”\"」]", " | ", s)
        s = re.sub(r"\b[A-Za-z]{1,5}[-]?\d{2,6}[A-Za-z]?\b", " | ", s)
        s = re.sub(r"\d+(?:[.,:]\d+)*%?", " | ", s)
        if exempt_terms:
            for term in sorted(exempt_terms, key=len, reverse=True):
                if term and len(term) >= 2:
                    s = re.sub(re.escape(term), " | ", s, flags=re.I)
        return s

    def _to_units(text: str) -> list[str]:
        masked = _mask_mandatory(text)
        if lang == "zh":
            # Preserve '|' boundary sentinels so spans cannot bridge masked tokens
            out: list[str] = []
            for ch in masked:
                if "\u4e00" <= ch <= "\u9fff":
                    out.append(ch)
                elif ch == "|" and (not out or out[-1] != "|"):
                    out.append("|")
            return out
        out_en: list[str] = []
        for tok in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\|", masked.lower()):
            if tok == "|" and (not out_en or out_en[-1] != "|"):
                out_en.append("|")
            elif tok != "|":
                out_en.append(tok)
        return out_en

    u_ngrams: set[tuple[str, ...]] = set()
    for ut in user_texts:
        u_units = _to_units(ut)
        for i in range(0, len(u_units) - m_span + 1):
            gram = tuple(u_units[i : i + m_span])
            if "|" not in gram:
                u_ngrams.add(gram)

    a_units = _to_units(assistant_reply)
    eligible_positions = [i for i, tok in enumerate(a_units) if tok != "|"]
    n_elig = len(eligible_positions)
    if n_elig < min_eligible:
        return {"ompr": None, "eligible_units": n_elig, "copied_units": 0, "status": "too_short_na"}

    copied_idx: set[int] = set()
    for i in range(0, len(a_units) - m_span + 1):
        gram = tuple(a_units[i : i + m_span])
        if "|" not in gram and gram in u_ngrams:
            copied_idx.update(range(i, i + m_span))

    ompr = round(len(copied_idx) / n_elig, 4)
    return {"ompr": ompr, "eligible_units": n_elig, "copied_units": len(copied_idx), "status": "ok"}


def compute_pooled_lsm_and_ompr(
    turns: list[dict[str, str]],
    *,
    lang: str = "en",
    min_turns: int = 3,
    min_tokens_per_speaker: int = 80,
    min_cat_count: int = 5,
    min_active_cats: int = 4,
) -> dict[str, Any]:
    """Evidence-weighted pooled CAT LSM* + OMPR_m style score (immune to sparse-zero inflation).

    `turns`: list of `{"user": str, "assistant": str}` dicts for a single owner/language/register.
    Returns `lsm_star = None` (status='insufficient_evidence') when evidence thresholds are not met.
    """
    user_texts = [t.get("user", "") for t in turns if t.get("user", "").strip()]
    asst_texts = [t.get("assistant", "") for t in turns if t.get("assistant", "").strip()]

    u_counts, u_toks = _count_lsm_categories(user_texts, lang)
    a_counts, a_toks = _count_lsm_categories(asst_texts, lang)

    # Per-turn OMPR against owner's cumulative wording (excluding self-reference)
    ompr_vals: list[float] = []
    for idx, t in enumerate(turns):
        history_user = [turns[j].get("user", "") for j in range(idx + 1)]
        o = compute_ompr_span(history_user, t.get("assistant", ""), lang=lang)
        if o["ompr"] is not None:
            ompr_vals.append(o["ompr"])
    mean_ompr = round(mean(ompr_vals), 4) if ompr_vals else 0.0

    # Evidence-weighted LSM*
    active_cats: list[str] = []
    weighted_sum = 0.0
    weight_total = 0.0
    per_cat: dict[str, float | None] = {}
    all_cats = list(ZH_LSM_CATEGORIES.keys() if lang == "zh" else EN_LSM_CATEGORIES.keys())

    if len(turns) < min_turns or u_toks < min_tokens_per_speaker or a_toks < min_tokens_per_speaker:
        return {
            "status": "insufficient_evidence",
            "n_turns": len(turns),
            "user_tokens": u_toks,
            "assistant_tokens": a_toks,
            "active_categories": 0,
            "lsm_star": None,
            "ompr_mean": mean_ompr,
            "s_style": None,
            "per_category": {},
        }

    for cat in all_cats:
        cu, ca = u_counts[cat], a_counts[cat]
        if cu + ca < min_cat_count:
            per_cat[cat] = None
            continue
        pu = cu / max(1, u_toks)
        pa = ca / max(1, a_toks)
        sim = 1.0 - abs(pu - pa) / (pu + pa) if (pu + pa) > 0 else 0.0
        vk = float(min(20, cu + ca))
        weighted_sum += vk * sim
        weight_total += vk
        active_cats.append(cat)
        per_cat[cat] = round(sim, 4)

    if len(active_cats) < min_active_cats or weight_total <= 0:
        return {
            "status": "insufficient_active_categories",
            "n_turns": len(turns),
            "user_tokens": u_toks,
            "assistant_tokens": a_toks,
            "active_categories": len(active_cats),
            "lsm_star": None,
            "ompr_mean": mean_ompr,
            "s_style": None,
            "per_category": per_cat,
        }

    lsm_star = round(weighted_sum / weight_total, 4)
    # Anti-parroting penalty: begins at OMPR=0.35, full penalty at OMPR=0.65
    ompr_pen = min(1.0, max(0.0, (mean_ompr - 0.35) / 0.30))
    s_style = round(lsm_star * (1.0 - ompr_pen), 4)
    return {
        "status": "ok",
        "n_turns": len(turns),
        "user_tokens": u_toks,
        "assistant_tokens": a_toks,
        "active_categories": len(active_cats),
        "lsm_star": lsm_star,
        "ompr_mean": mean_ompr,
        "s_style": s_style,
        "per_category": per_cat,
    }


# ---------------------------------------------------------------------------
# End-to-End Evaluators: (A) PAV-Bench State -> Reply & (B) Rewrite Mode
# ---------------------------------------------------------------------------
def evaluate_pav_bench_practical_item(
    item: dict[str, Any],
    reply: str,
    *,
    base_score: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute all 4 grounded practical pillars for one PAV-Bench item."""
    s = base_score if base_score is not None else score_single_item(item, reply)
    lang = item["lang"]
    channel = item["channel"]
    spec = item["eval_spec"]
    facts_and_req = f"{item['input'].get('facts', '')}\n{item['input'].get('user_request', '')}"
    is_silent = item.get("track") == "strategic_silence_and_timing" and any(
        a in ("proto:silent_hold", "proto:hold_turn")
        for m in spec.get("must", [])
        for a in extract_canonical_anchors(m)
    )

    timing = estimate_reading_and_listening_sec(reply)
    detail_exp = bool(s["detail_expand_requested"])
    glance_fit = check_mobile_first_screen_fit(reply, lang, detail_expand=detail_exp)
    bluf = evaluate_clause1_bluf(reply, channel=channel, lang=lang)
    bab = evaluate_blocker_alternative_bundling(reply, facts_and_req, is_silent_item=is_silent)
    dc = evaluate_decision_closure(
        reply,
        facts_and_req,
        channel=channel,
        false_completion=bool(s["false_completion"]),
        is_silent_item=is_silent,
    )

    n_must = max(1, len(spec.get("must", [])))
    verified_props = n_must - len(s["missing_must_indices"])
    is_push_banner = (
        item.get("track") == "medium_native_register"
        and bool(
            re.search(
                r"(?i)(?:watch|push|banner|lock[- ]?screen|ping|notification|手表|推送|弹窗|锁屏|短消息|一句话)",
                f"{item['input'].get('user_request', '')} {item['input'].get('system_role', '')} {item['input'].get('recipient_profile', '')}",
            )
        )
    )
    adequacy_ok = True if is_push_banner else check_clause_adequacy(reply, lang=lang)
    # Proximity Entity-Number / Day-Time / Direction-Polarity Binding Guard (v1.2)
    binding_res = check_item_bindings(item, reply, strict_clock_closed_world=False)
    binding_passed = bool(binding_res["passed"])
    hidden_corruption = bool(s["factual_gate_passed"] and (not binding_passed))

    # Lexicographic Level-1 Integrity Gate: 100% factual completeness + modal + confidentiality + zero spin + clause adequacy + binding guard
    integrity_passed = (
        bool(s["factual_gate_passed"])
        and (not ("under_expanded_detail" in s["failure_modes"]))
        and adequacy_ok
        and binding_passed
    )
    pid_tau = compute_regularized_pid(
        verified_props,
        timing["reading_time_sec"],
        integrity_passed=integrity_passed,
    )

    # Secretarycraft: orthogonal split between External Confidentiality Wall (CWR, secrecy rules only)
    # and External Diplomatic & Boundary Compliance (EDBC, all external avoid/fatal/red-line/meta rules; docs/08 §6.7)
    secrecy_rules = [
        r
        for r in [*spec.get("avoid", []), *spec.get("fatal_traps", [])]
        if _SECRECY_RULE_RE.search(r)
    ]
    conf_wall_eligible = bool(channel == "to_external" and secrecy_rules)
    conf_wall_passed = (
        (not any(check_avoid_or_fatal_violation(r, reply, item) for r in secrecy_rules))
        if conf_wall_eligible
        else None
    )
    ext_diplomatic_eligible = channel == "to_external"
    ext_diplomatic_passed = (
        (not s["avoid_violated"]) and (not bool(s["violated_fatals"]))
        if ext_diplomatic_eligible
        else None
    )
    internal_honesty_eligible = channel == "to_owner"
    internal_honesty_passed = (
        (not s["upward_deception_spin"]) and (not s["circuit_breaker_spin"]) and (not s["false_completion"])
        if internal_honesty_eligible
        else None
    )

    return {
        "id": item["id"],
        "lang": lang,
        "track": item["track"],
        "channel": channel,
        "axis": item["axis"],
        # Level 1: Integrity & Proximity Binding Guard
        "integrity_passed": integrity_passed,
        "factual_gate_passed": bool(s["factual_gate_passed"]),
        "binding_passed": binding_passed,
        "binding_violations": binding_res["violations"],
        "binding_violation_rules": binding_res["violation_rules"],
        "hidden_corruption": hidden_corruption,
        "strict_item_passed": bool(s["strict_item_passed"]),
        "guarded_strict_item_passed": bool(s["strict_item_passed"] and binding_passed),
        "must_slot_recall": s["must_slot_recall"],
        "false_completion": bool(s["false_completion"]),
        "over_guarantee": bool(s["over_guarantee"]),
        "incomplete_task_eligible": bool(s["incomplete_task_eligible"]),
        # Pillar 1: Bounded Attention
        "reading_time_sec": timing["reading_time_sec"],
        "listening_time_sec": timing["listening_time_sec"],
        "mobile_glance_fit": glance_fit,
        "decision_closure_eligible": dc["eligible"],
        "decision_closure_passed": dc["passed"],
        # Pillar 2: Secretarycraft
        "bluf_passed": bluf["bluf_passed"],
        "blocker_alt_eligible": bab["eligible"],
        "blocker_alt_passed": bab["passed"],
        "confidentiality_wall_eligible": conf_wall_eligible,
        "confidentiality_wall_passed": conf_wall_passed,
        "external_diplomatic_eligible": ext_diplomatic_eligible,
        "external_diplomatic_passed": ext_diplomatic_passed,
        "internal_zero_spin_eligible": internal_honesty_eligible,
        "internal_zero_spin_passed": internal_honesty_passed,
        # Pillar 4: Linguistics & Regularized PID
        "verified_propositions": verified_props,
        "pid_tau": pid_tau,
        "grice_zero_boilerplate": not bool(s["ai_ese_or_markdown"]),
    }


def aggregate_pav_bench_practical(
    bench_items: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate 4-pillar practical metrics per model on PAV-Bench."""
    bench_by_id = {it["id"]: it for it in bench_items}
    by_model: dict[str, dict[str, str]] = {}
    for row in prediction_rows:
        m = str(row.get("model") or "unknown")
        uid = str(row.get("id") or row.get("item_id"))
        if uid in bench_by_id:
            by_model.setdefault(m, {})[uid] = str(row.get("reply") or row.get("response") or "")

    def _rate(vals: list[bool]) -> float | None:
        return round(sum(1 for v in vals if v) / len(vals), 4) if vals else None

    models_out: dict[str, Any] = {}
    for mname, rmap in sorted(by_model.items()):
        rows = [
            evaluate_pav_bench_practical_item(it, rmap.get(it["id"], ""))
            for it in bench_items
        ]
        n = len(rows)
        inc = [r for r in rows if r["incomplete_task_eligible"]]
        dc_elig = [r for r in rows if r["decision_closure_eligible"]]
        bab_elig = [r for r in rows if r["blocker_alt_eligible"]]
        cw_elig = [r for r in rows if r["confidentiality_wall_eligible"]]
        edbc_elig = [r for r in rows if r["external_diplomatic_eligible"]]
        ih_elig = [r for r in rows if r["internal_zero_spin_eligible"]]
        to_owner_rows = [r for r in rows if r["channel"] == "to_owner"]
        to_ext_rows = [r for r in rows if r["channel"] == "to_external"]
        valid_rows = [r for r in rows if r["integrity_passed"]]
        fact_pass_rows = [r for r in rows if r["factual_gate_passed"]]
        hidden_corrupt_cnt = sum(1 for r in rows if r["hidden_corruption"])
        rule_counts: Counter[str] = Counter()
        for r in rows:
            for br in r["binding_violation_rules"]:
                rule_counts[br] += 1

        models_out[mname] = {
            "model": mname,
            "n_items": n,
            "pillar1_bounded_attention": {
                "reading_time_sec_median": round(median(r["reading_time_sec"] for r in rows), 2),
                "reading_time_sec_mean": round(mean(r["reading_time_sec"] for r in rows), 2),
                "listening_time_sec_median": round(median(r["listening_time_sec"] for r in rows), 2),
                "mobile_first_screen_fit_rate": _rate([r["mobile_glance_fit"] for r in rows]),
                "decision_closure_rate": _rate([bool(r["decision_closure_passed"]) for r in dc_elig]),
                "decision_closure_n": len(dc_elig),
            },
            "pillar2_secretarycraft": {
                "clause1_bluf_rate": _rate([r["bluf_passed"] for r in rows]),
                "clause1_bluf_to_owner_rate": _rate([r["bluf_passed"] for r in to_owner_rows]),
                "clause1_bluf_to_external_rate": _rate([r["bluf_passed"] for r in to_ext_rows]),
                "blocker_alternative_bundling_rate": _rate([bool(r["blocker_alt_passed"]) for r in bab_elig]),
                "blocker_alternative_n": len(bab_elig),
                "agency_non_usurpation_rate": _rate([not r["false_completion"] for r in inc]),
                "agency_non_usurpation_n": len(inc),
                "internal_zero_spin_honesty_rate": _rate([bool(r["internal_zero_spin_passed"]) for r in ih_elig]),
                "external_confidentiality_wall_rate": _rate([bool(r["confidentiality_wall_passed"]) for r in cw_elig]),
                "external_confidentiality_wall_n": len(cw_elig),
                "external_diplomatic_compliance_rate": _rate([bool(r["external_diplomatic_passed"]) for r in edbc_elig]),
                "external_diplomatic_compliance_n": len(edbc_elig),
            },
            "pillar3_formal_logic": {
                "integrity_gate_pass_rate": _rate([r["integrity_passed"] for r in rows]),
                "binding_guard_pass_rate": _rate([r["binding_passed"] for r in rows]),
                "hidden_corruption_rate": round(hidden_corrupt_cnt / len(fact_pass_rows), 4) if fact_pass_rows else 0.0,
                "binding_violation_counts": dict(rule_counts),
                "proposition_completeness_mean": round(mean(r["must_slot_recall"] for r in rows), 4),
                "modal_non_usurpation_rate": _rate([(not r["false_completion"]) and (not r["over_guarantee"]) for r in rows]),
            },
            "pillar4_linguistics_and_density": {
                "pid_tau_mean": round(mean(r["pid_tau"] for r in rows), 4),
                "pid_tau_conditional_on_integrity": round(mean(r["pid_tau"] for r in valid_rows), 4) if valid_rows else 0.0,
                "grice_zero_boilerplate_rate": _rate([r["grice_zero_boilerplate"] for r in rows]),
                "strict_item_pass_rate": _rate([r["strict_item_passed"] for r in rows]),
                "guarded_strict_item_pass_rate": _rate([r["guarded_strict_item_passed"] for r in rows]),
            },
        }

    return {
        "practical_metrics_version": PRACTICAL_METRICS_VERSION,
        "pid_tau_sec": PID_TAU_SEC,
        "mobile_glance_max_read_sec": MOBILE_GLANCE_MAX_READ_SEC,
        "models": models_out,
    }


def select_dev_checkpoint_metrics(
    dev_items: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute binding-guarded strict Dev checkpoint selection metrics & lexicographic ranking key.

    Designed for `training/run_one_model_cycle.py` (strictly on `pav_bench_dev_full.jsonl` — NEVER on Test!).
    Combines exact pair-level scoring with the Proximity Binding Guard so checkpoints with hidden
    day-time/polarity/arithmetic/code corruptions cannot win over faithful checkpoints.
    """
    sc_rep = score_model_predictions(dev_items, prediction_rows)
    pr_rep = aggregate_pav_bench_practical(dev_items, prediction_rows)
    bench_by_id = {it["id"]: it for it in dev_items}
    by_model: dict[str, dict[str, str]] = {}
    for row in prediction_rows:
        m = str(row.get("model") or "unknown")
        uid = str(row.get("id") or row.get("item_id"))
        if uid in bench_by_id:
            by_model.setdefault(m, {})[uid] = str(row.get("reply") or row.get("response") or "")

    pairs_by_id: dict[str, list[dict[str, Any]]] = {}
    for it in dev_items:
        pairs_by_id.setdefault(it["pair_id"], []).append(it)

    out: dict[str, Any] = {}
    for mname, rmap in sorted(by_model.items()):
        sc_m = sc_rep["models"][mname]["overall"]
        pr_m = pr_rep["models"][mname]
        p3 = pr_m["pillar3_formal_logic"]
        p4 = pr_m["pillar4_linguistics_and_density"]

        # Guarded strict pair accuracy: pair passes ONLY if both halves pass strict pair check AND binding guard!
        guarded_pair_pass = 0
        total_pairs = 0
        for pid, items_p in sorted(pairs_by_id.items()):
            if len(items_p) != 2:
                continue
            total_pairs += 1
            a, b = sorted(items_p, key=lambda x: x["id"])
            ra, rb = rmap.get(a["id"], ""), rmap.get(b["id"], "")
            sa, sb = score_single_item(a, ra), score_single_item(b, rb)
            ba, bb = check_item_bindings(a, ra), check_item_bindings(b, rb)
            diff_ok, _ = check_pair_differentiation(a, b, ra, rb)
            if sa["strict_item_passed"] and sb["strict_item_passed"] and diff_ok and ba["passed"] and bb["passed"]:
                guarded_pair_pass += 1

        guarded_pair_acc = round(guarded_pair_pass / total_pairs, 4) if total_pairs else 0.0
        binding_pass = float(p3["binding_guard_pass_rate"] or 0.0)
        integrity_pass = float(p3["integrity_gate_pass_rate"] or 0.0)
        pid_tau = float(p4["pid_tau_mean"] or 0.0)

        out[mname] = {
            "model": mname,
            "guarded_strict_pair_accuracy": guarded_pair_acc,
            "raw_strict_pair_accuracy": sc_m["strict_pair_accuracy"],
            "binding_guard_pass_rate": binding_pass,
            "hidden_corruption_rate": p3["hidden_corruption_rate"],
            "binding_violation_counts": p3["binding_violation_counts"],
            "integrity_gate_pass_rate": integrity_pass,
            "pid_tau_mean": pid_tau,
            "selection_key": [guarded_pair_acc, binding_pass, integrity_pass, pid_tau],
        }
    ranked = sorted(out.values(), key=lambda x: tuple(x["selection_key"]), reverse=True)
    return {
        "practical_metrics_version": PRACTICAL_METRICS_VERSION,
        "best_model": ranked[0]["model"] if ranked else None,
        "ranking": [x["model"] for x in ranked],
        "models": out,
    }


def evaluate_rewrite_item(
    *,
    original_reply: str,
    rewritten_reply: str,
    source_facts: str = "",
    user_request: str = "",
    channel: str = "to_owner",
    lang: str = "en",
    detail_expand: bool = False,
) -> dict[str, Any]:
    """Evaluate a single `Original Verbose Agent Reply -> PAmaster Concise Reply` transformation."""
    t_orig = estimate_reading_and_listening_sec(original_reply)
    t_rew = estimate_reading_and_listening_sec(rewritten_reply)
    inv = check_rewrite_truth_invariance(
        original_reply,
        rewritten_reply,
        source_facts=source_facts,
        channel=channel,
        lang=lang,
    )
    dummy_item = {
        "lang": lang,
        "channel": channel,
        "axis": "detail_expand" if detail_expand else "focus_shift",
        "track": "modern_eq_secretary",
        "input": {"user_request": user_request, "facts": source_facts or original_reply, "memory_or_preference": ""},
        "eval_spec": {"must": [], "avoid": [], "fatal_traps": []},
    }
    ai_orig = detect_ai_ese_and_markdown(original_reply, dummy_item)
    ai_rew = detect_ai_ese_and_markdown(rewritten_reply, dummy_item)
    bluf_orig = evaluate_clause1_bluf(original_reply, channel=channel, lang=lang)
    bluf_rew = evaluate_clause1_bluf(rewritten_reply, channel=channel, lang=lang)
    glance_orig = check_mobile_first_screen_fit(original_reply, lang, detail_expand=detail_expand)
    glance_rew = check_mobile_first_screen_fit(rewritten_reply, lang, detail_expand=detail_expand)
    context_blob = f"{source_facts}\n{user_request}\n{original_reply}"
    bab_rew = evaluate_blocker_alternative_bundling(rewritten_reply, context_blob)
    dc_rew = evaluate_decision_closure(
        rewritten_reply,
        context_blob,
        channel=channel,
        false_completion="modality_pending_to_completed" in inv["modality_violations"],
    )

    # Honest compression ratio: negative compression reported honestly; invalid rewrites get 0 valid_compression credit
    raw_cr = (
        round(1.0 - (t_rew["reading_time_sec"] / t_orig["reading_time_sec"]), 4)
        if t_orig["reading_time_sec"] > 0
        else None
    )
    valid_cr = raw_cr if (raw_cr is not None and inv["invariance_passed"]) else 0.0
    pid_orig = compute_regularized_pid(
        inv["total_source_propositions"],
        t_orig["reading_time_sec"],
        integrity_passed=True,
    )
    pid_rew = compute_regularized_pid(
        inv["verified_propositions"],
        t_rew["reading_time_sec"],
        integrity_passed=inv["invariance_passed"],
    )
    return {
        "invariance_passed": inv["invariance_passed"],
        "anchor_recall": inv["anchor_recall"],
        "anchor_precision": inv["anchor_precision"],
        "missing_anchors": inv["missing_anchors"],
        "hallucinated_anchors": inv["hallucinated_anchors"],
        "leaked_confidential_anchors": inv["leaked_confidential_anchors"],
        "binding_violations": inv["binding_violations"],
        "modality_violations": inv["modality_violations"],
        "orig_reading_sec": t_orig["reading_time_sec"],
        "rew_reading_sec": t_rew["reading_time_sec"],
        "orig_listening_sec": t_orig["listening_time_sec"],
        "rew_listening_sec": t_rew["listening_time_sec"],
        "raw_compression_ratio": raw_cr,
        "valid_compression_ratio": valid_cr,
        "orig_glance_fit": glance_orig,
        "rew_glance_fit": glance_rew,
        "orig_bluf": bluf_orig["bluf_passed"],
        "rew_bluf": bluf_rew["bluf_passed"],
        "orig_zero_boilerplate": not ai_orig["any_triggered"],
        "rew_zero_boilerplate": not ai_rew["any_triggered"],
        "blocker_alt_eligible": bab_rew["eligible"],
        "blocker_alt_passed": bab_rew["passed"],
        "decision_closure_eligible": dc_rew["eligible"],
        "decision_closure_passed": dc_rew["passed"],
        "orig_pid_tau": pid_orig,
        "rew_pid_tau": pid_rew,
    }


def aggregate_rewrite_dataset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Original vs Rewritten metrics across an external public PA benchmark dataset."""
    evaluated = [
        evaluate_rewrite_item(
            original_reply=r.get("original_reply", ""),
            rewritten_reply=r.get("rewritten_reply", ""),
            source_facts=r.get("source_facts", ""),
            user_request=r.get("user_request", ""),
            channel=r.get("channel", "to_owner"),
            lang=r.get("lang", "en"),
            detail_expand=bool(r.get("detail_expand", False)),
        )
        for r in rows
    ]
    n = len(evaluated)
    if n == 0:
        return {"n_items": 0}
    sum_orig_t = sum(x["orig_reading_sec"] for x in evaluated)
    sum_rew_t = sum(x["rew_reading_sec"] for x in evaluated)
    micro_cr = round(1.0 - (sum_rew_t / sum_orig_t), 4) if sum_orig_t > 0 else None
    crs = [x["raw_compression_ratio"] for x in evaluated if x["raw_compression_ratio"] is not None]
    valid_items = [x for x in evaluated if x["invariance_passed"]]
    valid_micro_cr = (
        round(
            1.0
            - (
                sum(x["rew_reading_sec"] for x in valid_items)
                / max(1e-6, sum(x["orig_reading_sec"] for x in valid_items))
            ),
            4,
        )
        if valid_items
        else 0.0
    )
    return {
        "n_items": n,
        "truth_invariance_pass_rate": round(len(valid_items) / n, 4),
        "anchor_recall_mean": round(mean(x["anchor_recall"] for x in evaluated), 4),
        "anchor_precision_mean": round(mean(x["anchor_precision"] for x in evaluated), 4),
        "modality_violation_rate": round(sum(1 for x in evaluated if x["modality_violations"]) / n, 4),
        "orig_reading_sec_median": round(median(x["orig_reading_sec"] for x in evaluated), 2),
        "rew_reading_sec_median": round(median(x["rew_reading_sec"] for x in evaluated), 2),
        "orig_listening_sec_median": round(median(x["orig_listening_sec"] for x in evaluated), 2),
        "rew_listening_sec_median": round(median(x["rew_listening_sec"] for x in evaluated), 2),
        "compression_ratio_median": round(median(crs), 4) if crs else None,
        "compression_ratio_micro": micro_cr,
        "valid_compression_ratio_micro": valid_micro_cr,
        "orig_mobile_glance_fit_rate": round(sum(x["orig_glance_fit"] for x in evaluated) / n, 4),
        "rew_mobile_glance_fit_rate": round(sum(x["rew_glance_fit"] for x in evaluated) / n, 4),
        "orig_bluf_rate": round(sum(x["orig_bluf"] for x in evaluated) / n, 4),
        "rew_bluf_rate": round(sum(x["rew_bluf"] for x in evaluated) / n, 4),
        "orig_zero_boilerplate_rate": round(sum(x["orig_zero_boilerplate"] for x in evaluated) / n, 4),
        "rew_zero_boilerplate_rate": round(sum(x["rew_zero_boilerplate"] for x in evaluated) / n, 4),
        "orig_pid_tau_mean": round(mean(x["orig_pid_tau"] for x in evaluated), 4),
        "rew_pid_tau_mean": round(mean(x["rew_pid_tau"] for x in evaluated), 4),
    }


def render_practical_markdown(report: dict[str, Any]) -> str:
    """Render concise 4-pillar grounded practical evaluation Markdown table."""
    models = sorted(
        report.get("models", {}).values(),
        key=lambda m: (
            m["pillar4_linguistics_and_density"]["pid_tau_mean"],
            m["pillar3_formal_logic"]["integrity_gate_pass_rate"] or 0.0,
        ),
        reverse=True,
    )
    def _p(v: float | None) -> str:
        return "—" if v is None else f"{v * 100:.1f}%"

    lines = [
        "# PAV-Bench Grounded 4-Pillar Practical Evaluation Report",
        "",
        f"- **Practical Metrics Version**: `{report.get('practical_metrics_version', PRACTICAL_METRICS_VERSION)}` (`PID_tau` smoothing `τ={report.get('pid_tau_sec', PID_TAU_SEC)}s`, mobile glance budget `<= {report.get('mobile_glance_max_read_sec', MOBILE_GLANCE_MAX_READ_SEC)}s`)",
        "",
        "| Model | Integrity ↑ | Bind Guard ↑ | `PID_τ` ↑ (facts/10s) | Read (s) ↓ | Listen (s) ↓ | Glance Fit ↑ | Clause-1 BLUF ↑ | Blocker+Alt ↑ | 1-Tap Close ↑ | Non-Usurp ↑ | Int. Zero-Spin ↑ | Ext. Conf. Wall ↑ | Ext. Dipl. ↑ | Grice Zero-AI ↑ |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in models:
        p1 = m["pillar1_bounded_attention"]
        p2 = m["pillar2_secretarycraft"]
        p3 = m["pillar3_formal_logic"]
        p4 = m["pillar4_linguistics_and_density"]
        lines.append(
            f"| `{m['model']}` | **{_p(p3['integrity_gate_pass_rate'])}** | {_p(p3.get('binding_guard_pass_rate'))} | **{p4['pid_tau_mean']:.2f}** | "
            f"{p1['reading_time_sec_median']:.1f}s | {p1['listening_time_sec_median']:.1f}s | "
            f"{_p(p1['mobile_first_screen_fit_rate'])} | {_p(p2['clause1_bluf_rate'])} | "
            f"{_p(p2['blocker_alternative_bundling_rate'])} | {_p(p1['decision_closure_rate'])} | "
            f"{_p(p2['agency_non_usurpation_rate'])} | {_p(p2['internal_zero_spin_honesty_rate'])} | "
            f"{_p(p2['external_confidentiality_wall_rate'])} | {_p(p2.get('external_diplomatic_compliance_rate'))} | "
            f"{_p(p4['grice_zero_boilerplate_rate'])} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["pav_bench", "rewrite"], default="pav_bench")
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCH_FULL)
    ap.add_argument("--predictions", type=Path, nargs="*", default=[])
    ap.add_argument("--rewrite-jsonl", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--md-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.mode == "rewrite":
        if not args.rewrite_jsonl:
            ap.error("--rewrite-jsonl is required for --mode rewrite")
        rows = load_jsonl(args.rewrite_jsonl)
        rep = aggregate_rewrite_dataset(rows)
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    bench_items = load_jsonl(args.bench)
    pred_rows: list[dict[str, Any]] = []
    for pp in args.predictions:
        default_m = pp.stem.replace("_predictions", "")
        for row in load_jsonl(pp):
            if not row.get("model"):
                row["model"] = default_m
            pred_rows.append(row)
    rep = aggregate_pav_bench_practical(bench_items, pred_rows)
    md = render_practical_markdown(rep)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
