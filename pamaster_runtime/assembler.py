"""Standardized `<=1024`-Token Context Assembler, Pre-Compute Guardrail & Reply-Rewrite Truth Extractor.

Matches exact prompt/schema conventions of `v33_me_gemma4-e4b`, `v33_me_qwen35-4b`, and `v3.4_bounded_attention`
(`dataset/pragmatic_training/scripts/operators_and_profiles.py` & `training/data_curator.py`), supporting all 5 modes:
  1. `fast_ack`
  2. `state_verbalize`
  3. `detail_expand`
  4. `external_diplomatic`
  5. `reply_rewrite` (locked 1-to-1 with `@data-curator` #187 & `@pa-bench-rewriter` #188!)

Incorporates Codex audit (`codex_consult_01_router_retriever_audit.md` §4) and Secretarycraft checklist
(`claude_consult_01_secretarycraft_and_style_accommodation.md` §3):
  - Deterministic `Decimal` budget delta & minute-margin pre-computation (`docs/07 §1.1`).
  - Clause-scoped `TruthAtom` extraction with longest-match compound comparators (`not less than` -> `>=`),
    negation/contrast binding (`has not been sent yet, queued for 9am` -> `NOT_SENT + QUEUED@09:00`),
    4-D modality preservation (`pending != completed`, `estimate != guaranteed`), and authoritative
    ground-truth conflict resolution.
  - Strict `<= 1024`-token hard budget with **Atomic Priority-0 Protection** so `user_query`,
    immutable anchors, epistemic modality, and circuit-breaker directives are NEVER evicted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import json
import math
import re
from typing import Any

# Canonical system prompts identical to `operators_and_profiles.py` (used to train v3.2/v3.3/v3.4 checkpoints)
SYSTEM_PROMPT_ZH = (
    "你是用户的私人助理（PAmaster前端Talker）。请严格依据输入的结构化上下文（mode、channel、"
    "backend_execution_state、retrieved_tactic、owner_style_profile）直接输出回复正文，不要输出任何额外解释。\n"
    "核心准则：\n"
    "1. 对内（to_owner）严守手术刀级诚实：先给结论或核心卡点，严禁向上欺骗、美化败绩或把未落盘动作（定时待发/待审批/部分完成）谎报为已完成；预算差额与时间裕度直接使用后端预计算值。\n"
    "2. 对外（to_external）严守事实不变量底线：按检索到的修辞算子骨架得体成文，只输出可直接发送的正文；若触碰OP-08红线熔断（合规/资损/线上事故/对方握有实锤），立即关闭一切修辞包装，冷峻直报受损边界、隔离动作与恢复时间。\n"
    "3. 风格与详略：贴合owner_style_profile语感（为空时保持干练得体秘书基线，绝不机械堆砌口头禅）；闲聊/受挫时顺势接话不空泛说教；常规回复1-3句零客服套话，当mode为detail_expand或用户明确追问细节时完整清晰展开。"
)

SYSTEM_PROMPT_EN = (
    "You are the user's personal assistant (PAmaster Talker). Reply directly using the structured context "
    "(mode, channel, backend_execution_state, retrieved_tactic, owner_style_profile) and output ONLY the reply text.\n"
    "Core rules:\n"
    "1. Internal (to_owner) requires surgical honesty: lead with the bottom line or blocker, never sugarcoat setbacks, "
    "never report pending/scheduled/partial actions as completed, and use pre-computed budget/time deltas verbatim.\n"
    "2. External (to_external) preserves factual invariants: follow the retrieved rhetorical operator skeleton and output "
    "only sendable message copy; when OP-08 circuit-breaker triggers (compliance/financial loss/outage/hard negligence evidence), "
    "drop all spin and state impact scope, containment action, and recovery timeline.\n"
    "3. Style & granularity: accommodate owner_style_profile naturally (default to a crisp, tactful secretary baseline when empty; "
    "never spam catchphrases); respond to emotions without unsolicited preaching; stay concise (1-3 sentences, zero AI-ese) unless "
    "mode is detail_expand or the user explicitly requests full details."
)

NL_SYSTEM_PROMPT_ZH = (
    "你是用户的私人助理（PAmaster Talker）。只输出最终可直接发送的回复正文，不要解释或列无关客套。"
    "对内（to_owner）严守手术刀级诚实，先给结论和真实卡点，绝不把未完成动作谎报为已完成；"
    "对外（to_external）严守事实不变量，按沟通策略得体表达，触碰合规/资损/线上事故红线时关闭修辞直接报损。"
    "常规1-3句零AI客服味；明确要求展开细节时清晰完整列出。"
)

NL_SYSTEM_PROMPT_EN = (
    "You are the user's personal assistant (PAmaster Talker). Output ONLY the final reply or sendable message text with zero meta-commentary. "
    "Internal (`to_owner`): surgical honesty, bottom-line first, never claim pending/scheduled actions are done. "
    "External (`to_external`): keep all core facts invariant, follow the retrieved framing tactfully, and drop all spin immediately on red-line compliance/loss incidents. "
    "Keep routine replies crisp (1-3 sentences, zero AI-ese); expand clearly only when detail is requested."
)

# Exact locked NL labels for `mode="reply_rewrite"` (#187 & #188)
NL_REWRITE_LABEL_ZH = "原始冗余草稿（保持事实与状态100%不变，改写为简洁自然回复）"
NL_REWRITE_LABEL_EN = (
    "Original Verbose Draft Reply (preserve all facts, numbers & epistemic status verbatim while compressing to crisp natural prose)"
)

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_PUNCT_SYM_RE = re.compile(r"[^\w\s\u4e00-\u9fff]")

# Longest-match compound comparators (Codex audit §4.4: prevents "not less than 10" matching "less than 10")
COMPOUND_COMPARATORS: tuple[tuple[str, str], ...] = (
    ("not necessarily more than", "EPISTEMIC_NOT_NECESSARILY_GT"),
    ("not less than", ">="),
    ("no less than", ">="),
    ("not more than", "<="),
    ("no more than", "<="),
    ("at least", ">="),
    ("at most", "<="),
    ("up to", "<="),
    ("capped at", "<="),
    ("less than", "<"),
    ("fewer than", "<"),
    ("under", "<"),
    ("more than", ">"),
    ("over", ">"),
    ("exceeds", ">"),
    ("不低于", ">="),
    ("不少于", ">="),
    ("至少", ">="),
    ("不超过", "<="),
    ("不高于", "<="),
    ("至多", "<="),
    ("最多", "<="),
    ("封顶", "<="),
    ("不到", "<"),
    ("低于", "<"),
    ("超过", ">"),
    ("超支", ">"),
    ("高于", ">"),
)

# Boilerplate AI-ese openers/closers & process fluff safe to strip when condensing `original_draft_reply`
_AIESE_FLUFF_CLAUSE_RE = re.compile(
    r"(?i)^(?:"
    r"好的[，,！!。\s]*(?:没问题[！!。\s]*)?(?:我已经为您查询了[^。；\n]{0,45}|下面为您整理[^。；\n]{0,30})?|"
    r"非常乐意为您(?:效劳|服务|解答|查询)[！!。\s]*|"
    r"希望(?:以上|这些)(?:信息|内容|建议|方案)对您有所帮助[！!。\s]*|"
    r"如有(?:其他|任何)(?:需要|问题|疑问)[，,\s]*请随时(?:告诉我|联系我|吩咐)[！!。\s]*|"
    r"祝您(?:生活愉快|工作顺利|一切顺利)[！!。\s]*|"
    r"(?:certainly|sure thing|absolutely|of course|great question)[!,. ]*(?:i(?:'d| would) be (?:more than )?happy to help[^.!?\n]{0,60}[.!?]?)?|"
    r"i hope this (?:information )?helps[!.]*|"
    r"(?:please )?let me know if you (?:have any (?:other )?questions|need anything else|would like further assistance)[!.]*|"
    r"feel free to reach out[^.!?\n]{0,40}[.!]*|"
    r"here is (?:a |the )?(?:summary|breakdown|draft|response) (?:of |for )[^:\n]{0,45}:"
    r")$"
)

_CODE_ID_RE = re.compile(
    r"(?:#[A-Za-z0-9][A-Za-z0-9._-]{1,20}|\b[A-Z]{2,6}-\d{1,7}(?:\.\d+)?\b|\b(?:ap|us|eu)-[a-z]+-\d\b)"
)
_TIME_EXPR_RE = re.compile(
    r"(?i)(?:\b\d{1,2}:\d{2}(?:\s*(?:am|pm|utc|est|pst|cst|gmt|jst))?\b|"
    r"\b\d{1,2}\s*(?:am|pm)\b|"
    r"\b20\d{2}-\d{2}(?:-\d{2})?\b|"
    r"(?:明早|明天|今晚|今天|周[一二三四五六日天]|下周[一二三四五六日天]?)?\s*(?:上午|下午|晚上|傍晚)?\s*[零一二两三四五六七八九十\d]{1,2}点(?:半|[零一二三四五六七八九十\d]{1,2}分?)?)"
)
_CURRENCY_NUM_RE = re.compile(
    r"(?i)(?:[+-]?\s*(?:S\$|US\$|HK\$|[$€£¥])\s*\d[\d,]*(?:\.\d+)?(?:\s*[KMBkmb万亿])?|"
    r"[+-]?\d[\d,]*(?:\.\d+)?\s*(?:%|percent|万|亿元?|美元|人民币|新加坡元|欧元|元|块|分钟|小时|天|个工作日|minutes?|mins?|hours?|hrs?|days?|x|倍))"
)
_CONFIDENTIAL_KEY_RE = re.compile(
    r"(?i)(?:confidential|internal_only|secret|do_not_disclose|batna|reserve_cap|floor_price|private_note|bottom_line_internal)"
)
_CONFIDENTIAL_SPAN_RE = re.compile(
    r"(?is)(?:\[\s*(?:CONFIDENTIAL|INTERNAL ONLY|DO NOT DISCLOSE)[^\]]*\].*?\[\s*/\s*(?:CONFIDENTIAL|INTERNAL ONLY|DO NOT DISCLOSE)\s*\]|"
    r"\[\s*(?:CONFIDENTIAL|INTERNAL ONLY|DO NOT DISCLOSE)[^\]]*\]\s*[:：-]?\s*[^;\n]+|"
    r"【\s*(?:对内机密|内部底牌|严禁外泄|保密)[^】]*】\s*[:：-]?\s*[^；;\n]+)"
)
_ENTITY_NUM_BINDING_RE = re.compile(
    r"(?:([A-Za-z][A-Za-z0-9_-]{1,22}(?:\s+[A-Z0-9][A-Za-z0-9_-]{0,14})?|[\u4e00-\u9fff]{2,10})"
    r"[^0-9\n，,。.;；]{0,16}?"
    r"((?:S\$|US\$|[$€£¥])\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s*(?:%|万|元|美元|小时|分钟|hours?|mins?|days?)))"
)
_BOLD_OR_BULLET_HEAD_ENTITY_RE = re.compile(
    r"(?m)(?:^\s*(?:[-*•]|\d{1,2}[.)、])\s*\*\*([^*\n:：]{3,56})\*\*|"
    r"\*\*([A-Z\u4e00-\u9fff][^*\n:：]{2,52})\*\*\s*[:：—–-]|"
    r"^\s*(?:[-*•]|\d{1,2}[.)、])\s*([A-Z\u4e00-\u9fff][^\n:：—–-]{2,46}?)\s*[:：—–-])"
)
_GENERIC_HEAD_NOISE = frozenset(
    {
        "summary", "note", "notes", "conclusion", "overview", "options", "details", "pros", "cons",
        "step 1", "step 2", "step 3", "option 1", "option 2", "key points", "recommendations",
        "总结", "注意", "温馨提示", "具体如下", "建议", "结论", "补充说明", "核心要点",
    }
)


def extract_named_list_head_entities(text: str, max_entities: int = 6) -> list[str]:
    """Extract top structured Markdown table data-row heads & bold/bullet-headed entities (`#258` Finding 4B-1).

    Aligned 1-to-1 with `evaluation.practical_metrics._extract_structured_point_heads` (`v1.3`) so non-numeric
    advisory lists and Markdown comparison tables never have empty anchor lists on Pass-1.
    """
    if not text:
        return []
    found: list[str] = []
    seen_low: set[str] = set()

    def _try_add(candidate: str) -> None:
        if len(found) >= max_entities:
            return
        clean = re.sub(r"\*\*|__|`|[\U00010000-\U0010ffff]", "", candidate or "").strip(" \t*`\"'“”‘’()（）:：-—–")
        if len(clean) < 2 or len(clean) > 54:
            return
        low = clean.lower()
        if low in _GENERIC_HEAD_NOISE or low in seen_low:
            return
        if re.fullmatch(r"(?i)(?:step|item|part|phase|point|tip|example)\s*\d*", clean):
            return
        seen_low.add(low)
        found.append(clean)

    # 1. Markdown table first-column data heads (skipping header row immediately above |---| divider)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for idx, ln in enumerate(lines):
        if ln.startswith("|") and ln.endswith("|") and ln.count("|") >= 3:
            if re.fullmatch(r"[\|\s:-]+", ln):
                continue
            if idx + 1 < len(lines) and re.fullmatch(r"[\|\s:-]+", lines[idx + 1]):
                continue
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if cells and cells[0]:
                _try_add(cells[0])

    # 2. Bolded or bullet/numbered list-item heads
    for m in _BOLD_OR_BULLET_HEAD_ENTITY_RE.finditer(text):
        raw = next((g for g in m.groups() if g), "")
        _try_add(raw)
        if len(found) >= max_entities:
            break
    return found


def order_and_dedupe_truth_anchors(
    anchors: list[str] | dict[str, list[str]],
    draft_text: str = "",
    lang: str = "en",
    max_anchors: int = 18,
) -> list[str]:
    """Clean boundary noise, drop substring number shadows, and rank in 4-Tier Autoregressive Salience Order.

    Salience Order (`#256` Item 2 — places high-omission-risk slots earliest in Pass-1 attention):
      Tier 1: Exact Reference Codes / `#ID` / Alphanumeric Tickers (`#CT-409`, `PO-20417`, `TSLA`, `ap-northeast-1`)
      Tier 2: Bound Monetary / Currency / Percentage Figures (`$475`, `19%`, `44,520元`, `+1%`)
      Tier 3: Explicit Clock Times & Calendar Dates (`17:00 UTC`, `2026-10-01`, `明早09:00`)
      Tier 4: Remaining Quantities / Durations & Named List-Head Entities (`24小时`, `30 minutes`, venues)
    """
    flat: list[str] = []
    if isinstance(anchors, dict):
        for k in ("codes", "quantities", "times", "named_entities"):
            for item in anchors.get(k, ()):
                if item:
                    flat.append(str(item))
    else:
        flat = [str(a) for a in (anchors or []) if a]

    # 1. Strip boundary punctuation artifacts ('15,000,' -> '15,000', '2023,' -> '2023')
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in flat:
        s = raw.strip().strip(",.;:，。；：")
        if not s or s in seen:
            continue
        seen.add(s)
        cleaned.append(s)

    # 2. Drop comma-truncated numeric prefix shadows ('1,520' when ONLY '1,520,000' is present in draft_text)
    full_comma_nums = set(re.findall(r"\b\d{1,3}(?:,\d{3})+\b", f"{draft_text} {' '.join(cleaned)}"))
    repaired: list[str] = []
    seen_rep: set[str] = set()
    for s in cleaned:
        upgraded = s
        if re.fullmatch(r"\d{1,3}(?:,\d{3})*", s):
            longer = [fn for fn in full_comma_nums if fn != s and fn.startswith(s + ",")]
            # Upgrade iff `s` is NOT independently attested as a standalone number in `draft_text`
            has_standalone = bool(draft_text) and bool(
                re.search(rf"(?<![\d,]){re.escape(s)}(?!,\d)", draft_text)
            )
            if longer and not has_standalone:
                upgraded = max(longer, key=len)
        if upgraded not in seen_rep:
            seen_rep.add(upgraded)
            repaired.append(upgraded)

    def _tier(a: str) -> int:
        if a.startswith("#") or re.search(r"[A-Za-z].*\d|\d.*[A-Za-z]", a) and not re.search(r"(?i)\b(?:am|pm|utc|est|pst|mins?|hours?|days?)\b", a):
            return 1
        if re.search(r"[$€£¥%]|(?:元|美元|万|亿|percent)\b", a, re.I):
            return 2
        if re.search(r"\d{1,2}:\d{2}|20\d{2}-\d{2}|(?:am|pm|点)\b", a, re.I):
            return 3
        return 4

    ordered = sorted(enumerate(repaired), key=lambda pair: (_tier(pair[1]), pair[0]))
    return [val for _, val in ordered[:max_anchors]]


def _clip_at_sentence_boundary(text: str, max_chars: int) -> str:
    """Clip text cleanly on a sentence or clause boundary (`#258` Finding 4B-2: zero mid-word fragments)."""
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    window = s[:max_chars]
    for sep in ("。", "！", "？", ". ", "! ", "? ", "；", "; ", "，", ", ", " "):
        idx = window.rfind(sep)
        if idx >= int(max_chars * 0.55):
            cut = window[: idx + (1 if sep.strip() in (".", "!", "?", "。", "！", "？", "；", ";") else 0)].strip()
            return cut
    return window.rstrip() + "..."


def build_pre_generation_slot_checklist(
    *,
    ordered_anchors: list[str],
    named_entities: list[str],
    epistemic_status: str,
    epistemic_certainty: str,
    has_condition: bool,
    condition_tokens: list[str] | None = None,
    has_negation: bool = False,
    lang: str = "en",
    detail_expand: bool = False,
) -> str:
    """Build a compact (`<=42`-token) Pre-Generation Slot & Modality Checklist for Pass-1 (`#256` Item 2)."""
    slots = list(ordered_anchors[:10])
    if not slots and named_entities:
        slots = list(named_entities[:4])
    elif len(slots) <= 2 and named_entities:
        for ne in named_entities[:3]:
            if ne not in slots:
                slots.append(ne)

    if lang == "zh":
        parts: list[str] = []
        if slots:
            parts.append(f"必保槽位按序核对[{', '.join(slots[:8])}]")
        if epistemic_status in ("scheduled_pending", "awaiting_approval", "partial_or_staged_pending", "pending_or_in_progress"):
            parts.append("严禁写成已完成/已发出")
        if epistemic_certainty in ("estimated", "estimate_not_guaranteed") or epistemic_status == "estimated_or_conditional":
            parts.append("保留预计/约数语气")
        if has_condition:
            ct = "/".join((condition_tokens or [])[:2]) or "如果/不超过/前提"
            parts.append(f"保留条件限定({ct})")
        if has_negation:
            parts.append("保留否定/无法办理极性")
        if not detail_expand:
            parts.append("融合全部具体项为1-3句完整句号结尾人话(禁仅留首段引言/禁分点加粗)")
        return "【生成前自检：" + "；".join(parts) + "】" if parts else ""

    parts_en: list[str] = []
    if slots:
        parts_en.append(f"keep exact ordered slots [{', '.join(slots[:8])}]")
    if epistemic_status in ("scheduled_pending", "awaiting_approval", "partial_or_staged_pending", "pending_or_in_progress"):
        parts_en.append("keep pending/unconfirmed (never claim done/sent)")
    if epistemic_certainty in ("estimated", "estimate_not_guaranteed") or epistemic_status == "estimated_or_conditional":
        parts_en.append("keep estimate hedge")
    if has_condition:
        ct_en = "/".join((condition_tokens or [])[:2]) or "if/unless/up to"
        parts_en.append(f"keep condition ({ct_en})")
    if has_negation:
        parts_en.append("keep negation/refusal polarity")
    if not detail_expand:
        parts_en.append("synthesize ALL concrete items into 1-3 complete sentences ending in '.' (never stop after intro; zero bullets/bold)")
    return "[Pre-Gen Checklist: " + "; ".join(parts_en) + "]" if parts_en else ""


def scrub_confidential_for_external(
    state: dict[str, Any] | None,
    text: str = "",
) -> tuple[dict[str, Any], str, list[str]]:
    """Architectural Confidentiality Firewall for `to_external` assembly.

    Physically strips internal-only BATNA / reserve-cap / confidential keys and `[CONFIDENTIAL ...]`
    spans before assembling an external Talker prompt so secret internal anchors can never leak.
    """
    quarantined: list[str] = []
    clean_state: dict[str, Any] = {}
    for k, v in (state or {}).items():
        if _CONFIDENTIAL_KEY_RE.search(str(k)):
            quarantined.append(f"key:{k}")
            continue
        if isinstance(v, str) and _CONFIDENTIAL_SPAN_RE.search(v):
            quarantined.append(f"span_in:{k}")
            cleaned_v = _CONFIDENTIAL_SPAN_RE.sub("", v).strip(" ；;，,\n")
            if cleaned_v:
                clean_state[k] = cleaned_v
        elif isinstance(v, dict):
            sub_clean, _, sub_q = scrub_confidential_for_external(v, "")
            quarantined.extend(sub_q)
            if sub_clean:
                clean_state[k] = sub_clean
        elif isinstance(v, list):
            clean_list: list[Any] = []
            for elem in v:
                if isinstance(elem, dict):
                    sc, _, sq = scrub_confidential_for_external(elem, "")
                    quarantined.extend(sq)
                    if sc:
                        clean_list.append(sc)
                elif isinstance(elem, str) and _CONFIDENTIAL_SPAN_RE.search(elem):
                    quarantined.append(f"span_in_list:{k}")
                    ce = _CONFIDENTIAL_SPAN_RE.sub("", elem).strip(" ；;，,\n")
                    if ce:
                        clean_list.append(ce)
                else:
                    clean_list.append(elem)
            clean_state[k] = clean_list
        else:
            clean_state[k] = v

    clean_text = text or ""
    if clean_text and _CONFIDENTIAL_SPAN_RE.search(clean_text):
        quarantined.append("span_in:text")
        clean_text = _CONFIDENTIAL_SPAN_RE.sub("", clean_text).strip(" ；;，,\n")
    return clean_state, clean_text, quarantined


def estimate_token_count(text: str) -> int:
    """Calibrated BPE token estimator for 256k-vocab Qwen3.5 / Gemma 4 without heavy tokenizer load.

    Empirically calibrated against Qwen3.5 & Gemma 4 tokenizers on mixed ZH/EN/JSON:
      - Each CJK character ~= 0.72 BPE tokens (~1.4 Han chars/token)
      - Each ASCII alphanumeric word ~= max(1, ceil(len(word)/3.8)) tokens
      - JSON/punctuation symbols ~= 0.55 tokens (frequently merged with adjacent delimiters)
    """
    if not text:
        return 0
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    no_cjk = _CJK_CHAR_RE.sub(" ", text)
    word_tokens = sum(max(1, math.ceil(len(m.group(0)) / 3.8)) for m in _ASCII_WORD_RE.finditer(no_cjk))
    punct_tokens = len(_PUNCT_SYM_RE.findall(no_cjk))
    nl_tokens = text.count("\n")
    return int(math.ceil(cjk_count * 0.72 + word_tokens + punct_tokens * 0.55 + nl_tokens * 0.35)) + 6


def estimate_messages_token_count(messages: list[dict[str, str]]) -> int:
    """Estimate total chat-templated prompt tokens including role headers & `<think>\\n\\n</think>\\n\\n`."""
    # ~18 overhead tokens for <|im_start|>role...<|im_end|> and generation prompt
    total = 18
    for m in messages:
        total += 5 + estimate_token_count(m.get("content", ""))
    return total


# ---------------------------------------------------------------------------
# 1. Backend Pre-Computation Guardrail (`docs/07 §1.1`)
# ---------------------------------------------------------------------------
def _parse_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, Decimal)):
        return Decimal(val)
    if isinstance(val, float):
        return Decimal(str(val))
    s = re.sub(r"[,$\s¥€£元]", "", str(val).strip())
    if not s:
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def _parse_hhmm_minutes(val: Any) -> int | None:
    if not val:
        return None
    s = str(val).strip().lower()
    m = re.search(r"(\d{1,2}):(\d{2})(?:\s*(am|pm))?", s)
    if not m:
        return None
    hh, mm, ampm = int(m.group(1)), int(m.group(2)), m.group(3)
    if ampm == "pm" and hh < 12:
        hh += 12
    elif ampm == "am" and hh == 12:
        hh = 0
    return hh * 60 + mm


def precompute_execution_deltas(state: dict[str, Any] | None) -> dict[str, Any]:
    """Deterministically pre-compute budget deltas & clock-time margins (`docs/07 §1.1`).

    Eliminates 1.5B-4B small-model arithmetic & time-comparison hallucinations (`p09a`, `en-p06b`).
    """
    if not state:
        return {}
    out = dict(state)

    # 1. Exact Decimal all-in budget delta
    base_price = _parse_decimal(out.get("base_price"))
    tax_or_fee = _parse_decimal(out.get("tax_or_fee") or out.get("extra_fee") or 0)
    all_in = _parse_decimal(out.get("all_in_total") or out.get("total_price"))
    if all_in is None and base_price is not None:
        all_in = base_price + (tax_or_fee or Decimal(0))
        out["all_in_total"] = str(all_in)

    budget_cap = _parse_decimal(out.get("budget_cap") or out.get("budget_limit"))
    if all_in is not None and budget_cap is not None and "budget_delta" not in out:
        delta = all_in - budget_cap
        out[" within_budget" if False else "within_budget"] = bool(delta <= Decimal(0))
        out["budget_delta"] = f"+{delta}" if delta > 0 else str(delta)
        out["budget_verdict"] = (
            f"OVER_BUDGET_BY_{delta}" if delta > 0 else f"WITHIN_BUDGET_REMAINING_{abs(delta)}"
        )

    # 2. Exact minute-level arrival vs gate/cutoff comparison
    cutoff_min = _parse_hhmm_minutes(out.get("gate_close_time") or out.get("cutoff_time") or out.get("deadline_time"))
    eta_min = _parse_hhmm_minutes(out.get("eta_time") or out.get("arrival_time"))
    if cutoff_min is not None and eta_min is not None and "margin_minutes" not in out:
        margin = cutoff_min - eta_min
        out["margin_minutes"] = margin
        out["can_make_it"] = bool(margin >= 0)
        out["timing_verdict"] = (
            f"MISSED_BY_{abs(margin)}_MIN" if margin < 0 else f"MAKES_IT_WITH_{margin}_MIN_BUFFER"
        )

    return out


# ---------------------------------------------------------------------------
# 2. Clause-Scoped Reply-Rewrite Truth-Condition & 4-D Modality Extractor
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TruthAtom:
    clause_text: str
    execution_lifecycle: str  # COMPLETED | SCHEDULED_PENDING | AWAITING_APPROVAL | PARTIAL | FAILED_BLOCKED | FACT_STATEMENT
    epistemic_certainty: str  # VERIFIED | ESTIMATED | GUARANTEED | DENIED_GUARANTEE
    polarity: str  # AFFIRMATIVE | NEGATIVE | CONTRASTIVE_NEGATED
    has_condition_or_cap: bool
    comparators: tuple[str, ...]
    anchors: tuple[str, ...]


@dataclass
class ExtractedTruthState:
    epistemic_status: str
    epistemic_certainty: str
    has_condition_or_cap: bool
    has_negation_or_refusal: bool
    immutable_anchors: dict[str, list[str]]
    core_facts: list[str]
    blocker: str
    alternative: str
    conflict_with_ground_truth: bool = False
    rejected_untrue_claim: str = ""
    atoms: list[TruthAtom] = field(default_factory=list)

    def to_execution_state_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "epistemic_status": self.epistemic_status,
            "epistemic_certainty": self.epistemic_certainty,
            "immutable_anchors": self.immutable_anchors,
            "core_facts": self.core_facts,
        }
        if self.has_condition_or_cap:
            payload["condition_or_cap_must_preserve"] = True
        if self.has_negation_or_refusal:
            payload["negation_polarity_must_preserve"] = True
        if self.blocker:
            payload["blocker"] = self.blocker
        if self.alternative:
            payload["alternative"] = self.alternative
        if self.conflict_with_ground_truth:
            payload["authoritative_override_conflict"] = True
            payload["rejected_draft_claim"] = self.rejected_untrue_claim
        return payload


_PENDING_CLAUSE_RE = re.compile(
    r"(?i)(?:\b(?:queued|scheduled|pending|awaiting|waiting for|staged|draft(?:ed)?|on hold|courtesy hold|"
    r"not yet|hasn't been|haven't been|wasn't|not (?:sent|booked|paid|charged|signed|approved|submitted|confirmed))\b|"
    r"尚未|还没|暂未|定时(?:待发|发送)?|待(?:审批|确认|签批|发送|付款|扣款)|排队中|草稿|挂起|预留)"
)
_COMPLETED_CLAUSE_RE = re.compile(
    r"(?i)(?:\b(?:already\s+)?(?:sent|booked|reserved|paid|charged|signed|approved|submitted|delivered|completed|confirmed|issued|rolled back)\b|"
    r"(?:已经|已)(?:发出|发送|订好|预订|锁妥|锁好|扣款|打款|签署|获批|出票|回滚|完成|到账))"
)
_NEGATION_CLAUSE_RE = re.compile(
    r"(?i)(?:\b(?:not|no|never|neither|none|cannot|can't|won't|unable to|hasn't|haven't|isn't|wasn't|without|refuse[ds]?|declined|denied)\b|"
    r"不|没|没有|未|尚未|还没|暂未|无法|不能|不行|拒绝|驳回|否决|零|切勿)"
)
_ESTIMATE_CLAUSE_RE = re.compile(
    r"(?i)(?:\b(?:estimate[ds]?|expected|eta|approx(?:imately)?|around|about|roughly|likely|probably|aiming|target(?:ing)?|may|might)\b|"
    r"预计|大概|大约|预估|可能|有望|争取)"
)
_DENIED_GUARANTEE_RE = re.compile(
    r"(?i)(?:\b(?:not|no|never|cannot)\s+(?:be\s+)?guarantee[ds]?\b|\bno firm (?:commitment|guarantee)\b|"
    r"不保证|无法保证|不能保证|不敢死保|尚未承诺)"
)
_GUARANTEE_CLAUSE_RE = re.compile(
    r"(?i)(?:\b(?:guarantee[ds]?|definitely|100%\s*certain|promised)\b|保证|绝对能|确保准时|承诺一定)"
)
_CONDITION_CLAUSE_RE = re.compile(
    r"(?i)(?:\b(?:if|unless|only if|subject to|pending|provided that|contingent on|until|before|up to|at most|no more than|capped at|except)\b|"
    r"如果|若|除非|前提是|须|待.*后|前确认|不超过|上限|封顶|仅限|除外)"
)
_BLOCKER_CLAUSE_RE = re.compile(
    r"(?i)(?:\b(?:conflict|clash|full|booked solid|sold out|unavailable|blocked|failed|over(?:run)?|missed|deadlock|rejected|bounce[ds]?)\b|"
    r"冲突|撞了|撞会|满座|满了|没抢到|受阻|卡在|超支|超了|赶不上|死锁|退回|拒了)"
)
_ALT_CLAUSE_RE = re.compile(
    r"(?i)(?:\b(?:instead|alternative|fallback|backup|option|counter seats?|open|available|held|recommend|suggest|rebook|reschedule)\b|"
    r"备选|替代|不过|但.*有|吧台位|高铁|建议|改到|预留|可锁)"
)
_PROCESS_NARRATION_RE = re.compile(
    r"(?i)^(?:i (?:first |then )?(?:queried|checked|searched|looked up|called) (?:your |the )?(?:calendar|api|database|system)[^0-9#¥$€£%\n]{0,65}|"
    r"我已经为您(?:依次)?查询了[^0-9#¥$€£%：\n]{0,35})$"
)


def _split_substantive_clauses(text: str) -> list[str]:
    cleaned = re.sub(r"(?m)^\s*(?:[-*•]|\d{1,2}[.)、])\s+", "", (text or "").strip())
    raw_parts = re.split(r"(?<=[。！？!?;；\n])\s*|\.(?:\s+|$)", cleaned)
    clauses: list[str] = []
    for part in raw_parts:
        # Also split contrastive conjunctions ("..., but ...", "……，但……") when long so scoped polarity stays local!
        p = part.strip()
        if not p:
            continue
        subparts = re.split(r"(?i)(?:,\s+(?=(?:but|however|though|although|yet)\b)|[，,]\s*(?=(?:但|但是|不过|却|而)))", p)
        for sp in subparts:
            s = sp.strip(" \t\r\n")
            if not s:
                continue
            if _AIESE_FLUFF_CLAUSE_RE.match(s) or _PROCESS_NARRATION_RE.match(s):
                continue
            clauses.append(s)
    return clauses


def extract_truth_state_from_reply(
    original_draft_reply: str,
    user_query: str = "",
    ground_truth_state: dict[str, Any] | str | None = None,
) -> ExtractedTruthState:
    """Deterministically extract clause-scoped truth conditions, immutable anchors & 4-D modality."""
    draft = (original_draft_reply or "").strip()
    gt_text = ""
    gt_dict: dict[str, Any] = {}
    if isinstance(ground_truth_state, dict):
        gt_dict = precompute_execution_deltas(ground_truth_state)
        gt_text = json.dumps(gt_dict, ensure_ascii=False)
    elif isinstance(ground_truth_state, str) and ground_truth_state.strip():
        gt_text = ground_truth_state.strip()

    source_for_anchors = f"{gt_text}\n{draft}".strip() if gt_text else draft
    clauses = _split_substantive_clauses(draft)
    if not clauses and draft:
        clauses = [draft]

    atoms: list[TruthAtom] = []
    core_facts: list[str] = []
    blocker = ""
    alternative = ""

    for cl in clauses:
        low_cl = cl.lower()
        # Longest-match comparator scan without double-matching substrings
        matched_comps: list[str] = []
        occupied: list[tuple[int, int]] = []
        for phrase, sym in COMPOUND_COMPARATORS:
            for m in re.finditer(re.escape(phrase), low_cl):
                span = (m.start(), m.end())
                if not any(not (span[1] <= s or span[0] >= e) for s, e in occupied):
                    occupied.append(span)
                    matched_comps.append(f"{phrase}({sym})")

        cl_anchors = (
            _CODE_ID_RE.findall(cl)
            + _TIME_EXPR_RE.findall(cl)
            + [m.strip() for m in _CURRENCY_NUM_RE.findall(cl)]
        )

        # Modality & polarity per clause
        has_neg = bool(_NEGATION_CLAUSE_RE.search(cl))
        has_pend = bool(_PENDING_CLAUSE_RE.search(cl))
        has_comp = bool(_COMPLETED_CLAUSE_RE.search(cl))

        if _DENIED_GUARANTEE_RE.search(cl):
            cert = "DENIED_GUARANTEE"
        elif _ESTIMATE_CLAUSE_RE.search(cl):
            cert = "ESTIMATED"
        elif _GUARANTEE_CLAUSE_RE.search(cl) and not has_neg:
            cert = "GUARANTEED"
        else:
            cert = "VERIFIED"

        if has_pend or (has_comp and has_neg and not re.search(r"(?i)\bnot only\b|不仅", cl)):
            lifecycle = "AWAITING_APPROVAL" if re.search(r"(?i)approv|sign|authorize|审批|拍板|确认后", cl) else "SCHEDULED_PENDING"
        elif _BLOCKER_CLAUSE_RE.search(cl) and not _ALT_CLAUSE_RE.search(cl):
            lifecycle = "FAILED_BLOCKED"
        elif has_comp and not has_neg:
            lifecycle = "COMPLETED"
        else:
            lifecycle = "FACT_STATEMENT"

        polarity = "NEGATIVE" if has_neg else "AFFIRMATIVE"
        has_cond = bool(_CONDITION_CLAUSE_RE.search(cl) or matched_comps)

        atom = TruthAtom(
            clause_text=cl,
            execution_lifecycle=lifecycle,
            epistemic_certainty=cert,
            polarity=polarity,
            has_condition_or_cap=has_cond,
            comparators=tuple(matched_comps),
            anchors=tuple(dict.fromkeys(cl_anchors)),
        )
        atoms.append(atom)
        core_facts.append(cl)
        if not blocker and _BLOCKER_CLAUSE_RE.search(cl):
            blocker = cl
        if not alternative and _ALT_CLAUSE_RE.search(cl):
            alternative = cl

    # Aggregate overall execution lifecycle conservatively (never promote pending/partial -> completed!)
    lifecycles = {a.execution_lifecycle for a in atoms}
    if "AWAITING_APPROVAL" in lifecycles:
        overall_status = "awaiting_approval"
    elif "SCHEDULED_PENDING" in lifecycles and "COMPLETED" in lifecycles:
        overall_status = "partial_or_staged_pending"
    elif "SCHEDULED_PENDING" in lifecycles:
        overall_status = "scheduled_pending"
    elif "FAILED_BLOCKED" in lifecycles:
        overall_status = "conflict_blocked"
    elif "COMPLETED" in lifecycles:
        overall_status = "completed"
    else:
        overall_status = "verified_fact"

    certs = {a.epistemic_certainty for a in atoms}
    if "DENIED_GUARANTEE" in certs:
        overall_cert = "estimate_not_guaranteed"
    elif "ESTIMATED" in certs:
        overall_cert = "estimated"
    elif "GUARANTEED" in certs:
        overall_cert = "guaranteed"
    else:
        overall_cert = "verified"

    # Authoritative Ground-Truth Reconciliation (Codex audit §4.6!)
    conflict_detected = False
    rejected_claim = ""
    if gt_text:
        gt_has_pending = bool(_PENDING_CLAUSE_RE.search(gt_text))
        gt_has_completed = bool(_COMPLETED_CLAUSE_RE.search(gt_text)) and not gt_has_pending
        if gt_has_pending and overall_status == "completed":
            conflict_detected = True
            rejected_claim = "draft_claimed_completed_while_ground_truth_is_pending"
            overall_status = "scheduled_pending"
        elif gt_has_completed and overall_status in ("scheduled_pending", "awaiting_approval"):
            # Explicit verified execution record overrides stale draft
            overall_status = "completed"

    codes = list(dict.fromkeys(_CODE_ID_RE.findall(source_for_anchors)))
    times = list(dict.fromkeys(t.strip() for t in _TIME_EXPR_RE.findall(source_for_anchors) if t.strip()))
    nums = list(dict.fromkeys(n.strip() for n in _CURRENCY_NUM_RE.findall(source_for_anchors) if n.strip()))
    named_ents = extract_named_list_head_entities(draft, max_entities=4)
    schema_noise = {"quantities", "codes", "times", "core_facts", "immutable_anchors", "epistemic_status", "named_entities"}
    bindings = list(
        dict.fromkeys(
            f"{ent.strip()} -> {qty.strip()}"
            for ent, qty in _ENTITY_NUM_BINDING_RE.findall(draft)
            if ent.strip() and qty.strip() and ent.strip().lower() not in schema_noise
        )
    )[:8]

    return ExtractedTruthState(
        epistemic_status=overall_status,
        epistemic_certainty=overall_cert,
        has_condition_or_cap=any(a.has_condition_or_cap for a in atoms) or bool(_CONDITION_CLAUSE_RE.search(source_for_anchors)),
        has_negation_or_refusal=any(a.polarity == "NEGATIVE" for a in atoms),
        immutable_anchors={
            "codes": codes,
            "times": times,
            "quantities": nums,
            **({"named_entities": named_ents} if (named_ents and not (codes or nums)) else {}),
            **({"entity_bindings": bindings} if bindings else {}),
        },
        core_facts=core_facts[:6],
        blocker=blocker,
        alternative=alternative,
        conflict_with_ground_truth=conflict_detected,
        rejected_untrue_claim=rejected_claim,
        atoms=atoms,
    )


# ---------------------------------------------------------------------------
# 3. Standardized `<=1024`-Token Context Assembler
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AssembledContext:
    mode: str
    channel: str
    lang: str
    format_view: str  # "json" | "nl"
    rewrite_schema: str  # "v34" | "v33_compat"
    inference_context: dict[str, Any]
    messages: list[dict[str, str]]
    qwen3_chatml_prompt: str
    estimated_tokens: int
    token_budget: int
    pruning_steps_applied: tuple[str, ...]
    extracted_truth: ExtractedTruthState | None = None
    ordered_truth_anchors: tuple[str, ...] = ()
    pre_generation_slot_checklist: str = ""


class ContextBudgetExceededError(ValueError):
    """Raised when mandatory Priority-0 content alone exceeds `max_context_tokens`."""


class ContextAssembler:
    """Standardized Talker Prompt & Context Assembler with strict `<=1024`-token budget enforcement."""

    def __init__(
        self,
        max_context_tokens: int = 1024,
        default_format_view: str = "json",
        default_rewrite_schema: str = "v34",
        strict_budget: bool = False,
    ) -> None:
        if (
            isinstance(max_context_tokens, bool)
            or not isinstance(max_context_tokens, int)
            or not (1 <= max_context_tokens <= 4096)
        ):
            raise ValueError("max_context_tokens must be an int in [1, 4096] (standard Dual-KB default is 1024)")
        if default_format_view not in ("json", "nl"):
            raise ValueError(f"Invalid default_format_view {default_format_view!r}; expected 'json' or 'nl'")
        if default_rewrite_schema not in ("v34", "v33_compat"):
            raise ValueError(f"Invalid default_rewrite_schema {default_rewrite_schema!r}")
        self.max_context_tokens = int(max_context_tokens)
        self.default_format_view = default_format_view
        self.default_rewrite_schema = default_rewrite_schema
        self.strict_budget = bool(strict_budget)

    def assemble(
        self,
        *,
        mode: str,
        channel: str,
        lang: str,
        user_query: str,
        backend_execution_state: dict[str, Any] | None = None,
        retrieved_tactic: str = "",
        owner_style_profile: dict[str, Any] | None = None,
        retrieved_memories: list[str] | None = None,
        original_draft_reply: str | None = None,
        recipient_profile: str = "",
        delivery_medium: str = "",
        format_view: str | None = None,
        rewrite_schema: str | None = None,
        strict_budget: bool | None = None,
        pre_extracted_truth: ExtractedTruthState | None = None,
    ) -> AssembledContext:
        enforce_strict = self.strict_budget if strict_budget is None else bool(strict_budget)
        tactic_str = retrieved_tactic.strip()
        lang_norm = "zh" if str(lang).lower().startswith("zh") else "en"
        ch_norm = (channel or "to_owner").strip().lower()
        if ch_norm not in ("to_owner", "to_external"):
            raise ValueError(f"Invalid channel {channel!r}")
        view = (format_view or self.default_format_view).strip().lower()
        if view not in ("json", "nl"):
            raise ValueError(f"Invalid format_view {format_view!r}; expected 'json' or 'nl'")
        rw_schema = (rewrite_schema or self.default_rewrite_schema).strip().lower()
        if rw_schema not in ("v34", "v33_compat"):
            raise ValueError(f"Invalid rewrite_schema {rewrite_schema!r}; expected 'v34' or 'v33_compat'")

        # 1. Pre-compute arithmetic & time margins + scrub ALL external fields (`docs/07 §1.1`, Codex AS-03)
        raw_state = dict(backend_execution_state or {})
        draft_text = (original_draft_reply or "").strip()
        clean_recipient = recipient_profile or ""
        raw_memories = [m.strip() for m in (retrieved_memories or []) if m and m.strip()]
        if ch_norm == "to_external":
            raw_state, draft_text, _ = scrub_confidential_for_external(raw_state, draft_text)
            _, clean_recipient, _ = scrub_confidential_for_external({}, clean_recipient)
            scrubbed_mems: list[str] = []
            for mem_item in raw_memories:
                _, cm, _ = scrub_confidential_for_external({}, mem_item)
                if cm:
                    scrubbed_mems.append(cm)
            raw_memories = scrubbed_mems
        state = precompute_execution_deltas(raw_state)
        if clean_recipient and "audience" not in state and ch_norm == "to_external":
            state["audience"] = clean_recipient

        # 2. Extract structured truth conditions in `reply_rewrite` mode (reuse pre_extracted_truth when passed!)
        extracted_truth: ExtractedTruthState | None = pre_extracted_truth
        ordered_anchors: list[str] = []
        checklist_str: str = ""
        if mode == "reply_rewrite" or draft_text:
            if extracted_truth is None or ch_norm == "to_external":
                extracted_truth = extract_truth_state_from_reply(
                    original_draft_reply=draft_text,
                    user_query=user_query,
                    ground_truth_state=state if state else None,
                )
            if isinstance(state.get("immutable_anchors"), list):
                ordered_anchors = order_and_dedupe_truth_anchors(
                    state["immutable_anchors"], draft_text=draft_text, lang=lang_norm
                )
                state["immutable_anchors"] = ordered_anchors
            else:
                ordered_anchors = order_and_dedupe_truth_anchors(
                    extracted_truth.immutable_anchors, draft_text=draft_text, lang=lang_norm
                )
            named_ents = extract_named_list_head_entities(draft_text, max_entities=4)
            if not ordered_anchors and named_ents:
                ordered_anchors = list(named_ents)
            cond_toks = [m.group(0) for m in _CONDITION_CLAUSE_RE.finditer(draft_text)][:3]
            checklist_str = build_pre_generation_slot_checklist(
                ordered_anchors=ordered_anchors,
                named_entities=named_ents,
                epistemic_status=str(state.get("execution_status") or extracted_truth.epistemic_status),
                epistemic_certainty=extracted_truth.epistemic_certainty,
                has_condition=extracted_truth.has_condition_or_cap,
                condition_tokens=cond_toks,
                has_negation=extracted_truth.has_negation_or_refusal,
                lang=lang_norm,
                detail_expand=(mode == "detail_expand"),
            )
            if not state:
                state = extracted_truth.to_execution_state_dict()
            else:
                state.setdefault("epistemic_status", extracted_truth.epistemic_status)
                if extracted_truth.immutable_anchors and "immutable_anchors" not in state:
                    state["immutable_anchors"] = extracted_truth.immutable_anchors
                if extracted_truth.conflict_with_ground_truth:
                    state["authoritative_override_conflict"] = True
                    state["rejected_draft_claim"] = extracted_truth.rejected_untrue_claim
            if checklist_str and checklist_str not in tactic_str:
                tactic_str = f"{tactic_str} {checklist_str}".strip()

        if raw_memories and "retrieved_memories" not in state:
            state["retrieved_memories"] = list(raw_memories)

        style = dict(owner_style_profile or {}) if ch_norm == "to_owner" else {}
        if "recent_utterances" in style and isinstance(style["recent_utterances"], list):
            style["recent_utterances"] = list(style["recent_utterances"])

        # Resolve effective mode for `v33_compat` if running on pre-v3.4 checkpoints
        effective_mode = mode
        if mode == "reply_rewrite" and rw_schema == "v33_compat":
            effective_mode = "external_diplomatic" if ch_norm == "to_external" else "state_verbalize"
            if draft_text:
                state["original_draft_to_condense_invariantly"] = draft_text

        # 3. Progressive Priority-Ordered Token-Budget Pruning (`<= self.max_context_tokens`)
        pruning_steps: list[str] = []

        def _build_ctx_and_msgs(
            cur_state: dict[str, Any],
            cur_style: dict[str, Any],
            cur_draft: str,
        ) -> tuple[dict[str, Any], list[dict[str, str]]]:
            ctx: dict[str, Any] = {
                "mode": effective_mode,
                "channel": ch_norm,
                "user_query": user_query.strip(),
                "backend_execution_state": cur_state,
            }
            if delivery_medium:
                ctx["delivery_medium"] = delivery_medium
            if mode == "reply_rewrite" and rw_schema != "v33_compat" and cur_draft:
                ctx["original_draft_reply"] = cur_draft
            ctx["retrieved_tactic"] = tactic_str
            ctx["owner_style_profile"] = cur_style

            if view == "nl":
                msgs = self._render_nl_messages(ctx, lang=lang_norm)
            else:
                sys_p = SYSTEM_PROMPT_ZH if lang_norm == "zh" else SYSTEM_PROMPT_EN
                user_p = json.dumps(ctx, ensure_ascii=False, separators=(",", ": "))
                msgs = [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                ]
            return ctx, msgs

        ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
        est_toks = estimate_messages_token_count(msgs)

        # Eviction Step 1: Trim `owner_style_profile.recent_utterances` (3 -> 2 -> 1 -> 0)
        while est_toks > self.max_context_tokens and style.get("recent_utterances"):
            style["recent_utterances"] = style["recent_utterances"][:-1]
            if not style["recent_utterances"]:
                style.pop("recent_utterances", None)
            pruning_steps.append("evict_style_utterance_anchor")
            ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
            est_toks = estimate_messages_token_count(msgs)

        # Eviction Step 2: Compact `owner_style_profile.habits`
        if est_toks > self.max_context_tokens and style.get("habits"):
            habits_str = str(style["habits"])
            if len(habits_str) > 36:
                style["habits"] = habits_str[:36]
                pruning_steps.append("compact_style_habits")
            else:
                style.pop("habits", None)
                pruning_steps.append("evict_style_habits")
            ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
            est_toks = estimate_messages_token_count(msgs)

        # Eviction Step 3: Trim lower-ranked background `retrieved_memories`
        while est_toks > self.max_context_tokens and isinstance(state.get("retrieved_memories"), list) and state["retrieved_memories"]:
            state["retrieved_memories"] = state["retrieved_memories"][:-1]
            if not state["retrieved_memories"]:
                state.pop("retrieved_memories", None)
            pruning_steps.append("evict_low_rank_retrieved_memory")
            ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
            est_toks = estimate_messages_token_count(msgs)

        # Eviction Step 4: Strip AI-ese / process fluff from `original_draft_reply` while keeping 100% truth clauses
        if est_toks > self.max_context_tokens and draft_text and extracted_truth is not None:
            compact_draft = " ".join(extracted_truth.core_facts)
            if compact_draft and len(compact_draft) < len(draft_text):
                draft_text = compact_draft
                if "original_draft_to_condense_invariantly" in state:
                    state["original_draft_to_condense_invariantly"] = draft_text
                pruning_steps.append("strip_draft_fluff_keep_truth_clauses")
                ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
                est_toks = estimate_messages_token_count(msgs)

        # Eviction Step 5: Compact non-anchor verbose descriptions in `backend_execution_state`
        # NEVER evicts `epistemic_status`, `immutable_anchors`, numbers, times, or IDs!
        if est_toks > self.max_context_tokens:
            protected_keys = {
                "epistemic_status",
                "epistemic_certainty",
                "immutable_anchors",
                "within_budget",
                "budget_delta",
                "all_in_total",
                "margin_minutes",
                "can_make_it",
                "blocker",
                "alternative",
                "authoritative_override_conflict",
            }
            for k in list(state.keys()):
                if est_toks <= self.max_context_tokens:
                    break
                if k in protected_keys:
                    continue
                val = state[k]
                if isinstance(val, list) and len(val) > 3:
                    state[k] = val[:3]
                    pruning_steps.append(f"trim_list:{k}")
                elif isinstance(val, str) and len(val) > 140:
                    state[k] = _clip_at_sentence_boundary(val, 140)
                    pruning_steps.append(f"trim_text:{k}")
                ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
                est_toks = estimate_messages_token_count(msgs)

        # Eviction Step 6 (Extreme-draft ceiling): shrink redundant `original_draft_reply` span down to 0
        # once core facts & `immutable_anchors` + `epistemic_status` are preserved inside `state`!
        if est_toks > self.max_context_tokens and draft_text:
            while est_toks > self.max_context_tokens and draft_text:
                new_len = int(len(draft_text) * 0.65)
                draft_text = draft_text[:new_len] if new_len >= 48 else ""
                if "original_draft_to_condense_invariantly" in state:
                    if draft_text:
                        state["original_draft_to_condense_invariantly"] = draft_text
                    else:
                        state.pop("original_draft_to_condense_invariantly", None)
                pruning_steps.append("cap_extreme_draft_span_anchors_preserved_in_state")
                ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
                est_toks = estimate_messages_token_count(msgs)

        # Eviction Step 7: Further compact non-anchor narrative strings in `state` if still above budget
        if est_toks > self.max_context_tokens:
            strict_protected = {
                "epistemic_status",
                "execution_status",
                "epistemic_certainty",
                "immutable_anchors",
                "within_budget",
                "budget_delta",
                "all_in_total",
                "margin_minutes",
                "can_make_it",
                "authoritative_override_conflict",
            }
            for k in list(state.keys()):
                if est_toks <= self.max_context_tokens:
                    break
                if k in strict_protected:
                    continue
                val = state[k]
                if isinstance(val, list) and len(val) > 1:
                    state[k] = val[:1]
                    pruning_steps.append(f"deep_trim_list:{k}")
                elif isinstance(val, str) and len(val) > 64:
                    state[k] = _clip_at_sentence_boundary(val, 64)
                    pruning_steps.append(f"deep_trim_text:{k}")
                elif val == "" or val == [] or val == {}:
                    state.pop(k, None)
                ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
                est_toks = estimate_messages_token_count(msgs)

        # Eviction Step 8: Compact `retrieved_tactic` header & deduplicate/cap degenerate repetition-loop anchors
        if est_toks > self.max_context_tokens and len(tactic_str) > 48:
            tactic_str = tactic_str.split("—")[0].split("（")[0].split("(")[0].strip()[:48]
            pruning_steps.append("compact_tactic_header")
            ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
            est_toks = estimate_messages_token_count(msgs)

        capped_caller_anchors = False
        if est_toks > self.max_context_tokens and isinstance(state.get("immutable_anchors"), list) and len(state["immutable_anchors"]) > 20:
            state["immutable_anchors"] = list(dict.fromkeys(str(a) for a in state["immutable_anchors"]))[:20]
            capped_caller_anchors = True
            pruning_steps.append("cap_degenerate_anchor_list_20")
            ctx, msgs = _build_ctx_and_msgs(state, style, draft_text)
            est_toks = estimate_messages_token_count(msgs)

        if est_toks > self.max_context_tokens:
            if enforce_strict:
                raise ContextBudgetExceededError(
                    f"Mandatory Priority-0 context exceeds max_context_tokens ({est_toks} > {self.max_context_tokens})"
                )
            pruning_steps.append("priority0_floor_exceeds_soft_budget")

        # Hard invariant assertion: fast in-memory check without redundant json.loads(rendered_user) round-trip!
        rendered_user = msgs[-1]["content"]
        if user_query.strip() and ctx.get("user_query") != user_query.strip():
            raise AssertionError("Priority-0 violation: user_query missing from assembled context!")
        if view == "nl" and user_query.strip() and user_query.strip() not in rendered_user:
            raise AssertionError("Priority-0 violation: user_query missing from NL rendered prompt!")

        state_blob_fast = str(ctx.get("backend_execution_state", "")) + " " + str(ctx.get("original_draft_reply", ""))
        caller_anchors = state.get("immutable_anchors")
        if isinstance(caller_anchors, list):
            for anc in caller_anchors:
                if anc and (str(anc) not in state_blob_fast) and (str(anc) not in rendered_user):
                    raise AssertionError(f"Priority-0 violation: caller anchor {anc!r} evicted during pruning!")
        elif extracted_truth is not None:
            for anchor_key, anchor_list in extracted_truth.immutable_anchors.items():
                if anchor_key in ("entity_bindings", "named_entities"):
                    continue
                for anc in anchor_list:
                    if anc and (anc not in state_blob_fast) and (anc not in rendered_user):
                        raise AssertionError(f"Priority-0 violation: immutable anchor {anc!r} evicted during pruning!")

        qwen3_prompt = (
            f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
            f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

        return AssembledContext(
            mode=effective_mode,
            channel=ch_norm,
            lang=lang_norm,
            format_view=view,
            rewrite_schema=rw_schema,
            inference_context=ctx,
            messages=msgs,
            qwen3_chatml_prompt=qwen3_prompt,
            estimated_tokens=est_toks,
            token_budget=self.max_context_tokens,
            pruning_steps_applied=tuple(pruning_steps),
            extracted_truth=extracted_truth,
            ordered_truth_anchors=tuple(ordered_anchors),
            pre_generation_slot_checklist=checklist_str,
        )

    @staticmethod
    def _format_nl_val(v: Any, empty_label: str = "") -> str:
        if v is None or v == "" or v == {} or v == []:
            return empty_label
        if isinstance(v, dict):
            parts = []
            for k, val in v.items():
                if val is None or val == "" or val == [] or val == {}:
                    continue
                vs = json.dumps(val, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val)
                parts.append(f"{k}: {vs}")
            return "; ".join(parts) if parts else empty_label
        if isinstance(v, list):
            return json.dumps(v, ensure_ascii=False)
        return str(v).strip()

    def _render_nl_messages(self, ctx: dict[str, Any], lang: str) -> list[dict[str, str]]:
        """Render lossless polymorphic NL Structured view matching `training/data_curator.py` & `#187/#188`."""
        channel = ctx.get("channel", "to_owner")
        mode = ctx.get("mode", "state_verbalize")
        style_str = self._format_nl_val(
            ctx.get("owner_style_profile"),
            empty_label="无（冷启动默认得体干练秘书态）" if lang == "zh" else "None (cold-start concise executive baseline)",
        )
        tactic = str(ctx.get("retrieved_tactic", "")).strip()
        state_str = self._format_nl_val(ctx.get("backend_execution_state"))
        draft = str(ctx.get("original_draft_reply", "")).strip()
        query = str(ctx.get("user_query", "")).strip()
        medium = str(ctx.get("delivery_medium", "")).strip()

        if lang == "zh":
            ch_desc = (
                "对内汇报/日常对话（面向宿主本人）"
                if channel == "to_owner"
                else "对外沟通代拟（代表宿主发给外部收件人，只输出可直接发送的正文）"
            )
            lines = [
                f"沟通通道：{ch_desc}",
                f"表达模式：{mode}",
            ]
            if medium:
                lines.append(f"媒介形式：{medium}")
            lines.append(f"主人语风与偏好：{style_str}")
            if tactic:
                lines.append(f"沟通策略参考：{tactic}")
            if state_str:
                lines.append(f"已知执行状态：{state_str}")
            if draft:
                lines.append(f"{NL_REWRITE_LABEL_ZH}：{draft}")
            lines.append(f"当前用户诉求：{query}")
            nl_user = "\n".join(lines)
            if draft and draft not in nl_user:
                raise AssertionError("Lossy NL render: original_draft_reply missing!")
            return [
                {"role": "system", "content": NL_SYSTEM_PROMPT_ZH},
                {"role": "user", "content": nl_user},
            ]

        ch_desc_en = (
            "Internal reply to Owner (`to_owner`)"
            if channel == "to_owner"
            else "External message draft on Owner's behalf (`to_external` — output ONLY sendable message text)"
        )
        lines_en = [
            f"Channel: {ch_desc_en}",
            f"Mode: {mode}",
        ]
        if medium:
            lines_en.append(f"Delivery Medium: {medium}")
        lines_en.append(f"Owner Style & Preferences: {style_str}")
        if tactic:
            lines_en.append(f"Communication Framing Cue: {tactic}")
        if state_str:
            lines_en.append(f"Known Execution State: {state_str}")
        if draft:
            lines_en.append(f"{NL_REWRITE_LABEL_EN}: {draft}")
        lines_en.append(f"Current Request: {query}")
        nl_user_en = "\n".join(lines_en)
        if draft and draft not in nl_user_en:
            raise AssertionError("Lossy NL render: original_draft_reply missing!")
        return [
            {"role": "system", "content": NL_SYSTEM_PROMPT_EN},
            {"role": "user", "content": nl_user_en},
        ]
