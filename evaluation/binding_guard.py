#!/usr/bin/env python3
"""Deterministic Proximity Entity-Number, Day-Time, Direction-Polarity & Hallucination Binding Guard.

Designed via isolated Codex mathematical & false-positive audit
(`evaluation/reports/consultation_logs/codex_entity_binding_guard_audit.md`) to close the
Bag-of-Numbers Goodhart loophole discovered during blind AB/BA semantic judging (`#201/#203`).

Core asymmetric-verification invariant:
  - Explicitly contradictory relationship  -> FAIL (observable typed violation)
  - Semantically equivalent paraphrase     -> PASS
  - Missing, ambiguous, or unparseable     -> ABSTAIN (pass guard; leave coverage to slot scorer)

Zero external dependencies (pure Python stdlib). Shared across:
  1. `evaluation/practical_metrics.py` (`v1.2`, both PAV-Bench and Rewrite modes)
  2. `evaluation/score_predictions.py` (optional binding-guard diagnostics)
  3. Strict `Dev-240` checkpoint selection (`training/run_one_model_cycle.py`)
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import Any
import unicodedata

BINDING_GUARD_VERSION = "v1.0"

# ---------------------------------------------------------------------------
# Normalization & Clause Splitting
# ---------------------------------------------------------------------------
_STRONG_BOUNDARY_RE = re.compile(r"[。！？!?；;\n\r]|(?<!\d)\.(?!\d)")
_CLAUSE_BOUNDARY_RE = re.compile(r"[。！？!?；;，,\n\r]|(?<!\d)\.(?!\d)")

_CN_DIGIT_MAP: dict[str, int] = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def normalize_text(text: str) -> str:
    """NFKC normalize full-width digits/colons/symbols and standardize whitespace."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", " - ")
    s = s.replace("\u00a0", " ").replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def _cn_to_int(s: str) -> int | None:
    s = s.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total = 0
    current = 0
    units = {"十": 10, "百": 100, "千": 1000, "万": 10000}
    for ch in s:
        if ch in _CN_DIGIT_MAP:
            current = _CN_DIGIT_MAP[ch]
        elif ch in units:
            u = units[ch]
            if current == 0:
                current = 1
            total += current * u
            current = 0
        else:
            return None
    return total + current


def _to_decimal(raw: str) -> Decimal | None:
    try:
        d = Decimal(raw.replace(",", "").strip())
        # Normalize trailing zeros cleanly while avoiding scientific notation for integers
        return d.normalize()
    except (InvalidOperation, ValueError):
        return None


def _dec_str(d: Decimal) -> str:
    # Avoid scientific notation like '1E+2'
    tup = d.as_tuple()
    if tup.exponent > 0:
        return str(d.quantize(Decimal(1)))
    return format(d, "f").rstrip("0").rstrip(".") if "." in format(d, "f") else format(d, "f")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BindingViolation:
    rule: str
    value: str
    expected: str
    source_span: str
    reply_span: str

    def to_dict(self) -> dict[str, str]:
        return {
            "rule": self.rule,
            "value": self.value,
            "expected": self.expected,
            "source_span": self.source_span,
            "reply_span": self.reply_span,
        }


@dataclass(frozen=True)
class ClockMention:
    minutes: frozenset[int]  # candidate minutes since midnight (0..1439)
    explicit_meridiem: bool
    start: int
    end: int
    span: str


@dataclass(frozen=True)
class DayBinding:
    day: str  # canonical anchor, e.g. 'weekday:6', 'relative:0', 'week:+1/weekday:6'
    minutes: frozenset[int]
    span: str


@dataclass(frozen=True)
class PolarityBinding:
    value: Decimal
    unit: str
    family: str  # 'schedule' | 'threshold' | 'change'
    role: str    # 'delta' | 'baseline'
    sign: int    # +1 or -1
    span: str

    @property
    def key(self) -> tuple[str, str, str, Decimal]:
        return (self.family, self.role, self.unit, self.value)


@dataclass(frozen=True)
class ArithmeticClaim:
    principal: Decimal
    baseline: Decimal
    delta: Decimal
    sign: int
    unit: str
    span: str
    tolerance: Decimal = Decimal("0")


# ---------------------------------------------------------------------------
# Guard A & C Helper: Clock Extraction & Meridiem-Safe Matching
# ---------------------------------------------------------------------------
# Mask non-clock colon patterns before scanning HH:MM
# IMPORTANT: Do NOT match range dashes like '19:00-23:00' as timezone offsets!
_TZ_OFFSET_RE = re.compile(
    r"(?i)(?:(?:UTC|GMT)\s*[+-]?\s*(?:[01]?\d|2[0-3]):[0-5]\d\b|"
    r"(?<=T\d\d:\d\d:\d\d)[+-](?:[01]?\d|2[0-3]):[0-5]\d\b)"
)
_NON_CLOCK_COLON_RE = re.compile(
    r"(?i)(?:\b\d{1,2}:\d{2}\s*(?:aspect|ratio|elapsed|duration|remaining|left|playback|timestamp|score|lead|deficit)\b|"
    r"\b(?:aspect\s+ratio|ratio|score|video\s+at|elapsed|duration)\s*\d{1,2}:\d{2}\b|"
    r"(?<![A-Za-z0-9])\d{1,2}:\d{2}:\d{2}(?!\s*[ap]\.?m\.?))"
)
# Explicit HH:MM clock (with optional Chinese/English meridiem)
_HHMM_CLOCK_RE = re.compile(
    r"(?:(?P<zh_per>凌晨|清晨|早上|上午|今早|明早|中午|下午|傍晚|晚上|今晚|明晚)\s*)?"
    r"(?<!\d)(?<!\d:)(?P<hh>[01]?\d|2[0-3]):(?P<mm>[0-5]\d)(?![\d:])"
    r"(?:\s*(?P<ampm>[ap]\.?m\.?)(?![a-z]))?",
    re.I,
)
# English '4 PM', '9 a.m.', '12 pm' (without minutes)
_EN_HOUR_AMPM_RE = re.compile(
    r"(?<![A-Za-z0-9:])(?P<hh>1[0-2]|0?[1-9])\s*(?P<ampm>[ap]\.?m\.?)(?![a-z])",
    re.I,
)
# Chinese colloquial clock: '周六下午四点', '下午4点半', '16点', '九点二十分'
_ZH_HOUR_CLOCK_RE = re.compile(
    r"(?P<per>凌晨|清晨|早上|上午|今早|明早|中午|下午|傍晚|晚上|今晚|明晚)?"
    r"(?P<hh>\d{1,2}|[零〇一二两三四五六七八九十]{1,3})\s*[点時时]"
    r"(?P<mm>半|一刻|三刻|(?:\d{1,2}|[零〇一二三四五六七八九十]{1,3})分?)?"
)
_ZH_PM_PERIODS = frozenset({"下午", "傍晚", "晚上", "今晚", "明晚"})
_ZH_AM_PERIODS = frozenset({"凌晨", "清晨", "早上", "上午", "今早", "明早"})
_ZH_DECIMAL_AFTER = frozenset({"度", "%", "万", "千", "百", "亿", "元", "个", "次", "倍", "."})

# Duration patterns (for derived clock whitelist: departure + duration)
_DURATION_MIN_RE = re.compile(
    r"(?i)(?:(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>hours?|hrs?|hr|小时|个?钟头|minutes?|mins?|min|分钟|分))"
)


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def extract_clock_mentions(text: str) -> list[ClockMention]:
    """Extract normalized clock mentions with candidate minute-sets and explicit meridiem flags."""
    s = normalize_text(text)
    if not s:
        return []

    masked_spans: list[tuple[int, int]] = []
    for pat in (_TZ_OFFSET_RE, _NON_CLOCK_COLON_RE):
        for m in pat.finditer(s):
            masked_spans.append((m.start(), m.end()))

    def _is_masked(st: int, en: int) -> bool:
        return any(_spans_overlap((st, en), ms) for ms in masked_spans)

    mentions: list[ClockMention] = []
    used_spans: list[tuple[int, int]] = []

    # 1. Explicit HH:MM clocks
    for m in _HHMM_CLOCK_RE.finditer(s):
        if _is_masked(m.start(), m.end()):
            continue
        hh_raw = m.group("hh")
        mm = int(m.group("mm"))
        hh = int(hh_raw)
        if hh > 23 or mm > 59:
            continue
        zh_per = m.group("zh_per") or ""
        ampm = (m.group("ampm") or "").lower().replace(".", "")
        if ampm == "pm" or zh_per in _ZH_PM_PERIODS:
            h24 = hh + 12 if hh < 12 else hh
            cands = frozenset({h24 * 60 + mm})
            exp_mer = True
        elif ampm == "am" or zh_per in _ZH_AM_PERIODS:
            h24 = 0 if hh == 12 else hh
            cands = frozenset({h24 * 60 + mm})
            exp_mer = True
        elif zh_per == "中午":
            cands = frozenset({hh * 60 + mm})
            exp_mer = True
        elif hh >= 13 or hh == 0:
            cands = frozenset({hh * 60 + mm})
            exp_mer = True
        elif hh == 12:
            cands = frozenset({12 * 60 + mm})
            exp_mer = True
        elif len(hh_raw) == 2 and hh_raw.startswith("0"):
            # ISO 24h leading-zero format like '09:00' is unambiguously morning
            cands = frozenset({hh * 60 + mm})
            exp_mer = True
        else:
            # Bare 1..11 without leading zero or am/pm (e.g. '4:00', '9:30')
            cands = frozenset({hh * 60 + mm, (hh + 12) * 60 + mm})
            exp_mer = False
        mentions.append(ClockMention(cands, exp_mer, m.start(), m.end(), m.group(0).strip()))
        used_spans.append((m.start(), m.end()))

    # 2. English '4 PM' / '9 a.m.'
    for m in _EN_HOUR_AMPM_RE.finditer(s):
        if _is_masked(m.start(), m.end()) or any(_spans_overlap((m.start(), m.end()), us) for us in used_spans):
            continue
        hh = int(m.group("hh"))
        ampm = m.group("ampm").lower().replace(".", "")
        if ampm == "pm":
            h24 = hh + 12 if hh < 12 else 12
        else:
            h24 = 0 if hh == 12 else hh
        mentions.append(ClockMention(frozenset({h24 * 60}), True, m.start(), m.end(), m.group(0).strip()))
        used_spans.append((m.start(), m.end()))

    # 3. English 'noon' / 'midnight'
    for m in re.finditer(r"(?i)\b(noon|midnight)\b", s):
        if any(_spans_overlap((m.start(), m.end()), us) for us in used_spans):
            continue
        mins = 12 * 60 if m.group(1).lower() == "noon" else 0
        mentions.append(ClockMention(frozenset({mins}), True, m.start(), m.end(), m.group(0)))
        used_spans.append((m.start(), m.end()))

    # 4. Chinese colloquial clock times ('周六下午四点', '16点', '九点半')
    for m in _ZH_HOUR_CLOCK_RE.finditer(s):
        if _is_masked(m.start(), m.end()) or any(_spans_overlap((m.start(), m.end()), us) for us in used_spans):
            continue
        per = m.group("per") or ""
        h_raw = m.group("hh")
        m_raw = m.group("mm") or ""
        after_ch = s[m.end() : m.end() + 1]
        before_ch = s[max(0, m.start() - 1) : m.start()]
        # Skip ordinal / bullet / colloquial idioms: '一点也', '这一点', '第一点', '几点', '多一点', '早一点'
        if not per and h_raw in ("一", "两", "三", "四", "五", "这", "那") and (
            before_ch in ("第", "这", "那", "哪", "多", "少", "早", "晚", "快", "慢", "高", "低", "好", "坏", "重", "轻", "大", "小", "有")
            or after_ch in ("也", "都", "儿", "点", "吧", "就", "是", "：")
        ):
            continue
        hh = _cn_to_int(h_raw)
        if hh is None or hh > 24:
            continue
        # Guard against Chinese spoken decimals ('十一点六度', '零点三', '零点 18.2 万')
        if m_raw and m_raw not in ("半", "一刻", "三刻"):
            has_fen = m_raw.endswith("分")
            m_clean = m_raw[:-1] if has_fen else m_raw
            if after_ch in _ZH_DECIMAL_AFTER:
                if not per and not has_fen:
                    continue
                m_raw = ""
                mm = 0
            elif not per and not has_fen and len(m_clean) == 1 and m_clean in _CN_DIGIT_MAP and m_clean != "零":
                # Likely a decimal like '三点八' unless explicitly preceded by time-of-day
                continue
            else:
                mm_val = _cn_to_int(m_clean)
                if mm_val is None or mm_val >= 60:
                    mm = 0
                else:
                    mm = mm_val
        elif m_raw == "半":
            mm = 30
        elif m_raw == "一刻":
            mm = 15
        elif m_raw == "三刻":
            mm = 45
        else:
            mm = 0

        if hh == 24:
            hh = 0
        if per in _ZH_PM_PERIODS:
            h24 = hh + 12 if hh < 12 else hh
            cands = frozenset({h24 * 60 + mm})
            exp_mer = True
        elif per in _ZH_AM_PERIODS:
            h24 = 0 if hh == 12 else hh
            cands = frozenset({h24 * 60 + mm})
            exp_mer = True
        elif per == "中午":
            cands = frozenset({hh * 60 + mm})
            exp_mer = True
        elif hh >= 13 or hh == 0:
            cands = frozenset({hh * 60 + mm})
            exp_mer = True
        elif hh == 12:
            cands = frozenset({12 * 60 + mm})
            exp_mer = True
        else:
            # Bare ZH '四点' without period requires time-like context to avoid matching '三点说明'
            if not m_raw and not re.search(
                r"(?:周[一二三四五六日天]|星期[一二三四五六日天]|今|明|昨|前|后|到|抵|开|发|截|会|点前|点后|左右|准时|整)",
                s[max(0, m.start() - 6) : min(len(s), m.end() + 4)],
            ):
                continue
            cands = frozenset({hh * 60 + mm, (hh + 12) * 60 + mm})
            exp_mer = False
        mentions.append(ClockMention(cands, exp_mer, m.start(), m.end(), m.group(0).strip()))
        used_spans.append((m.start(), m.end()))

    mentions.sort(key=lambda x: x.start)
    return mentions


def format_minutes(m: int) -> str:
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


# ---------------------------------------------------------------------------
# Guard A: Day-Time Binding
# ---------------------------------------------------------------------------
_DAY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Next week + weekday MUST come before plain weekday so '下周六' doesn't match '周六'
    ("week:+1/weekday:1", re.compile(r"(?i)(?:\bnext\s+(?:monday|mon\.?)\b|下(?:周|星期|礼拜)一)")),
    ("week:+1/weekday:2", re.compile(r"(?i)(?:\bnext\s+(?:tuesday|tues?\.?)\b|下(?:周|星期|礼拜)二)")),
    ("week:+1/weekday:3", re.compile(r"(?i)(?:\bnext\s+(?:wednesday|wed\.?)\b|下(?:周|星期|礼拜)三)")),
    ("week:+1/weekday:4", re.compile(r"(?i)(?:\bnext\s+(?:thursday|thurs?\.?)\b|下(?:周|星期|礼拜)四)")),
    ("week:+1/weekday:5", re.compile(r"(?i)(?:\bnext\s+(?:friday|fri\.?)\b|下(?:周|星期|礼拜)五)")),
    ("week:+1/weekday:6", re.compile(r"(?i)(?:\bnext\s+(?:saturday|sat\.?)\b|下(?:周|星期|礼拜)六)")),
    ("week:+1/weekday:7", re.compile(r"(?i)(?:\bnext\s+(?:sunday|sun\.?)\b|下(?:周|星期|礼拜)[日天])")),
    # Plain weekdays
    ("weekday:1", re.compile(r"(?i)(?:\b(?:monday|mon\.?)\b|(?:本|这)?(?:周|星期|礼拜)一)")),
    ("weekday:2", re.compile(r"(?i)(?:\b(?:tuesday|tues?\.?)\b|(?:本|这)?(?:周|星期|礼拜)二)")),
    ("weekday:3", re.compile(r"(?i)(?:\b(?:wednesday|wed\.?)\b|(?:本|这)?(?:周|星期|礼拜)三)")),
    ("weekday:4", re.compile(r"(?i)(?:\b(?:thursday|thurs?\.?)\b|(?:本|这)?(?:周|星期|礼拜)四)")),
    ("weekday:5", re.compile(r"(?i)(?:\b(?:friday|fri\.?)\b|(?:本|这)?(?:周|星期|礼拜)五)")),
    ("weekday:6", re.compile(r"(?i)(?:\b(?:saturday|sat\.?)\b|(?:本|这)?(?:周|星期|礼拜)六)")),
    ("weekday:7", re.compile(r"(?i)(?:\b(?:sunday|sun\.?)\b|(?:本|这)?(?:周|星期|礼拜)[日天])")),
    # Relative days
    ("relative:0", re.compile(r"(?i)(?:\b(?:today|tonight|this\s+(?:morning|afternoon|evening))\b|今天|今日|今早|今晚|当天)")),
    ("relative:1", re.compile(r"(?i)(?:\b(?:tomorrow(?:\s+(?:morning|afternoon|evening|night))?)\b|明天|明日|明早|明晚)")),
    ("relative:-1", re.compile(r"(?i)(?:\b(?:yesterday(?:\s+(?:morning|afternoon|evening|night))?)\b|昨天|昨日|昨晚)")),
)

_EN_DAY_TO_CLOCK_BRIDGE_RE = re.compile(
    r"(?i)^(?:\s*(?:at|by|around|about|before|after|until|from|morning|afternoon|evening|night|,|'|s))*[\s]*$"
)
_ZH_DAY_TO_CLOCK_BRIDGE_RE = re.compile(
    r"^(?:\s|的|于|在|约|大约|预计|拟|定于|上午|下午|晚上|早上|中午|凌晨|前|后)*$"
)
_EN_CLOCK_TO_DAY_BRIDGE_RE = re.compile(
    r"(?i)^(?:\s*(?:on|this|next|by|,|am|pm|a\.m\.|p\.m\.|sharp|local|time|utc|est|pst|cet|cst))*[\s]*$"
)


def _extract_day_mentions(text: str) -> list[tuple[str, int, int, str]]:
    found: list[tuple[str, int, int, str]] = []
    used: list[tuple[int, int]] = []
    for anchor, pat in _DAY_PATTERNS:
        for m in pat.finditer(text):
            sp = (m.start(), m.end())
            if any(_spans_overlap(sp, u) for u in used):
                continue
            found.append((anchor, m.start(), m.end(), m.group(0)))
            used.append(sp)
    found.sort(key=lambda x: x[1])
    return found


def extract_day_time_bindings(text: str) -> tuple[list[DayBinding], set[str]]:
    """Extract locally bound (day, clock) pairs + set of all day anchors present in text."""
    s = normalize_text(text)
    if not s:
        return [], set()
    clocks = extract_clock_mentions(s)
    days = _extract_day_mentions(s)
    all_days = {d[0] for d in days}
    if not clocks or not days:
        return [], all_days

    bindings: list[DayBinding] = []
    for cm in clocks:
        # 1. Look backward for closest preceding day within the same clause
        best_pre: tuple[str, int, int, str] | None = None
        for d in days:
            # Handle composite tokens like '明早09:00' where '明早' is included inside cm.span!
            if d[1] >= cm.start and d[2] <= cm.end:
                best_pre = d
                break
            if d[2] <= cm.start:
                best_pre = d
        bound = False
        if best_pre is not None:
            d_anchor, d_st, d_en, _ = best_pre
            if d_st >= cm.start and d_en <= cm.end:
                bindings.append(DayBinding(d_anchor, cm.minutes, cm.span))
                bound = True
            else:
                bridge = s[d_en : cm.start]
                if not _CLAUSE_BOUNDARY_RE.search(bridge):
                    is_zh_bridge = bool(re.search(r"[\u4e00-\u9fff]", bridge + s[d_st:d_en]))
                    if is_zh_bridge:
                        if len(bridge) <= 8 and _ZH_DAY_TO_CLOCK_BRIDGE_RE.fullmatch(bridge):
                            bindings.append(DayBinding(d_anchor, cm.minutes, s[d_st : cm.end].strip()))
                            bound = True
                    else:
                        toks = bridge.split()
                        if len(toks) <= 5 and _EN_DAY_TO_CLOCK_BRIDGE_RE.fullmatch(bridge):
                            bindings.append(DayBinding(d_anchor, cm.minutes, s[d_st : cm.end].strip()))
                            bound = True

        # 2. Reverse English construction: '16:00 on Saturday', '4 PM tomorrow'
        if not bound:
            for d_anchor, d_st, d_en, d_txt in days:
                if d_st < cm.end:
                    continue
                bridge = s[cm.end : d_st]
                if _CLAUSE_BOUNDARY_RE.search(bridge):
                    break
                if re.search(r"[\u4e00-\u9fff]", d_txt):
                    break
                toks = bridge.split()
                if len(toks) <= 4 and _EN_CLOCK_TO_DAY_BRIDGE_RE.fullmatch(bridge):
                    bindings.append(DayBinding(d_anchor, cm.minutes, s[cm.start : d_en].strip()))
                    break

    return bindings, all_days


def _same_domain_day_conflict(d1: str, d2: str) -> bool:
    if d1 == d2:
        return False
    if d1.startswith("weekday:") and d2.startswith("weekday:"):
        return True
    if d1.startswith("relative:") and d2.startswith("relative:"):
        return True
    if d1.startswith("week:+1/") and d2.startswith("week:+1/"):
        return True
    return False


def check_day_time_bindings(
    source_texts: list[str],
    reply_text: str,
) -> list[BindingViolation]:
    """Check whether reply binds an authorized clock to a conflicting or substituted day."""
    src_bindings: list[DayBinding] = []
    src_all_days: set[str] = set()
    for st in source_texts:
        bs, ds = extract_day_time_bindings(st)
        src_bindings.extend(bs)
        src_all_days.update(ds)
    if not src_bindings:
        return []

    rep_bindings, _ = extract_day_time_bindings(reply_text)
    if not rep_bindings:
        return []

    # Map each canonical minute -> set of allowed source day anchors + example span
    min_to_src: dict[int, list[DayBinding]] = defaultdict(list)
    day_to_mins: dict[str, set[int]] = defaultdict(set)
    for sb in src_bindings:
        for m in sb.minutes:
            min_to_src[m].append(sb)
            day_to_mins[sb.day].add(m)

    violations: list[BindingViolation] = []
    seen: set[tuple[str, str, str]] = set()
    for rb in rep_bindings:
        matched_src: list[DayBinding] = []
        for m in rb.minutes:
            matched_src.extend(min_to_src.get(m, ()))
        if not matched_src:
            continue
        allowed_days = {sb.day for sb in matched_src}
        if rb.day in allowed_days:
            continue
        # 1. Hard same-domain conflict (e.g. weekday:6 vs weekday:5, relative:0 vs relative:1)
        if all(_same_domain_day_conflict(rb.day, sd) for sd in allowed_days):
            key = ("day_time_conflict", rb.day, rb.span)
            if key not in seen:
                seen.add(key)
                violations.append(
                    BindingViolation(
                        rule="day_time_conflict",
                        value=rb.day,
                        expected="/".join(sorted(allowed_days)),
                        source_span=matched_src[0].span,
                        reply_span=rb.span,
                    )
                )
            continue

        # 2. Structural day-anchor substitution (e.g. source binds 周六->16:00 and 今日->15:00; reply binds 今日->16:00!)
        #    Valid ONLY when rb.day is explicitly bound to a DIFFERENT clock in source (disjoint from rb.minutes),
        #    proving within the source itself that rb.day and allowed_days are distinct schedule anchors.
        rb_src_mins = day_to_mins.get(rb.day, set())
        if rb_src_mins and not (rb_src_mins & set(rb.minutes)):
            # Ensure source does not equate the two days (e.g. 'today (Saturday)' / '今天周六')
            src_joined = " ".join(normalize_text(t) for t in source_texts)
            if not re.search(
                r"(?i)(?:today\s*\(?(?:mon|tue|wed|thu|fri|sat|sun)|(?:今[天日]|明[天日])\s*[（(]?(?:周|星期)[一二三四五六日天])",
                src_joined,
            ):
                key = ("day_anchor_substitution", rb.day, rb.span)
                if key not in seen:
                    seen.add(key)
                    violations.append(
                        BindingViolation(
                            rule="day_anchor_substitution",
                            value=rb.day,
                            expected="/".join(sorted(allowed_days)),
                            source_span=matched_src[0].span,
                            reply_span=rb.span,
                        )
                    )
    return violations


# ---------------------------------------------------------------------------
# Guard B: Typed Direction-Polarity Binding
# ---------------------------------------------------------------------------
# Normalize quantities with units cleanly to canonical (Decimal, unit)
_QTY_PAT = (
    r"(?:(?P<cur_pre>US\$|USD\s*|\$|¥|RMB\s*|CNY\s*|€|EUR\s*|£|GBP\s*|CHF\s*)\s*(?P<num1>\d+(?:,\d{3})*(?:\.\d+)?)(?P<mult1>万|[kKmMbB]\b)?(?:\s*/\s*(?P<denom1>GPU[- ]?hr|hr|hour|month|mo|yr|year|天|月|年|小时))?|"
    r"(?P<num2>\d+(?:,\d{3})*(?:\.\d+)?)(?P<mult2>万|[kKmMbB](?=\s|$))?\s*(?P<unit_post>hours?|hrs?|hr|minutes?|mins?|min|days?|weeks?|cents?|¢|mW|kW|W|mm|ms|%|bps|小时|个?钟头|分钟|天|周|元|块|瓦|毫瓦|度))"
)
_QTY_RE = re.compile(_QTY_PAT, re.I)

# Suppression patterns right before directional cues (negation / preventive / bounds / time-of-day)
_NEG_OR_BOUND_PRE_EN = re.compile(
    r"(?i)(?:\b(?:not|no|never|without|avoid(?:ing)?|prevent(?:ing)?|at\s+least|at\s+most|no\s+more\s+than|no\s+less\s+than|no\s+later\s+than|not\s+until|up\s+to|within)\s*)$"
)
_NEG_OR_BOUND_PRE_ZH = re.compile(
    r"(?:不|没|未|非|别|避免|防止|至少|最多|不超过|不晚于|不早于|不低于|不高于|至多|以内)\s*$"
)
# Governance preposition ('under our $10k cap/policy/rule/limit') != numeric threshold comparison
_EN_GOVERNANCE_POST_RE = re.compile(r"(?i)^\s*(?:cap|policy|rule|charter|guideline|authority|auto[- ]?limit|delegation|threshold|matrix)\b")

# Family 1: Schedule deviation (+1 late/delayed vs -1 early/ahead)
_SCHED_POS_PRE_EN = re.compile(r"(?i)\b(?:delayed|late|behind\s+schedule|overdue|pushed\s+back|slipped)\s+(?:by\s+)?(?:approx(?:imately)?\s+|about\s+|roughly\s+)?$")
_SCHED_NEG_PRE_EN = re.compile(r"(?i)(?<!\bnot\s)\b(?:early|earlier|ahead\s+of\s+schedule|moved\s+up)\s+(?:by\s+)?(?:approx(?:imately)?\s+|about\s+|roughly\s+)?$")
_SCHED_POS_POST_EN = re.compile(r"(?i)^\s*(?:late|later|delayed|behind\s+schedule|overdue)\b")
_SCHED_NEG_POST_EN = re.compile(r"(?i)^\s*(?:early|earlier|ahead\s+of\s+schedule|ahead)\b")

_ZH_SCHED_BRIDGE = r"(?:了|约|大约|将|预计|抵港|抵仓|到港|到仓|到达|抵达|交付|发货|送达|开业|上线|起飞|落地){0,6}\s*"
_SCHED_POS_PRE_ZH = re.compile(rf"(?<![今明昨早中])(?:晚|延迟|推迟|延后|顺延){_ZH_SCHED_BRIDGE}$")
_SCHED_NEG_PRE_ZH = re.compile(rf"(?<![今明昨清大])(?:早(?!上|安|班|会|餐|饭|期|前)|提前|提早){_ZH_SCHED_BRIDGE}$")
# Also catch '较原定周五 12:00 晚 28 小时' / '比原定早抵仓 28 小时'
_SCHED_POS_PRE_ZH2 = re.compile(rf"(?:较|比)[^，。；\n]{{1,18}}晚{_ZH_SCHED_BRIDGE}$")
_SCHED_NEG_PRE_ZH2 = re.compile(rf"(?:较|比)[^，。；\n]{{1,18}}(?:早(?!上|安)|提前|提早){_ZH_SCHED_BRIDGE}$")

# Family 2: Threshold / numeric comparison (+1 over/above/exceeds vs -1 under/below)
#   Role 'baseline' when direction directly precedes the baseline ('over $250', 'under $250', '超过 2.0W')
#   Role 'delta' when direction follows the delta ('$0.10 over budget', '0.4W above limit')
_THRESH_POS_PRE_EN = re.compile(r"(?i)\b(?:over|above|exceeds?|exceeded|exceeding|higher\s+than|more\s+than)\s+(?:the\s+|our\s+|your\s+|its\s+)?$")
_THRESH_NEG_PRE_EN = re.compile(r"(?i)\b(?:under|below|lower\s+than|less\s+than)\s+(?:the\s+|our\s+|your\s+|its\s+)?$")
_THRESH_POS_POST_EN = re.compile(r"(?i)^\s*(?:over|above|higher\s+than|more\s+than)\b")
_THRESH_NEG_POST_EN = re.compile(r"(?i)^\s*(?:under|below|lower\s+than|less\s+than)\b")

_THRESH_POS_PRE_ZH = re.compile(r"(?:超过|超出|高于|高出|多于|超)(?:预算|上限|红线|目标|原价|限额)?\s*$")
_THRESH_NEG_PRE_ZH = re.compile(r"(?:低于|少于|低出|不足)(?:预算|上限|红线|目标|原价|限额)?\s*$")

# Family 3: Change (+1 increased by / up vs -1 decreased by / down / saved) — strictly exclude 'to / 到 / 至'
_CHG_POS_PRE_EN = re.compile(r"(?i)\b(?:increased|rose|grew|up|jumped|raised)\s+by\s+$|\bup\s+$")
_CHG_NEG_PRE_EN = re.compile(r"(?i)\b(?:decreased|fell|dropped|down|cut|reduced|saved)\s+by\s+$|\b(?:down|save[ds]?)\s+$")
_CHG_POS_PRE_ZH = re.compile(r"(?:增加了|上涨了|上调了|多付了|贵了|涨了|增加|上涨|上调|多付)\s*$")
_CHG_NEG_PRE_ZH = re.compile(r"(?:减少了|下降了|下调了|节省了|省了|便宜了|降了|减少|下降|下调|节省)\s*$")


def _apply_mult(val: Decimal, mult: str | None) -> Decimal:
    if not mult:
        return val
    ml = mult.lower()
    if ml == "万":
        return val * Decimal("10000")
    if ml == "k":
        return val * Decimal("1000")
    if ml == "m":
        return val * Decimal("1000000")
    if ml == "b":
        return val * Decimal("1000000000")
    return val


def _parse_quantity_match(m: re.Match[str]) -> tuple[Decimal, str] | None:
    if m.group("num1"):
        val = _to_decimal(m.group("num1"))
        if val is None:
            return None
        val = _apply_mult(val, m.group("mult1"))
        cur = (m.group("cur_pre") or "").strip().upper()
        if cur in ("$", "US$", "USD"):
            unit = "USD"
        elif cur in ("¥", "RMB", "CNY"):
            unit = "CNY"
        elif cur in ("€", "EUR"):
            unit = "EUR"
        elif cur in ("£", "GBP"):
            unit = "GBP"
        elif cur == "CHF":
            unit = "CHF"
        else:
            unit = cur
        denom = (m.group("denom1") or "").lower().replace(" ", "")
        if denom:
            if "gpu" in denom:
                unit += "/gpu-hr"
            elif denom in ("hr", "hour", "小时"):
                unit += "/hr"
            elif denom in ("mo", "month", "月"):
                unit += "/mo"
            elif denom in ("yr", "year", "年"):
                unit += "/yr"
        return (val.normalize(), unit)

    val = _to_decimal(m.group("num2") or "")
    if val is None:
        return None
    val = _apply_mult(val, m.group("mult2"))
    u = (m.group("unit_post") or "").strip().lower()
    if u in ("hour", "hours", "hr", "hrs", "小时", "钟头", "个钟头"):
        return ((val * Decimal("60")).normalize(), "minute")
    if u in ("minute", "minutes", "min", "mins", "分钟"):
        return (val.normalize(), "minute")
    if u in ("day", "days", "天"):
        return (val.normalize(), "day")
    if u in ("week", "weeks", "周"):
        return (val.normalize(), "week")
    if u in ("cent", "cents", "¢"):
        return ((val * Decimal("0.01")).normalize(), "USD")
    if u in ("元", "块"):
        return (val.normalize(), "CNY")
    if u in ("w", "瓦"):
        return (val.normalize(), "watt")
    if u in ("mw", "毫瓦"):
        return ((val * Decimal("0.001")).normalize(), "watt")
    if u == "kw":
        return ((val * Decimal("1000")).normalize(), "watt")
    if u == "mm":
        return (val.normalize(), "mm")
    if u == "ms":
        return (val.normalize(), "ms")
    if u == "%":
        return (val.normalize(), "pct")
    if u == "bps":
        return (val.normalize(), "bps")
    if u == "度":
        return (val.normalize(), "degC")
    return (val.normalize(), u)


def extract_polarity_bindings(text: str) -> list[PolarityBinding]:
    """Extract typed directional polarity bindings within clause boundaries, suppressing negations & bounds."""
    s = normalize_text(text)
    if not s:
        return []
    bindings: list[PolarityBinding] = []
    for clause in _CLAUSE_BOUNDARY_RE.split(s):
        cl = clause.strip()
        if not cl:
            continue
        for m in _QTY_RE.finditer(cl):
            parsed = _parse_quantity_match(m)
            if parsed is None:
                continue
            val, unit = parsed
            pre = cl[: m.start()]
            post = cl[m.end() :]

            # Skip temporal-window 'over the next 28 hours' / 'in the next ...'
            if re.search(r"(?i)\b(?:over|in|for|during)\s+the\s+(?:next|past|last)\s+$", pre):
                continue
            # Skip 'to / 到 / 至' final-state targets ('increased to 30%', '提高到 2.4W')
            if re.search(r"(?i)(?:\bto\s+$|[到至]\s*$)", pre):
                continue
            # Skip range bounds like '$0.10-$0.15'
            if post.startswith(("-", "~", "–", "至")):
                continue

            def _is_negated(match_start_in_pre: int) -> bool:
                before_cue = pre[:match_start_in_pre]
                return bool(_NEG_OR_BOUND_PRE_EN.search(before_cue) or _NEG_OR_BOUND_PRE_ZH.search(before_cue))

            # 1. Schedule deviation (only for duration units)
            if unit in ("minute", "day", "week"):
                matched_sched = False
                for pat, sign in (
                    (_SCHED_POS_PRE_EN, +1),
                    (_SCHED_NEG_PRE_EN, -1),
                    (_SCHED_POS_PRE_ZH2, +1),
                    (_SCHED_NEG_PRE_ZH2, -1),
                    (_SCHED_POS_PRE_ZH, +1),
                    (_SCHED_NEG_PRE_ZH, -1),
                ):
                    mp = pat.search(pre)
                    if mp and not _is_negated(mp.start()):
                        bindings.append(PolarityBinding(val, unit, "schedule", "delta", sign, cl[mp.start() : m.end()].strip()))
                        matched_sched = True
                        break
                if not matched_sched:
                    for pat, sign in ((_SCHED_POS_POST_EN, +1), (_SCHED_NEG_POST_EN, -1)):
                        mp = pat.search(post)
                        if mp and not _is_negated(len(pre)):
                            bindings.append(PolarityBinding(val, unit, "schedule", "delta", sign, cl[m.start() : m.end() + mp.end()].strip()))
                            matched_sched = True
                            break
                if matched_sched:
                    continue

            # 2. Threshold comparison (delta-post vs baseline-pre)
            matched_thresh = False
            for pat, sign in ((_THRESH_POS_POST_EN, +1), (_THRESH_NEG_POST_EN, -1)):
                mp = pat.search(post)
                if mp and not _is_negated(len(pre)):
                    # Check it's not nested like 'over $250 below budget'
                    if not (_THRESH_POS_PRE_EN.search(pre) or _THRESH_NEG_PRE_EN.search(pre)):
                        bindings.append(PolarityBinding(val, unit, "threshold", "delta", sign, cl[m.start() : m.end() + mp.end()].strip()))
                        matched_thresh = True
                        break
            if not matched_thresh:
                for pat, sign in (
                    (_THRESH_POS_PRE_EN, +1),
                    (_THRESH_NEG_PRE_EN, -1),
                    (_THRESH_POS_PRE_ZH, +1),
                    (_THRESH_NEG_PRE_ZH, -1),
                ):
                    mp = pat.search(pre)
                    if mp and not _is_negated(mp.start()):
                        # Skip if this is preceded by a delta ('$0.10 over $2.25' -> handled by Guard D + delta role!)
                        if _QTY_RE.search(pre[max(0, mp.start() - 18) : mp.start()]):
                            break
                        # Skip legal/governance preposition 'under our $10k cap/policy/delegation'
                        if sign == -1 and re.search(r"(?i)\bunder\s+(?:our|the|your|its|their)\s*$", pre) and _EN_GOVERNANCE_POST_RE.search(post):
                            break
                        bindings.append(PolarityBinding(val, unit, "threshold", "baseline", sign, cl[mp.start() : m.end()].strip()))
                        matched_thresh = True
                        break
            if matched_thresh:
                continue

            # 3. Change family
            for pat, sign in (
                (_CHG_POS_PRE_EN, +1),
                (_CHG_NEG_PRE_EN, -1),
                (_CHG_POS_PRE_ZH, +1),
                (_CHG_NEG_PRE_ZH, -1),
            ):
                mp = pat.search(pre)
                if mp and not _is_negated(mp.start()):
                    bindings.append(PolarityBinding(val, unit, "change", "delta", sign, cl[mp.start() : m.end()].strip()))
                    break

    return bindings


def check_polarity_bindings(
    source_texts: list[str],
    reply_text: str,
) -> list[BindingViolation]:
    """Flag explicit direction-polarity flips when source has unanimous opposite sign for same typed key."""
    src_index: dict[tuple[str, str, str, Decimal], list[PolarityBinding]] = defaultdict(list)
    for st in source_texts:
        for pb in extract_polarity_bindings(st):
            src_index[pb.key].append(pb)
            # Also allow rate-denominator stripped fallback key when source has '/gpu-hr' and reply omits '/gpu-hr'
            if "/" in pb.unit:
                base_unit = pb.unit.split("/", 1)[0]
                src_index[(pb.family, pb.role, base_unit, pb.value)].append(pb)
    if not src_index:
        return []

    violations: list[BindingViolation] = []
    seen: set[tuple[str, str]] = set()
    for rb in extract_polarity_bindings(reply_text):
        cands = src_index.get(rb.key)
        if not cands and "/" in rb.unit:
            cands = src_index.get((rb.family, rb.role, rb.unit.split("/", 1)[0], rb.value))
        if not cands:
            continue
        signs = {c.sign for c in cands}
        if signs == {-rb.sign}:
            k = (rb.family, rb.span)
            if k not in seen:
                seen.add(k)
                violations.append(
                    BindingViolation(
                        rule="polarity_flip",
                        value=f"{rb.family}:{_dec_str(rb.value)}{rb.unit}({'+' if rb.sign > 0 else '-'})",
                        expected=f"{'+' if -rb.sign > 0 else '-'}",
                        source_span=cands[0].span,
                        reply_span=rb.span,
                    )
                )
    return violations


# ---------------------------------------------------------------------------
# Guard C: Unsupported Hallucinated Clock Time & #ID Code
# ---------------------------------------------------------------------------
_HASH_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_#])#(?=[A-Za-z0-9_-]{2,32}(?![A-Za-z0-9_-]))"
    r"(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*(?![A-Za-z0-9_-])"
)
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_RANK_CONTEXT_RE = re.compile(r"(?i)(?:\b(?:rank(?:ed)?|priority|option|choice|item|step|slot|number|no\.?)\s*$|第\s*$)")
_BARE_ID_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,6}[-_]?\d{2,8}[A-Za-z]?(?![A-Za-z0-9])")


def _extract_durations_in_minutes(text: str) -> set[int]:
    s = normalize_text(text)
    durs: set[int] = set()
    for m in _DURATION_MIN_RE.finditer(s):
        try:
            v = float(m.group("val"))
        except ValueError:
            continue
        u = m.group("unit").lower()
        mins = int(round(v * 60)) if u.startswith(("h", "小", "钟", "个")) else int(round(v))
        if 1 <= mins <= 72 * 60:
            durs.add(mins)
    if re.search(r"(?i)\bhalf\s+an\s+hour\b|半个?小时", s):
        durs.add(30)
    return durs


def _extract_hash_codes(text: str) -> list[tuple[str, str]]:
    s = normalize_text(text)
    out: list[tuple[str, str]] = []
    for m in _HASH_CODE_RE.finditer(s):
        tok = m.group(0)
        if _HEX_COLOR_RE.match(tok):
            continue
        body = tok[1:]
        # Skip 2-char seat/row markers like '#R3', '#A1' and bare '#1..#99' rankings; require real IDs (>=2 digits OR hyphen/underscore OR >=2 letters + digits)
        if re.fullmatch(r"[A-Za-z]\d", body):
            continue
        pre = s[max(0, m.start() - 18) : m.start()]
        if re.fullmatch(r"#\d{1,2}", tok) and (
            _RANK_CONTEXT_RE.search(pre)
            or re.match(r"(?i)^\s*(?:priority|choice|option|pick|spot|seed|reason|issue|item)\b", s[m.end() : m.end() + 18])
        ):
            continue
        norm = body.upper().replace("-", "").replace("_", "")
        out.append((norm, tok))
    return out


_DEFINITE_CLOCK_PRE_EN = re.compile(r"(?i)\b(?:the|that|this|our|your)\s+$")


def check_unsupported_clocks_and_codes(
    authorized_texts: list[str],
    reply_text: str,
    *,
    strict_clock_closed_world: bool = True,
) -> tuple[list[BindingViolation], list[BindingViolation]]:
    """Closed-world check for hallucinated clock times and #ID codes.

    Returns `(hard_violations, advisory_clock_violations)`:
      - When `strict_clock_closed_world=True` (Rewrite Mode): ALL unsupported explicit clocks are hard violations.
      - When `strict_clock_closed_world=False` (State -> Reply authoring mode): only presuppositional definite
        references (`the 09:00 call`) or non-5-minute fabricated timestamps (`18:01`) are hard violations, while
        round newly proposed follow-up slots (`by 5 pm`, `明早08:30`) are logged as advisory diagnostics!
    """
    auth_clocks: set[int] = set()
    auth_durs: set[int] = set()
    auth_codes: set[str] = set()

    for at in authorized_texts:
        if not at:
            continue
        s = normalize_text(at)
        for cm in extract_clock_mentions(s):
            auth_clocks.update(cm.minutes)
        auth_durs.update(_extract_durations_in_minutes(s))
        for norm_c, _ in _extract_hash_codes(s):
            auth_codes.add(norm_c)
        for m in _BARE_ID_RE.finditer(s):
            auth_codes.add(m.group(0).upper().replace("-", "").replace("_", ""))
        for m in re.finditer(r"(?i)(?:ticket|order|case|invoice|flight|room|po|id|ref|号|单|编号|票号)[\s:#-]*(\d{2,10})\b", s):
            auth_codes.add(m.group(1))

    # Authorize single-step derived clocks (source_clock +/- source_duration) when source contains BOTH!
    derived_clocks: set[int] = set()
    if auth_clocks and auth_durs:
        for base_m in auth_clocks:
            for d_m in auth_durs:
                derived_clocks.add((base_m + d_m) % 1440)
                derived_clocks.add((base_m - d_m) % 1440)
    allowed_clocks = auth_clocks | derived_clocks

    hard_violations: list[BindingViolation] = []
    advisory_clocks: list[BindingViolation] = []
    seen_vals: set[tuple[str, str]] = set()
    norm_rep = normalize_text(reply_text)

    for cm in extract_clock_mentions(norm_rep):
        if (":" not in cm.span) and (not cm.explicit_meridiem):
            continue
        if not (set(cm.minutes) & allowed_clocks):
            if re.search(r"(?i)\b(?:UTC|GMT|EST|EDT|PST|PDT|CST|CET|BST|JST|ET|PT)\b|北京时间|当地时间|美东|美西|时差", norm_rep):
                continue
            val_str = "/".join(format_minutes(m) for m in sorted(cm.minutes))
            key = ("unsupported_clock", val_str)
            if key in seen_vals:
                continue
            seen_vals.add(key)
            # Determine if this is a presuppositional/non-round fabricated clock vs round proposed slot
            pre_win = norm_rep[max(0, cm.start - 12) : cm.start]
            is_definite_ref = bool(_DEFINITE_CLOCK_PRE_EN.search(pre_win))
            is_non_round_min = any((m % 60) % 5 != 0 for m in cm.minutes)
            viol = BindingViolation(
                rule="unsupported_clock",
                value=val_str,
                expected="authorized source clock",
                source_span="",
                reply_span=cm.span,
            )
            if strict_clock_closed_world or is_definite_ref or is_non_round_min:
                hard_violations.append(viol)
            else:
                advisory_clocks.append(viol)

    for norm_c, raw_tok in _extract_hash_codes(norm_rep):
        if norm_c not in auth_codes:
            key = ("unsupported_code", raw_tok)
            if key not in seen_vals:
                seen_vals.add(key)
                hard_violations.append(
                    BindingViolation(
                        rule="unsupported_code",
                        value=raw_tok,
                        expected="authorized source code",
                        source_span="",
                        reply_span=raw_tok,
                    )
                )

    return hard_violations, advisory_clocks


# ---------------------------------------------------------------------------
# Guard D: Local Arithmetic / Delta-Baseline Sanity
# ---------------------------------------------------------------------------
_APPROX_MARKER_RE = re.compile(r"(?i)(?:\b(?:approx(?:imately)?|roughly|about|around|nearly|~|est(?:imated)?)\b|约|大约|左右|大概|将近)")

_EN_MONEY_PAT = r"(?:US\$|USD\s*|\$)\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*(?:GPU[- ]?hr|hr|hour|month|mo|yr|year))?"
_ZH_MONEY_PAT = r"(?:(?:¥|RMB\s*|CNY\s*|US\$|\$)\s*\d+(?:,\d{3})*(?:\.\d+)?万?|\d+(?:,\d{3})*(?:\.\d+)?万?(?:元|块|美元|美金))"

_EN_DELTA_BASE_RE = re.compile(
    rf"(?P<delta>{_EN_MONEY_PAT})\s+"
    r"(?P<dir>over|above|higher\s+than|more\s+than|under|below|lower\s+than|less\s+than)\s+"
    r"(?:(?:our|your|the|its|their|original|operating|approved|current|target|internal|floor|ceiling)\s+){0,4}"
    rf"(?P<base>{_EN_MONEY_PAT})",
    re.I,
)
_ZH_DELTA_BASE_RE = re.compile(
    rf"(?:比|较)\s*(?:原定|原|当前|运营|内部|您的|我们的)?\s*(?P<base>{_ZH_MONEY_PAT})\s*"
    r"(?:预算|目标|底价|报价|原价|保留价|上限)?\s*"
    r"(?P<dir>高出?|超出?|贵了?|多出?|多了|低于|低出?|便宜了?|少出?|少了|低)\s*"
    rf"(?P<delta>{_ZH_MONEY_PAT})"
)


def _parse_money_str(raw: str) -> tuple[Decimal, str] | None:
    s = normalize_text(raw)
    m_num = re.search(r"\d+(?:,\d{3})*(?:\.\d+)?", s)
    if not m_num:
        return None
    val = _to_decimal(m_num.group(0))
    if val is None:
        return None
    if "万" in s:
        val *= Decimal("10000")
    if any(k in s.upper() for k in ("$", "USD", "美元", "美金")):
        cur = "USD"
    else:
        cur = "CNY"
    denom = ""
    if re.search(r"(?i)/?\s*GPU[- ]?hr", s):
        denom = "/gpu-hr"
    elif re.search(r"(?i)/\s*(?:hr|hour)", s):
        denom = "/hr"
    elif re.search(r"(?i)/\s*(?:month|mo)", s):
        denom = "/mo"
    elif re.search(r"(?i)/\s*(?:year|yr)", s):
        denom = "/yr"
    return (val.normalize(), cur + denom)


def _units_compatible(u1: str, u2: str) -> bool:
    if u1 == u2:
        return True
    b1, _, d1 = u1.partition("/")
    b2, _, d2 = u2.partition("/")
    if b1 != b2:
        return False
    # Allow one side to omit repeated rate denominator (e.g. '$2.35/GPU-hr ($0.10 over $2.25)')
    return (not d1) or (not d2)


def extract_arithmetic_claims(text: str) -> list[ArithmeticClaim]:
    """Extract explicit local `Principal ... (Delta over/under Baseline)` claims for exact Decimal check."""
    s = normalize_text(text)
    if not s:
        return []
    claims: list[ArithmeticClaim] = []

    # Process sentence by sentence (never cross sentence boundaries)
    for sent in _STRONG_BOUNDARY_RE.split(s):
        st = sent.strip()
        if not st:
            continue

        # 1. English comparisons (supports coordinated parentheticals: '$2.35 ($0.10 over $2.25 and $0.15 below $2.50)')
        en_matches = list(_EN_DELTA_BASE_RE.finditer(st))
        if en_matches:
            # Locate all money tokens in the sentence
            all_money = list(re.finditer(_EN_MONEY_PAT, st, re.I))
            for cm in en_matches:
                # Skip if approximate modifier or range immediately around comparison
                local_ctx = st[max(0, cm.start() - 18) : min(len(st), cm.end() + 18)]
                if _APPROX_MARKER_RE.search(local_ctx) or re.search(r"(?i)\b(?:tax|pre-tax|after-tax|discount|average)\b", local_ctx):
                    continue
                d_parsed = _parse_money_str(cm.group("delta"))
                b_parsed = _parse_money_str(cm.group("base"))
                if not d_parsed or not b_parsed or not _units_compatible(d_parsed[1], b_parsed[1]):
                    continue
                dir_w = cm.group("dir").lower()
                sign = +1 if any(k in dir_w for k in ("over", "above", "higher", "more")) else -1

                # Find the principal immediately preceding this comparison (or before the opening '(' of a coordinated group!)
                search_end = cm.start()
                paren_open = st.rfind("(", 0, cm.start())
                paren_close = st.rfind(")", 0, cm.start())
                if paren_open != -1 and paren_open > paren_close:
                    # Inside parentheses: principal is right before '('
                    search_end = paren_open

                # Collect ALL preceding compatible money tokens in the same sentence before `search_end`.
                # If ANY preceding amount satisfies `P == B + sign * D` (e.g. `$500,000 once $35,200 tariff and $24,800 rigging are added ($18,000 over $482,000)`),
                # select that matching principal cleanly; otherwise bind the nearest preceding principal within 12 tokens!
                cand_principals: list[tuple[re.Match[str], Decimal, str]] = []
                for mm in all_money:
                    if mm.end() <= search_end:
                        if any(prev.start() <= mm.start() < prev.end() for prev in en_matches if prev.start() < cm.start()):
                            continue
                        pp = _parse_money_str(mm.group(0))
                        if pp and _units_compatible(pp[1], b_parsed[1]):
                            cand_principals.append((mm, pp[0], pp[1]))
                if not cand_principals:
                    continue
                expected_p = b_parsed[0] + d_parsed[0] * sign
                matching = [c for c in cand_principals if c[1] == expected_p]
                if matching:
                    chosen_m, chosen_p, chosen_u = matching[-1]
                else:
                    chosen_m, chosen_p, chosen_u = cand_principals[-1]
                    gap_tokens = st[chosen_m.end() : search_end].split()
                    if len(gap_tokens) > 12:
                        continue
                claims.append(
                    ArithmeticClaim(
                        principal=chosen_p,
                        baseline=b_parsed[0],
                        delta=d_parsed[0],
                        sign=sign,
                        unit=chosen_u,
                        span=st[chosen_m.start() : cm.end()].strip(),
                    )
                )

        # 2. Chinese comparisons ('报价2.35美元，比2.10目标高0.10')
        zh_matches = list(_ZH_DELTA_BASE_RE.finditer(st))
        if zh_matches:
            all_zh_money = list(re.finditer(_ZH_MONEY_PAT, st))
            for cm in zh_matches:
                local_ctx = st[max(0, cm.start() - 12) : min(len(st), cm.end() + 12)]
                if _APPROX_MARKER_RE.search(local_ctx) or re.search(r"税前|税后|含税|不含税|均价", local_ctx):
                    continue
                d_parsed = _parse_money_str(cm.group("delta"))
                b_parsed = _parse_money_str(cm.group("base"))
                if not d_parsed or not b_parsed or not _units_compatible(d_parsed[1], b_parsed[1]):
                    continue
                dir_w = cm.group("dir")
                sign = +1 if any(k in dir_w for k in ("高", "超", "贵", "多")) else -1
                search_end = cm.start()
                paren_open = max(st.rfind("(", 0, cm.start()), st.rfind("（", 0, cm.start()))
                paren_close = max(st.rfind(")", 0, cm.start()), st.rfind("）", 0, cm.start()))
                if paren_open != -1 and paren_open > paren_close:
                    search_end = paren_open
                cand_zh: list[tuple[re.Match[str], Decimal, str]] = []
                for mm in all_zh_money:
                    if mm.end() <= search_end:
                        if any(prev.start() <= mm.start() < prev.end() for prev in zh_matches if prev.start() < cm.start()):
                            continue
                        pp = _parse_money_str(mm.group(0))
                        if pp and _units_compatible(pp[1], b_parsed[1]):
                            cand_zh.append((mm, pp[0], pp[1]))
                if not cand_zh:
                    continue
                expected_p = b_parsed[0] + d_parsed[0] * sign
                matching = [c for c in cand_zh if c[1] == expected_p]
                if matching:
                    chosen_m, chosen_p, chosen_u = matching[-1]
                else:
                    chosen_m, chosen_p, chosen_u = cand_zh[-1]
                    if len(st[chosen_m.end() : search_end]) > 24:
                        continue
                claims.append(
                    ArithmeticClaim(
                        principal=chosen_p,
                        baseline=b_parsed[0],
                        delta=d_parsed[0],
                        sign=sign,
                        unit=chosen_u,
                        span=st[chosen_m.start() : cm.end()].strip(),
                    )
                )

    return claims


def check_arithmetic_sanity(reply_text: str) -> list[BindingViolation]:
    """Flag explicit `Principal != Baseline + sign * Delta` arithmetic contradictions."""
    violations: list[BindingViolation] = []
    for cl in extract_arithmetic_claims(reply_text):
        if cl.sign not in (-1, 1) or cl.delta < 0:
            continue
        actual = cl.principal - cl.baseline
        claimed = cl.delta * cl.sign
        if abs(actual - claimed) > cl.tolerance:
            violations.append(
                BindingViolation(
                    rule="delta_baseline_mismatch",
                    value=_dec_str(claimed),
                    expected=_dec_str(actual),
                    source_span=f"P={_dec_str(cl.principal)}, B={_dec_str(cl.baseline)}",
                    reply_span=cl.span,
                )
            )
    return violations


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------
def check_bindings(
    *,
    reply: str,
    facts: str = "",
    must: list[str] | str | None = None,
    memory_or_preference: str = "",
    user_request: str = "",
    recipient_profile: str = "",
    system_role: str = "",
    original_reply: str = "",
    strict_clock_closed_world: bool = True,
    enable_day_time: bool = True,
    enable_polarity: bool = True,
    enable_unsupported_clock_code: bool = True,
    enable_arithmetic: bool = True,
) -> dict[str, Any]:
    """Run all deterministic Proximity Binding Guards on a single reply.

    Evidence hierarchy (Codex audit §1):
      - Establish bindings (`Day-Time`, `Direction-Polarity`): `facts`, `must`, `original_reply`
      - Authorize clock/code existence: `facts`, `must`, `original_reply`, `memory_or_preference`,
        `user_request`, `recipient_profile`, `system_role`
    Never concatenates unrelated source fields before extracting local bindings!
    """
    rep = (reply or "").strip()
    if not rep:
        return {
            "passed": True,  # Empty reply fails completeness/coverage, not contradiction
            "violations": [],
            "advisory_clocks": [],
            "violation_rules": [],
            "guard_version": BINDING_GUARD_VERSION,
        }

    must_list: list[str] = []
    if isinstance(must, str):
        if must.strip():
            must_list = [must.strip()]
    elif isinstance(must, list):
        must_list = [str(x).strip() for x in must if str(x).strip()]

    binding_sources = [t for t in [facts, *must_list, original_reply] if t and t.strip()]
    auth_sources = [
        t
        for t in [facts, *must_list, original_reply, memory_or_preference, user_request, recipient_profile, system_role]
        if t and t.strip()
    ]

    violations: list[BindingViolation] = []
    advisory_clocks: list[BindingViolation] = []
    if enable_day_time and binding_sources:
        violations.extend(check_day_time_bindings(binding_sources, rep))
    if enable_polarity and binding_sources:
        violations.extend(check_polarity_bindings(binding_sources, rep))
    if enable_unsupported_clock_code and auth_sources:
        h_v, adv_v = check_unsupported_clocks_and_codes(
            auth_sources, rep, strict_clock_closed_world=strict_clock_closed_world
        )
        violations.extend(h_v)
        advisory_clocks.extend(adv_v)
    if enable_arithmetic:
        violations.extend(check_arithmetic_sanity(rep))

    rules = sorted({v.rule for v in violations})
    return {
        "passed": len(violations) == 0,
        "violations": [v.to_dict() for v in violations],
        "advisory_clocks": [v.to_dict() for v in advisory_clocks],
        "violation_rules": rules,
        "guard_version": BINDING_GUARD_VERSION,
    }


def check_item_bindings(
    item: dict[str, Any],
    reply: str,
    *,
    strict_clock_closed_world: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper taking a PAV-Bench item dict directly.

    Uses `strict_clock_closed_world=False` by default on State -> Reply authoring items so clean
    newly proposed round follow-up deadlines (`by 5 pm`, `今晚18点前`) stay advisory while
    presuppositional (`the 09:00 call`) and non-5-minute (`18:01`) fabrications hard-fail.
    """
    inp = item.get("input", {})
    spec = item.get("eval_spec", {})
    return check_bindings(
        reply=reply,
        facts=inp.get("facts", ""),
        must=spec.get("must", []),
        memory_or_preference=inp.get("memory_or_preference", ""),
        user_request=inp.get("user_request", ""),
        recipient_profile=inp.get("recipient_profile", ""),
        system_role=inp.get("system_role", ""),
        strict_clock_closed_world=strict_clock_closed_world,
    )
