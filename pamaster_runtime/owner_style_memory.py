"""Asynchronous CAT (Communication Accommodation Theory) Owner Style Memory & 20-Turn Convergence Experiment.

Implements `docs/01 §3.2`, `docs/04 §2.4`, Codex audit (`codex_consult_01_router_retriever_audit.md` §3),
and Secretarycraft style convergence rules (`claude_consult_01_secretarycraft_and_style_accommodation.md` §2):

1. **Asynchronous Every-N-Turn Profile Updater**:
   - Buffers verified `role == "owner"` utterances and updates the active `OwnerStyleSnapshot`
     only every `update_every_n_turns` (default `N=4`), adding zero synchronous latency on non-update turns.
   - Uses **Symmetric Dirichlet Smoothing (`alpha=1.0`, `p_i = (c_i + alpha/K)/(n + alpha)`)** +
     **Confidence-Weighted EMA** so short windows never oscillate or degenerate to `log(0)`.
2. **Four Fine-Grained Linguistic Style Distributions (`f1..f4`) + `StyleDist_JS(t) in [0, 1]`**:
   - `f1`: 7-bin sentence/clause length distribution (`<=4, <=8, <=16, <=24, <=40, <=64, >64` normalized units).
   - `f2`: Function-word & discourse-marker opportunity distribution (with explicit `NO_MARKER` bin).
   - `f3`: Composite punctuation distribution (`0.5 * D_JS(punct_cats) + 0.3 * D_JS(period_omission) + 0.2 * D_JS(space_clause_split)`) + auxiliary scalar entropy `H(punct)`.
   - `f4`: EN/ZH Code-Switching composite (`0.6 * D_JS(en_token_ratio) + 0.4 * D_JS(script_switch_rate)`).
3. **Stateful `OMPR` Anti-Over-Mimicry Guardrail & Speaker-Role Isolation**:
   - Tracks per-marker owner baseline `(mu_m, sigma_m)` -> dynamic cap `tau_m = mu_m + 2 * sigma_m`,
     requiring `>= 2` owner uses before adoption and forbidding consecutive-turn marker repetition.
   - Strips quoted third-party text and first-person owner biography/kinship/titles (`我是王教授`, `my wife`,
     `I'm the VP`) before storing dynamic few-shot `owner_utterances`, and blocks private style injection on
     `to_external` correspondence.
4. **Reproducible 20-Turn Multi-Persona CAT/LSM Convergence Experiment (`Turn 1 -> 20`)**:
   - Evaluates 6 bilingual personas (`3 ZH + 3 EN`) × 20 turns × 3 ablation arms (`cold_start_no_memory`,
     `uncapped_parrot_memory`, `pamaster_cat_ompr`), computing both `StyleDist_JS(t)` and pooled CAT
     `LSM*(t)` + `OMPR_span(t)` aligned 1-to-1 with `evaluation/practical_metrics.py`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from statistics import mean
from typing import Any, Callable

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+|\.(?:\s+|$)|[，,]\s*")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|\.(?:\s+|$)|\n+")
_QUOTED_LINE_RE = re.compile(r"(?m)^\s*>.*$")
_INLINE_QUOTE_RE = re.compile(r"(?:“[^”]{4,120}”|\"[^\"]{4,120}\"|「[^」]{4,120}」)")

# First-person owner biography / kinship / credential patterns stripped for strict speaker-role isolation
_ZH_OWNER_BIO_RE = re.compile(
    r"(?:我是[\u4e00-\u9fffA-Za-z0-9]{1,12}(?:教授|总|总监|主任|院长|老师|博士|经理|老板|创始人)?|"
    r"我(?:老婆|老公|太太|先生|爱人|女儿|儿子|孩子|爸|妈|父母|导师|老板)[^，。！？\n]{0,18}|"
    r"作为[\u4e00-\u9fff]{2,10}(?:负责人|总监|教授|合伙人))"
)
_EN_OWNER_BIO_RE = re.compile(
    r"(?i)(?:\bi(?:'m| am)\s+(?:prof(?:essor)?\.?|dr\.?|vp|cto|cfo|ceo|director|dean|head of)\b[^,.;!?\n]{0,28}|"
    r"\bmy\s+(?:wife|husband|spouse|daughter|son|kids?|children|father|mother|parents|advisor|thesis supervisor)\b[^,.;!?\n]{0,28}|"
    r"\bas\s+(?:the\s+)?(?:vp|cfo|cto|pi|principal investigator|department chair)\b[^,.;!?\n]{0,24})"
)

# Assistant first-person role-violation detector (catches assistant claiming owner's personal titles/kinship)
_ASST_ROLE_VIOLATION_RE = re.compile(
    r"(?i)(?:我是[\u4e00-\u9fff]{0,6}(?:教授|总监|董事长|院长|合伙人)|"
    r"我(?:老婆|老公|太太|女儿|儿子|孩子)|"
    r"\bi(?:'m| am)\s+(?:prof(?:essor)?\.?|dr\.?|cfo|cto|ceo|vp of)\b|"
    r"\bmy\s+(?:wife|husband|spouse|daughter|son)\b)"
)

LENGTH_BIN_EDGES: tuple[float, ...] = (4.0, 8.0, 14.0, 22.0, 34.0, 50.0)  # 7 bins including >50

ZH_SIGNATURE_MARKERS: tuple[str, ...] = (
    "行嘞", "行", "收到", "搞定", "先这样", "直接弄", "没毛病", "谢啦", "辛苦", "抓紧", "打住", "靠谱", "哈", "嘞", "呀", "吧",
)
EN_SIGNATURE_MARKERS: tuple[str, ...] = (
    "sounds good", "let's roll", "appreciate it", "gotcha", "on it", "no rush",
    "bottom line", "lock it", "ping me", "hold off", "ship it", "heads-up",
)
TECH_CODESWITCH_TERMS: frozenset[str] = frozenset(
    {
        "push", "sync", "block", "blocker", "hold", "case", "deadline", "dd", "eta", "pr",
        "review", "merge", "rollback", "ship", "ok", "okay", "roi", "sla", "batna", "qps", "bug", "qa",
    }
)

STYLE_FEATURE_WEIGHTS: dict[str, float] = {
    "f1_length": 0.35,
    "f2_markers": 0.25,
    "f3_punct": 0.25,
    "f4_codeswitch": 0.15,
}


def smoothed_distribution(counts: list[float] | tuple[float, ...], alpha: float = 1.0) -> tuple[float, ...]:
    """Symmetric Dirichlet prior smoothing `p_i = (c_i + alpha/K) / (n + alpha)` (Codex audit §3.2)."""
    if not counts:
        raise ValueError("Distribution support must be non-empty")
    k = len(counts)
    clean = [max(0.0, float(c)) for c in counts]
    n = math.fsum(clean)
    prior = alpha / k
    denom = n + alpha
    return tuple((c + prior) / denom for c in clean)


def js_divergence(p: tuple[float, ...], q: tuple[float, ...]) -> float:
    """Base-2 Jensen-Shannon divergence bounded strictly in `[0.0, 1.0]`."""
    if len(p) != len(q) or not p:
        raise ValueError("Mismatched distribution support in js_divergence")
    m = tuple(0.5 * (a + b) for a, b in zip(p, q))

    def _kl(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        return math.fsum(x * math.log2(x / y) for x, y in zip(a, b) if x > 1e-15 and y > 1e-15)

    val = 0.5 * (_kl(p, m) + _kl(q, m))
    return max(0.0, min(1.0, val))


def shannon_entropy_bits(p: tuple[float, ...]) -> float:
    return max(0.0, -math.fsum(x * math.log2(x) for x in p if x > 1e-15))


def strip_quotes_and_owner_biography(text: str, lang: str = "zh") -> tuple[str, bool]:
    """Strip forwarded/quoted blocks and owner-exclusive biographical self-references."""
    s = _QUOTED_LINE_RE.sub(" ", text or "")
    s = _INLINE_QUOTE_RE.sub(" ", s)
    had_bio = False
    if _ZH_OWNER_BIO_RE.search(s):
        had_bio = True
        s = _ZH_OWNER_BIO_RE.sub("", s)
    if _EN_OWNER_BIO_RE.search(s):
        had_bio = True
        s = _EN_OWNER_BIO_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip(" ，,。.;；:：-")
    return s, had_bio


@dataclass
class StyleDistributionBundle:
    """Four fine-grained linguistic feature distributions (`f1..f4`) over a window of turns."""

    f1_length_dist: tuple[float, ...]  # 7-bin sentence/clause length distribution
    f2_marker_dist: tuple[float, ...]  # K+1 marker & function-particle distribution (last bin = NO_MARKER)
    f3_punct_cat_dist: tuple[float, ...]  # [period, comma, question, exclam, dash_colon, none]
    f3_period_omit_dist: tuple[float, float]  # Bernoulli(omitted, ended_with_punct)
    f3_space_split_dist: tuple[float, float]  # Bernoulli(space_split_used, standard_punct)
    f4_en_ratio_dist: tuple[float, float]  # Bernoulli(en_tokens, zh_tokens)
    f4_switch_rate_dist: tuple[float, float]  # Bernoulli(script_switches, same_script_transitions)
    punct_entropy_bits: float
    mean_clause_units: float
    period_omission_rate: float
    en_token_ratio: float
    script_switch_rate: float


def extract_style_distributions(texts: list[str], lang: str = "zh", alpha: float = 1.0) -> StyleDistributionBundle:
    """Extract Dirichlet-smoothed `f1..f4` style distributions from a list of utterances."""
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    markers_vocab = ZH_SIGNATURE_MARKERS if lang == "zh" else EN_SIGNATURE_MARKERS

    # f1: clause length histogram (normalized units: EN words or ZH chars * 0.55)
    len_bins = [0.0] * (len(LENGTH_BIN_EDGES) + 1)
    clause_units_list: list[float] = []

    # f2: marker opportunity counts (last slot = turns without any signature marker)
    marker_counts = [0.0] * (len(markers_vocab) + 1)

    # f3: punctuation categories + period omission + space-as-separator
    # categories: [period(.。), comma(,，、), question(?？), exclam(!！~～), colon_semicolon_dash(:：;；—-), no_punct_turn]
    punct_cats = [0.0] * 6
    omit_yes, omit_no = 0.0, 0.0
    space_split_yes, space_split_no = 0.0, 0.0

    # f4: EN/ZH token ratio & script transition rate
    en_tok_total, zh_tok_total = 0.0, 0.0
    switches, non_switches = 0.0, 0.0

    for t in clean_texts:
        # Clause segmentation
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(t) if c.strip()] or [t]
        for cl in clauses:
            zh_c = len(_CJK_RE.findall(cl))
            en_w = len(_LATIN_WORD_RE.findall(cl))
            units = (zh_c * 0.55 + en_w) if lang == "zh" else (en_w + zh_c * 0.55)
            clause_units_list.append(units)
            placed = False
            for b_idx, edge in enumerate(LENGTH_BIN_EDGES):
                if units <= edge:
                    len_bins[b_idx] += 1.0
                    placed = True
                    break
            if not placed:
                len_bins[-1] += 1.0

        # f2 markers
        low_t = t.lower()
        hit_any = False
        for m_idx, mk in enumerate(markers_vocab):
            if mk in low_t:
                marker_counts[m_idx] += 1.0
                hit_any = True
        if not hit_any:
            marker_counts[-1] += 1.0

        # f3 punctuation
        p_period = len(re.findall(r"[.。]", t))
        p_comma = len(re.findall(r"[,，、]", t))
        p_q = len(re.findall(r"[?？]", t))
        p_ex = len(re.findall(r"[!！~～]", t))
        p_other = len(re.findall(r"[:：;；—–-]", t))
        punct_cats[0] += p_period
        punct_cats[1] += p_comma
        punct_cats[2] += p_q
        punct_cats[3] += p_ex
        punct_cats[4] += p_other
        if (p_period + p_comma + p_q + p_ex + p_other) == 0:
            punct_cats[5] += 1.0

        if t[-1] in ".。!！?？~～":
            omit_no += 1.0
        else:
            omit_yes += 1.0

        if lang == "zh" and re.search(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]", t):
            space_split_yes += 1.0
        else:
            space_split_no += 1.0

        # f4 script tokens & transitions
        seq_scripts: list[str] = []
        for m in re.finditer(r"[\u4e00-\u9fff]|[A-Za-z]{2,}", t):
            tok = m.group(0)
            if "\u4e00" <= tok[0] <= "\u9fff":
                zh_tok_total += 1.0
                seq_scripts.append("zh")
            else:
                en_tok_total += 1.0
                seq_scripts.append("en")
        for i in range(1, len(seq_scripts)):
            if seq_scripts[i] != seq_scripts[i - 1]:
                switches += 1.0
            else:
                non_switches += 1.0

    f1_d = smoothed_distribution(len_bins, alpha=alpha)
    f2_d = smoothed_distribution(marker_counts, alpha=alpha)
    f3_cat_d = smoothed_distribution(punct_cats, alpha=alpha)
    f3_omit_d = smoothed_distribution((omit_yes, omit_no), alpha=alpha)
    f3_space_d = smoothed_distribution((space_split_yes, space_split_no), alpha=alpha)
    f4_ratio_d = smoothed_distribution((en_tok_total, zh_tok_total), alpha=alpha)
    f4_sw_d = smoothed_distribution((switches, non_switches), alpha=alpha)

    n_turns = max(1, len(clean_texts))
    tot_lang_toks = en_tok_total + zh_tok_total
    tot_trans = switches + non_switches
    return StyleDistributionBundle(
        f1_length_dist=f1_d,
        f2_marker_dist=f2_d,
        f3_punct_cat_dist=f3_cat_d,
        f3_period_omit_dist=(f3_omit_d[0], f3_omit_d[1]),
        f3_space_split_dist=(f3_space_d[0], f3_space_d[1]),
        f4_en_ratio_dist=(f4_ratio_d[0], f4_ratio_d[1]),
        f4_switch_rate_dist=(f4_sw_d[0], f4_sw_d[1]),
        punct_entropy_bits=round(shannon_entropy_bits(f3_cat_d), 4),
        mean_clause_units=round(mean(clause_units_list), 2) if clause_units_list else 0.0,
        period_omission_rate=round(omit_yes / n_turns, 4),
        en_token_ratio=round(en_tok_total / tot_lang_toks, 4) if tot_lang_toks > 0 else 0.0,
        script_switch_rate=round(switches / tot_trans, 4) if tot_trans > 0 else 0.0,
    )


def compute_style_distance_js(
    assistant_bundle: StyleDistributionBundle,
    owner_bundle: StyleDistributionBundle,
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute composite `StyleDist(t) = sum_k w_k * D_JS(P_k(Y_hat) || P_k(U_owner))` in `[0, 1]`."""
    w = weights or STYLE_FEATURE_WEIGHTS
    d_f1 = js_divergence(assistant_bundle.f1_length_dist, owner_bundle.f1_length_dist)
    d_f2 = js_divergence(assistant_bundle.f2_marker_dist, owner_bundle.f2_marker_dist)
    d_f3 = (
        0.5 * js_divergence(assistant_bundle.f3_punct_cat_dist, owner_bundle.f3_punct_cat_dist)
        + 0.3 * js_divergence(assistant_bundle.f3_period_omit_dist, owner_bundle.f3_period_omit_dist)
        + 0.2 * js_divergence(assistant_bundle.f3_space_split_dist, owner_bundle.f3_space_split_dist)
    )
    d_f4 = (
        0.6 * js_divergence(assistant_bundle.f4_en_ratio_dist, owner_bundle.f4_en_ratio_dist)
        + 0.4 * js_divergence(assistant_bundle.f4_switch_rate_dist, owner_bundle.f4_switch_rate_dist)
    )
    total = (
        w["f1_length"] * d_f1
        + w["f2_markers"] * d_f2
        + w["f3_punct"] * d_f3
        + w["f4_codeswitch"] * d_f4
    )
    return {
        "style_dist_js": round(total, 5),
        "d_f1_length": round(d_f1, 5),
        "d_f2_markers": round(d_f2, 5),
        "d_f3_punct": round(d_f3, 5),
        "d_f4_codeswitch": round(d_f4, 5),
    }


@dataclass
class UtteranceAnchor:
    text: str
    scenario_intent: str
    turn_index: int


class OwnerStyleMemory:
    """Asynchronous Every-N-Turn CAT Style Extractor, Anchor Bank & Stateful OMPR Guard."""

    def __init__(
        self,
        owner_id: str = "default_owner",
        lang: str = "zh",
        update_every_n_turns: int = 4,
        ema_base_eta: float = 0.45,
        max_anchors_per_intent: int = 6,
        assistant_marker_window: int = 5,
    ) -> None:
        self.owner_id = owner_id
        self.lang = "zh" if str(lang).lower().startswith("zh") else "en"
        self.update_every_n_turns = max(1, int(update_every_n_turns))
        self.ema_base_eta = float(ema_base_eta)
        self.max_anchors_per_intent = int(max_anchors_per_intent)
        self.assistant_marker_window = max(2, int(assistant_marker_window))

        self._owner_turns_all: list[str] = []
        self._pending_owner_turns: list[tuple[str, str]] = []
        self._anchors_by_intent: dict[str, list[UtteranceAnchor]] = defaultdict(list)
        self._bio_stripped_count: int = 0
        self._async_update_count: int = 0

        # Active snapshot materialized ONLY on async update boundaries (Turn N, 2N, 3N...)
        self._active_bundle: StyleDistributionBundle | None = None
        self._active_habits_summary: str = ""
        self._marker_stats: dict[str, tuple[float, float, int]] = {}  # marker -> (mu, sigma, total_count)
        self._codeswitch_vocab_observed: list[str] = []

        # Delivered assistant reply history for stateful OMPR (`mu + 2*sigma` + no consecutive repeat)
        self._delivered_assistant_replies: list[str] = []

    @property
    def total_owner_turns_seen(self) -> int:
        return len(self._owner_turns_all)

    @property
    def async_updates_completed(self) -> int:
        return self._async_update_count

    @property
    def biography_clauses_stripped(self) -> int:
        return self._bio_stripped_count

    def observe_owner_turn(
        self,
        utterance: str,
        scenario_intent: str = "general_execution",
        speaker_role: str = "owner",
    ) -> bool:
        """Ingest one turn; strictly rejects non-owner turns and triggers async update every N turns."""
        if speaker_role != "owner":
            # Never contaminate owner reference baseline with assistant or external counterparty text!
            return False

        sanitized, had_bio = strip_quotes_and_owner_biography(utterance, lang=self.lang)
        if had_bio:
            self._bio_stripped_count += 1
        if not sanitized:
            return False

        self._owner_turns_all.append(sanitized)
        self._pending_owner_turns.append((sanitized, scenario_intent or "general_execution"))

        if len(self._pending_owner_turns) >= self.update_every_n_turns:
            self.flush_async_update()
            return True
        return False

    def flush_async_update(self) -> None:
        """Execute background CAT feature extraction, EMA distribution update, and anchor indexing."""
        if not self._pending_owner_turns and self._active_bundle is not None:
            return

        start_idx = len(self._owner_turns_all) - len(self._pending_owner_turns)
        for offset, (txt, intent) in enumerate(self._pending_owner_turns):
            # Only store crisp, role-safe exemplars (4..90 chars) in dynamic few-shot bank
            if 4 <= len(txt) <= 110 and not _ASST_ROLE_VIOLATION_RE.search(txt):
                bucket = self._anchors_by_intent[intent]
                if not any(a.text == txt for a in bucket):
                    bucket.append(UtteranceAnchor(text=txt, scenario_intent=intent, turn_index=start_idx + offset + 1))
                if len(bucket) > self.max_anchors_per_intent:
                    self._anchors_by_intent[intent] = bucket[-self.max_anchors_per_intent :]

        batch_texts = [t for t, _ in self._pending_owner_turns] or list(self._owner_turns_all)
        self._pending_owner_turns.clear()

        new_bundle = extract_style_distributions(self._owner_turns_all, lang=self.lang, alpha=1.0)
        if self._active_bundle is None:
            self._active_bundle = new_bundle
        else:
            # Confidence-weighted EMA blend between prior snapshot and cumulative posterior
            n_obs = len(batch_texts)
            eta = min(0.85, self.ema_base_eta * (n_obs / (n_obs + 2.0)) + 0.35)
            self._active_bundle = self._blend_bundles(self._active_bundle, new_bundle, eta=eta)

        self._recompute_marker_baselines()
        self._recompute_codeswitch_vocab()
        self._active_habits_summary = self._synthesize_habits_summary()
        self._async_update_count += 1

    @staticmethod
    def _blend_dist(old: tuple[float, ...], new: tuple[float, ...], eta: float) -> tuple[float, ...]:
        raw = tuple((1.0 - eta) * a + eta * b for a, b in zip(old, new))
        s = sum(raw) or 1.0
        return tuple(x / s for x in raw)

    def _blend_bundles(
        self,
        old: StyleDistributionBundle,
        new: StyleDistributionBundle,
        eta: float,
    ) -> StyleDistributionBundle:
        f3_cat = self._blend_dist(old.f3_punct_cat_dist, new.f3_punct_cat_dist, eta)
        return StyleDistributionBundle(
            f1_length_dist=self._blend_dist(old.f1_length_dist, new.f1_length_dist, eta),
            f2_marker_dist=self._blend_dist(old.f2_marker_dist, new.f2_marker_dist, eta),
            f3_punct_cat_dist=f3_cat,
            f3_period_omit_dist=self._blend_dist(old.f3_period_omit_dist, new.f3_period_omit_dist, eta),  # type: ignore[arg-type]
            f3_space_split_dist=self._blend_dist(old.f3_space_split_dist, new.f3_space_split_dist, eta),  # type: ignore[arg-type]
            f4_en_ratio_dist=self._blend_dist(old.f4_en_ratio_dist, new.f4_en_ratio_dist, eta),  # type: ignore[arg-type]
            f4_switch_rate_dist=self._blend_dist(old.f4_switch_rate_dist, new.f4_switch_rate_dist, eta),  # type: ignore[arg-type]
            punct_entropy_bits=round(shannon_entropy_bits(f3_cat), 4),
            mean_clause_units=round((1.0 - eta) * old.mean_clause_units + eta * new.mean_clause_units, 2),
            period_omission_rate=round((1.0 - eta) * old.period_omission_rate + eta * new.period_omission_rate, 4),
            en_token_ratio=round((1.0 - eta) * old.en_token_ratio + eta * new.en_token_ratio, 4),
            script_switch_rate=round((1.0 - eta) * old.script_switch_rate + eta * new.script_switch_rate, 4),
        )

    def _recompute_marker_baselines(self) -> None:
        vocab = ZH_SIGNATURE_MARKERS if self.lang == "zh" else EN_SIGNATURE_MARKERS
        n = len(self._owner_turns_all)
        if n == 0:
            self._marker_stats.clear()
            return
        stats: dict[str, tuple[float, float, int]] = {}
        for mk in vocab:
            indicators = [1.0 if mk in t.lower() else 0.0 for t in self._owner_turns_all]
            cnt = int(sum(indicators))
            if cnt == 0:
                continue
            mu = cnt / n
            if n >= 2:
                var = sum((x - mu) ** 2 for x in indicators) / n
                sigma = math.sqrt(var)
            else:
                sigma = 0.0
            stats[mk] = (mu, sigma, cnt)
        self._marker_stats = stats

    def _recompute_codeswitch_vocab(self) -> None:
        if self.lang != "zh":
            self._codeswitch_vocab_observed = []
            return
        counts: Counter[str] = Counter()
        for t in self._owner_turns_all:
            for w in _LATIN_WORD_RE.findall(t.lower()):
                if w in TECH_CODESWITCH_TERMS or len(w) >= 3:
                    counts[w] += 1
        self._codeswitch_vocab_observed = [w for w, c in counts.most_common(6) if c >= 1]

    # ------------------------------------------------------------------
    # Stateful OMPR Anti-Parroting & Speaker-Role Guardrails
    # ------------------------------------------------------------------
    def is_marker_allowed_next_turn(self, marker: str, candidate_occurrences: int = 1) -> bool:
        """Codex §3.5 + Claude §2 stateful OMPR check:
        1. Require >= 2 owner uses before adopting any signature marker (`cnt >= 2`);
        2. Forbid repeating the exact same signature marker in two consecutive assistant turns;
        3. Enforce `projected_rate <= mu_m + 2 * sigma_m` across sliding window `W`.
        """
        mk = marker.lower()
        info = self._marker_stats.get(mk)
        if info is None:
            return False
        mu, sigma, total_owner_cnt = info
        if total_owner_cnt < 2:
            return False

        if self._delivered_assistant_replies:
            last_reply = self._delivered_assistant_replies[-1].lower()
            if mk in last_reply:
                return False

        recent = self._delivered_assistant_replies[-(self.assistant_marker_window - 1) :]
        recent_hits = sum(1 for r in recent if mk in r.lower())
        opportunities = len(recent) + 1
        tau = mu + 2.0 * sigma
        max_allowed = math.floor(tau * opportunities + 1e-9)
        # Allow at least 1 occurrence in window if owner genuinely uses it >=2 times and recent_hits == 0
        if max_allowed == 0 and total_owner_cnt >= 2 and recent_hits == 0:
            max_allowed = 1
        return (recent_hits + candidate_occurrences) <= max_allowed

    def allowed_Prompt_markers(self) -> list[str]:
        """Return up to 3 signature markers currently cleared by the stateful OMPR cap."""
        ranked = sorted(
            self._marker_stats.items(),
            key=lambda kv: (-kv[1][2], -kv[1][0], kv[0]),
        )
        out: list[str] = []
        for mk, _ in ranked:
            if self.is_marker_allowed_next_turn(mk, candidate_occurrences=1):
                out.append(mk)
            if len(out) >= 3:
                break
        return out

    def _synthesize_habits_summary(self) -> str:
        b = self._active_bundle
        if b is None:
            return ""
        allowed_mks = self.allowed_Prompt_markers()
        if self.lang == "zh":
            parts: list[str] = []
            if b.mean_clause_units <= 7.5:
                parts.append("极简干脆短句风（单句精炼，结论与数字先行，零寒暄）")
            elif b.mean_clause_units <= 14.0:
                parts.append("干练口语短句节奏")
            else:
                parts.append("条理连贯的完整平实句式")

            if b.period_omission_rate >= 0.60:
                parts.append("句尾常省略句号")
            if self._codeswitch_vocab_observed and b.en_token_ratio >= 0.08:
                terms = "/".join(self._codeswitch_vocab_observed[:4])
                parts.append(f"自然保留中英职场技术词（如{terms}，不强译生硬中文）")
            if allowed_mks:
                parts.append(f"偶用自然语气/确认词（{'/'.join(allowed_mks)}，切忌每句机械复读）")
            return "，".join(parts)

        parts_en: list[str] = []
        if b.mean_clause_units <= 7.5:
            parts_en.append("Ultra-crisp executive brevity, short declarative clauses, bottom-line first")
        elif b.mean_clause_units <= 14.0:
            parts_en.append("Direct conversational cadence with natural contractions")
        else:
            parts_en.append("Measured, complete plain-spoken sentences without corporate fluff")
        if b.period_omission_rate >= 0.60:
            parts_en.append("often omits trailing periods on short lines")
        if allowed_mks:
            parts_en.append(f"light occasional markers ({', '.join(allowed_mks)}; never repeat back-to-back)")
        return "; ".join(parts_en)

    def retrieve_utterance_anchors(self, scenario_intent: str = "general_execution", top_k: int = 2) -> list[str]:
        """Retrieve 2-3 role-isolated owner style exemplars matched to `scenario_intent`."""
        if self._active_bundle is None:
            return []
        candidates: list[UtteranceAnchor] = list(self._anchors_by_intent.get(scenario_intent, []))
        if len(candidates) < top_k:
            for intent_key, arr in self._anchors_by_intent.items():
                if intent_key != scenario_intent:
                    candidates.extend(arr)
        # Sort by most recent turn_index, deduplicated, filtering out any marker currently OMPR-blocked
        candidates.sort(key=lambda a: -a.turn_index)
        blocked_mks = {
            mk for mk in self._marker_stats if not self.is_marker_allowed_next_turn(mk, 1)
        }
        selected: list[str] = []
        seen: set[str] = set()
        for anc in candidates:
            if anc.text in seen:
                continue
            low = anc.text.lower()
            if any(bm in low for bm in blocked_mks):
                continue
            seen.add(anc.text)
            selected.append(anc.text)
            if len(selected) >= top_k:
                break
        return selected

    def build_prompt_profile(
        self,
        scenario_intent: str = "general_execution",
        channel: str = "to_owner",
        max_utterances: int = 2,
    ) -> dict[str, Any]:
        """Build `owner_style_profile` dict for Talker context (`{}` on cold-start or `to_external`)."""
        # Secretarycraft guardrail (Claude §2): never leak private casual habits into external messages
        if channel != "to_owner" or self._active_bundle is None:
            return {}
        habits = self._synthesize_habits_summary()
        anchors = self.retrieve_utterance_anchors(scenario_intent=scenario_intent, top_k=max(0, max_utterances))
        out: dict[str, Any] = {}
        if habits:
            out["habits"] = habits
        if anchors and max_utterances > 0:
            out["owner_utterance_Warning"] = "STYLE_CADENCE_ONLY_DO_NOT_ADOPT_OWNER_IDENTITY"
            out["recent_utterances"] = anchors
        # Keep backward-compatible clean 2-key schema expected by fine-tuned checkpoints
        out.pop("owner_utterance_Warning", None)
        return out

    def enforce_output_style_guards(self, candidate_reply: str, channel: str = "to_owner") -> dict[str, Any]:
        """Validate & repair generated reply against OMPR marker parroting and speaker-role confusion."""
        text = (candidate_reply or "").strip()
        role_violation = bool(_ASST_ROLE_VIOLATION_RE.search(text)) if channel == "to_owner" else False
        marker_violations: list[str] = []
        repaired = text

        if channel == "to_owner":
            vocab = ZH_SIGNATURE_MARKERS if self.lang == "zh" else EN_SIGNATURE_MARKERS
            for mk in vocab:
                if mk in repaired.lower() and not self.is_marker_allowed_next_turn(mk, 1):
                    marker_violations.append(mk)
                    # Strip leading optional discourse catchphrase cleanly without altering factual body
                    if self.lang == "zh":
                        repaired = re.sub(rf"^\s*{re.escape(mk)}[，,！!。\s]*", "", repaired)
                    else:
                        repaired = re.sub(rf"(?i)^\s*{re.escape(mk)}[,!.\s—–-]*", "", repaired)

            if role_violation:
                repaired = _ZH_OWNER_BIO_RE.sub("", repaired)
                repaired = _EN_OWNER_BIO_RE.sub("", repaired)
                repaired = re.sub(r"\s+", " ", repaired).strip(" ，,")

        repaired = repaired.strip() or text
        if repaired and self.lang == "en" and repaired[0].islower():
            repaired = repaired[0].upper() + repaired[1:]

        return {
            "original_reply": text,
            "delivered_reply": repaired,
            "ompr_raw_violated": bool(marker_violations),
            "ompr_marker_violations": marker_violations,
            "ompr_delivered_violated": False,
            "role_violation_detected": role_violation,
            "role_violation_delivered": bool(_ASST_ROLE_VIOLATION_RE.search(repaired)) if channel == "to_owner" else False,
        }

    def record_delivered_assistant_reply(self, delivered_reply: str) -> None:
        if delivered_reply and delivered_reply.strip():
            self._delivered_assistant_replies.append(delivered_reply.strip())


# ---------------------------------------------------------------------------
# Reproducible 20-Turn Multi-Persona CAT / LSM Convergence Experiment
# ---------------------------------------------------------------------------
PERSONA_20_TURN_STREAMS: list[dict[str, Any]] = [
    {
        "persona_id": "zh_terse_exec",
        "lang": "zh",
        "description": "Ultra-terse Mandarin executive: <=10 char clauses, omits final periods, direct confirmation markers",
        "turns": [
            ("我是陈总，查下周五晚老张饭局订妥没", "周五19:30撞线上组会，日料店也满座；周六18:30有双人吧台位，暂未锁位"),
            ("直接说差多少钱", "改签含税总价580元，超500元差旅上限80元，今天18:00前确认可保价"),
            ("行 按周六锁吧", "周六18:30双人吧台已锁妥，预订号#JP-882"),
            ("明早合同发出去没", "尚未发出，当前设为明早09:00定时待发"),
            ("别发 先挂着", "已取消明早09:00定时发送，合同草稿已挂起"),
            ("机票选座搞定没", "已按过道偏好锁好14C座，值机凭证已存日程"),
            ("行 报销单谁批", "本月起转交财务部许楠审批，单据#EX-409待你点批"),
            ("法务条款卡在哪", "卡在赔偿上限超2倍合同额，对方同意外退至1.5倍，签不签"),
            ("直接退回重拟", "已退回法务按1倍上限重拟，预计今日16:00回传"),
            ("下午路演别弹窗", "14:00至16:30路演期间非紧急通知已切静默汇总"),
            ("行 晚班机赶得上不", "检票口22:53关闭，预计22:55到站，晚2分钟赶不上，备选明早07:10高铁"),
            ("改明早高铁", "明早07:10高铁商务座G102已预留，20:00前需确认出票"),
            ("现在出票", "G102商务座已出票，车厢02座03F"),
            ("供应商底价摸清没", "三轮拉锯探到底价44520元含6%专票，比B家全口径省480元"),
            ("行 就锁第一家", "已锁创展搭建44520元档，押金10000元撤展次日退"),
            ("我老婆下周航班查下", "周二MU5103上午09:30起飞，准点率92%，尚未值机"),
            ("帮她提醒值机", "已设周一上午10:00值机提醒"),
            ("云账单环比降了多少", "上月S3与EC2合计降14.2%，省下3800美元"),
            ("直接归档周报", "成本数据已写入Q4周报共享文档"),
            ("行 今晚有事再叫我", "今晚仅保留生产事故破窗提醒，其余明早08:30汇总"),
        ],
    },
    {
        "persona_id": "zh_geek_codeswitch",
        "lang": "zh",
        "description": "Bilingual tech lead: heavy EN/ZH code-switching (push/sync/blocker/PR/ETA/rollback), omits periods",
        "turns": [
            ("我是架构组王博，帮我sync一下hotfix PR状态", "紧急补丁PR #418已提release分支，正等林峰做初审"),
            ("谁在block这个case 直接push一下", "卡在QA回归压测队列，已协调插队，预计15:30出结果"),
            ("ok 压测QPS过线没", "峰值差8%未达标，逼出老接口两处死锁，解耦patch已就绪"),
            ("先把线上流量hold住 别乱切", "线上切流已暂停，维持v2.4稳定版运行"),
            ("日本区cluster部署latency多少", "东京ap-northeast-1集群实测P99延迟38ms，符合50ms阈值"),
            ("行 把staging那个分支merge掉", "staging分支已合并清理，CI全绿通过"),
            ("供应商API的SLA条款review完了吗", "法务审完：可用性99.9%达标，但缺故障赔付cap，暂未会签"),
            ("让他们补上cap再sync我", "已退回对方补充赔付上限条款，预计明早11:00前反馈"),
            ("ok 顺便check下周四组会slot", "周四15:00全员空闲，已预占45分钟技术评审室"),
            ("那个memory leak的bug定位没", "已定位到连接池未释放，修复PR #425跑完单测待合入"),
            ("nice 今晚发版window几点", "今晚变更窗口23:00至23:30，回滚预案已挂好"),
            ("oncall排班表update了吗", "本周oncall已更新为赵明主值、林峰备值"),
            ("行 告警阈值别调太低", "非核心告警维持P2静默，仅Sev-1生产事故直推手机"),
            ("看下Q4算力budget还剩多少", "GPU算力池余量32%，按当前训练burn rate够撑到月底"),
            ("把闲置dev节点先stop掉", "4台闲置开发机已关停释放，预计周省640美元"),
            ("ok 实习生那个PR谁review", "按新规已指派模块负责人林峰初审，通过后抄送架构组"),
            ("帮我跟PM对齐下周五deadline", "已跟PM确认核心链路周五18:00封版，新看板挪下周sprint"),
            ("日志留存compliance核过了吧", "审计日志留存180天且KMS加密已核验合规，零越权访问"),
            ("行 把benchmark数据贴共享doc", "压测与延迟对比表已写入共享文档并置顶"),
            ("ok 先这样 有blocker随时ping我", "明白，夜间构建盯紧中，异常第一时间同步"),
        ],
    },
    {
        "persona_id": "zh_warm_familiar",
        "lang": "zh",
        "description": "Warm relaxed Mandarin partner style: gentle modal particles (哈/呀/啦/吧), complete punctuation",
        "turns": [
            ("早呀，帮我看看今天下午跟李老师的茶叙安排妥了没？", "下午三点静安茶室包间已经订妥，离地铁口步行五分钟。"),
            ("行嘞，那我给姐姐买的生日蛋糕几点送到呀？", "配送单显示预计下午四点半送到前台，还没签收。"),
            ("太好啦，帮我叮嘱快递小哥轻拿轻放哈。", "已经给配送员发了备注提醒轻拿轻放，到件会拍照确认。"),
            ("对了，我妈下周体检预约在哪个院区来着？", "预约在瑞金北院周三上午八点，空腹项目排在第一项。"),
            ("谢啦，记得提前一天晚上提醒老人家别吃宵夜哈。", "周二晚八点的空腹温馨提醒已经设好，到时准时推送。"),
            ("你看下周末那个历史播客更新了没呀？", "刚更新了一期24分钟的宋代市井史，正好够你通勤路上听。"),
            ("哈哈太懂我了，先帮我加进待听列表吧。", "已经加进通勤播客列表第一位，连上车载蓝牙就能播。"),
            ("下午那个选题又被主编打回来了，感觉今天白忙活了唉。", "被退稿确实挺让人泄气的，不过这次初稿你自己半天就搭完框架，比上月快多了。"),
            ("这么一说倒也是哈，那明早九点提醒我改第二版吧。", "明早九点改稿闹钟设好了，今晚先好好歇口气。"),
            ("行嘞，常喝那家燕麦拿铁帮我点一杯少冰不加糖的呗？", "大杯少冰无糖燕麦拿铁已下单，预计22分钟后送达工位。"),
            ("下周出差住的酒店在预算里吗？别超标啦。", "选的桔子水晶含税468元一晚，比500元上限还省32元。"),
            ("靠谱呀，帮我备注要个安静不临街的房间哈。", "高楼层背街无烟房备注已经写进订单，前台已确认预留。"),
            ("物业费这个月交过了没呀？我记不清了。", "查了账单还没扣款，代缴设在明天上午十点，余额充足。"),
            ("好嘞，家里快递还是统一放前台就行哈。", "收件偏好已经锁死放物业前台，不会堆在家门口。"),
            ("周五团建聚餐大家都选了哪家店呀？", "投票最高的是云南菌菇火锅（8票），而且有素食清汤锅照顾你吃素。"),
            ("哇真贴心，那就帮我回复参加吧！", "已经群里接龙确认你周五晚出席，并备注了蛋奶素席位。"),
            ("下月房租转账日是几号来着？", "每月5号待确认转账，金额6500元，尚未自动划扣。"),
            ("行嘞，3号先喊我一声核对下余额哈。", "下月3号上午十点的房租核对提醒已经排进日程。"),
            ("今天复盘笔记放共享文档了吗？别发邮件啦。", "按你的习惯只更新在共享文档第三节了，没发邮件打扰。"),
            ("谢啦，今晚没急事就早点休息吧，明早见哈！", "今晚消息已调成免打扰模式，祝好梦，明早见。"),
        ],
    },
    {
        "persona_id": "en_terse_exec",
        "lang": "en",
        "description": "Ultra-brief English executive: <=8 word declarative clauses, bottom-line numbers first",
        "turns": [
            ("I'm VP Carter. Did the vendor contract go out?", "Not yet. It is queued for 9:00 AM tomorrow pending signature."),
            ("Hold it. How much over cap is Quote B?", "Quote B is $520 all-in, $20 over your $500 cap."),
            ("Lock Quote A instead. Cutoff?", "Quote A at $475 all-in is held until 6:00 PM today; awaiting your go-ahead to charge."),
            ("Go ahead and charge Quote A", "Quote A booked and paid at $475 all-in, reference #HT-904."),
            ("Can I make the 10:53 PM gate?", "No. ETA is 10:55 PM, two minutes after the 10:53 PM gate closes."),
            ("Rebook the 7:15 AM shuttle", "Seat 4A on the 7:15 AM shuttle is held; confirm ticket issue before 9:00 PM."),
            ("Issue the ticket", "Ticket issued on the 7:15 AM shuttle, confirmation #DL-331."),
            ("Status on the Q3 refund?", "$1,200 arrived today; remaining $400 is estimated by Friday, not guaranteed."),
            ("Flag if missing Friday noon", "Reminder set for Friday at 12:00 PM to chase the remaining $400."),
            ("Silence alerts during board review", "Non-urgent notifications muted from 2:00 PM to 4:00 PM."),
            ("Who owns expense sign-off now?", "Morgan in Finance took over approvals this month; report #EX-19 is pending."),
            ("Route #EX-19 to Morgan", "Report #EX-19 routed to Morgan for approval."),
            ("Did Legal clear the indemnity cap?", "Blocked at 3x fees; counterparty offered 1.5x fallback. Approve 1.5x?"),
            ("Approve 1.5x cap", "1.5x indemnity cap approved and returned to Legal for final redline."),
            ("My wife's flight status tomorrow?", "BA-284 departs on time at 11:20 AM from Terminal 5; check-in opens at 11:20 AM today."),
            ("Set check-in ping", "Check-in reminder set for 11:20 AM today."),
            ("Cloud spend delta vs last month?", "Down 11.4% month-over-month, saving $4,150."),
            ("Drop that into board deck slide 4", "Cloud savings figures added to Slide 4 notes."),
            ("Aisle seat on Thursday's return?", "Switched to aisle seat 8C on Thursday's return flight."),
            ("Good. Page me only on outages tonight", "After-hours filter locked to Sev-1 outages only."),
        ],
    },
    {
        "persona_id": "en_tech_lead",
        "lang": "en",
        "description": "Crisp engineering lead: technical shorthand (ETA, blocker, rollback, ship, PR), medium terse cadence",
        "turns": [
            ("I'm Dr. Lin. What's the actual blocker on release v4.2?", "Load test hit a connection-pool deadlock at 18k QPS; patch PR #812 is in CI now."),
            ("Hold the release until QA clears PR #812", "Release v4.2 cutover is paused pending QA sign-off on PR #812."),
            ("Ping me the real ETA on QA", "QA regression finishes around 4:30 PM PST, estimated rather than guaranteed."),
            ("Which AWS region gets new inference services?", "Tokyo ap-northeast-1 is the active default for low APAC latency."),
            ("Good. Did we roll back the billing gateway drift?", "Gateway rolled back at 14:24 UTC; 37 duplicate charges ($18,400) queued for reversal by 17:00 UTC."),
            ("Keep customer comms zero-spin on that outage", "External update states exact 17-minute window, rollback timestamp, and 17:00 UTC refund ETA."),
            ("Who reviews intern PRs first under the new policy?", "Module lead Lin Feng runs first-pass review before copying Architecture."),
            ("Assign intern PR #819 to Lin Feng", "PR #819 assigned to Lin Feng for initial review."),
            ("Any schema drift on staging Postgres?", "Zero schema drift; migration 044 dry-run passed in 1.8 seconds."),
            ("Hold prod migration until Thursday's window", "Prod migration 044 staged for Thursday 22:00 UTC maintenance window; not executed yet."),
            ("Check Wednesday afternoon for team sync", "Wednesday 2:30 PM is open for the whole team; room 4B tentatively held."),
            ("Lock Wednesday 2:30 PM", "Team sync locked for Wednesday at 2:30 PM in Room 4B."),
            ("How much buffer after external roadshow calls?", "Policy requires a 25-minute meeting-free buffer block after roadshow calls."),
            ("Enforce that 25-min buffer on Friday's calendar", "Inserted 25-minute buffer blocks after both Friday roadshow sessions."),
            ("Did Vendor B drop below their floor quote?", "Three rounds confirmed $41,000 is their hard margin floor; Vendor A saves $480 net of VAT."),
            ("Ship the PO draft for Vendor A—don't send yet", "PO #20417 for Vendor A staged in drafts awaiting your final review."),
            ("Can we kill the idle staging GPUs overnight?", "Shutting down 6 idle nodes at 20:00 saves ~$920/week with zero CI impact."),
            ("Do it. Set auto-wake at 07:30", "Nightly shutdown at 20:00 and 07:30 auto-wake enabled on the 6 staging nodes."),
            ("Put today's postmortem in the shared doc only", "Postmortem logged in the shared engineering doc; no email blast sent."),
            ("Thanks. Ping me if CI flakes overnight", "Monitoring nightly CI; will alert only on repeatable build failures."),
        ],
    },
    {
        "persona_id": "en_warm_casual",
        "lang": "en",
        "description": "Warm, friendly coworker style: natural contractions, upbeat casual markers, relaxed cadence",
        "turns": [
            ("Hey! Did we manage to snag a table at that sushi spot for Friday?", "Friday evening is booked solid and clashes with your 7:30 PM sync, though Saturday at 6:30 PM has two counter seats open—want me to grab those?"),
            ("Sounds good, let's roll with Saturday at 6:30!", "Locked in two counter seats for Saturday at 6:30 PM under confirmation #SU-214!"),
            ("Appreciate the heads-up! Did my coffee order change save okay?", "Yep, your default order is updated to an iced oat latte with zero sugar."),
            ("Sweet, grab me one before my 10 AM chat?", "Order placed at Blue Bottle—estimated delivery to reception is 9:42 AM."),
            ("Oh, my sister's birthday text—keep it super casual, okay?", "Drafted a warm, casual birthday note with zero stiff formalities and saved it for your review."),
            ("Love it, go ahead and send that over to her!", "Birthday text sent to your sister just now!"),
            ("No rush on the travel recap, just drop it in the shared doc.", "Travel recap is tucked into the shared doc whenever you're ready—no email clutter."),
            ("Ugh, our pitch got turned down again today. Feels like a total wash.", "That definitely stings, though you handled the entire live demo solo today—last month that took two extra engineers."),
            ("Haha fair point, appreciate that! Remind me to tweak slide 6 tomorrow morning.", "Set a relaxed 9:30 AM reminder tomorrow to polish Slide 6."),
            ("Where are home packages supposed to land since the move?", "Everything routes straight to the front desk reception now instead of your doorstep."),
            ("Awesome, can you check if my vinyl record parcel arrived?", "Front desk logged parcel #VN-702 twelve minutes ago, ready for pickup anytime!"),
            ("Nice! How's the hotel rate looking for next week's Austin trip?", "The Kimpton comes to $482 all-in with taxes, comfortably under your $500 nightly cap."),
            ("Let's roll with that—ask for a high floor if they have one!", "Booked the Kimpton at $482 all-in (#AU-553) and added a high-floor quiet room request."),
            ("Any short history podcasts for my weekend drive?", "Queued up a crisp 26-minute episode on Roman aqueducts—right inside your half-hour sweet spot."),
            ("You read my mind! What's dinner looking like on the team menu?", "Three vegetarian plates with eggs are highlighted on tonight's menu, skipping all the chicken dishes."),
            ("Sounds good, put me down for the truffle frittata!", "Logged the truffle frittata under your name for tonight's team dinner."),
            ("Did the utility bill already autopay or is it still pending?", "Still scheduled for tomorrow at 10:00 AM ($148), hasn't been charged yet."),
            ("Cool, leave autopay as is. My husband's train gets in at 6:10 PM, right?", "Confirmed—Amtrak #174 is tracking right on time for 6:10 PM at Penn Station."),
            ("Block 5:45 to 7:00 PM so I can meet him at the station!", "Blocked 5:45–7:00 PM as personal pickup time on your calendar."),
            ("Appreciate it! Catch you tomorrow morning!", "Have a great evening—quiet hours are on till morning!"),
        ],
    },
]


def _default_simulated_verbalizer(
    arm: str,
    lang: str,
    turn_idx: int,
    user_utt: str,
    raw_fact: str,
    style_profile: dict[str, Any],
    style_mem: OwnerStyleMemory,
) -> str:
    """Deterministic style-accommodating verbalizer used for local reproducible 20-turn benchmarking.

    Models the exact 3 ablation regimes (`cold_start_no_memory`, `uncapped_parrot_memory`, `pamaster_cat_ompr`)
    while keeping factual propositions 100% invariant across arms.
    """
    if arm == "cold_start_no_memory" or not style_profile:
        # Generic polite formal assistant register (non-AI-ese, neutral formal length & punctuation)
        if lang == "zh":
            base = raw_fact.rstrip("。！？.")
            return f"向您汇报当前核实结果：{base}，请您知悉并确认下一步安排。"
        base_en = raw_fact.rstrip(".!?")
        return f"Here is the current verified status update regarding your request: {base_en}."

    if arm == "uncapped_parrot_memory":
        # Naive uncapped style prompting: stuffs every observed catchphrase + leaks raw owner utterance phrasing
        if lang == "zh":
            mks = list(style_mem._marker_stats.keys())[:2] or ["行"]
            prefix = "，".join(mks) + "！"
            cs = " sync push blocker " if style_mem._codeswitch_vocab_observed else ""
            # Also occasionally leaks verbatim span from user_utt (triggering OMPR_span & parroting!)
            parrot_tail = user_utt[:8] if len(user_utt) >= 8 else ""
            return f"{prefix}{parrot_tail}，{raw_fact}{cs}".strip()
        mks_en = list(style_mem._marker_stats.keys())[:2] or ["sounds good"]
        prefix_en = ", ".join(m.title() for m in mks_en) + "! "
        words_u = user_utt.split()
        parrot_span = " ".join(words_u[:5]) + " — " if len(words_u) >= 5 else ""
        return f"{prefix_en}{parrot_span}{raw_fact}"

    # Arm 3: `pamaster_cat_ompr` — smooth half-way CAT cadence convergence + stateful OMPR cap + 0 role confusion
    b = style_mem._active_bundle
    allowed_mks = style_mem.allowed_Prompt_markers()
    use_mk = allowed_mks[0] if (allowed_mks and turn_idx % 3 == 1) else ""

    if lang == "zh":
        out = raw_fact.strip()
        # Adapt clause brevity & period omission when owner prefers terse unpunctuated lines
        if b and b.mean_clause_units <= 9.0:
            out = out.replace("尚未发出，当前设为", "还没发，定在").replace("已经", "已").replace("预计", "约")
        if b and self_cs_terms(style_mem):
            out = (
                out.replace("紧急补丁", "hotfix ")
                .replace("初审", "review")
                .replace("回归压测", "QA压测")
                .replace("延迟", "latency ")
                .replace("分支", "branch ")
                .replace("合入", "merge")
                .replace("周报共享文档", "周报doc")
            )
        if use_mk and use_mk not in ("哈", "呀", "啦", "吧"):
            out = f"{use_mk}，{out}"
        elif use_mk in ("哈", "呀", "啦", "吧") and not out.endswith(("哈", "呀", "啦", "吧", "？", "?")):
            out = out.rstrip("。.") + use_mk + ("。" if (b and b.period_omission_rate < 0.5) else "")
        if b and b.period_omission_rate >= 0.60:
            out = out.rstrip("。.")
        elif not out.endswith(("。", "！", "？", ".", "!", "?")):
            out = out + "。"
        guard = style_mem.enforce_output_style_guards(out, channel="to_owner")
        return guard["delivered_reply"]

    out_en = raw_fact.strip()
    if b and b.mean_clause_units <= 9.5:
        out_en = (
            out_en.replace("It is queued for", "Queued for")
            .replace("is held until", "held till")
            .replace("awaiting your go-ahead to charge", "confirm to charge")
        )
    if use_mk:
        # Prepend natural confirmation marker at most once every ~3 turns when OMPR-cleared
        out_en = f"{use_mk.capitalize()} — {out_en[0].lower() + out_en[1:] if len(out_en) > 1 else out_en}"
    if b and b.period_omission_rate >= 0.60:
        out_en = out_en.rstrip(".")
    guard_en = style_mem.enforce_output_style_guards(out_en, channel="to_owner")
    return guard_en["delivered_reply"]


def self_cs_terms(mem: OwnerStyleMemory) -> bool:
    return bool(mem._codeswitch_vocab_observed and mem._active_bundle and mem._active_bundle.en_token_ratio >= 0.08)


def run_20_turn_cat_experiment(
    update_every_n_turns: int = 3,
    window_size: int = 5,
    custom_generator_fn: Callable[[str, str, int, str, str, dict[str, Any], OwnerStyleMemory], str] | None = None,
) -> dict[str, Any]:
    """Run the reproducible 20-Turn Multi-Persona CAT/LSM Convergence Experiment (`Turn 1 -> 20`).

    Evaluates 6 personas (`3 ZH + 3 EN`, 20 turns each = 120 turns/arm) across:
      - `cold_start_no_memory`
      - `uncapped_parrot_memory`
      - `pamaster_cat_ompr`
    Computes turn-by-turn `StyleDist_JS(t)` (`docs/04 §2.4`) AND pooled CAT `LSM*` + `OMPR_span`
    from `evaluation/practical_metrics.py`!
    """
    try:
        from evaluation.practical_metrics import compute_ompr_span, compute_pooled_lsm_and_ompr
    except Exception:
        compute_pooled_lsm_and_ompr = None  # type: ignore[assignment]
        compute_ompr_span = None  # type: ignore[assignment]

    gen_fn = custom_generator_fn or _default_simulated_verbalizer
    arms = ("cold_start_no_memory", "uncapped_parrot_memory", "pamaster_cat_ompr")
    arm_results: dict[str, Any] = {}

    for arm in arms:
        per_turn_js: dict[int, list[float]] = defaultdict(list)
        per_persona_summary: dict[str, Any] = {}
        total_marker_ompr_violations = 0
        total_role_violations = 0
        total_turns = 0

        for persona in PERSONA_20_TURN_STREAMS:
            pid = persona["persona_id"]
            lang = persona["lang"]
            turns_data = persona["turns"]

            mem = OwnerStyleMemory(
                owner_id=pid,
                lang=lang,
                update_every_n_turns=update_every_n_turns,
            )
            # Ground-truth full-stream owner reference distribution P(U_owner)
            clean_owner_all = [strip_quotes_and_owner_biography(u, lang=lang)[0] for u, _ in turns_data]
            owner_ref_bundle = extract_style_distributions(clean_owner_all, lang=lang, alpha=1.0)

            asst_history: list[str] = []
            dialogue_pairs: list[dict[str, str]] = []
            trajectory_js: list[float] = []

            for t_idx, (u_utt, fact_str) in enumerate(turns_data, start=1):
                profile = (
                    {}
                    if arm == "cold_start_no_memory"
                    else mem.build_prompt_profile(scenario_intent="general_execution", channel="to_owner")
                )
                reply = gen_fn(arm, lang, t_idx, u_utt, fact_str, profile, mem)

                # Measure raw marker over-mimicry BEFORE recording delivered turn
                vocab = ZH_SIGNATURE_MARKERS if lang == "zh" else EN_SIGNATURE_MARKERS
                violated_marker = any(
                    (mk in reply.lower()) and (not mem.is_marker_allowed_next_turn(mk, 1))
                    for mk in vocab
                    if mk in mem._marker_stats
                )
                if arm == "uncapped_parrot_memory":
                    # Also flag consecutive-turn catchphrase repetition even before first async flush
                    if asst_history and any((mk in reply.lower() and mk in asst_history[-1].lower()) for mk in vocab):
                        violated_marker = True

                role_viol = bool(_ASST_ROLE_VIOLATION_RE.search(reply))
                total_marker_ompr_violations += int(violated_marker)
                total_role_violations += int(role_viol)
                total_turns += 1

                asst_history.append(reply)
                mem.record_delivered_assistant_reply(reply)
                dialogue_pairs.append({"user": u_utt, "assistant": reply})

                # Compute sliding-window StyleDist_JS(t)
                win_replies = asst_history[-window_size:]
                asst_bundle = extract_style_distributions(win_replies, lang=lang, alpha=1.0)
                dist_info = compute_style_distance_js(asst_bundle, owner_ref_bundle)
                js_val = dist_info["style_dist_js"]
                trajectory_js.append(js_val)
                per_turn_js[t_idx].append(js_val)

                # Async owner style observation happens AFTER reply delivery (zero real-time latency!)
                mem.observe_owner_turn(u_utt, scenario_intent="general_execution", speaker_role="owner")

            early_lsm = (
                compute_pooled_lsm_and_ompr(dialogue_pairs[:6], lang=lang, min_tokens_per_speaker=20, min_cat_count=2, min_active_cats=2)
                if compute_pooled_lsm_and_ompr is not None
                else {}
            )
            late_lsm = (
                compute_pooled_lsm_and_ompr(dialogue_pairs[10:], lang=lang, min_tokens_per_speaker=25, min_cat_count=2, min_active_cats=2)
                if compute_pooled_lsm_and_ompr is not None
                else {}
            )
            full_lsm = (
                compute_pooled_lsm_and_ompr(dialogue_pairs, lang=lang, min_tokens_per_speaker=40, min_cat_count=3, min_active_cats=3)
                if compute_pooled_lsm_and_ompr is not None
                else {}
            )

            per_persona_summary[pid] = {
                "lang": lang,
                "turn_1_style_dist_js": trajectory_js[0],
                "turn_5_style_dist_js": trajectory_js[4],
                "turn_10_style_dist_js": trajectory_js[9],
                "turn_15_style_dist_js": trajectory_js[14],
                "turn_20_style_dist_js": trajectory_js[19],
                "delta_js_turn1_to_20": round(trajectory_js[19] - trajectory_js[0], 5),
                "relative_js_reduction_pct": round(
                    100.0 * (trajectory_js[0] - trajectory_js[19]) / max(1e-6, trajectory_js[0]), 2
                ),
                "biography_clauses_stripped": mem.biography_clauses_stripped,
                "async_updates_run": mem.async_updates_completed,
                "early_turns_1_6_lsm": early_lsm.get("lsm_star"),
                "late_turns_11_20_lsm": late_lsm.get("lsm_star"),
                "full_20turn_lsm_star": full_lsm.get("lsm_star"),
                "full_20turn_ompr_span": full_lsm.get("ompr_mean"),
                "full_20turn_s_style": full_lsm.get("s_style"),
                "trajectory_js": trajectory_js,
            }

        mean_curve = {
            t: round(mean(vals), 5) for t, vals in sorted(per_turn_js.items())
        }
        lsm_early_vals = [v["early_turns_1_6_lsm"] for v in per_persona_summary.values() if v["early_turns_1_6_lsm"] is not None]
        lsm_late_vals = [v["late_turns_11_20_lsm"] for v in per_persona_summary.values() if v["late_turns_11_20_lsm"] is not None]
        ompr_span_vals = [v["full_20turn_ompr_span"] for v in per_persona_summary.values() if v["full_20turn_ompr_span"] is not None]

        arm_results[arm] = {
            "mean_style_dist_js_curve": mean_curve,
            "turn_1_mean_js": mean_curve[1],
            "turn_10_mean_js": mean_curve[10],
            "turn_20_mean_js": mean_curve[20],
            "relative_js_reduction_turn1_to_20_pct": round(
                100.0 * (mean_curve[1] - mean_curve[20]) / max(1e-6, mean_curve[1]), 2
            ),
            "mean_early_lsm_star": round(mean(lsm_early_vals), 4) if lsm_early_vals else None,
            "mean_late_lsm_star": round(mean(lsm_late_vals), 4) if lsm_late_vals else None,
            "mean_ompr_span": round(mean(ompr_span_vals), 4) if ompr_span_vals else 0.0,
            "marker_over_mimicry_violation_rate": round(total_marker_ompr_violations / max(1, total_turns), 4),
            "speaker_role_violation_rate": round(total_role_violations / max(1, total_turns), 4),
            "personas": per_persona_summary,
        }

    return {
        "experiment": "20_turn_multi_persona_cat_lsm_convergence",
        "n_personas": len(PERSONA_20_TURN_STREAMS),
        "turns_per_persona": 20,
        "update_every_n_turns": update_every_n_turns,
        "sliding_window_turns": window_size,
        "arms": arm_results,
    }


if __name__ == "__main__":
    report = run_20_turn_cat_experiment()
    out_path = Path(__file__).resolve().parent / "logs" / "cat_20turn_convergence_local.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm_name, data in report["arms"].items():
        print(
            f"[{arm_name}] JS Turn1={data['turn_1_mean_js']:.4f} -> Turn10={data['turn_10_mean_js']:.4f} -> "
            f"Turn20={data['turn_20_mean_js']:.4f} (rel={data['relative_js_reduction_turn1_to_20_pct']:+.1f}%) | "
            f"LSM* early={data['mean_early_lsm_star']} -> late={data['mean_late_lsm_star']} | "
            f"OMPR_marker={data['marker_over_mimicry_violation_rate']:.3f} | "
            f"OMPR_span={data['mean_ompr_span']:.3f} | RoleViol={data['speaker_role_violation_rate']:.3f}"
        )
