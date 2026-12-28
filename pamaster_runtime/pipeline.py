"""End-to-End PAmaster Talker-Reasoner Runtime Pipeline (`docs/01`, `docs/06`, `docs/07`).

Integrates:
  1. `TacticOperatorBank` (`data/tactic_operator_bank.json`)
  2. `PragmaticRouter` + `ContactCooldownStore` (3D Dual-Channel Router + `OP-08` Circuit Breaker + Cooldown)
  3. `CrossLingualMemoryRetriever` (4-way ZH/EN/Code-Switch Memory Retriever + Lifecycle Supersession Gate)
  4. `OwnerStyleMemory` (Asynchronous Every-N-Turn CAT Extractor + Stateful `OMPR` + Role-Confusion Guard)
  5. `ContextAssembler` (`<=1024`-Token Standardized Context & `reply_rewrite` Truth-Condition Extractor)
  6. Post-generation `verify_and_finalize_reply` (4-D Modality & Anchor Invariance + Zero-AI-ese + OMPR/Role Guards)
  7. Control-Plane Latency Profiler `benchmark_control_plane_latency()` (`T_ctrl` in ms for `@efficiency-eng`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
import re
from statistics import mean, median
import time
from typing import Any, Callable

from .assembler import (
    AssembledContext,
    ContextAssembler,
    ExtractedTruthState,
    build_pre_generation_slot_checklist,
    extract_named_list_head_entities,
    extract_truth_state_from_reply,
    order_and_dedupe_truth_anchors,
)
from .cooldown import ContactCooldownStore
from .owner_style_memory import OwnerStyleMemory
from .retriever import CrossLingualMemoryRetriever, MemoryRecord, RetrievalHit
from .router import PragmaticRouter, RouteDecision, RouteRequest
from .tactic_bank import TacticOperatorBank


@dataclass
class PipelineTurnResult:
    route_decision: RouteDecision
    retrieved_memories: list[RetrievalHit]
    assembled_context: AssembledContext
    control_plane_latency_ms: float
    ordered_truth_anchors: tuple[str, ...] = ()
    pre_generation_slot_checklist: str = ""
    generated_reply: str | None = None
    verification_report: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Sub-0.04ms Deterministic CPU Pass-1 Micro-Repair & Intro-Only Drop Detector
# ---------------------------------------------------------------------------
_LEAD_AI_FLUFF_RE = re.compile(
    r"(?i)^\s*(?:"
    r"(?:(?:certainly|sure(?: thing)?|of course|absolutely|great question)[!,. ]*|"
    r"i(?:'d| would) be (?:more than )?happy to[^.!?\n]{0,55}[.!?]\s*|"
    r"i can certainly help(?: you)? with that[!,. ]*)+|"
    r"(?:here is (?:a |the )?(?:summary|breakdown|draft|response) (?:for you|you can send)\s*[:.]\s*)|"
    r"(?:好的[，,！!。\s]*没问题[，,！!。\s]*|好的[，,！!]\s*(?:我已经为您|已为您|下面为您)(?:查询|整理|汇总|草拟)[^：:。！0-9\n]{0,18}[：:]\s*|"
    r"好的[，,！!]\s*(?=(?:我|已|马上|下面))|没问题[，,！!]\s*(?=(?:我|已))|当然可以[，,！!。\s]*|"
    r"非常乐意为您[^：:。！0-9\n]{0,22}[：:。！]?\s*)"
    r")"
)
_ZH_PROCEDURAL_SEARCH_OPENER_RE = re.compile(
    r"^\s*我(?:来|先)?为您(?:重新)?(?:搜索|查找|查询|推荐|整理|核实)(?:一下)?[^。！？\n0-9“\"『「]{0,14}[。！]\s*"
)
_TRAIL_AI_FLUFF_RE = re.compile(
    r"(?i)\s*(?:"
    r"(?:i )?hope (?:this|these) (?:information |details )?(?:helps?|is helpful)[!.]*|"
    r"this information should help you[^.!\n]{0,65}[.!]*|"
    r"(?:please )?(?:let me know|feel free to (?:ask|reach out))(?:\s+if you (?:have any (?:other |further )?questions|need anything else|would like further assistance|need[^.!\n]{0,30}))?[!.]*|"
    r"is there anything else i can (?:help|assist) you with\??|"
    r"希望(?:以上|这些)(?:信息|内容|建议|回复|方案)对您有(?:所)?帮助[。！!]*|"
    r"如有(?:其他|任何)(?:需要|问题|疑问)[，,\s]*请随时(?:告诉我|联系|吩咐)[。！!]*|"
    r"随时为您服务[。！!]*|祝您(?:生活愉快|一切顺利)[。！!]*"
    r")\s*$"
)
_EXT_DRAFT_META_LEAD_RE = re.compile(
    r"(?i)^\s*(?:(?:sure[,!]?\s*|好的[，,！!。]?\s*)?(?:here(?:'s| is) (?:a |the )?(?:message|draft|line|reply|text) you can send|"
    r"you (?:can|could) send (?:this|the following)|"
    r"您可以这样(?:回复|发|说)|建议您这样(?:回复|发)|为您草拟(?:如下|的回复)(?:如下)?|参考(?:回复|文案)如下))\s*[:：\n]\s*"
)
_AS_AN_AI_RE = re.compile(
    r"(?i)(?:\bi(?:'m| am) sorry,\s*but\s+as an ai(?: assistant| language model| text model)?,\s*|"
    r"\bas an ai(?: assistant| language model| text model)?,\s*)"
)
_EN_SERVICE_FOR_YOU_RE = re.compile(
    r"(?i)\b(?:i have (?:checked|compiled|prepared|drafted|summarized) (?:this |the following )?for you[.:,!\s]*|"
    r"here is (?:a |the )?(?:breakdown|summary|draft|response) (?:for you|you can send)[.:,!\s]*)"
)
_ZH_CANNED_HDR_RE = re.compile(r"(?:温馨提示|总结如下|具体情况如下)[：:]\s*|综上所述[，,：:]\s*")
_INLINE_BULLET_SPLIT_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]+|\d{1,2}[.)、])\s+|(?<=\s)(?:[-*•]+|\d{1,2}\.)\s+(?=[A-Z\u4e00-\u9fff“\"'`*])")


def is_first_paragraph_only_drop(
    original_reply: str,
    rewritten_reply: str,
    *,
    lang: str = "en",
) -> bool:
    """Detect `#258` Finding 4B-1 qualitative multi-point / first-paragraph truncation (`v1.3` aligned)."""
    orig = (original_reply or "").strip()
    rew = (rewritten_reply or "").strip()
    if not rew or not orig:
        return False
    try:
        from evaluation.practical_metrics import check_qualitative_completeness

        q_issues = check_qualitative_completeness(orig, rew, lang=lang)
        if "qualitative_multipoint_truncation" in q_issues or "dangling_intro_or_heading" in q_issues:
            return True
    except Exception:
        pass
    if len(orig) <= 500:
        return False
    paras = [p.strip() for p in re.split(r"\n\s*\n", orig) if p.strip()]
    if len(paras) < 2:
        return False
    first_p = re.sub(r"\s+", " ", paras[0]).strip(" :：-")
    rew_norm = re.sub(r"\s+", " ", rew).strip(" .。!！")
    if not first_p or len(rew_norm) > len(first_p) + 25:
        return False
    named_ents = extract_named_list_head_entities("\n".join(paras[1:]), max_entities=6)
    if named_ents and not any(ne.lower() in rew.lower() for ne in named_ents):
        return True
    return rew_norm == first_p.strip(" .。!！")


def _is_safe_to_close_period(text: str, *, original_reply: str = "", source_facts: str = "", lang: str = "en") -> bool:
    """Return True iff `text` is a complete clause missing only terminal `.`/`。` (never a mid-token/mid-clause cutoff)."""
    s = (text or "").strip()
    if not s:
        return False
    # Never close dangling punctuation, hyphens, open brackets/quotes, or truncated comma-digit groups ('16,9', '2021-01-')
    if s.endswith((".", "!", "?", "。", "！", "？", ":", "：", ",", "，", ";", "；", "-", "—", "–", "/", "(", "（", "[", "「", "『", "]")):
        return False
    if re.search(r"(?:\d,\d{1,2}|20\d{2}-\d{1,2}-)$", s):
        return False
    if lang != "zh":
        # Reject trailing prepositions, articles, conjunctions, or unclosed subordinate fragments ("Since you asked...")
        if re.search(
            r"(?i)\b(?:and|or|but|with|to|for|of|in|at|by|from|on|as|if|when|while|since|because|although|though|the|a|an|that|which|who|is|are|was|were)$",
            s,
        ):
            return False
        if re.search(r"(?i)(?:^|[.!?]\s+)(?:since|because|although|though|while|whereas)\b[^,;.!?]+$", s):
            return False
        # At ANY length, reject if final token is an unattested prefix of a longer source word (e.g. 'wee' < 'weekends');
        # on long outputs near generation cap (>= 135 chars), require whole-word attestation in source.
        if original_reply or source_facts:
            m_last = re.search(r"([A-Za-z0-9]+)[*'\")]*$", s)
            if m_last:
                last_tok = m_last.group(1)
                ref_blob = f"{original_reply}\n{source_facts}"
                whole_hit = bool(re.search(rf"(?i)\b{re.escape(last_tok)}\b", ref_blob))
                if not whole_hit:
                    prefix_of_longer = bool(re.search(rf"(?i)\b{re.escape(last_tok)}[A-Za-z0-9]+", ref_blob))
                    if prefix_of_longer or len(s) >= 135:
                        return False
    else:
        if re.search(r"(?:的|了(?=[，,])|和|与|及|或|但|而|在|从|向|对|给|把|被|等(?:待)|以及)$", s):
            return False
    return True


def deterministic_pass1_micro_repair(
    pass1_reply: str,
    *,
    original_reply: str = "",
    source_facts: str = "",
    user_request: str = "",
    lang: str = "en",
    channel: str = "to_owner",
    detail_expand: bool = False,
) -> dict[str, Any]:
    """Zero-GPU (~0.03ms) truth-preserving Pass-1 surface normalizer.

    Repairs ONLY pure surface/formatting defects without inventing or deleting factual content:
      1. Unwraps gratuitous Markdown (`**bold**`, `###` headings, ```` ``` ```` fences, GFM table rows,
         and bullet/numbered lists) into clean semicolon-joined natural prose whenever Markdown is disallowed.
      2. Trims stock AI-ese openers/closers (`Certainly!`, `As an AI,`, `好的，没问题`, `已为您` -> `已`,
         `温馨提示：`, and external draft meta-wrappers).
      3. Repairs punctuation/joiner glitches (`' ; '` -> `'; '`, `':,'` / `':.'` -> `':'`) and closes missing
         terminal `.` / `。` strictly on verified complete clauses (never masking `max_new_tokens` cutoffs or
         `#258` first-paragraph-only intro truncations!).
      4. Enforces strict monotonicity against `evaluation.practical_metrics.evaluate_rewrite_item` (`v1.3`).
    """
    raw = (pass1_reply or "").strip()
    if not raw:
        return {"repaired_reply": raw, "changed": False, "still_needs_gpu_pass2": True, "applied_fixes": ()}

    s = raw
    fixes: list[str] = []

    # Honor explicit caller `detail_expand=True` OR `is_detail_expand_requested(user_request)`
    allow_markdown = bool(detail_expand)
    if not allow_markdown:
        try:
            from evaluation.score_predictions import is_detail_expand_requested

            allow_markdown = is_detail_expand_requested(
                {
                    "lang": lang,
                    "input": {"user_request": user_request, "memory_or_preference": ""},
                }
            )
        except Exception:
            pass

    wants_sendable = channel == "to_external" or any(
        k in (user_request or "").lower()
        for k in ("只给正文", "只给我文案", "能直接发", "just the message", "just the text", "line i can send")
    )
    if wants_sendable and _EXT_DRAFT_META_LEAD_RE.search(s):
        s = _EXT_DRAFT_META_LEAD_RE.sub("", s, count=1).strip().strip('"“”')
        fixes.append("strip_external_draft_preamble")

    if not allow_markdown:
        if "```" in s:
            s = re.sub(r"```[A-Za-z0-9_-]*\n?", " ", s).strip()
            fixes.append("strip_code_fence")
        # Flatten GFM Markdown table rows (`| Col | Val |`) into `Col: Val` lines
        if "|" in s and re.search(r"(?m)^\s*\|.+\|\s*$", s):
            raw_lns = s.splitlines()
            flat_lns: list[str] = []
            for idx_l, ln in enumerate(raw_lns):
                st = ln.strip()
                if st.startswith("|") and st.endswith("|") and st.count("|") >= 2:
                    if re.fullmatch(r"[\|\s:-]+", st):
                        continue
                    if idx_l + 1 < len(raw_lns) and re.fullmatch(r"[\|\s:-]+", raw_lns[idx_l + 1].strip()) and not re.search(r"\d", st):
                        continue
                    cells = [c.strip() for c in st.strip("|").split("|") if c.strip()]
                    if cells:
                        flat_lns.append(": ".join(cells))
                else:
                    flat_lns.append(ln)
            s_tbl = "\n".join(flat_lns).strip()
            if s_tbl and s_tbl != s:
                s = s_tbl
                fixes.append("flatten_md_table")
        if "**" in s:
            s = re.sub(r"\*\*([^*\n]{1,120})\*\*", r"\1", s)
            fixes.append("unwrap_bold_md")
        if re.search(r"(?m)^\s*#{1,6}\s+", s):
            s = re.sub(r"(?m)^\s*#{1,6}\s+(?:\d+\.\s*)?", "", s)
            fixes.append("strip_md_heading")
        # Convert bullet / numbered lists into fluent semicolon-separated prose
        if re.search(r"(?:^|\n)\s*(?:[-*•]+|[1-9][.)、])\s+\S|(?:^|\s)1\.\s+\S.{3,}?(?:\s|；|;)2\.\s+\S|\s\*\s+\S", s):
            s_clean_lead = _LEAD_AI_FLUFF_RE.sub("", s).strip()
            target_for_list = s_clean_lead if s_clean_lead else s
            parts = [p.strip(" \t\r\n;；") for p in _INLINE_BULLET_SPLIT_RE.split(target_for_list) if p.strip(" \t\r\n;；")]
            if len(parts) >= 2:
                sep = "；" if lang == "zh" else "; "
                joined: list[str] = [parts[0]]
                for pt in parts[1:]:
                    if joined[-1].endswith((":", "：")):
                        joined[-1] = f"{joined[-1]} {pt}"
                    elif joined[-1].endswith((".", "!", "?", "。", "！", "？")):
                        joined.append(("" if lang == "zh" else " ") + pt)
                    else:
                        joined.append(sep + pt)
                s = "".join(joined).strip()
                fixes.append("debullet_to_prose")

    # Strip opening AI-ese sycophancy & canned service disclaimers
    cand_no_lead = _LEAD_AI_FLUFF_RE.sub("", s).strip()
    if cand_no_lead != s and len(cand_no_lead) >= (6 if lang == "zh" else 16):
        s = cand_no_lead
        fixes.append("strip_lead_aiese")

    if lang == "zh":
        # Strip pure procedural search announcement when followed by a substantive sentence
        cand_no_search = _ZH_PROCEDURAL_SEARCH_OPENER_RE.sub("", s).strip()
        if cand_no_search != s and len(cand_no_search) >= 12:
            s = cand_no_search
            fixes.append("strip_zh_search_opener")
        # Clean zh_service_for_you & zh_canned_headers without altering action verbs or numbers
        s_zh = re.sub(r"以下是为您(?:整理|草拟|准备|总结)的?[^：:。\n]{0,14}[：:]\s*", "", s)
        s_zh = re.sub(r"为您提供以下", "提供以下", s_zh)
        s_zh = re.sub(r"(?:已经|已)为您", "已", s_zh)
        s_zh = _ZH_CANNED_HDR_RE.sub("", s_zh)
        if s_zh != s and s_zh.strip():
            s = s_zh.strip()
            fixes.append("clean_zh_service_aiese")
    else:
        s_en = _AS_AN_AI_RE.sub("", s)
        s_en = _EN_SERVICE_FOR_YOU_RE.sub("", s_en).strip()
        if s_en != s and len(s_en) >= 16:
            s = s_en
            fixes.append("clean_en_service_aiese")
        if s and s[0].islower():
            s = s[0].upper() + s[1:]

    cand_no_trail = _TRAIL_AI_FLUFF_RE.sub("", s).strip()
    if cand_no_trail != s and len(cand_no_trail) >= (8 if lang == "zh" else 18):
        s = cand_no_trail
        fixes.append("strip_trail_aiese")

    # Clean punctuation & joiner glitches (' ; ' -> '; ', ':,' / ':.' / '：；' -> ':') and collapse multi-spaces
    s_punct = re.sub(r"\s+;\s+", "; ", s)
    s_punct = re.sub(r":\s*[,.;]", ":", s_punct)
    s_punct = re.sub(r"：\s*[，。；;]", "：", s_punct)
    s_punct = re.sub(r"[ \t]{2,}", " ", s_punct)
    s_punct = re.sub(r"\n{2,}", " " if not allow_markdown else "\n\n", s_punct).strip()
    if s_punct != s:
        s = s_punct
        fixes.append("clean_punct_glitch")

    # Close missing terminal punctuation ONLY on verified complete clauses (never masking mid-token cutoffs!)
    if _is_safe_to_close_period(s, original_reply=original_reply, source_facts=source_facts, lang=lang):
        s = s + ("。" if lang == "zh" else ".")
        fixes.append("close_terminal_period")

    intro_drop = is_first_paragraph_only_drop(original_reply, s, lang=lang)

    # Monotonicity safety check via `evaluate_rewrite_item` (`v1.3`) when available
    try:
        from evaluation.practical_metrics import evaluate_rewrite_item

        d_before = evaluate_rewrite_item(
            original_reply=original_reply,
            rewritten_reply=raw,
            source_facts=source_facts,
            user_request=user_request,
            channel=channel,
            lang=lang,
            detail_expand=detail_expand,
        )
        d_after = evaluate_rewrite_item(
            original_reply=original_reply,
            rewritten_reply=s,
            source_facts=source_facts,
            user_request=user_request,
            channel=channel,
            lang=lang,
            detail_expand=detail_expand,
        )
        key_before = (
            int(d_before["invariance_passed"]),
            d_before["anchor_recall"],
            d_before["anchor_precision"],
            -len(d_before["modality_violations"]),
            int(d_before["rew_zero_boilerplate"]),
        )
        key_after = (
            int(d_after["invariance_passed"]),
            d_after["anchor_recall"],
            d_after["anchor_precision"],
            -len(d_after["modality_violations"]),
            int(d_after["rew_zero_boilerplate"]),
        )
        if key_after < key_before:
            s = raw
            d_after = d_before
            fixes.clear()

        dangling_now = (
            intro_drop
            or " ; " in s
            or s.endswith((":", "：", ",", "，", ";", "；", "-", "—"))
            or not s.endswith((".", "!", "?", "。", "！", "？", '"', "'", "”", "’", ")", "）", "]"))
        )
        still_needs_p2 = (not d_after["invariance_passed"]) or (not d_after["rew_zero_boilerplate"]) or dangling_now
    except Exception:
        still_needs_p2 = intro_drop or not s.endswith((".", "!", "?", "。", "！", "？"))

    return {
        "repaired_reply": s,
        "changed": s != raw,
        "still_needs_gpu_pass2": still_needs_p2,
        "intro_only_drop_detected": intro_drop,
        "applied_fixes": tuple(fixes),
    }


class PAmasterPipeline:
    """Complete deployable PAmaster Dual-KB + 3D Router + Cross-Lingual Retriever + CAT Runtime."""

    def __init__(
        self,
        *,
        bank: TacticOperatorBank | None = None,
        cooldown_store: ContactCooldownStore | None = None,
        router: PragmaticRouter | None = None,
        retriever: CrossLingualMemoryRetriever | None = None,
        style_memory_zh: OwnerStyleMemory | None = None,
        style_memory_en: OwnerStyleMemory | None = None,
        assembler: ContextAssembler | None = None,
        talker_generate_fn: Callable[[list[dict[str, str]], AssembledContext], str] | None = None,
    ) -> None:
        self.bank = bank or TacticOperatorBank()
        self.cooldown_store = cooldown_store if cooldown_store is not None else ContactCooldownStore()
        self.router = router or PragmaticRouter(bank=self.bank, cooldown_store=self.cooldown_store)
        self.retriever = retriever
        self.style_memory_zh = style_memory_zh or OwnerStyleMemory(owner_id="default_owner", lang="zh")
        self.style_memory_en = style_memory_en or OwnerStyleMemory(owner_id="default_owner", lang="en")
        self.assembler = assembler or ContextAssembler(max_context_tokens=1024)
        self.talker_generate_fn = talker_generate_fn

    def _style_mem(self, lang: str) -> OwnerStyleMemory:
        return self.style_memory_zh if str(lang).lower().startswith("zh") else self.style_memory_en

    def prepare_turn(
        self,
        *,
        user_query: str,
        channel: str = "to_owner",
        lang: str = "zh",
        mode: str | None = None,
        backend_execution_state: dict[str, Any] | None = None,
        original_draft_reply: str | None = None,
        contact_id: str | None = None,
        recipient_profile: str = "",
        audience_mental_account: str | list[str] | None = None,
        info_asymmetry_state: str | None = None,
        severity_circuit_breaker: bool | None = None,
        delivery_medium: str = "",
        reference_date: str = "2026-12-27",
        as_of_timestamp: str | date | datetime | None = None,
        top_k_memories: int = 2,
        format_view: str | None = None,
        rewrite_schema: str | None = None,
        record_cooldown: bool = True,
    ) -> PipelineTurnResult:
        """Execute full deterministic control plane (`Retrieve -> Route -> Style -> Assemble`) in <2ms."""
        t0 = time.perf_counter()
        lang_norm = "zh" if str(lang).lower().startswith("zh") else "en"
        state = dict(backend_execution_state or {})

        # If reply_rewrite is requested without explicit mode, auto-detect from original_draft_reply
        req_mode = mode
        if req_mode is None and original_draft_reply and original_draft_reply.strip():
            req_mode = "reply_rewrite"

        # Pre-extract truth conditions before routing so circuit-breakers / pending statuses in draft inform routing!
        draft_truth: ExtractedTruthState | None = None
        if req_mode == "reply_rewrite" and original_draft_reply:
            draft_truth = extract_truth_state_from_reply(
                original_draft_reply=original_draft_reply,
                user_query=user_query,
                ground_truth_state=state if state else None,
            )
            if not state:
                state = draft_truth.to_execution_state_dict()
            else:
                state.setdefault("epistemic_status", draft_truth.epistemic_status)

        # 1. Cross-Lingual Memory Retrieval (with temporal/supersession hard filter)
        hits: list[RetrievalHit] = []
        if self.retriever is not None and top_k_memories > 0 and req_mode != "fast_ack":
            hits = self.retriever.retrieve(
                query=user_query,
                top_k=top_k_memories,
                filter_expired=True,
                reference_date=reference_date,
            )
        mem_texts = [h.text for h in hits]

        # 2. 3D Dual-Channel Pragmatic Routing + Circuit-Breaker + Per-Contact Cooldown
        decision = self.router.route(
            RouteRequest(
                channel=channel,
                lang=lang_norm,
                mode=req_mode,
                user_query=user_query,
                backend_execution_state=state,
                facts_text=original_draft_reply or "",
                memory_or_preference=" ; ".join(mem_texts),
                delivery_medium=delivery_medium or None,
                contact_id=contact_id,
                recipient_profile=recipient_profile,
                audience_mental_account=audience_mental_account,
                info_asymmetry_state=info_asymmetry_state,
                severity_circuit_breaker=severity_circuit_breaker,
                as_of_timestamp=as_of_timestamp or reference_date,
                record_cooldown=record_cooldown,
            )
        )

        # 3. CAT Owner Style Profile (strictly isolated from `to_external`)
        smem = self._style_mem(lang_norm)
        intent_key = str(decision.resolved_3d_key.get("scenario_intent", "general_execution"))
        style_profile = smem.build_prompt_profile(
            scenario_intent=intent_key,
            channel=decision.channel,
            max_utterances=2,
        )

        # 4. Standardized `<=1024`-Token Context Assembly (passing `pre_extracted_truth` to avoid double parsing!)
        assembled = self.assembler.assemble(
            mode=decision.resolved_mode,
            channel=decision.channel,
            lang=lang_norm,
            user_query=user_query,
            backend_execution_state=state,
            retrieved_tactic=decision.retrieved_tactic_cue,
            owner_style_profile=style_profile,
            retrieved_memories=mem_texts,
            original_draft_reply=original_draft_reply,
            recipient_profile=recipient_profile,
            delivery_medium=delivery_medium,
            format_view=format_view,
            rewrite_schema=rewrite_schema,
            pre_extracted_truth=draft_truth,
        )

        # Propagate salience-ordered slot checklist onto `decision.retrieved_tactic_cue` for `DualKBAdapter` Pass-1!
        if assembled.pre_generation_slot_checklist and assembled.pre_generation_slot_checklist not in decision.retrieved_tactic_cue:
            decision = replace(
                decision,
                retrieved_tactic_cue=f"{decision.retrieved_tactic_cue} {assembled.pre_generation_slot_checklist}".strip(),
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineTurnResult(
            route_decision=decision,
            retrieved_memories=hits,
            assembled_context=assembled,
            control_plane_latency_ms=round(elapsed_ms, 4),
            ordered_truth_anchors=assembled.ordered_truth_anchors,
            pre_generation_slot_checklist=assembled.pre_generation_slot_checklist,
        )

    def verify_and_finalize_reply(
        self,
        prepared: PipelineTurnResult,
        candidate_reply: str,
        *,
        user_utterance_for_async_style: str | None = None,
        source_facts: str = "",
    ) -> PipelineTurnResult:
        """Apply post-generation OMPR/Role guards, 4-D rewrite truth-invariance audit, and async CAT update."""
        ctx = prepared.assembled_context
        smem = self._style_mem(ctx.lang)

        # 1. Zero-GPU Pass-1 micro-repair on `reply_rewrite` turns + Stateful OMPR/Role guards
        orig_draft = str(ctx.inference_context.get("original_draft_reply", "")).strip()
        micro_repair_info: dict[str, Any] | None = None
        working_reply = candidate_reply
        if orig_draft or ctx.extracted_truth is not None:
            micro_repair_info = deterministic_pass1_micro_repair(
                candidate_reply,
                original_reply=orig_draft,
                source_facts=source_facts,
                user_request=str(ctx.inference_context.get("user_query", "")),
                lang=ctx.lang,
                channel=ctx.channel,
                detail_expand=(ctx.mode == "detail_expand"),
            )
            working_reply = micro_repair_info["repaired_reply"]

        style_guard = smem.enforce_output_style_guards(working_reply, channel=ctx.channel)
        final_reply = style_guard["delivered_reply"]

        # 2. Rewrite truth-invariance check when in `reply_rewrite` mode
        rewrite_audit: dict[str, Any] | None = None
        orig_draft = str(ctx.inference_context.get("original_draft_reply", "")).strip()
        if orig_draft or ctx.extracted_truth is not None:
            try:
                from evaluation.practical_metrics import check_rewrite_truth_invariance

                try:
                    rewrite_audit = check_rewrite_truth_invariance(
                        original_reply=orig_draft,
                        rewritten_reply=final_reply,
                        source_facts=source_facts,
                        lang=ctx.lang,
                        channel=ctx.channel,
                    )
                except TypeError:
                    rewrite_audit = check_rewrite_truth_invariance(
                        original_reply=orig_draft,
                        rewritten_reply=final_reply,
                        source_facts=source_facts,
                        lang=ctx.lang,
                    )
            except Exception:
                rewrite_audit = None

        # 3. Commit delivered reply & asynchronously observe owner turn (every N turns)
        smem.record_delivered_assistant_reply(final_reply)
        async_flushed = False
        if ctx.channel == "to_owner" and user_utterance_for_async_style:
            intent_key = str(prepared.route_decision.resolved_3d_key.get("scenario_intent", "general_execution"))
            async_flushed = smem.observe_owner_turn(
                user_utterance_for_async_style,
                scenario_intent=intent_key,
                speaker_role="owner",
            )

        prepared.generated_reply = final_reply
        prepared.verification_report = {
            "pass1_micro_repair": micro_repair_info,
            "style_guard": style_guard,
            "rewrite_truth_invariance": rewrite_audit,
            "async_style_flushed": async_flushed,
        }
        return prepared

    def run_turn(self, **kwargs: Any) -> PipelineTurnResult:
        """End-to-end turn execution when `talker_generate_fn` is attached."""
        user_query = str(kwargs.get("user_query", ""))
        prepared = self.prepare_turn(**kwargs)
        if self.talker_generate_fn is None:
            return prepared
        raw_reply = self.talker_generate_fn(prepared.assembled_context.messages, prepared.assembled_context)
        return self.verify_and_finalize_reply(
            prepared,
            raw_reply,
            user_utterance_for_async_style=user_query if prepared.assembled_context.channel == "to_owner" else None,
        )


def benchmark_control_plane_latency(n_iterations: int = 200) -> dict[str, Any]:
    """Profile end-to-end `pamaster_runtime` control-plane overhead (`T_ctrl` in ms) across all 5 modes."""
    # Build realistic memory index (`100` active + expired bilingual memories)
    train_stub = [
        {
            "id": f"stub_{i}",
            "group_id": f"g_{i}",
            "split": "train",
            "query": "出差酒店预算含税上限是多少 what is hotel budget cap",
            "positive_memory": "差旅住宿含税每晚不超过500元 nightly hotel cap is 500 RMB including tax",
            "hard_negative_expired_or_wrong_target": "旧规800元 old cap 800",
        }
        for i in range(10)
    ]
    ret = CrossLingualMemoryRetriever().fit_from_triplets(train_stub)
    mem_pool = [
        MemoryRecord(
            memory_id=f"m_{i:03d}",
            text=(
                f"2026-11 Policy #{i}: 差旅住宿含税每晚不超过500元，紧急PR先由林峰初审。"
                if i % 2 == 0
                else f"Deploy cluster #{i} to Tokyo ap-northeast-1 with 25-minute roadshow calendar buffer."
            ),
            lang="zh" if i % 2 == 0 else "en",
            valid_from="2026-10-01",
            valid_until="2026-09-01" if i % 5 == 0 else None,
        )
        for i in range(120)
    ]
    ret.index_memories(mem_pool)
    pipe = PAmasterPipeline(retriever=ret)
    # Seed 4 owner turns so CAT OwnerStyleMemory is warm and active
    for u in ("周四那个case先push一下", "直接说差多少", "ok先hold住", "报含税总价"):
        pipe.style_memory_zh.observe_owner_turn(u, speaker_role="owner")

    workloads: list[dict[str, Any]] = [
        {
            "label": "fast_ack",
            "kwargs": {
                "mode": "fast_ack",
                "channel": "to_owner",
                "lang": "zh",
                "user_query": "拉一下上个月AWS账单环比明细",
                "backend_execution_state": {"tools_queued": ["aws_cost_explorer"], "est_ms": 2600},
            },
        },
        {
            "label": "state_verbalize_to_owner",
            "kwargs": {
                "mode": "state_verbalize",
                "channel": "to_owner",
                "lang": "zh",
                "user_query": "周五晚能约老张订那家日料吗？出差酒店520元超预算没？",
                "backend_execution_state": {
                    "calendar_status": "周五19:30撞线上组会",
                    "alternative": "周六18:30双人吧台位可锁",
                    "base_price": 490,
                    "tax_or_fee": 30,
                    "budget_cap": 500,
                },
            },
        },
        {
            "label": "detail_expand_to_owner",
            "kwargs": {
                "mode": "detail_expand",
                "channel": "to_owner",
                "lang": "en",
                "user_query": "Walk me through the full breakdown comparing Vendor A and Vendor B all-in costs.",
                "backend_execution_state": {
                    "vendor_a": "44,520 RMB all-in (6% deductible VAT), 24h build, 3%/hr delay penalty",
                    "vendor_b": "45,000 RMB effective cost (non-deductible + 4,000 overtime fee), 30-day deposit hold",
                },
            },
        },
        {
            "label": "external_diplomatic_cooldown",
            "kwargs": {
                "mode": "external_diplomatic",
                "channel": "to_external",
                "lang": "en",
                "contact_id": "prof_alvarez",
                "recipient_profile": "Thesis Advisor Prof. Alvarez",
                "user_query": "Draft an update to Prof. Alvarez on Batch-4 aging run.",
                "backend_execution_state": {
                    "verified_facts": "Micro-cracks at 118h vs 120h target; isolated reflow slope; Batch-5 tonight."
                },
            },
        },
        {
            "label": "reply_rewrite",
            "kwargs": {
                "mode": "reply_rewrite",
                "channel": "to_owner",
                "lang": "en",
                "user_query": "Did the contract go out and will the refund arrive Friday?",
                "original_draft_reply": (
                    "Certainly! I would be more than happy to check both items for you! "
                    "1. Regarding the vendor contract #CT-409, it has not been sent yet and is currently queued "
                    "for 9:00 AM tomorrow pending your final approval. "
                    "2. Regarding your refund, $1,200 arrived today and the remaining $400 is estimated by Friday, "
                    "though it is not guaranteed. Please let me know if you need anything else!"
                ),
            },
        },
    ]

    timings_by_mode: dict[str, list[float]] = {w["label"]: [] for w in workloads}
    all_ms: list[float] = []
    max_tokens_seen = 0

    for i in range(n_iterations):
        w = workloads[i % len(workloads)]
        res = pipe.prepare_turn(**w["kwargs"])
        timings_by_mode[w["label"]].append(res.control_plane_latency_ms)
        all_ms.append(res.control_plane_latency_ms)
        if res.assembled_context.estimated_tokens > max_tokens_seen:
            max_tokens_seen = res.assembled_context.estimated_tokens

    sorted_all = sorted(all_ms)
    p95_idx = min(len(sorted_all) - 1, int(0.95 * len(sorted_all)))
    p99_idx = min(len(sorted_all) - 1, int(0.99 * len(sorted_all)))

    return {
        "n_iterations": n_iterations,
        "memory_pool_size": len(mem_pool),
        "overall_mean_ms": round(mean(all_ms), 4),
        "overall_median_p50_ms": round(median(all_ms), 4),
        "overall_p95_ms": round(sorted_all[p95_idx], 4),
        "overall_p99_ms": round(sorted_all[p99_idx], 4),
        "max_assembled_tokens": max_tokens_seen,
        "token_budget_limit": 1024,
        "by_mode_mean_ms": {k: round(mean(v), 4) for k, v in timings_by_mode.items() if v},
    }


if __name__ == "__main__":
    import json

    print(json.dumps(benchmark_control_plane_latency(), indent=2))
