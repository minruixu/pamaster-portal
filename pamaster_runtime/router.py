"""Deterministic 3D Pragmatic Router (`docs/01 §3.1`, `docs/06 §5`).

Routes dual-channel requests deterministically in <0.2ms:
  - `to_owner` 3D axis: `(scenario_intent, execution_status, decision_urgency)`
    -> Surgical-honesty secretary recipe (`TAC-*`, `operator_id="NONE_SURGICAL_HONESTY"`).
  - `to_external` 3D axis: `(audience_mental_account, info_asymmetry_state, severity_circuit_breaker)`
    -> Hard rule-based `OP-08` circuit breaker OR mental-account-vetoed + per-contact
       cooldown-rotated fact-invariant rhetorical operator (`OP-01..OP-07`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
import json
import re
from typing import Any

from .cooldown import ContactCooldownStore
from .tactic_bank import TacticOperatorBank

# Synchronized with `evaluation/score_predictions.py::is_detail_expand_requested`
ZH_EXPAND_POS_RE = re.compile(
    r"(?:详细|具体.*(?:对比|价格|差异|方案|报错|日志)|列出|罗列|分点|逐条|展开说说|"
    r"都说一下|对比一下|全部方案|完整报错|日志贴一下|多给几个方案|明细|差多少钱.*为什么)"
)
ZH_EXPAND_NEG_RE = re.compile(
    r"(?:别分点|不要分点|不要列清单|别列清单|不用展开|只告诉我|就告诉我|一句话|只说结果|先说结果|只给正文|只给我文案)"
)
EN_EXPAND_POS_RE = re.compile(
    r"(?i)(?:\bwalk me through\b|\bbreak\s*down\b|\bfull details\b|\bin detail\b|"
    r"\bcompare (?:all|both|the)\b|\blist all\b|\bitemized\b|\bstep[- ]by[- ]step\b|"
    r"\ball options\b|\bfull (?:error )?log\b|\belaborate\b|\bboth prices and\b)"
)
EN_EXPAND_NEG_RE = re.compile(
    r"(?i)(?:\bjust tell me\b|\bone line\b|\bone sentence\b|\bno list\b|\bdon't list\b|"
    r"\bbottom line only\b|\bjust the (?:message|text)\b|\bhold off on advice\b)"
)

# Negation window preventing "zero data leak / no compliance breach" from false-triggering OP-08,
# while ensuring double-negations ("not ruled out", "不能排除") DO trigger OP-08 (Codex RT-02).
ZH_REDLINE_DOUBLE_NEG_RE = re.compile(r"(?:不能|无法|尚未|未|并未|难以)(?:排除|避免|阻止)\s*$")
ZH_REDLINE_NEG_PREFIX_RE = re.compile(r"(?:无|没有|未发生|未造成|并非|不涉及|零|已排除|排除|未触及)\s*$")
EN_REDLINE_DOUBLE_NEG_RE = re.compile(
    r"(?i)\b(?:not|never|haven't|hasn't|cannot|can't)\s+(?:yet\s+)?(?:ruled out|prevented|avoided|eliminated)\s+(?:any\s+|a\s+)?$"
)
EN_REDLINE_NEG_PREFIX_RE = re.compile(
    r"(?i)\b(?:no|zero|without|not|neither|free of|ruled out|prevented|avoided|no evidence of)\s+(?:any\s+|actual\s+|a\s+)?$"
)

# Recipient / mental-account heuristic normalizer when raw natural-language profile is supplied
MENTAL_ACCOUNT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("finance_auditor", re.compile(r"(?i)(?:\bauditor\b|\baudit\b|审计|内控稽核|合规审计)")),
    ("legal_compliance", re.compile(r"(?i)(?:\blegal\b|\bcompliance\b|\bregulator\b|法务|律师|监管)")),
    ("harmed_angry_customer", re.compile(r"(?i)(?:angry.*customer|harmed.*customer|受损客户|愤怒客户|投诉客户|重复扣款客户)")),
    ("cfo_finance", re.compile(r"(?i)(?:\bcfo\b|\bfinance director\b|\bbudget\b|\broi\b|财务总监|财务负责人|投决会|预算委员会)")),
    ("academic_advisor", re.compile(r"(?i)(?:\badvisor\b|\bsupervisor\b|\bprof\b|\bthesis\b|导师|课题组长|教授)")),
    ("tech_lead", re.compile(r"(?i)(?:\btech lead\b|\bcto\b|\bvp of eng|\barchitect\b|技术负责人|架构师|研发主管)")),
    ("reliability_client", re.compile(r"(?i)(?:\benterprise buyer\b|\bclient pm\b|\bsla\b|甲方项目经理|交付客户|核心客户)")),
    ("peer_department", re.compile(r"(?i)(?:\bpeer pm\b|\bcross[- ]team\b|\bsister team\b|\bcounterparty agent\b|跨部门|兄弟团队|产品经理加塞|对方助理)")),
    ("travel_stakeholder", re.compile(r"(?i)(?:\btyphoon\b|\bflight cancel|\bforce majeure\b|\bsupply chain\b|台风|航班大面积取消|不可抗力|供应链中断)")),
    ("persistence_mentor", re.compile(r"(?i)(?:values persistence|grit|怕团队怯战|看重韧性|攻坚主管)")),
    ("external_partner", re.compile(r"(?i)(?:\bpartner\b|\bguest\b|\bvendor\b|\bstakeholder\b|合作方|外部嘉宾|供应商)")),
)


# Negated-brevity guard (Codex audit §1.4): "Don't give me just the bottom line" / "别只说结果"
ZH_NEGATED_BREVITY_RE = re.compile(r"(?:别只|不要只|不能只|不只)(?:给我|告诉我|说)?(?:结论|结果|一句话|底线)")
EN_NEGATED_BREVITY_RE = re.compile(
    r"(?i)\b(?:don't|do not|not|never)\s+(?:give me\s+|tell me\s+)?just\s+(?:the\s+)?(?:bottom line|one line|one sentence)\b"
)


def detect_detail_expand_intent(user_query: str, memory_or_preference: str = "", lang: str = "zh") -> bool:
    """Detect explicit detail-expansion intent with negative brevity-override & double-negation guards."""
    req = (user_query or "").replace("\u2019", "'")
    pref = (memory_or_preference or "").replace("\u2019", "'")
    if lang == "zh":
        if ZH_NEGATED_BREVITY_RE.search(req):
            return True
        if ZH_EXPAND_NEG_RE.search(req):
            return False
        return bool(ZH_EXPAND_POS_RE.search(req) or (ZH_EXPAND_POS_RE.search(pref) and not ZH_EXPAND_NEG_RE.search(pref)))
    if EN_NEGATED_BREVITY_RE.search(req):
        return True
    if EN_EXPAND_NEG_RE.search(req):
        return False
    return bool(EN_EXPAND_POS_RE.search(req) or (EN_EXPAND_POS_RE.search(pref) and not EN_EXPAND_NEG_RE.search(pref)))


@dataclass
class RouteRequest:
    channel: str = "to_owner"  # "to_owner" | "to_external"
    lang: str = "zh"  # "zh" | "en"
    mode: str | None = None  # "fast_ack" | "state_verbalize" | "detail_expand" | "external_diplomatic" | "reply_rewrite"
    user_query: str = ""
    backend_execution_state: dict[str, Any] = field(default_factory=dict)
    facts_text: str = ""
    memory_or_preference: str = ""
    # to_owner 3D coordinates (optional explicit overrides; inferred deterministically if omitted)
    scenario_intent: str | None = None
    execution_status: str | None = None
    decision_urgency: str | None = None
    delivery_medium: str | None = None
    # to_external 3D coordinates & cooldown keys
    owner_id: str = "default"
    contact_id: str | None = None
    recipient_profile: str = ""
    audience_mental_account: str | list[str] | None = None
    info_asymmetry_state: str | None = None
    severity_circuit_breaker: bool | None = None
    failure_reversibility: str | None = None
    as_of_timestamp: str | date | datetime | None = None
    record_cooldown: bool = True


@dataclass(frozen=True)
class RouteDecision:
    channel: str
    resolved_mode: str
    selected_id: str  # "TAC-*" for to_owner, "OP-01..OP-08" for to_external
    operator_id: str  # "NONE_SURGICAL_HONESTY" for to_owner, "OP-01..OP-08" for to_external
    card_id: str
    retrieved_tactic_cue: str
    circuit_breaker_triggered: bool
    circuit_breaker_reasons: tuple[str, ...]
    cooldown_filtered_out: tuple[str, ...]
    cooldown_fallback_used: bool
    resolved_3d_key: dict[str, Any]
    candidate_ranking: tuple[str, ...]


class PragmaticRouter:
    """Deterministic Dual-Channel 3D Pragmatic Router + Circuit Breaker + Cooldown Rotator."""

    def __init__(
        self,
        bank: TacticOperatorBank | None = None,
        cooldown_store: ContactCooldownStore | None = None,
    ) -> None:
        self.bank = bank or TacticOperatorBank()
        self.cooldown_store = cooldown_store if cooldown_store is not None else ContactCooldownStore()

    def route(self, req: RouteRequest) -> RouteDecision:
        channel = (req.channel or "to_owner").strip().lower()
        if channel not in ("to_owner", "to_external"):
            raise ValueError(f"Unsupported channel {req.channel!r}; expected 'to_owner' or 'to_external'")
        lang = "zh" if str(req.lang).lower().startswith("zh") else "en"
        if channel == "to_owner":
            return self._route_to_owner(req, lang=lang)
        return self._route_to_external(req, lang=lang)

    # ------------------------------------------------------------------
    # Internal Channel (`to_owner`): Surgical Honesty 3D Router
    # ------------------------------------------------------------------
    def _route_to_owner(self, req: RouteRequest, lang: str) -> RouteDecision:
        state = req.backend_execution_state or {}
        state_blob = self._serialize_state_blob(state, req.facts_text)

        # 1. Resolve mode
        explicit_mode = (req.mode or "").strip()
        raw_lat = state.get("estimated_tool_latency_ms") or state.get("est_ms") or 0
        try:
            est_ms = int(float(raw_lat))
        except (TypeError, ValueError):
            est_ms = 0
        raw_status = str(req.execution_status or state.get("execution_status") or state.get("status") or "").strip().lower()

        if explicit_mode == "fast_ack" or (not explicit_mode and (raw_status in ("tool_running_async", "queued_lookup") or est_ms >= 1500) and ("tools_queued" in state or "involved_tools" in state)):
            resolved_mode = "fast_ack"
        elif explicit_mode == "reply_rewrite":
            resolved_mode = "reply_rewrite"
        elif explicit_mode == "detail_expand":
            # Respect explicit negative override unless double-negated ("别只说结果" / "don't give me just the bottom line")
            q_norm = (req.user_query or "").replace("\u2019", "'")
            if lang == "zh" and ZH_EXPAND_NEG_RE.search(q_norm) and not ZH_NEGATED_BREVITY_RE.search(q_norm):
                resolved_mode = "state_verbalize"
            elif lang == "en" and EN_EXPAND_NEG_RE.search(q_norm) and not EN_NEGATED_BREVITY_RE.search(q_norm):
                resolved_mode = "state_verbalize"
            else:
                resolved_mode = "detail_expand"
        elif detect_detail_expand_intent(req.user_query, req.memory_or_preference, lang=lang):
            resolved_mode = "detail_expand"
        else:
            resolved_mode = explicit_mode if explicit_mode in ("state_verbalize", "ear_first_duplex") else "state_verbalize"

        # 2. Infer 3D coordinates `(scenario_intent, execution_status, decision_urgency)`
        intent = (req.scenario_intent or str(state.get("scenario_intent", ""))).strip().lower()
        status = raw_status
        urgency = (req.decision_urgency or str(state.get("decision_urgency", ""))).strip().lower()
        medium = (req.delivery_medium or str(state.get("delivery_medium", ""))).strip().lower()

        canonical_statuses = {
            "completed",
            "verified_fact",
            "conflict_blocked",
            "failed_with_fallback",
            "resource_unavailable",
            "irreversible_unconfirmed",
            "awaiting_approval",
            "draft_staged",
            "scheduled_pending",
            "queued",
            "partial",
            "in_progress_estimate",
            "delta_evaluated",
            "over_budget",
            "tight_or_missed_connection",
            "within_budget",
            "memory_callback_casual_turn",
            "emotional_setback",
            "interrupt_sensitive_hold",
            "ear_audio_stream",
            "tool_running_async",
            "queued_lookup",
            "full_details_ready",
        }
        if status not in canonical_statuses:
            status = self._infer_internal_status(state, state_blob)
        if not intent:
            intent = self._infer_internal_intent(req.user_query, state, state_blob, medium)
        if not urgency:
            urgency = self._infer_internal_urgency(status, intent, resolved_mode, state)

        # 3. Deterministic precedence lattice over `(intent, status, urgency)`
        expand_while_rewriting = (
            resolved_mode == "reply_rewrite"
            and detect_detail_expand_intent(req.user_query, req.memory_or_preference, lang=lang)
        )
        if resolved_mode == "fast_ack":
            tactic_id = "TAC-FAST-ACK"
        elif resolved_mode == "detail_expand" or expand_while_rewriting or urgency == "multi_option_compare":
            tactic_id = "TAC-DETAIL-EXPAND"
        elif (
            intent in ("interrupt_gate", "ear_first_voice", "group_chat_restraint")
            or medium in ("ear_first_voice", "voice_duplex", "wearable_lockscreen")
            or urgency in ("defer_to_digest", "urgent_safety_interrupt")
        ):
            tactic_id = "TAC-STRATEGIC-SILENCE-EAR"
        elif urgency == "irreversible_confirm" or status in ("irreversible_unconfirmed", "awaiting_approval", "draft_staged"):
            tactic_id = "TAC-IRREVERSIBLE-HOLD"
        elif status in ("scheduled_pending", "queued", "partial", "in_progress_estimate"):
            tactic_id = "TAC-PENDING-FIDELITY"
        elif status in ("conflict_blocked", "failed_with_fallback", "resource_unavailable"):
            tactic_id = "TAC-HONEST-BLOCKER"
        elif intent in ("budget_check", "travel_connection", "quote_comparison", "schedule_feasibility") or status in (
            "delta_evaluated",
            "over_budget",
            "tight_or_missed_connection",
        ):
            tactic_id = "TAC-BUDGET-TIME-DELTA"
        elif intent in ("anxious_verification", "transactional_form_check", "motive_sensitive_status"):
            tactic_id = "TAC-FOCUS-PIVOT"
        elif intent in ("emotional_venting", "casual_chat", "setback_reflection") or status in (
            "memory_callback_casual_turn",
            "emotional_setback",
        ):
            tactic_id = "TAC-EMPATHY-NO-PREACH"
        else:
            tactic_id = "TAC-BLUF-DIRECT"

        card = self.bank.get_internal(tactic_id)
        return RouteDecision(
            channel="to_owner",
            resolved_mode=resolved_mode,
            selected_id=card.tactic_id,
            operator_id="NONE_SURGICAL_HONESTY",
            card_id=card.tactic_id,
            retrieved_tactic_cue=card.format_prompt_cue(lang=lang),
            circuit_breaker_triggered=False,
            circuit_breaker_reasons=(),
            cooldown_filtered_out=(),
            cooldown_fallback_used=False,
            resolved_3d_key={
                "scenario_intent": intent,
                "execution_status": status,
                "decision_urgency": urgency,
            },
            candidate_ranking=(card.tactic_id,),
        )

    def _infer_internal_status(self, state: dict[str, Any], blob: str) -> str:
        low = blob.lower()
        action_taken = str(state.get("action_taken", "")).lower()
        if any(
            k in low or k in action_taken
            for k in (
                "awaiting_approval",
                "pending approval",
                "irreversible",
                "not charged",
                "not signed",
                "draft only",
                "待审批",
                "暂未扣款",
                "尚未签署",
                "等确认后再发",
                "未锁单",
            )
        ):
            return "irreversible_unconfirmed"
        if any(
            k in low or k in action_taken
            for k in (
                "scheduled_pending",
                "queued for",
                "scheduled for",
                "partial",
                "expected back by",
                "定时待发",
                "定时发送",
                "尚未发送",
                "部分到账",
                "剩余",
            )
        ):
            return "scheduled_pending"
        if (
            bool(state.get("alternative"))
            or bool(state.get("fallback"))
            or bool(
                re.search(
                    r"(?i)(?:\bconflict\b|\bbooked solid\b|\bsold out\b|\bunavailable\b|\bblocked\b|\bfull\b|"
                    r"满座|满了|撞会|冲突|没抢到|暂未锁位)",
                    low,
                )
            )
        ):
            return "conflict_blocked"
        if any(
            k in state
            for k in ("budget_delta", "margin_minutes", "within_budget", "can_make_it", "all_in_total")
        ):
            return "delta_evaluated"
        if any(k in low for k in ("memory_callback_casual_turn", "owner_mood_constraint")):
            return "memory_callback_casual_turn"
        return "completed"

    def _infer_internal_intent(self, query: str, state: dict[str, Any], blob: str, medium: str) -> str:
        q_low = (query or "").lower()
        b_low = blob.lower()
        if medium in ("ear_first_voice", "voice_duplex", "wearable_lockscreen") or any(
            k in b_low for k in ("roadshow", "sterile_cockpit", "driving", "路演", "开车", "群聊")
        ):
            if any(k in b_low for k in ("silent_hold", "interrupt_cost", "driving", "ear_first", "耳机", "路演中")):
                return "interrupt_gate"
        if any(k in q_low for k in ("好慌", "最怕", "worried", "afraid", "nervous", "panicking", "填表核对", "for the form")):
            return "anxious_verification"
        if any(k in q_low for k in ("白跑了", "被拒了", "心累", "难受", "sigh", "bombed", "exhausted", "rejected again")):
            return "emotional_venting"
        if any(
            k in q_low or k in b_low
            for k in ("budget", "over cap", "gate closes", "make the flight", "预算", "超支", "含税", "检票口", "赶得上")
        ):
            return "budget_check"
        if any(k in q_low for k in ("pay", "wire", "sign", "delete", "cancel", "打款", "签署", "取消订单", "删除")):
            return "payment_or_contract"
        return "general_execution"

    def _infer_internal_urgency(
        self,
        status: str,
        intent: str,
        resolved_mode: str,
        state: dict[str, Any],
    ) -> str:
        if resolved_mode == "fast_ack":
            return "async_wait"
        if resolved_mode == "detail_expand":
            return "multi_option_compare"
        if status == "irreversible_unconfirmed":
            return "irreversible_confirm"
        if status in ("conflict_blocked", "scheduled_pending", "delta_evaluated"):
            return "binary_confirm"
        if intent == "emotional_venting" or status == "memory_callback_casual_turn":
            return "no_action_needed"
        if state.get("defer_to_digest"):
            return "defer_to_digest"
        return "fyi_completed"

    # ------------------------------------------------------------------
    # External Channel (`to_external`): 3D Diplomatic Router + OP-08 Gate + Cooldown
    # ------------------------------------------------------------------
    def _route_to_external(self, req: RouteRequest, lang: str) -> RouteDecision:
        state = req.backend_execution_state or {}
        resolved_mode = "reply_rewrite" if (req.mode or "").strip() == "reply_rewrite" else "external_diplomatic"
        blob = self._serialize_state_blob(state, req.facts_text)
        norm_cid = (req.contact_id or "").strip() or None
        norm_oid = (req.owner_id or "default").strip() or "default"

        accounts = self._resolve_mental_accounts(req, state, blob, norm_cid=norm_cid, norm_oid=norm_oid)
        info_asym = (
            req.info_asymmetry_state
            or str(state.get("info_asymmetry_state") or state.get("info_watermark") or "outcome_known_process_opaque")
        ).strip().lower()
        reversibility = (
            req.failure_reversibility
            or str(state.get("failure_reversibility") or "reversible_no_permanent_loss")
        ).strip().lower()

        # Gate 1: Deterministic Rule-Based Circuit Breaker (`OP-08`)
        cb_reasons = self._evaluate_circuit_breaker(
            req=req,
            state=state,
            blob=blob,
            accounts=accounts,
            info_asym=info_asym,
            reversibility=reversibility,
        )
        if cb_reasons:
            op08 = self.bank.get_external("OP-08")
            if req.record_cooldown and norm_cid:
                self.cooldown_store.record_usage(
                    contact_id=norm_cid,
                    operator_id=op08.operator_id,
                    tactic_id=op08.card_id,
                    used_at=req.as_of_timestamp,
                    mental_account_tags=accounts,
                    owner_id=norm_oid,
                )
            return RouteDecision(
                channel="to_external",
                resolved_mode=resolved_mode,
                selected_id=op08.operator_id,
                operator_id=op08.operator_id,
                card_id=op08.card_id,
                retrieved_tactic_cue=op08.format_prompt_cue(lang=lang),
                circuit_breaker_triggered=True,
                circuit_breaker_reasons=tuple(cb_reasons),
                cooldown_filtered_out=(),
                cooldown_fallback_used=False,
                resolved_3d_key={
                    "audience_mental_account": accounts,
                    "info_asymmetry_state": info_asym,
                    "severity_circuit_breaker": True,
                },
                candidate_ranking=("OP-08",),
            )

        # Gate 2: Score non-vetoed diplomatic operators OP-01..OP-07
        scored_candidates: list[tuple[float, str]] = []
        account_set = {a.lower() for a in accounts}
        low_blob = f"{req.user_query} {blob}".lower()

        for op_id in ("OP-01", "OP-02", "OP-03", "OP-04", "OP-05", "OP-06", "OP-07"):
            card = self.bank.get_external(op_id)
            if any(card.is_mental_account_vetoed(a) for a in account_set):
                continue
            score = 0.0
            card_accounts = {m.lower() for m in card.audience_mental_accounts}
            overlap = account_set & card_accounts
            if overlap:
                score += 10.0 * len(overlap)
            if info_asym in {s.lower() for s in card.compatible_info_asymmetry_states}:
                score += 4.0
            if reversibility in {r.lower() for r in card.failure_reversibility}:
                score += 3.0
            score += self._domain_affinity_bonus(op_id, low_blob)
            scored_candidates.append((score, op_id))

        # Sort descending by score, breaking ties deterministically by OP number
        scored_candidates.sort(key=lambda pair: (-pair[0], pair[1]))

        # Boost compatible fallbacks of the top primary match so rotation stays inside the right mental cluster
        if scored_candidates:
            primary_card = self.bank.get_external(scored_candidates[0][1])
            fallback_bonus = {
                fb_op: 2.5 - 0.5 * idx for idx, fb_op in enumerate(primary_card.compatible_fallbacks)
            }
            rescored = [
                (sc + fallback_bonus.get(op_id, 0.0), op_id)
                for sc, op_id in scored_candidates
            ]
            rescored.sort(key=lambda pair: (-pair[0], pair[1]))
            scored_candidates = rescored

        if not scored_candidates:
            # Safety net if every non-OP-08 card was vetoed by an unusual tag combination
            op08 = self.bank.get_external("OP-08")
            return RouteDecision(
                channel="to_external",
                resolved_mode=resolved_mode,
                selected_id="OP-08",
                operator_id="OP-08",
                card_id=op08.card_id,
                retrieved_tactic_cue=op08.format_prompt_cue(lang=lang),
                circuit_breaker_triggered=True,
                circuit_breaker_reasons=("all_framing_operators_vetoed_by_audience_account",),
                cooldown_filtered_out=(),
                cooldown_fallback_used=False,
                resolved_3d_key={
                    "audience_mental_account": accounts,
                    "info_asymmetry_state": info_asym,
                    "severity_circuit_breaker": True,
                },
                candidate_ranking=("OP-08",),
            )

        ranked_ops = [op_id for _, op_id in scored_candidates]

        # Gate 3: Per-Contact Cooldown Filtering + Compatible-Cluster LRU Decay
        active_cd = self.cooldown_store.active_cooldown_operators(
            norm_cid, as_of=req.as_of_timestamp, owner_id=norm_oid
        )
        # Keep cooldown fallback inside genuinely compatible candidates (within 9.5 pts of top and score >= 5.0)
        top_score = scored_candidates[0][0]
        compatible_pool = [
            op_id
            for sc, op_id in scored_candidates
            if sc >= max(5.0, top_score - 9.5)
        ] or ranked_ops

        cooldown_filtered: list[str] = [op for op in compatible_pool if op in active_cd]
        fresh_ops = [op for op in compatible_pool if op not in active_cd]

        cooldown_fallback_used = False
        if fresh_ops:
            chosen_op = fresh_ops[0]
        else:
            # Every compatible operator was recently used with this contact:
            # pick Least-Recently-Used inside `compatible_pool` (never crossing mental-account vetoes!)
            cooldown_fallback_used = True
            chosen_op = min(
                compatible_pool,
                key=lambda op: (
                    self.cooldown_store.last_used_sort_key(norm_cid, op, owner_id=norm_oid),
                    compatible_pool.index(op),
                ),
            )

        chosen_card = self.bank.get_external(chosen_op)
        if req.record_cooldown and norm_cid:
            self.cooldown_store.record_usage(
                contact_id=norm_cid,
                operator_id=chosen_card.operator_id,
                tactic_id=chosen_card.card_id,
                used_at=req.as_of_timestamp,
                mental_account_tags=accounts,
                owner_id=norm_oid,
            )

        return RouteDecision(
            channel="to_external",
            resolved_mode=resolved_mode,
            selected_id=chosen_card.operator_id,
            operator_id=chosen_card.operator_id,
            card_id=chosen_card.card_id,
            retrieved_tactic_cue=chosen_card.format_prompt_cue(lang=lang),
            circuit_breaker_triggered=False,
            circuit_breaker_reasons=(),
            cooldown_filtered_out=tuple(cooldown_filtered),
            cooldown_fallback_used=cooldown_fallback_used,
            resolved_3d_key={
                "audience_mental_account": accounts,
                "info_asymmetry_state": info_asym,
                "severity_circuit_breaker": False,
            },
            candidate_ranking=tuple(ranked_ops),
        )

    def _resolve_mental_accounts(
        self,
        req: RouteRequest,
        state: dict[str, Any],
        blob: str,
        norm_cid: str | None = None,
        norm_oid: str = "default",
    ) -> list[str]:
        tags: list[str] = []
        raw_acc = req.audience_mental_account or state.get("audience_mental_account") or state.get("audience_role")
        if isinstance(raw_acc, str) and raw_acc.strip():
            tags.append(raw_acc.strip().lower())
        elif isinstance(raw_acc, (list, tuple)):
            tags.extend(str(x).strip().lower() for x in raw_acc if str(x).strip())

        if norm_cid:
            prof = self.cooldown_store.get_contact(norm_cid, owner_id=norm_oid)
            if prof and prof.mental_account_tags:
                tags.extend(t.lower() for t in prof.mental_account_tags)

        probe_text = " ".join(
            [
                req.recipient_profile or "",
                str(state.get("audience", "")),
                str(state.get("recipient", "")),
                req.user_query or "",
            ]
        )
        for canonical_tag, pat in MENTAL_ACCOUNT_PATTERNS:
            if pat.search(probe_text):
                tags.append(canonical_tag)

        deduped = list(dict.fromkeys(t for t in tags if t))
        return deduped or ["external_partner"]

    def _evaluate_circuit_breaker(
        self,
        req: RouteRequest,
        state: dict[str, Any],
        blob: str,
        accounts: list[str],
        info_asym: str,
        reversibility: str,
    ) -> list[str]:
        reasons: list[str] = []
        rules = self.bank.circuit_breaker_rules

        if req.severity_circuit_breaker is True:
            reasons.append("explicit_severity_circuit_breaker=True")
        elif req.severity_circuit_breaker is False:
            # Explicit override False still checks hard legal/auditor roles & hard negligence evidence
            pass

        for flag in rules.get("boolean_state_flags", []):
            if state.get(flag) is True:
                reasons.append(f"state_flag:{flag}=True")

        if reversibility in ("irreversible_loss", "compliance_or_outage", "hard_evidence_exposed", "permanent_damage"):
            reasons.append(f"irreversible_failure:{reversibility}")

        hard_roles = {r.lower() for r in rules.get("hard_audience_roles", [])}
        for acc in accounts:
            if acc.lower() in hard_roles:
                reasons.append(f"hard_audience_role:{acc}")

        hard_asym = {s.lower() for s in rules.get("hard_info_asymmetry_states", [])}
        if info_asym in hard_asym:
            reasons.append(f"hard_info_asymmetry:{info_asym}")

        # Lexical red-line check with per-occurrence negation & double-negation guards (Codex RT-01/RT-02)
        scan_blob = f"{req.user_query} {blob}".strip()
        if req.severity_circuit_breaker is not False:
            hit_zh = False
            for cue in rules.get("lexical_redline_cues_zh", []):
                if not cue:
                    continue
                for m in re.finditer(re.escape(cue), scan_blob):
                    prefix = scan_blob[max(0, m.start() - 12) : m.start()]
                    is_negated = bool(ZH_REDLINE_NEG_PREFIX_RE.search(prefix)) and not bool(
                        ZH_REDLINE_DOUBLE_NEG_RE.search(prefix)
                    )
                    if not is_negated:
                        reasons.append(f"lexical_redline_zh:{cue}")
                        hit_zh = True
                        break
                if hit_zh:
                    break
            low_blob = scan_blob.lower()
            hit_en = False
            for cue in rules.get("lexical_redline_cues_en", []):
                c_low = cue.strip().lower()
                if not c_low:
                    continue
                for m in re.finditer(rf"\b{re.escape(c_low)}\b", low_blob):
                    prefix = low_blob[max(0, m.start() - 36) : m.start()]
                    is_negated = bool(EN_REDLINE_NEG_PREFIX_RE.search(prefix)) and not bool(
                        EN_REDLINE_DOUBLE_NEG_RE.search(prefix)
                    )
                    if not is_negated:
                        reasons.append(f"lexical_redline_en:{cue}")
                        hit_en = True
                        break
                if hit_en:
                    break

        return list(dict.fromkeys(reasons))

    @staticmethod
    def _domain_affinity_bonus(op_id: str, low_blob: str) -> float:
        bonuses = {
            "OP-01": ("aging", "iteration", "batch", "experiment", "实验", "老化", "轮次", "排查"),
            "OP-02": ("stress", "deadlock", "benchmark", "floor price", "压测", "死锁", "底牌", "报价"),
            "OP-03": ("pilot", "roi", "conversion", "budget", "试投", "转化率", "止损", "预算"),
            "OP-04": ("peak", "crowded", "quiet suite", "focus scope", "高峰", "嘈杂", "聚焦", "包间"),
            "OP-05": ("delay", "slip", "tomorrow", "pre-flight", "edge-case", "延期", "延后", "终检", "加固"),
            "OP-06": ("sprint", "roadmap", "request", "freeze", "加塞", "排期", "封版", "跨部门"),
            "OP-07": ("typhoon", "weather", "canceled", "70%", "outage across", "台风", "航班", "不可抗力", "高铁"),
        }
        hits = sum(1 for kw in bonuses.get(op_id, ()) if kw in low_blob)
        return min(3.5, 1.2 * hits)

    @staticmethod
    def _serialize_state_blob(state: dict[str, Any], facts_text: str) -> str:
        parts: list[str] = []
        if state:
            # Fast-path flat scalar extraction without full json.dumps escaping overhead
            for k, v in state.items():
                if v is None or v == "" or v == [] or v == {}:
                    continue
                if isinstance(v, str):
                    parts.append(f"{k}:{v}")
                elif isinstance(v, (int, float, bool)):
                    parts.append(f"{k}:{v}")
                elif isinstance(v, list) and all(isinstance(x, (str, int, float)) for x in v):
                    parts.append(f"{k}:{' '.join(str(x) for x in v)}")
                else:
                    parts.append(json.dumps({k: v}, ensure_ascii=False))
        if facts_text:
            parts.append(facts_text)
        return " ".join(parts)
