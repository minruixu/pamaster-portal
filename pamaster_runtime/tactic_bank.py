"""Dual-channel Pragmatic Tactic & Fact-Invariant Rhetorical Operator Bank.

Loads `data/tactic_operator_bank.json` and exposes typed lookup, schema validation,
checkpoint-aligned prompt cue formatting (`retrieved_tactic`), mental-account
compatibility checks, and circuit-breaker rule accessors.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

RUNTIME_DIR = Path(__file__).resolve().parent
DEFAULT_BANK_PATH = RUNTIME_DIR / "data" / "tactic_operator_bank.json"


@dataclass(frozen=True)
class InternalTacticCard:
    tactic_id: str
    channel: str
    modes: tuple[str, ...]
    scenario_intents: tuple[str, ...]
    execution_statuses: tuple[str, ...]
    decision_urgencies: tuple[str, ...]
    name_zh: str
    name_en: str
    cue_zh: str
    cue_en: str
    discourse_recipe: tuple[str, ...]
    anti_patterns: tuple[str, ...]
    max_sentences: int

    def format_prompt_cue(self, lang: str = "zh") -> str:
        """Return the exact concise `retrieved_tactic` string expected by fine-tuned Talker checkpoints."""
        return self.cue_zh if lang == "zh" else self.cue_en


@dataclass(frozen=True)
class RhetoricalOperatorCard:
    operator_id: str
    card_id: str
    channel: str
    cooldown_exempt: bool
    name_zh: str
    name_en: str
    skeleton_zh: str
    skeleton_en: str
    failure_reversibility: tuple[str, ...]
    audience_mental_accounts: tuple[str, ...]
    compatible_info_asymmetry_states: tuple[str, ...]
    incompatible_mental_accounts: tuple[str, ...]
    compatible_fallbacks: tuple[str, ...]
    do_not_call_when: tuple[str, ...]
    rhetorical_steps: dict[str, str]
    forbidden_cliches_zh: tuple[str, ...]
    forbidden_cliches_en: tuple[str, ...]
    exemplars: tuple[str, ...]

    def format_prompt_cue(self, lang: str = "zh") -> str:
        """Render the exact `name + 3-step skeleton` prompt cue trained in `operators_and_profiles.py`."""
        if lang == "zh":
            return f"{self.name_zh} — {self.skeleton_zh}"
        return f"{self.name_en} — {self.skeleton_en}"

    def is_mental_account_vetoed(self, mental_account: str) -> bool:
        norm = (mental_account or "").strip().lower()
        return norm in {m.lower() for m in self.incompatible_mental_accounts}


class TacticOperatorBank:
    """In-memory validated store for internal secretary tactics and external OP-01..OP-08 operators."""

    def __init__(self, bank_path: Path | str = DEFAULT_BANK_PATH) -> None:
        self.bank_path = Path(bank_path)
        raw = json.loads(self.bank_path.read_text(encoding="utf-8"))
        self.schema_version: str = str(raw.get("schema_version", "1.0.0"))
        self._internal: dict[str, InternalTacticCard] = {}
        self._external: dict[str, RhetoricalOperatorCard] = {}
        self._card_id_to_op: dict[str, str] = {}

        for item in raw.get("internal_tactics", []):
            idx = item.get("index_key", {})
            card = InternalTacticCard(
                tactic_id=str(item["tactic_id"]),
                channel=str(item.get("channel", "to_owner")),
                modes=tuple(item.get("modes", ["state_verbalize"])),
                scenario_intents=tuple(idx.get("scenario_intent", [])),
                execution_statuses=tuple(idx.get("execution_status", [])),
                decision_urgencies=tuple(idx.get("decision_urgency", [])),
                name_zh=str(item["name_zh"]),
                name_en=str(item["name_en"]),
                cue_zh=str(item["cue_zh"]),
                cue_en=str(item["cue_en"]),
                discourse_recipe=tuple(item.get("discourse_recipe", [])),
                anti_patterns=tuple(item.get("anti_patterns", [])),
                max_sentences=int(item.get("max_sentences", 2)),
            )
            if card.channel != "to_owner":
                raise ValueError(f"Internal tactic {card.tactic_id} must have channel=='to_owner'")
            self._internal[card.tactic_id] = card

        for item in raw.get("external_operators", []):
            trig = item.get("routing_triggers", {})
            card = RhetoricalOperatorCard(
                operator_id=str(item["operator_id"]),
                card_id=str(item["card_id"]),
                channel=str(item.get("channel", "to_external")),
                cooldown_exempt=bool(item.get("cooldown_exempt", False)),
                name_zh=str(item["name_zh"]),
                name_en=str(item["name_en"]),
                skeleton_zh=str(item["skeleton_zh"]),
                skeleton_en=str(item["skeleton_en"]),
                failure_reversibility=tuple(trig.get("failure_reversibility", [])),
                audience_mental_accounts=tuple(trig.get("audience_mental_account", [])),
                compatible_info_asymmetry_states=tuple(trig.get("compatible_info_asymmetry_states", [])),
                incompatible_mental_accounts=tuple(item.get("incompatible_mental_accounts", [])),
                compatible_fallbacks=tuple(item.get("compatible_fallbacks", [])),
                do_not_call_when=tuple(item.get("do_not_call_when", [])),
                rhetorical_steps=dict(item.get("rhetorical_operator", {})),
                forbidden_cliches_zh=tuple(item.get("forbidden_cliches_zh", [])),
                forbidden_cliches_en=tuple(item.get("forbidden_cliches_en", [])),
                exemplars=tuple(item.get("exemplars", [])),
            )
            if card.channel != "to_external":
                raise ValueError(f"External operator {card.operator_id} must have channel=='to_external'")
            self._external[card.operator_id] = card
            self._card_id_to_op[card.card_id] = card.operator_id

        self.circuit_breaker_rules: dict[str, Any] = dict(raw.get("circuit_breaker_rules", {}))
        self._validate_integrity()

    def _validate_integrity(self) -> None:
        expected_ops = {f"OP-0{i}" for i in range(1, 9)}
        missing = expected_ops - set(self._external.keys())
        if missing:
            raise ValueError(f"Missing mandatory external operators: {sorted(missing)}")
        if not self._external["OP-08"].cooldown_exempt:
            raise ValueError("OP-08 circuit-breaker operator MUST be cooldown_exempt=True")
        required_internal = {
            "TAC-BLUF-DIRECT",
            "TAC-HONEST-BLOCKER",
            "TAC-IRREVERSIBLE-HOLD",
            "TAC-PENDING-FIDELITY",
            "TAC-FAST-ACK",
            "TAC-DETAIL-EXPAND",
        }
        missing_int = required_internal - set(self._internal.keys())
        if missing_int:
            raise ValueError(f"Missing mandatory internal tactics: {sorted(missing_int)}")

    @property
    def internal_tactics(self) -> dict[str, InternalTacticCard]:
        return dict(self._internal)

    @property
    def external_operators(self) -> dict[str, RhetoricalOperatorCard]:
        return dict(self._external)

    def normalize_operator_id(self, op_or_card_id: str) -> str:
        key = (op_or_card_id or "").strip()
        if key in self._external:
            return key
        if key in self._card_id_to_op:
            return self._card_id_to_op[key]
        upper = key.upper()
        if upper in self._external:
            return upper
        if upper in self._card_id_to_op:
            return self._card_id_to_op[upper]
        raise KeyError(f"Unknown operator or card ID: {op_or_card_id!r}")

    def get_internal(self, tactic_id: str) -> InternalTacticCard:
        return self._internal[tactic_id]

    def get_external(self, op_or_card_id: str) -> RhetoricalOperatorCard:
        return self._external[self.normalize_operator_id(op_or_card_id)]

    def format_cue(self, tactic_or_op_id: str, lang: str = "zh") -> str:
        if tactic_or_op_id in self._internal:
            return self._internal[tactic_or_op_id].format_prompt_cue(lang=lang)
        norm_op = self.normalize_operator_id(tactic_or_op_id)
        return self._external[norm_op].format_prompt_cue(lang=lang)
