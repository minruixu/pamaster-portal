"""Persistent Per-Contact Rhetorical Operator Cooldown Pool (`docs/06 §5.2`).

Prevents repetitive rhetorical formulas to the same external recipient across
consecutive interactions while guaranteeing two hard safety invariants:
  1. `OP-08` (Red-Line Circuit Breaker) is ALWAYS exempt from cooldown blocking.
  2. When all compatible operators for a contact are inside the active cooldown
     window, the store exposes exact recency (`last_used_key`) so the router can
     decay gracefully to the Least-Recently-Used compatible operator without
     crossing mental-account hard vetoes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Any


EXEMPT_OPERATORS: frozenset[str] = frozenset({"OP-08", "OP08_CIRCUIT_BREAKER_SURGICAL_OWNERSHIP"})


def parse_iso_timestamp(value: str | date | datetime | None) -> datetime:
    """Parse `YYYY-MM-DD` or ISO-8601 datetime into a normalized timezone-aware UTC datetime."""
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    raw = str(value).strip()
    if not raw:
        return datetime.now(timezone.utc)
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        dt = datetime.strptime(raw, "%Y-%m-%d")
        return dt.replace(tzinfo=timezone.utc)
    if len(raw) == 7 and raw[4] == "-":
        dt = datetime.strptime(raw + "-01", "%Y-%m-%d")
        return dt.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(raw)
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@dataclass
class OperatorUsageRecord:
    operator_id: str
    tactic_id: str
    used_at: str
    turn_seq: int

    def to_dict(self, cooldown_active: bool = True) -> dict[str, Any]:
        return {
            "operator_id": self.operator_id,
            "tactic_id": self.tactic_id,
            "used_at": self.used_at,
            "turn_seq": self.turn_seq,
            "cooldown_active": cooldown_active,
        }


@dataclass
class ContactCooldownProfile:
    contact_id: str
    relationship_role: str = "external_stakeholder"
    mental_account_tags: list[str] = field(default_factory=list)
    cooldown_window_days: int = 21
    cooldown_turn_window: int = 2
    turn_counter: int = 0
    recent_used_operators: list[OperatorUsageRecord] = field(default_factory=list)

    def to_dict(self, as_of: datetime | None = None) -> dict[str, Any]:
        ref = as_of or datetime.now(timezone.utc)
        return {
            "contact_id": self.contact_id,
            "relationship_role": self.relationship_role,
            "mental_account_tags": list(self.mental_account_tags),
            "cooldown_window_days": self.cooldown_window_days,
            "cooldown_turn_window": self.cooldown_turn_window,
            "turn_counter": self.turn_counter,
            "recent_used_operators": [
                rec.to_dict(cooldown_active=self._is_record_active(rec, ref))
                for rec in self.recent_used_operators
            ],
        }

    def _is_record_active(self, rec: OperatorUsageRecord, as_of: datetime) -> bool:
        if rec.operator_id in EXEMPT_OPERATORS or rec.tactic_id in EXEMPT_OPERATORS:
            return False
        used_dt = parse_iso_timestamp(rec.used_at)
        delta = as_of - used_dt
        # Clock-skew safety (Codex audit §1.3): future `used_at` conservatively remains active
        if delta < timedelta(0):
            return True
        window_td = timedelta(days=self.cooldown_window_days)
        # Exact half-open 21-day boundary: [0, T) is cooling; delta >= T is expired
        return timedelta(0) <= delta < window_td


class ContactCooldownStore:
    """File-backed or in-memory per-contact rhetorical operator cooldown pool."""

    EXEMPT_OPERATORS = EXEMPT_OPERATORS

    def __init__(
        self,
        store_path: Path | str | None = None,
        default_window_days: int = 21,
        default_turn_window: int = 2,
    ) -> None:
        self.store_path = Path(store_path) if store_path is not None else None
        self.default_window_days = int(default_window_days)
        self.default_turn_window = int(default_turn_window)
        self._contacts: dict[str, ContactCooldownProfile] = {}
        if self.store_path is not None and self.store_path.exists():
            self._load()

    def _load(self) -> None:
        if self.store_path is None or not self.store_path.exists():
            return
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        contacts_raw = raw.get("contacts", raw) if isinstance(raw, dict) else {}
        if isinstance(contacts_raw, list):
            contacts_iter = {c["contact_id"]: c for c in contacts_raw if isinstance(c, dict) and "contact_id" in c}
        else:
            contacts_iter = contacts_raw
        for cid, entry in contacts_iter.items():
            recs = [
                OperatorUsageRecord(
                    operator_id=str(r.get("operator_id") or r.get("tactic_id", "")),
                    tactic_id=str(r.get("tactic_id") or r.get("operator_id", "")),
                    used_at=str(r.get("used_at", "")),
                    turn_seq=int(r.get("turn_seq", idx + 1)),
                )
                for idx, r in enumerate(entry.get("recent_used_operators", []))
            ]
            turn_counter = int(entry.get("turn_counter", len(recs)))
            self._contacts[str(cid)] = ContactCooldownProfile(
                contact_id=str(cid),
                relationship_role=str(entry.get("relationship_role", "external_stakeholder")),
                mental_account_tags=[str(t) for t in entry.get("mental_account_tags", [])],
                cooldown_window_days=int(entry.get("cooldown_window_days", self.default_window_days)),
                cooldown_turn_window=int(entry.get("cooldown_turn_window", self.default_turn_window)),
                turn_counter=turn_counter,
                recent_used_operators=recs,
            )

    def save(self, as_of: str | date | datetime | None = None) -> None:
        if self.store_path is None:
            return
        ref = parse_iso_timestamp(as_of)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0.0",
            "contacts": {cid: prof.to_dict(as_of=ref) for cid, prof in sorted(self._contacts.items())},
        }
        tmp_path = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.store_path)

    @staticmethod
    def _scoped_key(contact_id: str, owner_id: str = "default") -> str:
        cid = (contact_id or "").strip()
        oid = (owner_id or "default").strip() or "default"
        if not cid:
            return ""
        if oid == "default" and not cid.startswith("["):
            return cid
        return json.dumps([oid, cid], ensure_ascii=False, separators=(",", ":"))

    def upsert_contact(
        self,
        contact_id: str,
        relationship_role: str | None = None,
        mental_account_tags: list[str] | None = None,
        cooldown_window_days: int | None = None,
        cooldown_turn_window: int | None = None,
        owner_id: str = "default",
    ) -> ContactCooldownProfile:
        cid = self._scoped_key(contact_id, owner_id=owner_id)
        if not cid:
            raise ValueError("contact_id must be non-empty")
        prof = self._contacts.get(cid)
        if prof is None:
            prof = ContactCooldownProfile(
                contact_id=cid,
                relationship_role=relationship_role or "external_stakeholder",
                mental_account_tags=list(mental_account_tags or []),
                cooldown_window_days=(
                    int(cooldown_window_days) if cooldown_window_days is not None else self.default_window_days
                ),
                cooldown_turn_window=(
                    int(cooldown_turn_window) if cooldown_turn_window is not None else self.default_turn_window
                ),
            )
            self._contacts[cid] = prof
        else:
            if relationship_role:
                prof.relationship_role = relationship_role
            if mental_account_tags is not None:
                merged = list(dict.fromkeys([*prof.mental_account_tags, *mental_account_tags]))
                prof.mental_account_tags = merged
            if cooldown_window_days is not None:
                prof.cooldown_window_days = int(cooldown_window_days)
            if cooldown_turn_window is not None:
                prof.cooldown_turn_window = int(cooldown_turn_window)
        self.save()
        return prof

    def get_contact(self, contact_id: str, owner_id: str = "default") -> ContactCooldownProfile | None:
        key = self._scoped_key(contact_id, owner_id=owner_id)
        return self._contacts.get(key) if key else None

    def active_cooldown_operators(
        self,
        contact_id: str | None,
        as_of: str | date | datetime | None = None,
        owner_id: str = "default",
    ) -> set[str]:
        """Return set of `operator_id`s currently on cooldown for `contact_id` (`OP-08` never included)."""
        if not contact_id or not str(contact_id).strip():
            return set()
        prof = self.get_contact(contact_id, owner_id=owner_id)
        if prof is None:
            return set()
        ref = parse_iso_timestamp(as_of)
        blocked: set[str] = set()
        for rec in prof.recent_used_operators:
            if rec.operator_id in self.EXEMPT_OPERATORS or rec.tactic_id in self.EXEMPT_OPERATORS:
                continue
            if prof._is_record_active(rec, ref):
                blocked.add(rec.operator_id)
        return blocked

    def is_on_cooldown(
        self,
        contact_id: str | None,
        operator_id: str,
        as_of: str | date | datetime | None = None,
        owner_id: str = "default",
    ) -> bool:
        if operator_id in self.EXEMPT_OPERATORS:
            return False
        return operator_id in self.active_cooldown_operators(contact_id, as_of=as_of, owner_id=owner_id)

    def last_used_sort_key(
        self,
        contact_id: str | None,
        operator_id: str,
        owner_id: str = "default",
    ) -> tuple[float, int]:
        """Return `(unix_seconds, turn_seq)` of the most recent usage (`(-inf, -1)` if never used).

        Smaller values mean *older* (Least-Recently-Used) and are preferred during full-saturation decay.
        """
        if not contact_id or not str(contact_id).strip():
            return (float("-inf"), -1)
        prof = self.get_contact(contact_id, owner_id=owner_id)
        if prof is None:
            return (float("-inf"), -1)
        latest: tuple[float, int] = (float("-inf"), -1)
        for rec in prof.recent_used_operators:
            if rec.operator_id == operator_id or rec.tactic_id == operator_id:
                ts = parse_iso_timestamp(rec.used_at).timestamp()
                cand = (ts, rec.turn_seq)
                if cand > latest:
                    latest = cand
        return latest

    def record_usage(
        self,
        contact_id: str,
        operator_id: str,
        tactic_id: str | None = None,
        used_at: str | date | datetime | None = None,
        relationship_role: str | None = None,
        mental_account_tags: list[str] | None = None,
        owner_id: str = "default",
    ) -> ContactCooldownProfile:
        prof = self.upsert_contact(
            contact_id=contact_id,
            relationship_role=relationship_role,
            mental_account_tags=mental_account_tags,
            owner_id=owner_id,
        )
        ref = parse_iso_timestamp(used_at)
        iso_utc = ref.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        prof.turn_counter += 1
        prof.recent_used_operators.append(
            OperatorUsageRecord(
                operator_id=operator_id,
                tactic_id=tactic_id or operator_id,
                used_at=iso_utc,
                turn_seq=prof.turn_counter,
            )
        )
        # Keep bounded history while preserving the latest record for every non-exempt operator (Codex CD-06)
        if len(prof.recent_used_operators) > 32:
            latest_idx_by_op: dict[str, int] = {}
            for idx, r in enumerate(prof.recent_used_operators):
                if r.operator_id not in self.EXEMPT_OPERATORS:
                    latest_idx_by_op[r.operator_id] = idx
            keep_indices = set(latest_idx_by_op.values()) | set(
                range(len(prof.recent_used_operators) - 24, len(prof.recent_used_operators))
            )
            prof.recent_used_operators = [
                r for idx, r in enumerate(prof.recent_used_operators) if idx in keep_indices
            ]
        self.save(as_of=ref)
        return prof
