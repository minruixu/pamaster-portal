"""Cross-Lingual Memory & Anchor Retriever with Non-Cheating Temporal/Supersession Filtering.

Implements Codex-audited (`pamaster_runtime/logs/codex_consult_01_router_retriever_audit.md`)
strict train/test isolation on `tier1_retrieval_triplets.jsonl` (`3,196` four-way ZH/EN triplets:
`train = 2,844`, `val/test = 352`, `0` `group_id` overlap):

1. **Zero Train->Test Leakage**:
   - All index/scoring parameters — Robertson BM25 IDF & `avgdl`, Character `(2,4)`-gram IDF,
     Word/CJK `(1,2)`-gram IDF, and the Directional Bilingual Discounted-PPMI Query-Expansion
     Bridge (`zh <-> en`) — are fitted **exclusively on `train` (`2,844` rows)** and locked with
     a deterministic SHA-256 `artifact_fingerprint()`.
2. **Non-Cheating Temporal & Version Supersession Gate**:
   - NEVER reads raw `validity_meta["negative_active"]` (which in Class-B topical datasets like
     `PersonaMem-v2`, `ChMap-Data`, and `VCSum` is a query-relative label rather than a lifecycle property).
   - Evaluates eligibility strictly from canonical memory lifecycle metadata:
     (a) `valid_from` / `valid_until` vs `reference_date` (`YYYY-MM-DD`, inclusive `valid_until`);
     (b) `superseded_by` pointing to an effective successor record (`valid_from <= reference_date`);
     (c) Multi-session state supersession (`(persona_id, fact_slot, session_order)`) when an evolved
         later session snapshot replaces an earlier baseline snapshot of the same persona/slot;
     (d) Embedded policy revision date supersession within the same `(scope_id, policy_topic)` when
         explicit `2026年11月...修订` supersedes an earlier `2025年...` policy memo.
   - Reports `Recall@1/3/5`, `MRR`, `Class-A Expired-Memory Rejection Rate (EMRR)`,
     `Class-B Topical Distractor Retention Rate` (target `100%`), and `Active-Positive Retention Rate` (`100%`).
3. **Pluggable Dense Neural Encoder Fusion**:
   - Runs in pure Python stdlib out-of-the-box (`backend="local_hybrid"`), and seamlessly fuses
     precomputed or live `multilingual-e5-small` / fine-tuned dense embeddings (`backend="dense_hybrid"`)
     when available from `[g4]` GPU runs.
"""
from __future__ import annotations

import calendar
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRIPLETS_PATH = (
    REPO_ROOT / "dataset" / "pragmatic_training" / "merged_tier1" / "tier1_retrieval_triplets.jsonl"
)
DEFAULT_PRECOMPUTED_DENSE_PATH = Path(__file__).resolve().parent / "logs" / "val_e5_finetuned_embeddings.json"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_NUM_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_EMBEDDED_YM_ZH_RE = re.compile(r"(20\d{2})年(?:(\d{1,2})月|(春|夏|秋|冬)季?)?")
_EMBEDDED_YM_ISO_RE = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])(?:-([0-3]\d))?\b")

_SEASON_TO_MONTH = {"春": "03", "夏": "06", "秋": "09", "冬": "12"}

_EN_STOPWORDS = frozenset(
    {
        "the", "a", "an", "to", "of", "in", "for", "on", "with", "at", "by", "from", "is", "are",
        "was", "were", "be", "been", "do", "does", "did", "we", "our", "my", "me", "i", "you",
        "your", "what", "which", "who", "how", "when", "where", "that", "this", "it", "and", "or",
        "as", "if", "so", "up", "right", "now", "following", "just", "can", "could", "would", "should",
    }
)
_ZH_STOPCHARS = frozenset("的了是在我有和就人不都一一个上也很到说要去你着没有看好自己这那请问下帮查核对最新现在怎么什么哪")

# Domain-general bilingual workplace/time/policy anchor glossary (zero benchmark/val inspection;
# standard dictionary equivalents bridging disjoint scripts alongside train-mined PPMI associations).
_STATIC_BILINGUAL_LEXICON: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("budget", "cap", "nightly", "accommodation", "hotel"), ("预算", "上限", "差旅", "住宿", "酒店")),
    (("tax", "taxes", "including", "all-in", "vat"), ("含税", "税", "专票", "总价")),
    (("deploy", "region", "cluster", "inference", "latency", "tokyo"), ("部署", "区域", "集群", "推理", "延迟", "东京")),
    (("branch", "hotfix", "pr", "pull", "merge", "release", "review"), ("分支", "热修复", "补丁", "合入", "审核", "初审", "代码")),
    (("intern", "cto", "lead", "architecture", "owner"), ("实习生", "负责人", "架构", "主官")),
    (("vendor", "supplier", "settlement", "currency", "invoice", "net-45", "net-15", "sgd", "rmb", "usd"), ("供应商", "结算", "币种", "账期", "合同", "离岸", "人民币", "新加坡元", "美元")),
    (("roadshow", "buffer", "calendar", "back-to-back", "minutes", "25", "silent"), ("路演", "缓冲", "日程", "会议", "背靠背", "25", "分钟", "静默")),
    (("hardware", "supply", "chain", "semiconductor", "wafer", "photomask", "28nm"), ("硬件", "供应链", "车规", "流片", "光罩", "28nm", "内控")),
    (("expense", "reimbursement", "finance", "approval", "admin"), ("报销", "费用", "财务", "审批", "行政")),
    (("flight", "seat", "aisle", "window", "airline", "airport"), ("机票", "航班", "座位", "过道", "靠窗", "机场")),
    (("coffee", "oat", "latte", "sugar", "americano"), ("咖啡", "燕麦", "拿铁", "糖", "美式")),
    (("vegetarian", "eggs", "meat", "chicken", "menu", "dinner", "diet"), ("吃素", "素食", "蛋", "鸡肉", "菜单", "晚饭")),
    (("package", "delivery", "courier", "reception", "front", "door", "move"), ("快递", "包裹", "前台", "家门口", "搬家")),
    (("incident", "outage", "production", "notification", "after-hours", "night"), ("事故", "生产", "故障", "推送", "通知", "下班", "晚上")),
    (("meeting", "team", "wednesday", "monday", "afternoon", "morning"), ("组会", "团队", "周三", "周一", "下午", "上午")),
    (("recap", "debrief", "summary", "shared", "document", "email"), ("复盘", "总结", "共享", "文档", "邮件")),
    (("delay", "client", "customer", "blame", "update", "sync"), ("延期", "客户", "追责", "同步", "进度")),
    (("family", "sister", "casual", "formal", "text"), ("家人", "姐姐", "客套", "短信", "平时")),
    (("podcast", "history", "commute", "weekend", "half", "hour"), ("播客", "历史", "通勤", "周末", "半小时")),
    (("nda", "legal", "clause", "redline", "liability", "cap", "audit"), ("保密", "法务", "条款", "红线", "责任", "审计", "风控")),
    (("clinical", "hospital", "trial", "patient", "irb", "protocol"), ("临床", "医院", "试验", "患者", "伦理", "方案")),
    (("backup", "retention", "log", "encryption", "key", "security"), ("备份", "留存", "日志", "加密", "密钥", "安全")),
    (("travel", "visa", "rail", "business", "class", "economy"), ("出差", "签证", "高铁", "商务座", "经济舱")),
    (("hiring", "headcount", "offer", "salary", "interview", "candidate"), ("招聘", "编制", "薪资", "面试", "候选人")),
)


def normalize_date_str(value: str | None, *, end_of_month: bool = True) -> str | None:
    """Normalize `YYYY-MM` or `YYYY-MM-DD` to comparable `YYYY-MM-DD` date string."""
    if not value:
        return None
    s = str(value).strip()
    if not s:
        return None
    if len(s) == 7 and s[4] == "-":
        try:
            yr, mo = int(s[:4]), int(s[5:7])
            if 1 <= mo <= 12:
                day = calendar.monthrange(yr, mo)[1] if end_of_month else 1
                return f"{yr:04d}-{mo:02d}-{day:02d}"
        except ValueError:
            return None
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return None


def extract_embedded_ym(text: str) -> str | None:
    """Extract explicit embedded policy revision timestamp (`YYYY-MM`) if present in memory text."""
    m_zh = _EMBEDDED_YM_ZH_RE.search(text or "")
    if m_zh:
        yr, mo, season = m_zh.groups()
        if mo:
            return f"{yr}-{int(mo):02d}"
        if season in _SEASON_TO_MONTH:
            return f"{yr}-{_SEASON_TO_MONTH[season]}"
        return f"{yr}-01"
    m_iso = _EMBEDDED_YM_ISO_RE.search(text or "")
    if m_iso:
        return f"{m_iso.group(1)}-{m_iso.group(2)}"
    return None


def _normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").casefold().strip()


def tokenize_multilingual(text: str) -> list[str]:
    """Deterministic script-aware tokenizer producing Latin words/codes + CJK unigrams & bigrams."""
    norm = _normalize_text(text)
    tokens: list[str] = []
    # 1. Latin / numeric / code tokens
    for m in _LATIN_NUM_RE.finditer(norm):
        w = m.group(0)
        tokens.append(w)
        # Lightweight morphological stem for English plurals/gerunds/past tense
        if len(w) >= 5 and w.isalpha():
            if w.endswith("ing") and len(w) >= 6:
                tokens.append(w[:-3])
            elif w.endswith("ies") and len(w) >= 6:
                tokens.append(w[:-3] + "y")
            elif w.endswith("ed") and len(w) >= 5:
                tokens.append(w[:-2])
            elif w.endswith("s") and not w.endswith("ss"):
                tokens.append(w[:-1])

    # 2. Contiguous CJK spans -> unigrams + bigrams
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", norm)
    for run in cjk_runs:
        for ch in run:
            tokens.append(ch)
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])
    return tokens


def extract_content_bridge_terms(text: str) -> tuple[set[str], set[str]]:
    """Separate English content stems and Chinese content bigrams/chars for bilingual PPMI mining."""
    norm = _normalize_text(text)
    en_terms: set[str] = set()
    for m in _LATIN_NUM_RE.finditer(norm):
        w = m.group(0)
        if w in _EN_STOPWORDS or (len(w) < 2 and not w.isdigit()):
            continue
        en_terms.add(w)
        if len(w) >= 5 and w.isalpha() and w.endswith("s") and not w.endswith("ss"):
            en_terms.add(w[:-1])

    zh_terms: set[str] = set()
    for run in re.findall(r"[\u4e00-\u9fff]+", norm):
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if not (bg[0] in _ZH_STOPCHARS and bg[1] in _ZH_STOPCHARS):
                zh_terms.add(bg)
        for ch in run:
            if ch not in _ZH_STOPCHARS:
                zh_terms.add(ch)
    return en_terms, zh_terms


def extract_char_ngrams(text: str, min_n: int = 2, max_n: int = 4) -> Counter[str]:
    norm = re.sub(r"\s+", " ", _normalize_text(text))
    counts: Counter[str] = Counter()
    if len(norm) == 1:
        counts[norm] += 1
        return counts
    for n in range(min_n, max_n + 1):
        for i in range(len(norm) - n + 1):
            gram = norm[i : i + n]
            if gram.strip():
                counts[gram] += 1
    return counts


def extract_word_ngrams(tokens: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for i, t in enumerate(tokens):
        counts[t] += 1
        if i + 1 < len(tokens):
            counts[f"{t}_{tokens[i + 1]}"] += 1
    return counts


@dataclass(frozen=True)
class MemoryRecord:
    """Canonical unlabeled memory item stored in the Dual-KB Memory Pool."""

    memory_id: str
    text: str
    lang: str = "zh"
    valid_from: str | None = None
    valid_until: str | None = None
    superseded_by: str | None = None
    fact_slot_key: str | None = None
    persona_id: str | None = None
    session_order: int | None = None
    embedded_revision_ym: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalHit:
    memory_id: str
    text: str
    score: float
    rank: int
    component_scores: dict[str, float]


class CrossLingualMemoryRetriever:
    """Train-fitted Cross-Lingual Hybrid Memory Retriever + Non-Cheating Lifecycle Filter."""

    def __init__(
        self,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
        weights: tuple[float, float, float, float] = (0.34, 0.18, 0.16, 0.32),
    ) -> None:
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self.rrf_k = int(rrf_k)
        self.weights = weights  # (bm25, char_ngram, word_ngram, bilingual_bridge)

        # Frozen train-only statistical artifacts
        self._is_fitted: bool = False
        self._train_doc_count: int = 0
        self._avg_doc_len: float = 1.0
        self._bm25_df: dict[str, int] = {}
        self._char_idf: dict[str, float] = {}
        self._word_idf: dict[str, float] = {}
        self._bridge_en_to_zh: dict[str, list[tuple[str, float]]] = {}
        self._bridge_zh_to_en: dict[str, list[tuple[str, float]]] = {}
        self._artifact_sha256: str = ""

        # Runtime indexed memory corpus (unlabeled) + Precomputed Inverted Posting Lists (`T_ctrl` fast path)
        self._memories: dict[str, MemoryRecord] = {}
        self._doc_tokens: dict[str, Counter[str]] = {}
        self._doc_lens: dict[str, int] = {}
        self._doc_bm25_denom: dict[str, float] = {}
        self._doc_char_vecs: dict[str, tuple[dict[str, float], float]] = {}
        self._doc_word_vecs: dict[str, tuple[dict[str, float], float]] = {}
        self._doc_bridge_terms: dict[str, tuple[set[str], set[str]]] = {}
        self._doc_script: dict[str, str] = {}
        self._inv_bm25: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self._inv_char: dict[str, list[tuple[str, float]]] = defaultdict(list)
        self._inv_word: dict[str, list[tuple[str, float]]] = defaultdict(list)
        self._inv_bridge_zh: dict[str, list[str]] = defaultdict(list)
        self._inv_bridge_en: dict[str, list[str]] = defaultdict(list)
        self._elig_cache: dict[tuple[str, bool], list[str]] = {}
        self._slot_latest_session: dict[tuple[str, str], int] = {}
        self._slot_latest_ym: dict[str, str] = {}
        self._active_ids_cache: set[str] = set()

        # Optional dense embeddings (`memory_id -> L2-normalized tuple/list[float]`)
        self._dense_doc_vecs: dict[str, list[float]] = {}
        self._dense_query_fn: Callable[[str], list[float]] | None = None

    # ------------------------------------------------------------------
    # 1. Strict Train-Only Fitting & Cryptographic Freeze Fingerprint
    # ------------------------------------------------------------------
    def fit_from_triplets(self, train_triplets: list[dict[str, Any]]) -> "CrossLingualMemoryRetriever":
        """Fit all IDF, BM25 length, and bilingual PPMI bridge tables strictly on explicit `split=='train'`."""
        for row in train_triplets:
            sp = str(row.get("split") or "").strip().lower()
            if sp != "train":
                raise ValueError(
                    f"Leakage firewall: fit_from_triplets requires explicit split=='train', got id={row.get('id')} split={sp!r}!"
                )
        # Clear any previously indexed corpus so refit never leaves stale TF-IDF vectors (Codex RE-06)
        self._memories.clear()
        self._doc_tokens.clear()
        self._doc_lens.clear()
        self._doc_bm25_denom.clear()
        self._doc_char_vecs.clear()
        self._doc_word_vecs.clear()
        self._doc_bridge_terms.clear()
        self._doc_script.clear()
        self._inv_bm25.clear()
        self._inv_char.clear()
        self._inv_word.clear()
        self._inv_bridge_zh.clear()
        self._inv_bridge_en.clear()
        self._elig_cache.clear()
        self._dense_doc_vecs.clear()
        self._dense_query_fn = None

        unique_docs: list[str] = []
        seen_docs: set[str] = set()
        for row in train_triplets:
            for key in ("positive_memory", "hard_negative_expired_or_wrong_target"):
                txt = str(row.get(key) or "").strip()
                if txt and txt not in seen_docs:
                    seen_docs.add(txt)
                    unique_docs.append(txt)

        if not unique_docs:
            raise ValueError("Cannot fit retriever on empty training document set")

        n_docs = len(unique_docs)
        bm25_df: Counter[str] = Counter()
        char_df: Counter[str] = Counter()
        word_df: Counter[str] = Counter()
        total_len = 0

        for doc in unique_docs:
            toks = tokenize_multilingual(doc)
            total_len += len(toks)
            for t in set(toks):
                bm25_df[t] += 1
            for cg in extract_char_ngrams(doc).keys():
                char_df[cg] += 1
            for wg in extract_word_ngrams(toks).keys():
                word_df[wg] += 1

        self._train_doc_count = n_docs
        self._avg_doc_len = max(1.0, total_len / n_docs)
        self._bm25_df = dict(sorted(bm25_df.items()))
        # Keep DF>=2 n-grams for compact, low-noise TF-IDF vectors
        self._char_idf = {
            g: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for g, df in sorted(char_df.items())
            if df >= 2
        }
        self._word_idf = {
            g: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for g, df in sorted(word_df.items())
            if df >= 1
        }

        # Mine Directional Bilingual Discounted Positive-PMI Bridge strictly from train (query, positive_memory)
        # counting each (group_id, en_term, zh_term) at most ONCE per training group (Codex §2.7!)
        en_group_counts: Counter[str] = Counter()
        zh_group_counts: Counter[str] = Counter()
        pair_group_counts: Counter[tuple[str, str]] = Counter()
        group_en_seen: dict[str, set[str]] = defaultdict(set)
        group_zh_seen: dict[str, set[str]] = defaultdict(set)

        for idx, row in enumerate(train_triplets):
            gid = str(row.get("group_id") or f"row_{idx}")
            q_en, q_zh = extract_content_bridge_terms(str(row.get("query", "")))
            p_en, p_zh = extract_content_bridge_terms(str(row.get("positive_memory", "")))
            all_en = q_en | p_en
            all_zh = q_zh | p_zh
            if all_en and all_zh:
                group_en_seen[gid].update(all_en)
                group_zh_seen[gid].update(all_zh)

        n_bilingual_groups = max(1, len(group_en_seen))
        for gid in sorted(group_en_seen.keys()):
            ens = group_en_seen[gid]
            zhs = group_zh_seen[gid]
            for e in ens:
                en_group_counts[e] += 1
            for z in zhs:
                zh_group_counts[z] += 1
            for e in ens:
                for z in zhs:
                    pair_group_counts[(e, z)] += 1

        raw_en_to_zh: dict[str, list[tuple[str, float]]] = defaultdict(list)
        raw_zh_to_en: dict[str, list[tuple[str, float]]] = defaultdict(list)

        for (e, z), c_ez in pair_group_counts.items():
            if c_ez < 2:
                continue
            c_e = en_group_counts[e]
            c_z = zh_group_counts[z]
            pmi = math.log((c_ez * n_bilingual_groups) / max(1, c_e * c_z))
            if pmi <= 0.0:
                continue
            discount = c_ez / (c_ez + 4.0)
            weight = discount * pmi
            if weight > 0.05:
                raw_en_to_zh[e].append((z, weight))
                raw_zh_to_en[z].append((e, weight))

        # Merge domain-general static bilingual dictionary anchors with high confidence weight
        for en_tuple, zh_tuple in _STATIC_BILINGUAL_LEXICON:
            for e in en_tuple:
                for z in zh_tuple:
                    raw_en_to_zh[e].append((z, 2.2))
                    raw_zh_to_en[z].append((e, 2.2))
                    if len(z) == 2:
                        raw_en_to_zh[e].append((z[0], 0.8))
                        raw_en_to_zh[e].append((z[1], 0.8))

        self._bridge_en_to_zh = self._normalize_top_bridge(raw_en_to_zh, top_k=8)
        self._bridge_zh_to_en = self._normalize_top_bridge(raw_zh_to_en, top_k=8)
        self._is_fitted = True
        self._artifact_sha256 = self._compute_artifact_fingerprint()
        return self

    @staticmethod
    def _normalize_top_bridge(
        raw_map: dict[str, list[tuple[str, float]]],
        top_k: int = 8,
    ) -> dict[str, list[tuple[str, float]]]:
        agg_out: dict[str, list[tuple[str, float]]] = {}
        for src in sorted(raw_map.keys()):
            merged: dict[str, float] = {}
            for dst, w in raw_map[src]:
                if w > merged.get(dst, 0.0):
                    merged[dst] = w
            ranked = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            tot = sum(w for _, w in ranked)
            if tot > 0:
                agg_out[src] = [(dst, round(w / tot, 6)) for dst, w in ranked]
        return agg_out

    def _compute_artifact_fingerprint(self) -> str:
        payload = json.dumps(
            {
                "n_docs": self._train_doc_count,
                "avg_dl": self._avg_doc_len,
                "bm25_df": self._bm25_df,
                "char_idf": self._char_idf,
                "word_idf": self._word_idf,
                "bridge_e2z": self._bridge_en_to_zh,
                "bridge_z2e": self._bridge_zh_to_en,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def artifact_fingerprint(self) -> str:
        """Live cryptographic SHA-256 digest over 100% of train-fitted parameters (Codex RE-05)."""
        if not self._is_fitted:
            return ""
        return self._compute_artifact_fingerprint()

    # ------------------------------------------------------------------
    # 2. Indexing Canonical Unlabeled Memory Corpus & Lifecycle Registry
    # ------------------------------------------------------------------
    def index_memories(
        self,
        records: list[MemoryRecord],
        dense_vectors: dict[str, list[float]] | None = None,
        dense_query_encoder: Callable[[str], list[float]] | None = None,
    ) -> None:
        """Index a pool of unlabeled `MemoryRecord` items without altering any train-fitted parameters."""
        if not self._is_fitted:
            raise RuntimeError("Call fit_from_triplets(train_rows) before index_memories()")

        self._memories.clear()
        self._doc_tokens.clear()
        self._doc_lens.clear()
        self._doc_bm25_denom.clear()
        self._doc_char_vecs.clear()
        self._doc_word_vecs.clear()
        self._doc_bridge_terms.clear()
        self._doc_script.clear()
        self._inv_bm25.clear()
        self._inv_char.clear()
        self._inv_word.clear()
        self._inv_bridge_zh.clear()
        self._inv_bridge_en.clear()
        self._elig_cache.clear()
        self._slot_latest_session.clear()
        self._slot_latest_ym.clear()
        self._active_ids_cache.clear()

        seen_mids: set[str] = set()
        for rec in records:
            if rec.memory_id in seen_mids:
                raise ValueError(f"Duplicate memory_id in index_memories: {rec.memory_id!r}")
            seen_mids.add(rec.memory_id)
            mid = rec.memory_id
            self._memories[mid] = rec
            self._active_ids_cache.add(mid)
            self._doc_script[mid] = "zh" if _CJK_RE.search(rec.text) else "en"
            toks = tokenize_multilingual(rec.text)
            t_counts = Counter(toks)
            dl = max(1, len(toks))
            self._doc_tokens[mid] = t_counts
            self._doc_lens[mid] = dl
            self._doc_bm25_denom[mid] = self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (dl / self._avg_doc_len))
            for term, tf in t_counts.items():
                self._inv_bm25[term].append((mid, tf))

            c_vec, c_norm = self._build_tfidf_vec(extract_char_ngrams(rec.text), self._char_idf)
            self._doc_char_vecs[mid] = (c_vec, c_norm)
            if c_norm > 0.0:
                inv_cn = 1.0 / c_norm
                for cg, cval in c_vec.items():
                    self._inv_char[cg].append((mid, cval * inv_cn))

            w_vec, w_norm = self._build_tfidf_vec(extract_word_ngrams(toks), self._word_idf)
            self._doc_word_vecs[mid] = (w_vec, w_norm)
            if w_norm > 0.0:
                inv_wn = 1.0 / w_norm
                for wg, wval in w_vec.items():
                    self._inv_word[wg].append((mid, wval * inv_wn))

            d_en, d_zh = extract_content_bridge_terms(rec.text)
            self._doc_bridge_terms[mid] = (d_en, d_zh)
            for e in d_en:
                self._inv_bridge_en[e].append(mid)
            for z in d_zh:
                self._inv_bridge_zh[z].append(mid)

            # Register multi-session lineage & embedded policy revision dates per logical fact_slot_key
            if rec.persona_id and rec.fact_slot_key and rec.session_order is not None:
                sk = (rec.persona_id, rec.fact_slot_key)
                if rec.session_order > self._slot_latest_session.get(sk, -1):
                    self._slot_latest_session[sk] = rec.session_order
            ym = rec.embedded_revision_ym or extract_embedded_ym(rec.text)
            if rec.fact_slot_key and ym:
                if ym > self._slot_latest_ym.get(rec.fact_slot_key, ""):
                    self._slot_latest_ym[rec.fact_slot_key] = ym

        self._dense_doc_vecs = dict(dense_vectors) if dense_vectors is not None else {}
        self._dense_query_fn = dense_query_encoder

    @staticmethod
    def _build_tfidf_vec(counts: Counter[str], idf_map: dict[str, float]) -> tuple[dict[str, float], float]:
        vec: dict[str, float] = {}
        sq = 0.0
        for g, c in counts.items():
            idf = idf_map.get(g)
            if idf is None:
                continue
            val = (1.0 + math.log(c)) * idf
            vec[g] = val
            sq += val * val
        return vec, math.sqrt(sq) if sq > 0.0 else 0.0

    # ------------------------------------------------------------------
    # 3. Non-Cheating Temporal & Version Supersession Gate (Codex §2.3)
    # ------------------------------------------------------------------
    def check_temporal_eligibility(
        self,
        record: MemoryRecord,
        reference_date: str = "2026-12-27",
    ) -> tuple[bool, str]:
        """Determine whether `record` is temporally active at `reference_date` using ONLY lifecycle metadata."""
        ref_norm = normalize_date_str(reference_date, end_of_month=True) or "2026-12-27"
        v_from = normalize_date_str(record.valid_from, end_of_month=False)
        v_until = normalize_date_str(record.valid_until, end_of_month=True)

        if v_from is not None and v_from > ref_norm:
            return False, "not_yet_valid"
        if v_until is not None and v_until < ref_norm:
            return False, "expired"

        # Explicit version successor check (`superseded_by`)
        if record.superseded_by:
            succ = self._memories.get(record.superseded_by)
            if succ is not None:
                succ_from = normalize_date_str(succ.valid_from)
                if succ_from and len(str(succ.valid_from).strip()) == 7:
                    succ_from = str(succ.valid_from).strip() + "-01"
                if succ_from is None or succ_from <= ref_norm:
                    return False, "superseded"
            else:
                # Documented completed supersession pointer in snapshot metadata
                return False, "superseded"

        # Multi-session persona fact supersession (`(persona_id, fact_slot_key, session_order)`)
        if record.persona_id and record.fact_slot_key and record.session_order is not None:
            latest_sess = self._slot_latest_session.get((record.persona_id, record.fact_slot_key), record.session_order)
            if record.session_order < latest_sess:
                return False, "superseded_session"

        # Embedded policy revision date supersession within same logical policy slot
        ym = record.embedded_revision_ym or extract_embedded_ym(record.text)
        if record.fact_slot_key and ym and record.metadata.get("versioned_policy_slot"):
            latest_ym = self._slot_latest_ym.get(record.fact_slot_key, ym)
            if ym < latest_ym and (latest_ym + "-01") <= ref_norm:
                return False, "superseded_revision_date"

        return True, "eligible"

    # ------------------------------------------------------------------
    # 4. Hybrid Cross-Lingual Retrieval Scoring & Ranking
    # ------------------------------------------------------------------
    def _bm25_idf(self, term: str) -> float:
        df = self._bm25_df.get(term, 0)
        n = max(1, self._train_doc_count)
        # Positive Robertson IDF; unseen OOV anchors (e.g. exact numbers/codes) get capped max IDF
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    @staticmethod
    def _cosine(q_vec: tuple[dict[str, float], float], d_vec: tuple[dict[str, float], float]) -> float:
        qd, qn = q_vec
        dd, dn = d_vec
        if qn == 0.0 or dn == 0.0:
            return 0.0
        if len(qd) > len(dd):
            qd, dd = dd, qd
        dot = sum(v * dd.get(k, 0.0) for k, v in qd.items())
        return dot / (qn * dn)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_expired: bool = True,
        reference_date: str = "2026-12-27",
        candidate_ids: list[str] | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve top-K memories for `query` across ZH/EN/Code-Switch directions."""
        if not self._memories:
            return []

        if candidate_ids is not None:
            eligible_ids = [
                mid
                for mid in candidate_ids
                if (not filter_expired) or self.check_temporal_eligibility(self._memories[mid], reference_date=reference_date)[0]
            ]
        else:
            ck = (reference_date, bool(filter_expired))
            cached_elig = self._elig_cache.get(ck)
            if cached_elig is None:
                cached_elig = [
                    mid
                    for mid in sorted(self._memories.keys())
                    if (not filter_expired) or self.check_temporal_eligibility(self._memories[mid], reference_date=reference_date)[0]
                ]
                self._elig_cache[ck] = cached_elig
            eligible_ids = cached_elig

        if not eligible_ids:
            return []
        eligible_set = set(eligible_ids)

        q_tokens = tokenize_multilingual(query)
        q_tok_counts = Counter(q_tokens)
        q_en, q_zh = extract_content_bridge_terms(query)

        # Optional dense query embedding
        q_dense: list[float] | None = None
        if self._dense_query_fn is not None and self._dense_doc_vecs:
            q_dense = self._dense_query_fn(query)

        bm25_scores: dict[str, float] = {mid: 0.0 for mid in eligible_ids}
        char_scores: dict[str, float] = {mid: 0.0 for mid in eligible_ids}
        word_scores: dict[str, float] = {mid: 0.0 for mid in eligible_ids}
        bridge_scores: dict[str, float] = {mid: 0.0 for mid in eligible_ids}
        dense_scores: dict[str, float] = {}

        # Component 1: Fast inverted-posting Robertson BM25 (exact mathematical equivalence, O(nnz))
        k1_plus_1 = self.bm25_k1 + 1.0
        for t, qf in q_tok_counts.items():
            postings = self._inv_bm25.get(t)
            if not postings:
                continue
            q_mult = self._bm25_idf(t) * (1.0 + 0.1 * min(3, qf - 1))
            for mid, tf in postings:
                if mid in eligible_set:
                    bm25_scores[mid] += q_mult * ((tf * k1_plus_1) / (tf + self._doc_bm25_denom[mid]))

        if q_dense is not None:
            for mid in eligible_ids:
                dv = self._dense_doc_vecs.get(mid)
                if dv is not None:
                    dense_scores[mid] = sum(a * b for a, b in zip(q_dense, dv))
        else:
            # Components 2, 3, 4 needed only when running sparse/bridge RRF (`local_hybrid`)
            q_cvec, q_cnorm = self._build_tfidf_vec(extract_char_ngrams(query), self._char_idf)
            if q_cnorm > 0.0:
                inv_qcn = 1.0 / q_cnorm
                for cg, qval in q_cvec.items():
                    c_post = self._inv_char.get(cg)
                    if c_post:
                        qv = qval * inv_qcn
                        for mid, d_unit in c_post:
                            if mid in eligible_set:
                                char_scores[mid] += qv * d_unit

            q_wvec, q_wnorm = self._build_tfidf_vec(extract_word_ngrams(q_tokens), self._word_idf)
            if q_wnorm > 0.0:
                inv_qwn = 1.0 / q_wnorm
                for wg, qval in q_wvec.items():
                    w_post = self._inv_word.get(wg)
                    if w_post:
                        qv = qval * inv_qwn
                        for mid, d_unit in w_post:
                            if mid in eligible_set:
                                word_scores[mid] += qv * d_unit

            expanded_zh_weights: dict[str, float] = {}
            for e in q_en:
                for z, w in self._bridge_en_to_zh.get(e, ()):
                    if w > expanded_zh_weights.get(z, 0.0):
                        expanded_zh_weights[z] = w
            for z, w in expanded_zh_weights.items():
                z_post = self._inv_bridge_zh.get(z)
                if z_post:
                    inc = w * self._bm25_idf(z)
                    for mid in z_post:
                        if mid in eligible_set:
                            bridge_scores[mid] += inc

            expanded_en_weights: dict[str, float] = {}
            for z in q_zh:
                for e, w in self._bridge_zh_to_en.get(z, ()):
                    if w > expanded_en_weights.get(e, 0.0):
                        expanded_en_weights[e] = w
            for e, w in expanded_en_weights.items():
                e_post = self._inv_bridge_en.get(e)
                if e_post:
                    inc = w * self._bm25_idf(e)
                    for mid in e_post:
                        if mid in eligible_set:
                            bridge_scores[mid] += inc

            for num_t in (t for t in q_en if any(ch.isdigit() for ch in t)):
                n_post = self._inv_bridge_en.get(num_t)
                if n_post:
                    inc = 1.5 * self._bm25_idf(num_t)
                    for mid in n_post:
                        if mid in eligible_set:
                            bridge_scores[mid] += inc

        # Score Fusion:
        # - Without dense encoder (`local_hybrid`): Weighted Reciprocal Rank Fusion over the 4 lexical/bridge components.
        # - With cross-lingual dense encoder (`dense_hybrid`): Script-invariant Dense Cosine backbone +
        #   High-IDF Specific-Anchor BM25 tie-breaker (`docs/07 §1.3`: disambiguates rare proper nouns,
        #   numbers, and room/order IDs without giving same-script stopwords an unfair offset over
        #   cross-script `en->zh` / `zh->en` memories!).
        fused: dict[str, float] = {mid: 0.0 for mid in eligible_ids}
        if dense_scores:
            high_idf_q_tokens = {
                t: idf
                for t in q_tok_counts
                if (idf := self._bm25_idf(t)) >= 4.5 or any(ch.isdigit() for ch in t)
            }
            digit_q_tokens = {t: idf for t, idf in high_idf_q_tokens.items() if any(ch.isdigit() for ch in t)}
            script_q_tokens = {t: idf for t, idf in high_idf_q_tokens.items() if t not in digit_q_tokens}

            # Compute script-specific high-IDF BM25 and zero-center within each document script's top-8 dense
            # neighborhood so same-script distractors NEVER gain a systematic positive offset over cross-script
            # (`en->zh` / `zh->en`) semantic matches!
            raw_script_bonus: dict[str, float] = {}
            digit_bonus: dict[str, float] = {}
            doc_script: dict[str, str] = {}
            for mid in eligible_ids:
                rec_txt = self._memories[mid].text
                doc_script[mid] = "zh" if _CJK_RE.search(rec_txt) else "en"
                d_counts = self._doc_tokens[mid]
                dl = self._doc_lens[mid]
                denom_norm = self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (dl / self._avg_doc_len))

                d_bm = 0.0
                for t, idf in digit_q_tokens.items():
                    tf = d_counts.get(t, 0)
                    if tf > 0:
                        d_bm += idf * ((tf * (self.bm25_k1 + 1.0)) / (tf + denom_norm))
                digit_bonus[mid] = 0.030 * min(1.0, d_bm / 15.0)

                s_bm = 0.0
                for t, idf in script_q_tokens.items():
                    tf = d_counts.get(t, 0)
                    if tf > 0:
                        s_bm += idf * ((tf * (self.bm25_k1 + 1.0)) / (tf + denom_norm))
                raw_script_bonus[mid] = 0.030 * min(1.0, s_bm / 22.0)

            for sc_label in ("zh", "en"):
                sc_ids = sorted(
                    (m for m in eligible_ids if doc_script[m] == sc_label),
                    key=lambda m: -dense_scores.get(m, 0.0),
                )
                top_neighborhood = sc_ids[:8]
                mean_offset = (
                    sum(raw_script_bonus[m] for m in top_neighborhood) / len(top_neighborhood)
                    if top_neighborhood
                    else 0.0
                )
                for m in sc_ids:
                    centered = raw_script_bonus[m] - mean_offset if m in top_neighborhood else 0.0
                    fused[m] = dense_scores.get(m, 0.0) + digit_bonus[m] + centered
        else:
            w_bm25, w_char, w_word, w_bridge = self.weights
            comp_lists: list[tuple[float, dict[str, float]]] = [
                (w_bm25, bm25_scores),
                (w_char, char_scores),
                (w_word, word_scores),
                (w_bridge, bridge_scores),
            ]
            max_by_comp: list[float] = [max(sc_map.values()) if sc_map else 0.0 for _, sc_map in comp_lists]

            for (weight, sc_map), max_sc in zip(comp_lists, max_by_comp):
                if max_sc <= 1e-12:
                    continue
                pos_items = sorted(
                    ((sc, mid) for mid, sc in sc_map.items() if sc > 1e-12),
                    key=lambda pair: (-pair[0], pair[1]),
                )
                last_sc: float | None = None
                cur_rank = 0
                for idx, (sc, mid) in enumerate(pos_items, start=1):
                    if last_sc is None or abs(sc - last_sc) > 1e-12:
                        cur_rank = idx
                        last_sc = sc
                    norm_val = sc / max_sc
                    fused[mid] += weight * (1.0 / (self.rrf_k + cur_rank) + 0.012 * norm_val)

        ranked_ids = sorted(eligible_ids, key=lambda mid: (-fused[mid], mid))[: max(1, top_k)]
        hits: list[RetrievalHit] = []
        for r_idx, mid in enumerate(ranked_ids, start=1):
            rec = self._memories[mid]
            hits.append(
                RetrievalHit(
                    memory_id=mid,
                    text=rec.text,
                    score=round(fused[mid], 6),
                    rank=r_idx,
                    component_scores={
                        "bm25": round(bm25_scores[mid], 4),
                        "char_ngram": round(char_scores[mid], 4),
                        "word_ngram": round(word_scores[mid], 4),
                        "bilingual_bridge": round(bridge_scores[mid], 4),
                        **(
                            {"dense": round(dense_scores[mid], 4)}
                            if mid in dense_scores
                            else {}
                        ),
                    },
                )
            )
        return hits


# ---------------------------------------------------------------------------
# Strict Benchmark Corpus Builder & Evaluator for `tier1_retrieval_triplets.jsonl`
# ---------------------------------------------------------------------------
TRUE_TEMPORAL_NEGATIVE_TYPES = frozenset(
    {
        "expired_superseded_higher_lexical_overlap",
        "evolved_policy_higher_lexical_overlap",
        "cross_lingual_evolved_policy_higher_lexical_overlap",
        "multi_session_evolved_vs_earlier_persona_fact",
    }
)


def build_eval_corpus_from_triplets(
    eval_triplets: list[dict[str, Any]],
) -> tuple[list[MemoryRecord], dict[str, tuple[str, str, bool]]]:
    """Convert held-out `val` triplets into an unlabeled global MemoryRecord pool + evaluator-only label map.

    CRITICAL ANTI-CHEATING INVARIANT (Codex §2.2):
      - NEVER copies raw `validity_meta['negative_active'] == False` onto Class-B topical distractors
        (`PersonaMem-v2`, `ChMap-Data`, `VCSum`, `cleanroom-secretarycraft`).
      - Only attaches genuine lifecycle fields (`valid_from`, `valid_until`, `superseded_by`,
        or multi-session `(persona_id, fact_slot_key, session_order)`).
    Returns:
      `(records, query_to_labels)` where `query_to_labels[row_id] = (pos_mem_id, neg_mem_id, is_class_a_temporal)`.
    """
    text_to_mid: dict[tuple[str, str | None, str | None, int | None], str] = {}
    records: list[MemoryRecord] = []
    query_to_labels: dict[str, tuple[str, str, bool]] = {}

    for idx, row in enumerate(eval_triplets):
        rid = str(row["id"])
        gid = str(row.get("group_id") or rid)
        neg_type = row.get("negative_type")
        vmeta = row.get("validity_meta") or {}
        lang_dir = str(row.get("lang_direction", "zh->zh"))
        mem_lang = lang_dir.split("->")[-1] if "->" in lang_dir else "zh"

        pos_txt = str(row["positive_memory"]).strip()
        neg_txt = str(row["hard_negative_expired_or_wrong_target"]).strip()

        # Genuine lifecycle metadata ONLY (never `negative_active`!)
        pos_vfrom = vmeta.get("positive_valid_from")
        neg_vuntil = vmeta.get("negative_valid_until")
        superseded_by_tag = vmeta.get("superseded_by")

        is_msc_session = bool(
            vmeta.get("positive_is_latest_session") and vmeta.get("negative_is_initial_session_baseline")
        )
        is_class_a = bool(neg_vuntil or superseded_by_tag or is_msc_session)

        pos_slot = gid if is_msc_session else None
        pos_key = (pos_txt, pos_vfrom, None, 2 if is_msc_session else None, pos_slot)
        if pos_key not in text_to_mid:
            pos_mid = f"mem_pos_{len(records):04d}"
            text_to_mid[pos_key] = pos_mid
            records.append(
                MemoryRecord(
                    memory_id=pos_mid,
                    text=pos_txt,
                    lang=mem_lang,
                    valid_from=pos_vfrom,
                    valid_until=None,
                    superseded_by=None,
                    fact_slot_key=gid if is_msc_session else None,
                    persona_id=gid if is_msc_session else str(vmeta.get("persona_id") or ""),
                    session_order=2 if is_msc_session else None,
                )
            )
        else:
            pos_mid = text_to_mid[pos_key]

        neg_key = (
            neg_txt,
            None,
            neg_vuntil,
            1 if is_msc_session else None,
            pos_slot,
        )
        if neg_key not in text_to_mid:
            neg_mid = f"mem_neg_{len(records):04d}"
            text_to_mid[neg_key] = neg_mid
            records.append(
                MemoryRecord(
                    memory_id=neg_mid,
                    text=neg_txt,
                    lang=mem_lang,
                    valid_from=None,
                    valid_until=neg_vuntil,
                    superseded_by=pos_mid if superseded_by_tag else None,
                    fact_slot_key=gid if is_msc_session else None,
                    persona_id=gid if is_msc_session else str(vmeta.get("persona_id") or ""),
                    session_order=1 if is_msc_session else None,
                )
            )
        else:
            neg_mid = text_to_mid[neg_key]

        query_to_labels[rid] = (pos_mid, neg_mid, is_class_a and (neg_type in TRUE_TEMPORAL_NEGATIVE_TYPES or is_class_a))

    return records, query_to_labels


def evaluate_retriever_on_triplets(
    triplets_path: Path | str = DEFAULT_TRIPLETS_PATH,
    reference_date: str = "2026-12-27",
    dense_doc_vecs: dict[str, list[float]] | None = None,
    dense_query_vecs: dict[str, list[float]] | None = None,
    auto_load_precomputed_dense: bool = False,
    precomputed_dense_path: Path | str = DEFAULT_PRECOMPUTED_DENSE_PATH,
) -> dict[str, Any]:
    """Train strictly on `split=='train'` (`2,844` rows) and evaluate on `split=='val'` (`352` rows)."""
    if auto_load_precomputed_dense and dense_doc_vecs is None and Path(precomputed_dense_path).exists():
        blob = json.loads(Path(precomputed_dense_path).read_text(encoding="utf-8"))
        dense_doc_vecs = blob.get("doc_vecs")
        dense_query_vecs = blob.get("query_vecs")
    rows = [
        json.loads(line)
        for line in Path(triplets_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_rows = [r for r in rows if r.get("split") == "train"]
    val_rows = [r for r in rows if r.get("split") == "val"]

    train_groups = {r.get("group_id") for r in train_rows if r.get("group_id")}
    val_groups = {r.get("group_id") for r in val_rows if r.get("group_id")}
    group_overlap = len(train_groups & val_groups)
    if group_overlap != 0:
        raise AssertionError(f"Group-split leakage detected: {group_overlap} shared group_ids!")

    retriever = CrossLingualMemoryRetriever().fit_from_triplets(train_rows)
    fp_before = retriever.artifact_fingerprint()

    val_records, label_map = build_eval_corpus_from_triplets(val_rows)
    q_vec_lookup = dense_query_vecs or {}
    q_fn = (lambda q: q_vec_lookup[q]) if (dense_doc_vecs and dense_query_vecs) else None
    retriever.index_memories(val_records, dense_vectors=dense_doc_vecs, dense_query_encoder=q_fn)

    # Audit temporal lifecycle gate (Class A EMRR vs Class B Retention vs Positive Retention)
    rec_by_id = {r.memory_id: r for r in val_records}
    class_a_total = 0
    class_a_rejected = 0
    class_b_total = 0
    class_b_retained = 0
    pos_total = 0
    pos_retained = 0

    for r in val_rows:
        pos_mid, neg_mid, is_class_a = label_map[str(r["id"])]
        pos_ok, _ = retriever.check_temporal_eligibility(rec_by_id[pos_mid], reference_date=reference_date)
        neg_ok, neg_reason = retriever.check_temporal_eligibility(rec_by_id[neg_mid], reference_date=reference_date)
        pos_total += 1
        pos_retained += int(pos_ok)
        if is_class_a:
            class_a_total += 1
            class_a_rejected += int((not neg_ok) and neg_reason in ("expired", "superseded", "superseded_session"))
        else:
            class_b_total += 1
            class_b_retained += int(neg_ok)

    def _run_pass(filter_expired: bool) -> dict[str, Any]:
        ranks_all: list[int] = []
        ranks_by_dir: dict[str, list[int]] = defaultdict(list)
        pairwise_wins = 0
        expired_intrusion_top1 = 0
        n_Pool = len(val_records)

        for r in val_rows:
            rid = str(r["id"])
            q = str(r["query"])
            ldir = str(r.get("lang_direction", "unknown"))
            pos_mid, neg_mid, is_class_a = label_map[rid]
            hits = retriever.retrieve(
                q,
                top_k=n_Pool,
                filter_expired=filter_expired,
                reference_date=reference_date,
            )
            rank_map = {h.memory_id: h.rank for h in hits}
            pos_rank = rank_map.get(pos_mid, n_Pool + 1)
            neg_rank = rank_map.get(neg_mid, n_Pool + 2)
            ranks_all.append(pos_rank)
            ranks_by_dir[ldir].append(pos_rank)
            if pos_rank < neg_rank:
                pairwise_wins += 1
            if is_class_a and hits and hits[0].memory_id == neg_mid:
                expired_intrusion_top1 += 1

        def _agg(rlist: list[int]) -> dict[str, Any]:
            n = max(1, len(rlist))
            return {
                "n": len(rlist),
                "recall_at_1": round(sum(1 for x in rlist if x <= 1) / n, 4),
                "recall_at_3": round(sum(1 for x in rlist if x <= 3) / n, 4),
                "recall_at_5": round(sum(1 for x in rlist if x <= 5) / n, 4),
                "mrr": round(sum(1.0 / x for x in rlist) / n, 4),
            }

        per_dir = {d: _agg(rlist) for d, rlist in sorted(ranks_by_dir.items())}
        macro_r1 = round(sum(v["recall_at_1"] for v in per_dir.values()) / max(1, len(per_dir)), 4)
        macro_mrr = round(sum(v["mrr"] for v in per_dir.values()) / max(1, len(per_dir)), 4)
        return {
            "overall_micro": _agg(ranks_all),
            "macro_4dir_recall_at_1": macro_r1,
            "macro_4dir_mrr": macro_mrr,
            "pairwise_pos_beats_hard_neg": round(pairwise_wins / max(1, len(val_rows)), 4),
            "class_a_expired_top1_intrusion_rate": round(expired_intrusion_top1 / max(1, class_a_total), 4),
            "by_lang_direction": per_dir,
        }

    unfiltered_metrics = _run_pass(filter_expired=False)
    filtered_metrics = _run_pass(filter_expired=True)

    fp_after = retriever.artifact_fingerprint()
    if fp_before != fp_after:
        raise AssertionError("Leakage firewall tripped: train artifact fingerprint mutated during evaluation!")

    return {
        "dataset_path": str(triplets_path),
        "train_triplets": len(train_rows),
        "val_test_triplets": len(val_rows),
        "group_id_overlap": group_overlap,
        "candidate_memory_pool_size": len(val_records),
        "train_artifact_sha256": fp_after,
        "lifecycle_gate_audit": {
            "class_a_temporal_negatives": class_a_total,
            "expired_memory_rejection_rate_emrr": round(class_a_rejected / max(1, class_a_total), 4),
            "class_b_topical_negatives": class_b_total,
            "class_b_topical_retention_rate": round(class_b_retained / max(1, class_b_total), 4),
            "active_positive_retention_rate": round(pos_retained / max(1, pos_total), 4),
        },
        "global_retrieval_unfiltered": unfiltered_metrics,
        "global_retrieval_lifecycle_filtered": filtered_metrics,
    }


if __name__ == "__main__":
    res = evaluate_retriever_on_triplets()
    print(json.dumps(res, ensure_ascii=False, indent=2))
