"""Paper-aligned statistical Curator implementing Equations (4)-(6) of MARS.

Mined strictly offline from historical training memory M and kept frozen during
evaluation.  Each instance is assigned a five-field discrete signature over:

1. ``length_bucket``      (discretized series length)
2. ``periodicity_bucket`` (discretized periodicity / seasonality)
3. ``noise_bucket``       (discretized noise / stationarity)
4. ``dimension_bucket``   (univariate vs. multivariate)
5. ``dataset_group``      (domain / dataset group)

For each training record r in M and candidate c in C, the regret is:

    reg(r, c) = max_{c'} P(r, c') - P(r, c).

Aggregating over training records sharing signature j yields two rule sets:
- Selection rules R+: family m_j frequently ranks among the top-5 configurations.
- Failure rules   R-: family m_j frequently incurs large regret (>= regret_threshold).

Equation (4):
    rho_j = n_{j, m_j} / n_j,
    b_{m_j} = N_{m_j} / |M|,
    w_j = rho_j * sqrt(rho_j / b_{m_j}).

Equation (5):
    s_stat(q, r) = (1 / |R_q|) * (
        sum_{j in R_q^+} delta_{j,r} * w_j * rho_j
        - sum_{j in R_q^-} delta_{j,r} * w_j * rho_j
    ),  or 0 when R_q is empty.

Equation (6):
    s_ctx(q, r) = (1 - alpha) * norm(s_ret(q, r)) + alpha * norm(s_stat(q, r)),
    with min-max normalization over the M retrieved records (0 if constant)
    and default alpha = 0.3.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Literal

from .memory import RetrievedCase, candidate_family
from .skillhub import dataset_group as _infer_dataset_group

ARTIFACT_KIND = "curator_rule_bank_v1"
ARTIFACT_VERSION = "1.0"

FIVE_FIELD_SIGNATURE_KEYS: tuple[str, ...] = (
    "length_bucket",
    "periodicity_bucket",
    "noise_bucket",
    "dimension_bucket",
    "dataset_group",
)

DOMAIN_AGNOSTIC_SIGNATURE_KEYS: tuple[str, ...] = (
    "length_bucket",
    "periodicity_bucket",
    "noise_bucket",
    "dimension_bucket",
)


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        return bool(numeric) if math.isfinite(numeric) else None
    return None


def _bucket_length(length: float) -> str:
    if length < 1000:
        return "short"
    if length < 5000:
        return "medium"
    if length < 20000:
        return "long"
    return "very_long"


def _bucket_three(value: float, low: float, high: float, names: tuple[str, str, str]) -> str:
    if value < low:
        return names[0]
    if value < high:
        return names[1]
    return names[2]


def curator_signature(
    meta_features: dict[str, Any] | None,
    file_name: str = "",
) -> dict[str, str]:
    """Compute the paper's five-field discrete signature (zero anomaly_rate use)."""
    meta = meta_features if isinstance(meta_features, dict) else {}

    length = _finite_float(meta.get("time_steps", meta.get("length")), 0.0)

    seasonal = _optional_bool(meta.get("seasonal"))
    if seasonal is not None:
        periodicity = "high" if seasonal else "low"
    elif meta.get("periodicity_proxy") is not None:
        periodicity = _bucket_three(
            _finite_float(meta.get("periodicity_proxy"), 0.0),
            0.15,
            0.45,
            ("low", "medium", "high"),
        )
    else:
        periodicity = "low"

    stationary = _optional_bool(meta.get("stationary"))
    if stationary is not None:
        noise = "low" if stationary else "medium"
    elif meta.get("noise_proxy") is not None:
        noise = _bucket_three(
            _finite_float(meta.get("noise_proxy"), 0.0),
            0.05,
            0.5,
            ("low", "medium", "high"),
        )
    else:
        noise = "low"

    if_uni = _optional_bool(meta.get("if_univariate"))
    if if_uni is not None:
        dimension = "univariate" if if_uni else "multivariate"
    else:
        dimension = "multivariate" if _finite_float(meta.get("dimension"), 1.0) > 1.0 else "univariate"

    return {
        "length_bucket": _bucket_length(length),
        "periodicity_bucket": periodicity,
        "noise_bucket": noise,
        "dimension_bucket": dimension,
        "dataset_group": _infer_dataset_group(file_name, meta),
    }


@dataclass(frozen=True)
class CuratorRule:
    """Single empirical rule j in R+ or R- defined by Equation (4)."""

    rule_id: str
    rule_type: Literal["selection", "failure"]
    signature: dict[str, str]
    model_family: str
    n_j: int
    n_j_m: int
    global_count: int
    total_memory: int
    rho: float
    base_rate: float
    lift: float
    weight: float
    description: str = ""

    @property
    def score_contribution(self) -> float:
        """Per-rule term w_j * rho_j appearing in Equation (5)."""
        return self.weight * self.rho

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CuratorRule":
        return cls(
            rule_id=str(data["rule_id"]),
            rule_type="selection" if data["rule_type"] == "selection" else "failure",
            signature={str(k): str(v) for k, v in (data.get("signature") or {}).items()},
            model_family=str(data["model_family"]),
            n_j=int(data["n_j"]),
            n_j_m=int(data["n_j_m"]),
            global_count=int(data["global_count"]),
            total_memory=int(data["total_memory"]),
            rho=float(data["rho"]),
            base_rate=float(data["base_rate"]),
            lift=float(data["lift"]),
            weight=float(data["weight"]),
            description=str(data.get("description", "")),
        )


@dataclass
class CuratorRuleBank:
    """Frozen offline repository of Equation (4) selection (R+) and failure (R-) rules."""

    rules: list[CuratorRule]
    total_memory: int
    min_support: int = 5
    regret_threshold: float = 0.30
    top_k_selection: int = 5
    min_selection_rate: float = 0.20
    min_failure_rate: float = 0.20
    provenance: dict[str, Any] = field(default_factory=dict)
    compatibility: dict[str, Any] = field(default_factory=dict)

    @property
    def selection_rules(self) -> list[CuratorRule]:
        return [rule for rule in self.rules if rule.rule_type == "selection"]

    @property
    def failure_rules(self) -> list[CuratorRule]:
        return [rule for rule in self.rules if rule.rule_type == "failure"]

    def match_rules(
        self,
        meta_features: dict[str, Any] | None,
        file_name: str = "",
    ) -> tuple[list[CuratorRule], list[CuratorRule]]:
        """Return (R_q^+, R_q^-) matching target q by exact signature agreement.

        If 5-field rules (including ``dataset_group``) match ``q`` exactly
        (in-domain), those are returned; otherwise 4-field domain-agnostic
        rules (agreeing on length, periodicity, noise, and dimension) are
        returned so disjoint test domains receive exact-agreement rules.
        """
        sig_q = curator_signature(meta_features, file_name)
        by_granularity: dict[int, list[CuratorRule]] = defaultdict(list)
        for rule in self.rules:
            if not rule.signature:
                continue
            if all(sig_q.get(key) == val for key, val in rule.signature.items()):
                by_granularity[len(rule.signature)].append(rule)

        if not by_granularity:
            return [], []

        # Prefer the most specific exact-agreement signature level present
        best_granularity = max(by_granularity.keys())
        matched = by_granularity[best_granularity]
        matched.sort(key=lambda r: (-r.score_contribution, -r.n_j_m, r.rule_id))

        pos = [r for r in matched if r.rule_type == "selection"]
        neg = [r for r in matched if r.rule_type == "failure"]
        return pos, neg

    def select_relevant_skills(
        self,
        meta_features: dict[str, Any] | None,
        file_name: str = "",
        *,
        top_n: int = 8,
    ) -> dict[str, Any]:
        """Format matched rules R_q = R_q^+ U R_q^- for the Reasoner prompt."""
        pos, neg = self.match_rules(meta_features, file_name)
        sig_q = curator_signature(meta_features, file_name)

        half = max(1, top_n // 2)
        selected_pos = pos[:half]
        selected_neg = neg[: max(1, top_n - len(selected_pos))]

        matched_payload: list[dict[str, Any]] = []
        for rule in selected_pos:
            level = "strong" if (rule.rho >= 0.40 and rule.lift >= 1.15) else "weak"
            matched_payload.append(
                {
                    "skill_id": rule.rule_id,
                    "skill_type": "selection_pattern",
                    "confidence_level": level,
                    "signature": dict(rule.signature),
                    "support_count": rule.n_j_m,
                    "total_signature_count": rule.n_j,
                    "rho": round(rule.rho, 4),
                    "base_rate": round(rule.base_rate, 4),
                    "lift": round(rule.lift, 4),
                    "weight": round(rule.weight, 4),
                    "preferred_models": [
                        {
                            "model": rule.model_family,
                            "support_count": rule.n_j_m,
                            "support_rate": round(rule.rho, 4),
                        }
                    ],
                    "rule": rule.description,
                }
            )
        for rule in selected_neg:
            matched_payload.append(
                {
                    "skill_id": rule.rule_id,
                    "skill_type": "failure_pattern",
                    "confidence_level": "avoid",
                    "signature": dict(rule.signature),
                    "support_count": rule.n_j_m,
                    "total_signature_count": rule.n_j,
                    "rho": round(rule.rho, 4),
                    "base_rate": round(rule.base_rate, 4),
                    "lift": round(rule.lift, 4),
                    "weight": round(rule.weight, 4),
                    "avoided_models": [
                        {
                            "model": rule.model_family,
                            "failure_count": rule.n_j_m,
                            "failure_rate": round(rule.rho, 4),
                        }
                    ],
                    "rule": rule.description,
                }
            )

        return {
            "query_signature": sig_q,
            "num_selection_rules_matched": len(pos),
            "num_failure_rules_matched": len(neg),
            "matched_skills": matched_payload,
        }

    def assert_compatible(
        self,
        *,
        expected_modality: str | None = None,
        candidate_ids: list[str] | tuple[str, ...] | set[str] | None = None,
        require_production: bool = False,
    ) -> None:
        modality = self.compatibility.get("modality")
        if expected_modality is not None and modality != expected_modality:
            raise ValueError(
                f"CuratorRuleBank modality {modality!r} is incompatible with {expected_modality!r}"
            )
        if require_production and self.compatibility.get("production_ready") is not True:
            raise ValueError("CuratorRuleBank is not marked production-ready")
        if candidate_ids is not None:
            actual = set(str(item) for item in self.compatibility.get("candidate_catalog", []))
            expected = set(str(item) for item in candidate_ids)
            if not actual or actual != expected:
                raise ValueError(
                    f"CuratorRuleBank candidate catalog mismatch: artifact={len(actual)}, benchmark={len(expected)}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_kind": ARTIFACT_KIND,
            "artifact_version": ARTIFACT_VERSION,
            "total_memory": self.total_memory,
            "min_support": self.min_support,
            "regret_threshold": self.regret_threshold,
            "top_k_selection": self.top_k_selection,
            "min_selection_rate": self.min_selection_rate,
            "min_failure_rate": self.min_failure_rate,
            "provenance": dict(self.provenance),
            "compatibility": dict(self.compatibility),
            "rules": [rule.to_dict() for rule in self.rules],
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_name(f".{destination.name}.tmp")
        try:
            tmp.write_text(
                json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            tmp.replace(destination)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_modality: str | None = None,
        candidate_ids: list[str] | tuple[str, ...] | set[str] | None = None,
        require_production: bool = False,
    ) -> "CuratorRuleBank":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("artifact_kind") != ARTIFACT_KIND:
            raise ValueError(f"{path} is not a valid {ARTIFACT_KIND} artifact")
        bank = cls(
            rules=[CuratorRule.from_dict(item) for item in data.get("rules", [])],
            total_memory=int(data.get("total_memory", 0)),
            min_support=int(data.get("min_support", 5)),
            regret_threshold=float(data.get("regret_threshold", 0.30)),
            top_k_selection=int(data.get("top_k_selection", 5)),
            min_selection_rate=float(data.get("min_selection_rate", 0.20)),
            min_failure_rate=float(data.get("min_failure_rate", 0.20)),
            provenance=dict(data.get("provenance") or {}),
            compatibility=dict(data.get("compatibility") or {}),
        )
        if expected_modality is not None or candidate_ids is not None or require_production:
            bank.assert_compatible(
                expected_modality=expected_modality,
                candidate_ids=candidate_ids,
                require_production=require_production,
            )
        return bank


def is_curator_artifact(path: str | Path | None) -> bool:
    """Return True if ``path`` points to a JSON file with artifact_kind == curator_rule_bank_v1."""
    if not path:
        return False
    file_path = Path(path)
    if not file_path.is_file():
        return False
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and data.get("artifact_kind") == ARTIFACT_KIND


def _extract_record_fields(item: Any) -> tuple[dict[str, Any], str, list[str], dict[str, float]]:
    """Extract (meta_features, file_name, ordered_candidates, vus_by_candidate)."""
    if isinstance(item, dict):
        meta = dict(item.get("meta_features") or {})
        file_name = str(item.get("file_name") or "")
        vus_raw = item.get("candidate_vus_pr") or {}
        vus = {str(k): float(v) for k, v in vus_raw.items()}
        ranks = item.get("candidate_ranks") or {}
        if ranks:
            ordered = sorted(vus.keys(), key=lambda c: (float(ranks[c]), -vus[c], c))
        else:
            ordered = sorted(vus.keys(), key=lambda c: (-vus[c], c))
        return meta, file_name, ordered, vus

    # BenchmarkDataset-like object
    meta = dict(getattr(item, "meta_features", {}) or {})
    file_name = str(getattr(item, "file_name", "") or "")
    ranked = item.ranked_candidates()
    ordered = [cand.candidate_id for cand in ranked]
    vus = {cand.candidate_id: float(cand.metrics.get("vus_pr", 0.0)) for cand in ranked}
    return meta, file_name, ordered, vus


def build_curator_rule_bank(
    records: Iterable[Any],
    *,
    min_support: int = 5,
    regret_threshold: float = 0.30,
    top_k_selection: int = 5,
    min_selection_rate: float = 0.20,
    min_failure_rate: float = 0.20,
    include_domain_group_rules: bool = True,
    include_domain_agnostic_rules: bool = True,
    provenance: dict[str, Any] | None = None,
    compatibility: dict[str, Any] | None = None,
) -> CuratorRuleBank:
    """Mine offline Equation (4) selection (R+) and failure (R-) rules from training memory M."""
    if min_support <= 0:
        raise ValueError("min_support must be positive")
    if top_k_selection <= 0:
        raise ValueError("top_k_selection must be positive")
    if regret_threshold < 0.0:
        raise ValueError("regret_threshold must be non-negative")

    granularity_keysets: list[tuple[str, ...]] = []
    if include_domain_group_rules:
        granularity_keysets.append(FIVE_FIELD_SIGNATURE_KEYS)
    if include_domain_agnostic_rules:
        granularity_keysets.append(DOMAIN_AGNOSTIC_SIGNATURE_KEYS)
    if not granularity_keysets:
        raise ValueError("At least one signature granularity must be enabled")

    total_memory = 0
    global_pos: Counter[str] = Counter()
    global_neg: Counter[str] = Counter()
    sig_total: dict[tuple[tuple[str, str], ...], int] = defaultdict(int)
    sig_pos: dict[tuple[tuple[str, str], ...], Counter[str]] = defaultdict(Counter)
    sig_neg: dict[tuple[tuple[str, str], ...], Counter[str]] = defaultdict(Counter)

    for item in records:
        meta, file_name, ordered, vus = _extract_record_fields(item)
        if not ordered or not vus:
            continue
        total_memory += 1

        top_k_families = {candidate_family(cid) for cid in ordered[:top_k_selection]}

        max_perf = max(vus.values())
        family_min_regret: dict[str, float] = {}
        for cid, perf in vus.items():
            fam = candidate_family(cid)
            reg = max_perf - perf
            if fam not in family_min_regret or reg < family_min_regret[fam]:
                family_min_regret[fam] = reg
        failure_families = {
            fam
            for fam, min_reg in family_min_regret.items()
            if min_reg >= regret_threshold and fam not in top_k_families
        }

        for fam in top_k_families:
            global_pos[fam] += 1
        for fam in failure_families:
            global_neg[fam] += 1

        full_sig = curator_signature(meta, file_name)
        for keyset in granularity_keysets:
            sig_key = tuple((k, full_sig[k]) for k in keyset)
            sig_total[sig_key] += 1
            for fam in top_k_families:
                sig_pos[sig_key][fam] += 1
            for fam in failure_families:
                sig_neg[sig_key][fam] += 1

    if total_memory == 0:
        raise ValueError("Cannot build CuratorRuleBank from empty training memory")

    rules: list[CuratorRule] = []
    for sig_key in sorted(sig_total.keys()):
        n_j = sig_total[sig_key]
        if n_j < min_support:
            continue
        sig_dict = dict(sig_key)
        sig_desc = ", ".join(f"{k}={v}" for k, v in sig_key)
        sig_hash = hashlib.sha1(sig_desc.encode("utf-8")).hexdigest()[:10]

        for fam, n_j_m in sorted(sig_pos[sig_key].items()):
            rho = n_j_m / n_j
            if rho < min_selection_rate:
                continue
            global_cnt = global_pos[fam]
            base_rate = global_cnt / total_memory
            if base_rate <= 0.0:
                continue
            lift = rho / base_rate
            weight = rho * math.sqrt(lift)
            rules.append(
                CuratorRule(
                    rule_id=f"pos_{len(sig_dict)}f_{sig_hash}_{fam}",
                    rule_type="selection",
                    signature=sig_dict,
                    model_family=fam,
                    n_j=n_j,
                    n_j_m=n_j_m,
                    global_count=global_cnt,
                    total_memory=total_memory,
                    rho=rho,
                    base_rate=base_rate,
                    lift=lift,
                    weight=weight,
                    description=(
                        f"Selection rule ({sig_desc}): prefer {fam} "
                        f"(top-{top_k_selection} rate={rho:.1%} vs global {base_rate:.1%}, "
                        f"lift={lift:.2f}x, w={weight:.3f}, support={n_j_m}/{n_j})."
                    ),
                )
            )

        for fam, n_j_m in sorted(sig_neg[sig_key].items()):
            rho = n_j_m / n_j
            if rho < min_failure_rate:
                continue
            global_cnt = global_neg[fam]
            base_rate = global_cnt / total_memory
            if base_rate <= 0.0:
                continue
            lift = rho / base_rate
            weight = rho * math.sqrt(lift)
            rules.append(
                CuratorRule(
                    rule_id=f"neg_{len(sig_dict)}f_{sig_hash}_{fam}",
                    rule_type="failure",
                    signature=sig_dict,
                    model_family=fam,
                    n_j=n_j,
                    n_j_m=n_j_m,
                    global_count=global_cnt,
                    total_memory=total_memory,
                    rho=rho,
                    base_rate=base_rate,
                    lift=lift,
                    weight=weight,
                    description=(
                        f"Failure rule ({sig_desc}): avoid {fam} "
                        f"(high-regret>={regret_threshold:.2f} rate={rho:.1%} vs global {base_rate:.1%}, "
                        f"lift={lift:.2f}x, w={weight:.3f}, support={n_j_m}/{n_j})."
                    ),
                )
            )

    rules.sort(key=lambda r: (r.rule_type, -len(r.signature), -r.score_contribution, r.rule_id))
    return CuratorRuleBank(
        rules=rules,
        total_memory=total_memory,
        min_support=min_support,
        regret_threshold=regret_threshold,
        top_k_selection=top_k_selection,
        min_selection_rate=min_selection_rate,
        min_failure_rate=min_failure_rate,
        provenance=dict(provenance or {}),
        compatibility=dict(compatibility or {}),
    )


class Curator:
    """Offline statistical Curator implementing Equations (4)-(6) of MARS."""

    def __init__(
        self,
        rule_bank: CuratorRuleBank,
        *,
        alpha: float = 0.3,
        top_k_candidates: int = 5,
        use_selection_rules: bool = True,
        use_failure_rules: bool = True,
    ) -> None:
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        if top_k_candidates <= 0:
            raise ValueError("top_k_candidates must be positive")
        self.rule_bank = rule_bank
        self.alpha = float(alpha)
        self.top_k_candidates = int(top_k_candidates)
        self.use_selection_rules = bool(use_selection_rules)
        self.use_failure_rules = bool(use_failure_rules)
        # Compatibility attribute names for existing summary loggers
        self.use_failure_patterns = self.use_failure_rules

    def stat_score(
        self,
        case: RetrievedCase,
        matched_pos: list[CuratorRule],
        matched_neg: list[CuratorRule],
    ) -> float:
        """Compute s_stat(q, r) per Equation (5)."""
        pos_rules = matched_pos if self.use_selection_rules else []
        neg_rules = matched_neg if self.use_failure_rules else []
        total_rules = len(pos_rules) + len(neg_rules)
        if total_rules == 0:
            return 0.0

        top_k = min(self.top_k_candidates, len(case.top_candidates))
        case_families = {
            candidate_family(cid).lower()
            for cid in case.top_candidates[:top_k]
        }

        pos_sum = sum(
            rule.weight * rule.rho
            for rule in pos_rules
            if rule.model_family.lower() in case_families
        )
        neg_sum = sum(
            rule.weight * rule.rho
            for rule in neg_rules
            if rule.model_family.lower() in case_families
        )
        return (pos_sum - neg_sum) / float(total_rules)

    def rerank(
        self,
        cases: list[RetrievedCase],
        query_meta_features: dict[str, Any],
        query_file_name: str = "",
    ) -> list[RetrievedCase]:
        """Reorder D_q^ret into D_q^ctx via Equations (5)-(6) without adding/dropping records."""
        if not cases:
            return []
        if len(cases) == 1 or self.alpha <= 1e-12:
            return list(cases)

        matched_pos, matched_neg = self.rule_bank.match_rules(query_meta_features, query_file_name)
        pos_rules = matched_pos if self.use_selection_rules else []
        neg_rules = matched_neg if self.use_failure_rules else []
        if not pos_rules and not neg_rules:
            return list(cases)

        ret_scores = [float(case.retrieval_score) for case in cases]
        stat_scores = [self.stat_score(case, pos_rules, neg_rules) for case in cases]

        norm_ret = _min_max_normalize(ret_scores)
        norm_stat = _min_max_normalize(stat_scores)

        ctx_scores = [
            (1.0 - self.alpha) * nr + self.alpha * ns
            for nr, ns in zip(norm_ret, norm_stat)
        ]

        order = sorted(range(len(cases)), key=lambda idx: (-ctx_scores[idx], idx))
        return [replace(cases[idx], retrieval_score=float(ctx_scores[idx])) for idx in order]


def _min_max_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    span = high - low
    if span < 1e-12:
        return [0.0 for _ in values]
    return [(v - low) / span for v in values]
