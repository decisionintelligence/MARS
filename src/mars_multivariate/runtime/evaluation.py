"""Fixed-critic, no-guided AgenticSelection evaluation loop."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .actor import ActorConfig, ActorRequest, build_actor
from .config import EvaluationConfig
from .critic import CriticConfig, CriticRequest, build_critic
from .curator import Curator, CuratorRuleBank, is_curator_artifact
from .data import BenchmarkDataset, load_benchmark, time_series_contract
from .memory import DualEncoderCaseMemory
from .reranker import SkillReranker
from .skills import OfflineSkillHub


@dataclass
class _EvaluationState:
    """Mutable per-query state while a query batch advances independently."""

    query: BenchmarkDataset
    candidates: list[str]
    cases: list[Any]
    actor_cases: list[Any]
    matched_rules: dict[str, Any] | None = None
    feedback: dict[str, Any] | None = None
    rounds: list[dict[str, Any]] = field(default_factory=list)
    final_ranking: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False


def run_evaluation(
    config: EvaluationConfig,
    *,
    memory: Any | None = None,
    actor: Any | None = None,
    critic: Any | None = None,
) -> dict[str, Any]:
    """Run the final static-retrieval actor-critic path and persist JSON results."""

    if config.eval_batch_size <= 0:
        raise ValueError("eval_batch_size must be positive")
    queries = load_benchmark(config.benchmark_path, max_records=config.max_records)
    if memory is None:
        memory_datasets = load_benchmark(config.memory_path)
        multivariate = any(
            time_series_contract(query).declared_channel_count > 1 for query in queries
        )
        if is_curator_artifact(config.skillhub_path):
            rule_bank = CuratorRuleBank.load(
                config.skillhub_path,
                expected_modality="multivariate" if multivariate else None,
                candidate_ids=queries[0].candidate_ids() if multivariate and queries else None,
                require_production=multivariate,
            )
            reranker = Curator(
                rule_bank,
                alpha=config.skill_alpha,
                top_k_candidates=config.skill_candidate_depth,
            )
        else:
            skillhub = OfflineSkillHub.load(
                config.skillhub_path,
                expected_modality="multivariate" if multivariate else None,
                candidate_ids=queries[0].candidate_ids() if multivariate and queries else None,
                require_production=multivariate,
            )
            reranker = SkillReranker(
                skillhub,
                alpha=config.skill_alpha,
                top_k_candidates=config.skill_candidate_depth,
            )
        memory = DualEncoderCaseMemory(
            memory_datasets,
            checkpoint_path=config.encoder_checkpoint,
            config_path=config.encoder_config_path,
            device=config.encoder_device,
            batch_size=config.embedding_batch_size,
            dtype=config.dtype,
            skill_reranker=reranker,
        )
    if actor is None:
        actor = build_actor(
            ActorConfig(
                model_path=config.actor_model_path,
                backend=config.actor_backend,
                device=config.actor_device,
                dtype=config.dtype,
                max_new_tokens=config.actor_max_new_tokens,
                tensor_parallel_size=config.actor_tensor_parallel_size,
                gpu_memory_utilization=config.actor_gpu_memory_utilization,
            )
        )
    if critic is None:
        critic = build_critic(
            CriticConfig(
                model_path=config.critic_model_path,
                chatts_repo=config.chatts_repo,
                backend=config.critic_backend,
                device=config.critic_device,
                dtype=config.dtype,
                max_new_tokens=config.critic_max_new_tokens,
                stop_confidence=config.early_stop_confidence,
                tensor_parallel_size=config.critic_tensor_parallel_size,
                gpu_memory_utilization=config.critic_gpu_memory_utilization,
                max_model_len=config.critic_max_model_len,
            )
        )

    records: list[dict[str, Any]] = []
    for start in range(0, len(queries), config.eval_batch_size):
        records.extend(
            _evaluate_batch(
                queries[start : start + config.eval_batch_size],
                config,
                memory,
                actor,
                critic,
            )
        )
    summary = summarize(records, config)
    output = Path(config.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary_path = output.with_name(f"{output.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _evaluate_batch(
    queries: list[BenchmarkDataset],
    config: EvaluationConfig,
    memory: Any,
    actor: Any,
    critic: Any,
) -> list[dict[str, Any]]:
    """Advance a chunk with batched model calls and independent early stopping."""

    states: list[_EvaluationState] = []
    for query in queries:
        cases = memory.search(
            query,
            top_m=config.top_m,
            exclude_dataset_id=query.dataset_id if config.leave_one_out else None,
        )
        matched_rules = None
        reranker_obj = getattr(memory, "skill_reranker", None)
        rule_bank_obj = getattr(reranker_obj, "rule_bank", None)
        if (
            config.inject_curator_rules
            and rule_bank_obj is not None
            and hasattr(rule_bank_obj, "select_relevant_skills")
        ):
            matched_rules = rule_bank_obj.select_relevant_skills(
                query.meta_features,
                query.file_name,
            )
        states.append(
            _EvaluationState(
                query=query,
                candidates=query.candidate_ids(),
                cases=cases,
                actor_cases=cases[: config.actor_case_count],
                matched_rules=matched_rules,
            )
        )

    for round_index in range(1, config.max_rounds + 1):
        active = [state for state in states if not state.finished]
        if not active:
            break
        actor_requests = [
            ActorRequest(
                state.query,
                state.candidates,
                state.actor_cases,
                config.top_k,
                memory.base_rates,
                state.feedback,
                state.matched_rules,
            )
            for state in active
        ]
        proposals = actor.select_many(actor_requests)
        _require_batch_size("actor", proposals, len(active))
        critic_requests = [
            CriticRequest(
                state.query,
                state.candidates,
                state.actor_cases,
                proposal,
                config.top_k,
            )
            for state, proposal in zip(active, proposals, strict=True)
        ]
        reviews = critic.critique_many(critic_requests)
        _require_batch_size("critic", reviews, len(active))

        for state, proposal, review in zip(active, proposals, reviews, strict=True):
            accepted = review.get("accepted_top_k") or []
            state.final_ranking = accepted if accepted else proposal.get("top_k", [])
            state.rounds.append({"round": round_index, "actor": proposal, "critic": review})
            decision = review.get("decision")
            confidence = float(review.get("confidence", 0.0))
            if decision == "abort" or (
                decision == "stop" and confidence >= config.early_stop_confidence
            ):
                state.finished = True
            else:
                state.feedback = {
                    "advice": review.get("advice", ""),
                    "issues": review.get("issues", []),
                    "accepted_top_k": accepted,
                }

    return [_build_record(state, config.top_k) for state in states]


def _require_batch_size(component: str, outputs: list[Any], expected: int) -> None:
    if len(outputs) != expected:
        raise RuntimeError(
            f"{component} returned {len(outputs)} outputs for a batch of {expected} requests"
        )


def _build_record(state: _EvaluationState, top_k: int) -> dict[str, Any]:
    selected = [
        item.get("candidate_id")
        for item in state.final_ranking
        if isinstance(item, dict) and item.get("candidate_id") is not None
    ][:top_k]
    metrics = _selection_metrics(state.query, selected, top_k=top_k)
    actor_parse_error = any(bool(item["actor"].get("parse_error")) for item in state.rounds)
    critic_parse_error = any(bool(item["critic"].get("parse_error")) for item in state.rounds)
    return {
        "dataset_id": state.query.dataset_id,
        "file_name": state.query.file_name,
        "selected_top_k": selected,
        "oracle_top_k": [item.candidate_id for item in state.query.ranked_candidates()[:top_k]],
        "retrieved_case_ids": [case.dataset_id for case in state.cases],
        "actor_case_ids": [case.dataset_id for case in state.actor_cases],
        "rounds": state.rounds,
        "num_actor_critic_rounds": len(state.rounds),
        "actor_parse_error": actor_parse_error,
        "critic_parse_error": critic_parse_error,
        "metrics": metrics,
    }


def _selection_metrics(
    query: BenchmarkDataset,
    selected: list[str],
    *,
    top_k: int = 5,
) -> dict[str, float | bool | None]:
    """Compute the production top-k ranking and top-1 VUS-PR metrics."""

    ranked = query.ranked_candidates()
    if not ranked:
        return {
            "top1_vus_pr": None,
            "oracle_vus_pr": None,
            "top1_regret": None,
            "top1_hit": False,
            "hit_at_k": 0.0,
            "overlap_at_k": 0.0,
            "jaccard_at_k": 0.0,
            "ndcg_at_k": 0.0,
            "mrr": 0.0,
            "hit_at_5": 0.0,
            "overlap_at_5": 0.0,
            "jaccard_at_5": 0.0,
            "ndcg_at_5": 0.0,
        }
    oracle = ranked[0]
    oracle_top_k = [item.candidate_id for item in ranked[:top_k]]
    predicted = query.candidates.get(selected[0]) if selected else None
    oracle_vus = float(oracle.metrics.get("vus_pr", 0.0))
    predicted_vus = float(predicted.metrics.get("vus_pr", 0.0)) if predicted else 0.0
    rank_by_candidate = {item.candidate_id: item.local_rank for item in ranked}
    predicted_top_k = selected[:top_k]
    overlap = _overlap_at_k(predicted_top_k, oracle_top_k, top_k=top_k)
    jaccard = _jaccard(predicted_top_k, oracle_top_k)
    hit = float(bool(set(predicted_top_k) & set(oracle_top_k)))
    ndcg = _ndcg_at_k(predicted_top_k, rank_by_candidate, top_k=top_k)
    reciprocal_rank = _reciprocal_rank(predicted_top_k, set(oracle_top_k))
    return {
        "top1_vus_pr": predicted_vus,
        "oracle_vus_pr": oracle_vus,
        "top1_regret": max(0.0, oracle_vus - predicted_vus),
        "top1_hit": bool(predicted and predicted.candidate_id == oracle.candidate_id),
        "hit_at_k": hit,
        "overlap_at_k": overlap,
        "jaccard_at_k": jaccard,
        "ndcg_at_k": ndcg,
        "mrr": reciprocal_rank,
        "hit_at_5": hit,
        "overlap_at_5": overlap,
        "jaccard_at_5": jaccard,
        "ndcg_at_5": ndcg,
    }


def summarize(records: list[dict[str, Any]], config: EvaluationConfig) -> dict[str, Any]:
    scored = [record for record in records if record["metrics"]["top1_regret"] is not None]

    def metric_mean(key: str) -> float | None:
        if not scored:
            return None
        return sum(float(record["metrics"][key]) for record in scored) / len(scored)

    def record_mean(key: str) -> float | None:
        if not records:
            return None
        return sum(float(record[key]) for record in records) / len(records)

    metrics = {
        "hit_at_k": metric_mean("hit_at_k"),
        "top1_accuracy": metric_mean("top1_hit"),
        "overlap_at_k": metric_mean("overlap_at_k"),
        "jaccard_at_k": metric_mean("jaccard_at_k"),
        "ndcg_at_k": metric_mean("ndcg_at_k"),
        "mrr": metric_mean("mrr"),
        "mean_predicted_top1_vus_pr": metric_mean("top1_vus_pr"),
        "mean_oracle_top1_vus_pr": metric_mean("oracle_vus_pr"),
        "mean_top1_vus_pr_regret": metric_mean("top1_regret"),
        "actor_parse_error_rate": record_mean("actor_parse_error"),
        "critic_parse_error_rate": record_mean("critic_parse_error"),
        "mean_actor_critic_rounds": record_mean("num_actor_critic_rounds"),
    }
    return {
        "num_records": len(records),
        "top1_vus_pr": metrics["mean_predicted_top1_vus_pr"],
        "top1_regret": metrics["mean_top1_vus_pr_regret"],
        "top1_accuracy": metrics["top1_accuracy"],
        "hit_at_5": metrics["hit_at_k"],
        "overlap_at_5": metrics["overlap_at_k"],
        "jaccard_at_5": metrics["jaccard_at_k"],
        "ndcg_at_5": metrics["ndcg_at_k"],
        "mrr": metrics["mrr"],
        "actor_parse_error_rate": metrics["actor_parse_error_rate"],
        "critic_parse_error_rate": metrics["critic_parse_error_rate"],
        "mean_rounds": metrics["mean_actor_critic_rounds"],
        "metrics": metrics,
        "settings": asdict(config),
        "guided_retrieval": False,
    }


def _overlap_at_k(predicted: list[str], oracle_top_k: list[str], *, top_k: int) -> float:
    if top_k <= 0:
        return 0.0
    return len(set(predicted[:top_k]) & set(oracle_top_k[:top_k])) / top_k


def _jaccard(first: list[str], second: list[str]) -> float:
    union = set(first) | set(second)
    if not union:
        return 0.0
    return len(set(first) & set(second)) / len(union)


def _ndcg_at_k(
    predicted: list[str],
    rank_by_candidate: dict[str, float],
    *,
    top_k: int,
) -> float:
    if top_k <= 0:
        return 0.0

    def relevance(candidate_id: str) -> float:
        rank = rank_by_candidate.get(candidate_id, math.inf)
        if not math.isfinite(rank):
            return 0.0
        return 1.0 / math.log2(rank + 1.0)

    dcg = sum(
        relevance(candidate_id) / math.log2(index + 2.0)
        for index, candidate_id in enumerate(predicted[:top_k])
    )
    ideal = sorted((relevance(candidate_id) for candidate_id in rank_by_candidate), reverse=True)[:top_k]
    idcg = sum(value / math.log2(index + 2.0) for index, value in enumerate(ideal))
    return dcg / idcg if idcg > 0.0 else 0.0


def _reciprocal_rank(predicted: list[str], relevant: set[str]) -> float:
    for index, candidate_id in enumerate(predicted, start=1):
        if candidate_id in relevant:
            return 1.0 / index
    return 0.0
