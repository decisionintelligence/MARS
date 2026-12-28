import json
import math

import pytest

from mars_multivariate.runtime.config import EvaluationConfig
from mars_multivariate.runtime.data import record_to_dataset
from mars_multivariate.runtime.evaluation import _selection_metrics, run_evaluation
from mars_multivariate.runtime.memory_types import RetrievedCase, compute_base_rates


def _dataset(sample_id: str):
    candidates = ["A", "B", "C", "D", "E", "F"]
    return record_to_dataset(
        {
            "sample_id": sample_id,
            "file_name": f"KDD21/{sample_id}.csv",
            "time_series": [0.0, 1.0, 0.0],
            "meta_features": {"length": 100, "dimension": 1},
            "candidates": candidates,
            "candidate_ranks": {candidate: rank for rank, candidate in enumerate(candidates, 1)},
            "candidate_vus_pr": {
                candidate: score
                for candidate, score in zip(candidates, [0.9, 0.8, 0.7, 0.6, 0.5, 0.1], strict=True)
            },
        }
    )


def _config(tmp_path, benchmark, *, batch_size=3):
    return EvaluationConfig(
        benchmark_path=str(benchmark),
        memory_path="memory.jsonl",
        encoder_checkpoint="encoder.pt",
        skillhub_path="skills.json",
        output_path=str(tmp_path / "records.jsonl"),
        actor_backend="mock",
        critic_backend="mock",
        eval_batch_size=batch_size,
    )


def test_selection_metrics_match_production_top_five_semantics():
    query = _dataset("query")
    metrics = _selection_metrics(query, ["B", "F", "A"], top_k=5)

    relevance = {candidate: 1.0 / math.log2(rank + 1.0) for rank, candidate in enumerate("ABCDEF", 1)}
    dcg = sum(
        relevance[candidate] / math.log2(index + 2.0)
        for index, candidate in enumerate(["B", "F", "A"])
    )
    ideal = [relevance[candidate] for candidate in "ABCDE"]
    idcg = sum(value / math.log2(index + 2.0) for index, value in enumerate(ideal))

    assert metrics["top1_vus_pr"] == pytest.approx(0.8)
    assert metrics["oracle_vus_pr"] == pytest.approx(0.9)
    assert metrics["top1_regret"] == pytest.approx(0.1)
    assert metrics["top1_hit"] is False
    assert metrics["hit_at_5"] == 1.0
    assert metrics["overlap_at_5"] == pytest.approx(2 / 5)
    assert metrics["jaccard_at_5"] == pytest.approx(2 / 6)
    assert metrics["mrr"] == 1.0
    assert metrics["ndcg_at_5"] == pytest.approx(dcg / idcg)
    assert metrics["ndcg_at_k"] == metrics["ndcg_at_5"]


def test_eval_batch_size_batches_active_queries_and_preserves_static_retrieval(tmp_path):
    queries = [_dataset(f"q{index}") for index in range(1, 4)]
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(
        "".join(
            json.dumps(
                {
                    "sample_id": query.dataset_id,
                    "file_name": query.file_name,
                    "time_series": query.time_series,
                    "meta_features": query.meta_features,
                    "candidates": query.candidate_ids(),
                    "candidate_ranks": {
                        item.candidate_id: item.local_rank for item in query.ranked_candidates()
                    },
                    "candidate_vus_pr": {
                        item.candidate_id: item.metrics["vus_pr"] for item in query.ranked_candidates()
                    },
                }
            )
            + "\n"
            for query in queries
        ),
        encoding="utf-8",
    )
    memory_dataset = _dataset("memory")
    memory_case = RetrievedCase(
        memory_dataset.dataset_id,
        memory_dataset.file_name,
        1.0,
        memory_dataset.candidate_ids(),
        memory_dataset.ranked_candidates(),
        memory_dataset.meta_features,
    )

    class RecordingMemory:
        base_rates = compute_base_rates([memory_dataset])

        def __init__(self):
            self.search_ids = []

        def search(self, query, *, top_m, exclude_dataset_id):
            assert top_m == 20
            assert exclude_dataset_id == query.dataset_id
            self.search_ids.append(query.dataset_id)
            return [memory_case] * 5

    class RecordingActor:
        def __init__(self):
            self.batch_sizes = []

        def select_many(self, requests):
            self.batch_sizes.append(len(requests))
            return [
                {
                    "top_k": [
                        {"candidate_id": candidate, "rank": rank, "confidence": 1.0}
                        for rank, candidate in enumerate(request.candidates[:5], 1)
                    ],
                    "parse_error": "actor parse" if request.query.dataset_id == "q2" and request.critic_feedback is None else None,
                }
                for request in requests
            ]

    class RecordingCritic:
        def __init__(self):
            self.batch_sizes = []
            self.calls_by_query = {}

        def critique_many(self, requests):
            self.batch_sizes.append(len(requests))
            outputs = []
            stop_after = {"q1": 1, "q2": 2, "q3": 3}
            for request in requests:
                query_id = request.query.dataset_id
                count = self.calls_by_query.get(query_id, 0) + 1
                self.calls_by_query[query_id] = count
                stopping = count >= stop_after[query_id]
                outputs.append(
                    {
                        "decision": "stop" if stopping else "revise",
                        "confidence": 1.0 if stopping else 0.0,
                        "accepted_top_k": request.proposal["top_k"],
                        "advice": "revise",
                        "issues": [],
                        "parse_error": "critic parse" if query_id == "q3" and count == 1 else None,
                    }
                )
            return outputs

    memory = RecordingMemory()
    actor = RecordingActor()
    critic = RecordingCritic()
    summary = run_evaluation(
        _config(tmp_path, benchmark),
        memory=memory,
        actor=actor,
        critic=critic,
    )

    assert memory.search_ids == ["q1", "q2", "q3"]
    assert actor.batch_sizes == [3, 2, 1]
    assert critic.batch_sizes == [3, 2, 1]
    assert summary["mean_rounds"] == pytest.approx(2.0)
    assert summary["actor_parse_error_rate"] == pytest.approx(1 / 3)
    assert summary["critic_parse_error_rate"] == pytest.approx(1 / 3)
    assert summary["hit_at_5"] == 1.0
    assert summary["overlap_at_5"] == 1.0
    assert summary["jaccard_at_5"] == 1.0
    assert summary["ndcg_at_5"] == pytest.approx(1.0)
    assert summary["mrr"] == 1.0
    assert summary["metrics"]["mean_actor_critic_rounds"] == pytest.approx(2.0)
    assert summary["guided_retrieval"] is False

    records = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert [record["num_actor_critic_rounds"] for record in records] == [1, 2, 3]
    assert all("ndcg_at_k" in record["metrics"] for record in records)
    assert all(len(record["retrieved_case_ids"]) == 5 for record in records)
