import contextlib
import json
import os
import subprocess
import sys
import types
from dataclasses import fields

import numpy as np

from mars_multivariate.cli.evaluate import build_parser, config_from_args
from mars_multivariate.paths import actor_model_path, chatts_repo, critic_model_path
from mars_multivariate.runtime import actor as actor_module
from mars_multivariate.runtime import critic as critic_module
from mars_multivariate.runtime.actor import ActorConfig, MockActor, VLLMQwenActor, parse_json_object
from mars_multivariate.runtime.config import EvaluationConfig
from mars_multivariate.runtime.critic import CriticConfig, MockCritic, VLLMChatTSCritic
from mars_multivariate.runtime.data import record_to_dataset
from mars_multivariate.runtime.evaluation import run_evaluation
from mars_multivariate.runtime.memory import DualEncoderCaseMemory
from mars_multivariate.runtime.memory_types import RetrievedCase, compute_base_rates
from mars_multivariate.runtime.prompts import CHATTS_CRITIC_USER_TEMPLATE
from mars_multivariate.runtime.reranker import SkillReranker
from mars_multivariate.runtime.skills import OfflineSkillHub, SelectionSkill


def _config(tmp_path, benchmark):
    return EvaluationConfig(
        benchmark_path=str(benchmark),
        memory_path="memory.jsonl",
        encoder_checkpoint="encoder.pt",
        skillhub_path="skills.json",
        output_path=str(tmp_path / "records.jsonl"),
        actor_backend="mock",
        critic_backend="mock",
    )


def _dataset(sample_id="query"):
    return record_to_dataset(
        {
            "sample_id": sample_id,
            "file_name": f"KDD21/{sample_id}.csv",
            "time_series": [0.0, 1.0, 0.0],
            "meta_features": {"length": 100, "dimension": 1, "trend": False},
            "candidates": ["A_{}", "B_{}", "C_{}", "D_{}", "E_{}"],
            "candidate_ranks": {"A_{}": 1, "B_{}": 2, "C_{}": 3, "D_{}": 4, "E_{}": 5},
            "candidate_vus_pr": {"A_{}": 0.9, "B_{}": 0.7, "C_{}": 0.5, "D_{}": 0.3, "E_{}": 0.1},
        }
    )


def test_final_evaluation_defaults_have_no_guided_control(tmp_path):
    config = _config(tmp_path, tmp_path / "benchmark.jsonl")
    names = {item.name for item in fields(config)}
    assert (config.top_m, config.actor_case_count, config.top_k) == (20, 5, 5)
    assert (config.skill_alpha, config.skill_candidate_depth) == (0.3, 5)
    assert (config.max_rounds, config.early_stop_confidence) == (3, 0.7)
    assert config.critic_max_new_tokens == 2048
    assert config.critic_max_model_len == 16384
    assert (config.actor_gpu_memory_utilization, config.critic_gpu_memory_utilization) == (0.80, 0.70)
    assert (config.actor_tensor_parallel_size, config.critic_tensor_parallel_size) == (1, 1)
    assert (config.encoder_device, config.critic_device, config.actor_device) == ("cuda:0", "cuda:0", "cuda:1")
    assert config.critic_model_path == str(critic_model_path())
    assert config.chatts_repo == str(chatts_repo())
    assert config.leave_one_out is True
    assert not any("guided" in name for name in names)


def test_memory_search_is_cosine_ranked_and_leave_one_out():
    first = _dataset("first")
    second = _dataset("second")
    memory = object.__new__(DualEncoderCaseMemory)
    memory.datasets = [first, second]
    memory.embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    memory.skill_reranker = None
    memory._encode_datasets = lambda datasets: np.asarray([[1.0, 0.0]], dtype=np.float32)
    cases = memory.search(first, top_m=20, exclude_dataset_id="first")
    assert [case.dataset_id for case in cases] == ["second"]
    assert cases[0].top_candidates[0] == "A_{}"


def test_skill_reranker_is_read_only_and_uses_final_defaults():
    dataset = _dataset("memory")
    ranked = dataset.ranked_candidates()
    cases = [
        RetrievedCase("one", "one", 0.9, ["B_{}"], ranked, {}),
        RetrievedCase("two", "two", 0.8, ["A_{}"], ranked, {}),
    ]
    skill = SelectionSkill(
        "prefer-a",
        "selection_pattern",
        {"length_bucket": "short"},
        confidence=1.0,
        support_count=10,
        preferred_models=[{"model": "A", "support_rate": 1.0}],
    )
    hub = OfflineSkillHub((skill,))
    reranker = SkillReranker(hub)
    output = reranker.rerank(cases, {"length": 100}, "KDD21/x.csv")
    assert reranker.alpha == 0.3
    assert reranker.top_k_candidates == 5
    assert hub.skills == (skill,)
    assert cases[0].retrieval_score == 0.9
    assert len(output) == 2


def test_fixed_prompt_and_optional_json_repair_path():
    assert "accepted_top_k" in CHATTS_CRITIC_USER_TEMPLATE
    assert "array of exactly" in CHATTS_CRITIC_USER_TEMPLATE
    assert parse_json_object('prefix {"decision":"stop"} suffix') == {"decision": "stop"}
    critic = CriticConfig()
    assert critic.max_new_tokens == 2048
    assert critic.max_model_len == 16384
    assert (critic.gpu_memory_utilization, critic.tensor_parallel_size) == (0.70, 1)
    actor = ActorConfig()
    assert (actor.gpu_memory_utilization, actor.tensor_parallel_size) == (0.80, 1)


def test_critic_recovery_uses_review_object_after_broken_actor_prefix():
    from mars_multivariate.runtime.critic import normalize_critic_output

    candidates = ["A_{}", "B_{}"]
    raw = (
        '{"candidate_id":"broken prefix"'
        '\n{"decision":"stop","confidence":0.9,"quality_score":0.8,'
        '"advice":"ok","issues":[],"accepted_top_k":['
        '{"candidate_id":"A_{}","rank":1,"confidence":0.9},'
        '{"candidate_id":"B_{}","rank":2,"confidence":0.8}]}'
    )
    review = normalize_critic_output(raw, candidates, top_k=2)
    assert review["parse_error"] is None
    assert review["decision"] == "stop"
    assert [item["candidate_id"] for item in review["accepted_top_k"]] == candidates


def test_critic_rejects_incomplete_or_hallucinated_ranking():
    from mars_multivariate.runtime.critic import normalize_critic_output

    proposal = {"top_k": [{"candidate_id": "A_{}", "confidence": 0.8}, {"candidate_id": "B_{}"}]}
    raw = '{"decision":"revise","confidence":0.6,"accepted_top_k":[{"candidate_id":"A_{}"}]}'
    review = normalize_critic_output(raw, ["A_{}", "B_{}"], top_k=2, proposal=proposal)
    assert review["parse_error"] is not None
    assert review["decision"] == "revise"
    assert [item["candidate_id"] for item in review["accepted_top_k"]] == ["A_{}", "B_{}"]


def test_actor_and_critic_accept_short_aliases_and_persist_full_ids():
    from mars_multivariate.runtime.actor import normalize_actor_output
    from mars_multivariate.runtime.critic import normalize_critic_output

    candidates = ['KMeans_{"window_size":100}', "Torsk_{}", "CATCH_{many params}"]
    actor = normalize_actor_output(
        '{"top_k":[{"candidate_id":"M2","rank":1},{"candidate_id":"M01","rank":2}]}',
        candidates,
        top_k=2,
    )
    assert [item["candidate_id"] for item in actor["top_k"]] == [candidates[1], candidates[0]]

    review = normalize_critic_output(
        '{"decision":"stop","confidence":0.9,"accepted_top_k":['
        '{"candidate_id":"M01","rank":1},{"candidate_id":"M02","rank":2}]}',
        candidates,
        top_k=2,
        proposal=actor,
    )
    assert review["parse_error"] is None
    assert [item["candidate_id"] for item in review["accepted_top_k"]] == [candidates[0], candidates[1]]


def test_critic_accepts_compact_alias_array_and_preserves_truncated_advice():
    from mars_multivariate.runtime.critic import normalize_critic_output

    candidates = ["A_{}", "B_{}"]
    review = normalize_critic_output(
        '{"decision":"stop","confidence":0.9,"quality_score":0.8,'
        '"accepted_top_k":["M01","M02"],"advice":"ok"}',
        candidates,
        top_k=2,
    )
    assert review["parse_error"] is None
    assert [item["candidate_id"] for item in review["accepted_top_k"]] == candidates

    truncated = (
        '{"decision":"revise","confidence":0.65,"quality_score":0.75,'
        '"advice":"prioritize M01 and M02","issues":["x"]'
    )
    review = normalize_critic_output(
        truncated,
        candidates,
        top_k=2,
        proposal={"top_k": [{"candidate_id": "A_{}"}, {"candidate_id": "B_{}"}]},
    )
    assert review["parse_error"] is not None
    assert review["advice"] == "prioritize M01 and M02"
    assert review["issues"] == ["x"]
    assert len(review["accepted_top_k"]) == 2


def test_critic_parse_recovers_truncated_confidence_and_advice():
    from mars_multivariate.runtime.critic import normalize_critic_output

    raw = (
        '{"decision":"stop","confidence":0.9,"quality_score":0.95,'
        '"advice":"The ranking is valid and supported by evidence",'
        '"issues":[],"accepted_top_k":['
        '{"candidate_id":"A_{}","rank":1},'
        '{"candidate_id":"B_{}","rank":2}]}'
    )
    review = normalize_critic_output(raw, ["A_{}", "B_{}"], top_k=2)
    assert review["parse_error"] is None
    assert review["confidence"] == 0.9


def test_mocked_evaluation_writes_results_without_loading_weights(tmp_path):
    query = _dataset()
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(
        json.dumps(
            {
                "sample_id": "query",
                "file_name": "KDD21/query.csv",
                "time_series": [0, 1, 0],
                "meta_features": {"length": 100, "dimension": 1},
                "candidates": query.candidate_ids(),
                "candidate_ranks": {item.candidate_id: item.local_rank for item in query.ranked_candidates()},
                "candidate_vus_pr": {item.candidate_id: item.metrics["vus_pr"] for item in query.ranked_candidates()},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    memory_dataset = _dataset("memory")
    case = RetrievedCase(
        "memory",
        "KDD21/memory.csv",
        1.0,
        query.candidate_ids(),
        memory_dataset.ranked_candidates(),
        memory_dataset.meta_features,
    )

    class FakeMemory:
        base_rates = compute_base_rates([memory_dataset])

        def search(self, query, *, top_m, exclude_dataset_id):
            assert top_m == 20
            assert exclude_dataset_id == "query"
            return [case] * 5

    config = _config(tmp_path, benchmark)
    summary = run_evaluation(
        config,
        memory=FakeMemory(),
        actor=MockActor(),
        critic=MockCritic(CriticConfig(backend="mock")),
    )
    assert summary["num_records"] == 1
    assert summary["guided_retrieval"] is False
    assert summary["top1_regret"] == 0.0
    assert (tmp_path / "records.jsonl").is_file()
    assert (tmp_path / "records_summary.json").is_file()


def test_cli_maps_validated_paths_and_devices():
    args = build_parser().parse_args(
        [
            "--benchmark",
            "benchmark.jsonl",
            "--memory-benchmark",
            "memory.jsonl",
            "--encoder-checkpoint",
            "encoder.pt",
            "--skillhub",
            "skills.json",
            "--output",
            "records.jsonl",
        ]
    )
    config = config_from_args(args)
    assert config.critic_model_path == str(critic_model_path())
    assert config.chatts_repo == str(chatts_repo())
    assert (config.encoder_device, config.critic_device, config.actor_device) == ("cuda:0", "cuda:0", "cuda:1")


def test_vllm_engines_receive_production_memory_and_parallel_settings(monkeypatch):
    actor_calls = []
    critic_calls = []

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=FakeTokenizer))
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=lambda **kwargs: actor_calls.append(kwargs) or object()))
    monkeypatch.setattr(actor_module, "apply_vllm_transformers_compat_patches", lambda: None)
    monkeypatch.setattr(actor_module, "_vllm_visible_device", lambda device: "1")
    monkeypatch.setattr(actor_module, "temporary_cuda_visible_devices", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(actor_module, "wait_for_vllm_engine_ready", lambda model: None)
    VLLMQwenActor(ActorConfig())
    assert actor_calls == [
        {
            "model": str(actor_model_path()),
            "trust_remote_code": True,
            "dtype": "bfloat16",
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": 0.80,
        }
    ]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=lambda **kwargs: critic_calls.append(kwargs) or object()))
    monkeypatch.setattr(critic_module, "register_chatts_vllm", lambda repo: None)
    monkeypatch.setattr(critic_module, "apply_vllm_transformers_compat_patches", lambda: None)
    monkeypatch.setattr(critic_module, "_vllm_visible_device", lambda device: "0")
    monkeypatch.setattr(critic_module, "temporary_cuda_visible_devices", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(critic_module, "wait_for_vllm_engine_ready", lambda model: None)
    VLLMChatTSCritic(CriticConfig())
    assert critic_calls == [
        {
            "model": str(critic_model_path()),
            "trust_remote_code": True,
            "dtype": "bfloat16",
            "max_model_len": 16384,
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": 0.70,
                "limit_mm_per_prompt": {"timeseries": 16},
        }
    ]


def test_dynamic_chatts_registration_configures_current_and_worker_processes(tmp_path, monkeypatch):
    repo = tmp_path / "ChatTS"
    registration = repo / "chatts" / "vllm" / "chatts_vllm.py"
    registration.parent.mkdir(parents=True)
    registration.write_text("# registration marker\n", encoding="utf-8")
    calls = []
    bootstrap = types.SimpleNamespace(
        install_vllm_plugin_hook=lambda: calls.append("hook"),
        bootstrap_chatts_vllm=lambda path: calls.append(("bootstrap", path)),
    )
    monkeypatch.setattr(critic_module, "_import_chatts_vllm_bootstrap", lambda: bootstrap)
    monkeypatch.delenv("AGENTIC_CHATTS_REPO", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)

    resolved = critic_module.register_chatts_vllm(repo)

    assert resolved == repo.resolve()
    assert os.environ["AGENTIC_CHATTS_REPO"] == str(repo.resolve())
    assert str(critic_module._vllm_worker_site_dir()) in os.environ["PYTHONPATH"].split(os.pathsep)
    assert calls == ["hook", ("bootstrap", repo.resolve())]


def test_evaluation_cli_help_is_final_path_only():
    help_text = build_parser().format_help().lower()
    assert "top-20" in help_text and "alpha 0.3" in help_text
    assert "2048-token" in help_text and "retrieval is not changed" in help_text
    assert "guided" not in help_text
    completed = subprocess.run(
        [sys.executable, "-m", "mars_multivariate.cli.evaluate", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
