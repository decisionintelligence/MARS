import json

import pytest

from mars_multivariate.baselines.backends import (
    MockChatBackend,
    OpenAICompatibleBackend,
    OpenAICompatibleConfig,
    render_chat_prompt,
)
from mars_multivariate.baselines.parsing import parse_selection, parse_synthesis_choice
from mars_multivariate.baselines.prompts import (
    build_plan_messages,
    build_selection_messages,
    build_synthesis_messages,
    visible_context,
)
from mars_multivariate.baselines.runner import (
    BaselineRunConfig,
    _backend_config,
    _run_hash,
    evaluate_dataset,
    run_baselines,
)
from mars_multivariate.baselines.types import ChatResponse
from mars_multivariate.cli.evaluate_baselines import build_parser
from mars_multivariate.runtime.data import record_to_dataset


CANDIDATES = [
    'ZMS_{"window": 12}',
    'IsolationForest_{"n_estimators": 100}',
    "SpectralResidual_{}",
]


def _raw_record(sample_id="sample-1"):
    return {
        "sample_id": sample_id,
        "file_name": f"KDD21/{sample_id}.csv",
        "time_series": [0.0, 0.1, 0.0, 2.0, 0.1],
        "meta_features": {
            "dataset_name": "KDD21",
            "trend": False,
            "stationary": True,
            "length": 5,
            "anomaly_rate": 0.2,
            "type_value": "Shapelet",
            "secret_performance": "must not leak",
        },
        "candidates": CANDIDATES,
        "candidate_ranks": {candidate: rank for rank, candidate in enumerate(CANDIDATES, 1)},
        "candidate_vus_pr": {CANDIDATES[0]: 0.9, CANDIDATES[1]: 0.5, CANDIDATES[2]: 0.1},
        "candidate_top_1": CANDIDATES[0],
    }


def _dataset(sample_id="sample-1"):
    return record_to_dataset(_raw_record(sample_id))


def _serialized(messages):
    return json.dumps(messages, ensure_ascii=False).lower()


def test_prompts_use_only_observable_context_and_neutral_catalog():
    dataset = _dataset()
    context = visible_context(dataset)
    assert context["metadata"] == {
        "trend": False,
        "stationary": True,
        "length": 5,
    }
    messages = build_selection_messages(dataset, CANDIDATES, use_cot=False)
    text = _serialized(messages)
    for forbidden in (
        "candidate_ranks",
        "candidate_vus_pr",
        "candidate_top_1",
        "local_rank",
        "vus_pr",
        "anomaly_rate",
        "type_value",
        "secret_performance",
        "0.9",
    ):
        assert forbidden not in text
    assert "moving z-score statistical detector" in text
    assert "tsad adaptation of arxiv:2504.02119" in text


def test_benchmark_identity_strings_are_not_model_visible():
    record = _raw_record("UCR_Anomaly_10000.txt")
    record["file_name"] = "SMD/NASA-MSL-new/KDD21/UCR_Anomaly_10000.txt"
    record["meta_features"]["dataset_name"] = "NASA-MSL-new"
    dataset = record_to_dataset(record)
    prompts = (
        build_selection_messages(dataset, CANDIDATES, use_cot=False),
        build_selection_messages(dataset, CANDIDATES, use_cot=True),
        build_plan_messages(dataset, CANDIDATES, plan_id="plan_1", focus="morphology"),
    )
    for messages in prompts:
        text = _serialized(messages)
        for identifier in ("kdd21", "ucr_anomaly", "nasa-msl-new", record["file_name"].lower()):
            assert identifier not in text


def test_cot_and_three_plan_prompts_are_explicit_adaptations():
    dataset = _dataset()
    cot = _serialized(build_selection_messages(dataset, CANDIDATES, use_cot=True))
    assert "privately compare trend" in cot
    plan_prompts = [
        _serialized(build_plan_messages(dataset, CANDIDATES, plan_id=f"plan_{index}", focus=focus))
        for index, focus in enumerate(("morphology", "temporal structure", "robustness"), 1)
    ]
    assert len(set(plan_prompts)) == 3
    assert all("automl-agent-adapt(p=3)" in prompt for prompt in plan_prompts)
    assert all("adaptation of arxiv:2410.02958" in prompt for prompt in plan_prompts)


def test_custom_descriptions_reject_outcome_derived_text():
    with pytest.raises(ValueError, match="forbidden"):
        build_selection_messages(
            _dataset(), CANDIDATES, use_cot=False, descriptions={"ZMS": "highest win_rate detector"}
        )


def test_selection_parser_repairs_wrapping_but_strictly_validates_semantics():
    valid = json.dumps({"selected_id": CANDIDATES[1], "reason": "fit"})
    assert parse_selection(valid, CANDIDATES).selected_id == CANDIDATES[1]
    assert parse_selection(f"```json\n{valid}\n```", CANDIDATES).selected_id == CANDIDATES[1]
    with pytest.raises(ValueError, match="exactly match"):
        parse_selection(json.dumps({"selected_id": "unknown", "reason": "fit"}), CANDIDATES)
    with pytest.raises(ValueError, match="keys must be exactly"):
        parse_selection(
            json.dumps({"selected_id": CANDIDATES[0], "reason": "fit", "score": 1}),
            CANDIDATES,
        )


def test_selection_parser_uses_optional_json_repair_before_validation():
    pytest.importorskip("json_repair")
    repaired = "{'selected_id': 'SpectralResidual_{}', 'reason': 'fit',}"
    assert parse_selection(repaired, CANDIDATES).selected_id == CANDIDATES[2]


class ThinkingAwareTokenizer:
    def __init__(self):
        self.enable_thinking = None

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, enable_thinking
    ):
        self.enable_thinking = enable_thinking
        return "structured-prompt"


class LegacyTokenizer:
    def __init__(self):
        self.calls = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.calls += 1
        return "legacy-prompt"


def test_local_prompt_rendering_disables_supported_thinking_templates():
    tokenizer = ThinkingAwareTokenizer()
    prompt = render_chat_prompt(tokenizer, [{"role": "user", "content": "return JSON"}])
    assert prompt == "structured-prompt"
    assert tokenizer.enable_thinking is False


def test_local_prompt_rendering_falls_back_for_legacy_templates_without_keyword():
    tokenizer = LegacyTokenizer()
    prompt = render_chat_prompt(tokenizer, [{"role": "user", "content": "return JSON"}])
    assert prompt == "legacy-prompt"
    assert tokenizer.calls == 1


def test_thinking_fix_does_not_relax_strict_parser_semantics():
    with pytest.raises(ValueError, match="repairable JSON object"):
        parse_selection("I considered every candidate and chose the first one.", CANDIDATES)
    with pytest.raises(ValueError, match="exactly match"):
        parse_selection(json.dumps({"selected_id": "not-in-catalog", "reason": "fit"}), CANDIDATES)


def test_synthesis_prompt_requests_short_plan_reference_not_candidate_transcription():
    messages = build_synthesis_messages(
        _dataset(),
        verified_proposals=[
            {
                "plan_id": "plan_1",
                "focus": "morphology",
                "selected_id": CANDIDATES[0],
                "reason": "verified",
            }
        ],
    )
    instruction = messages[-1]["content"]
    assert '{"plan_id":"<verified plan id>","reason":"<brief synthesis>"}' in instruction
    assert "Do not reproduce the candidate ID" in instruction


def test_synthesis_parser_selects_only_a_verified_plan_id():
    choice = parse_synthesis_choice(
        json.dumps({"plan_id": "plan_2", "reason": "best verified evidence"}),
        ("plan_1", "plan_2"),
    )
    assert choice.plan_id == "plan_2"
    with pytest.raises(ValueError, match="verified plan"):
        parse_synthesis_choice(
            json.dumps({"plan_id": "plan_3", "reason": "not available"}),
            ("plan_1", "plan_2"),
        )
    with pytest.raises(ValueError, match="keys must be exactly"):
        parse_synthesis_choice(
            json.dumps({"plan_id": "plan_1", "reason": "fit", "selected_id": CANDIDATES[0]}),
            ("plan_1",),
        )


def test_deterministic_mock_executes_all_three_workflows_with_auditable_calls():
    backend = MockChatBackend()
    direct = evaluate_dataset(_dataset(), query_index=0, method="llm_ms_meta", backend=backend)
    cot = evaluate_dataset(_dataset(), query_index=0, method="llm_ms_meta_cot", backend=backend)
    automl = evaluate_dataset(_dataset(), query_index=0, method="automl_agent_adapt", backend=backend)

    assert direct["parse_error"] is None and len(direct["calls"]) == 1
    assert cot["parse_error"] is None and len(cot["calls"]) == 1
    assert automl["parse_error"] is None and len(automl["calls"]) == 7
    assert [call["response_kind"] for call in automl["calls"]] == [
        "plan_selection",
        "verification",
        "plan_selection",
        "verification",
        "plan_selection",
        "verification",
        "synthesis",
    ]
    assert all(len(call["prompt_hash"]) == 64 and "raw_response" in call for call in automl["calls"])
    assert automl["selected_id"] in CANDIDATES
    synthesis_choice = automl["calls"][-1]["parsed"]
    selected_plan = next(
        call["parsed"]
        for call in automl["calls"]
        if call["request_id"].endswith(f"{synthesis_choice['plan_id']}:proposal")
    )
    assert automl["selected_id"] == selected_plan["selected_id"]
    assert automl["reason"] == selected_plan["reason"]
    assert len(automl["candidate_catalog_hash"]) == 64
    assert automl["adaptation_notice"].endswith("arXiv:2410.02958")
    assert evaluate_dataset(_dataset(), query_index=0, method="automl_agent_adapt", backend=backend) == automl


class MalformedBackend:
    name = "malformed"
    model = "bad-json-model"

    def complete(self, request):
        return ChatResponse(text='{"selected_id":"unknown"}', model=self.model)


def test_parse_failures_are_recorded_without_silent_candidate_fallback():
    record = evaluate_dataset(_dataset(), query_index=0, method="llm_ms_meta", backend=MalformedBackend())
    assert record["selected_id"] is None
    assert "keys must be exactly" in record["parse_error"]
    assert record["calls"][0]["parse_error"] == record["parse_error"]


def test_jsonl_runner_resumes_without_duplicate_model_calls(tmp_path):
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(
        "\n".join(json.dumps(_raw_record(sample_id)) for sample_id in ("one", "two")) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "records.jsonl"
    config = BaselineRunConfig(
        benchmark_path=str(benchmark),
        output_path=str(output),
        method="llm_ms_meta",
    )
    first = run_baselines(config, backend=MockChatBackend())
    second = run_baselines(config, backend=MockChatBackend())
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert first["num_written"] == 2
    assert second["num_written"] == 0
    assert second["num_previously_completed"] == 2
    assert len(records) == 2
    assert len({record["dataset_id"] for record in records}) == 2
    assert all(record["run_hash"] == first["run_hash"] for record in records)


def test_resume_rejects_mixed_run_configuration(tmp_path):
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(json.dumps(_raw_record()) + "\n", encoding="utf-8")
    output = tmp_path / "records.jsonl"
    run_baselines(
        BaselineRunConfig(str(benchmark), str(output), "llm_ms_meta"), backend=MockChatBackend()
    )
    with pytest.raises(ValueError, match="different baseline configuration"):
        run_baselines(
            BaselineRunConfig(str(benchmark), str(output), "llm_ms_meta_cot"), backend=MockChatBackend()
        )


def test_baseline_cli_exposes_reproducible_backends_and_methods():
    parser = build_parser()
    help_text = parser.format_help()
    assert "llm_ms_meta_cot" in help_text
    assert "automl_agent_adapt" in help_text
    assert "openai" in help_text and "vllm" in help_text and "mock" in help_text
    assert parser.parse_args(
        ["--benchmark", "benchmark.jsonl", "--output", "records.jsonl", "--method", "llm_ms_meta"]
    ).max_tokens == 1024


def test_run_hash_captures_backend_decoding_configuration():
    first = OpenAICompatibleBackend(
        OpenAICompatibleConfig(base_url="https://example.test/v1", model="model", max_tokens=2048)
    )
    second = OpenAICompatibleBackend(
        OpenAICompatibleConfig(base_url="https://example.test/v1", model="model", max_tokens=4096)
    )
    first_hash = _run_hash(
        "llm_ms_meta", first.name, first.model, {}, backend_config=_backend_config(first)
    )
    second_hash = _run_hash(
        "llm_ms_meta", second.name, second.model, {}, backend_config=_backend_config(second)
    )
    assert first_hash != second_hash
