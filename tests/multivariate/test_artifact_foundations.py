import json

import pytest

from mars_multivariate.cli.build_artifacts import build_parser
from mars_multivariate.training.data import SelectionListwiseDataset
from mars_multivariate.training.artifacts import (
    SPLIT_SEED,
    VALIDATION_GROUPS,
    SplitLeakageError,
    build_grouped_artifacts,
    plan_grouped_artifacts,
)


def _record(index, group, *, file_name=None, start=0):
    candidates = [f"candidate_{candidate:02d}_{{}}" for candidate in range(39)]
    return {
        "sample_id": f"{group}-{index}",
        "dataset_name": group,
        "file_name": file_name or f"{group}.csv",
        "time_series": [[float(index), float(index + 1), float(index + 2)], []],
        "meta_features": {"dataset_name": group, "if_univariate": False},
        "candidates": candidates,
        "candidates_sorted_by_rank": candidates,
        "candidate_ranks": {
            candidate: rank + 1 for rank, candidate in enumerate(candidates)
        },
        "candidate_vus_pr": {
            candidate: 1.0 - rank / 39 for rank, candidate in enumerate(candidates)
        },
        "candidate_top_1": candidates[:1],
        "segment_info": {"start_idx": start, "segment_length": 3},
    }


def _write_training(path, *, shared_file=False):
    rows = [_record(0, "TrainOnly", file_name="shared.csv" if shared_file else None)]
    rows.extend(
        _record(index + 1, group, file_name="shared.csv" if shared_file and group == "CalIt2" else None)
        for index, group in enumerate(sorted(VALIDATION_GROUPS))
    )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def test_builder_cli_exposes_training_only_interface():
    options = build_parser().format_help()
    assert "--training-data" in options
    assert "--validate-only" in options
    assert "evaluation" not in {action.dest for action in build_parser()._actions}


def test_fixed_group_plan_has_no_leakage_and_no_raw_series(tmp_path):
    source = tmp_path / "training.jsonl"
    _write_training(source)

    plan = plan_grouped_artifacts(source)

    assert plan.manifest["seed"] == SPLIT_SEED == 42
    assert plan.manifest["validation_groups"] == sorted(VALIDATION_GROUPS)
    assert plan.manifest["counts"] == {"train": 1, "validation": 4, "total": 5}
    assert plan.manifest["source"]["evaluation_inputs"] == []
    assert plan.manifest["leakage_checks"] == {
        "dataset_group_overlap": [],
        "file_overlap": [],
        "sample_id_overlap": [],
        "time_series_hash_overlap_count": 0,
        "overlapping_segment_crossover": [],
        "within_split_overlapping_segment_pairs": {"train": 0, "validation": 0},
        "passed": True,
    }
    assert {row["dataset_name"] for row in plan.validation_index} == VALIDATION_GROUPS
    assert all("time_series" not in row for row in (*plan.train_index, *plan.validation_index))
    assert plan.train_index[0]["series"]["active_mask"] == [True, False]
    assert plan.train_index[0]["series"]["channel_ids"] == ["channel_000", "channel_001"]
    assert plan.manifest["candidate_count"] == 39


def test_artifact_writer_emits_source_references_and_supervision_atomically(tmp_path):
    source = tmp_path / "training.jsonl"
    rows = [
        _record(index, "TrainOnly", file_name=f"train-{index}.csv")
        for index in range(10)
    ]
    rows.extend(
        _record(
            100 + group_index * 3 + offset,
            group,
            file_name=f"{group}-{offset}.csv",
        )
        for group_index, group in enumerate(sorted(VALIDATION_GROUPS))
        for offset in range(3)
    )
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output = tmp_path / "artifacts"

    manifest = build_grouped_artifacts(source, output)

    assert sorted(path.name for path in output.iterdir()) == [
        "split_manifest.json",
        "train_datasets.jsonl",
        "train_index.jsonl",
        "train_listwise.jsonl",
        "train_triplets.jsonl",
        "validation_datasets.jsonl",
        "validation_index.jsonl",
        "validation_listwise.jsonl",
        "validation_triplets.jsonl",
    ]
    saved = json.loads((output / "split_manifest.json").read_text())
    assert saved == manifest
    assert manifest["counts"]["train_listwise"] == 30
    assert manifest["counts"]["validation_listwise"] == 36
    for name in manifest["artifact_files"]:
        text = (output / name).read_text()
        assert '"time_series"' not in text
        assert '"candidate_ranks"' not in text
    train_lists = [json.loads(line) for line in (output / "train_listwise.jsonl").read_text().splitlines()]
    train_files = {
        row["sample_id"]: row["file_name"] for row in rows if row["dataset_name"] == "TrainOnly"
    }
    assert all(len(item["candidate_ids"]) == 8 for item in train_lists)
    assert all(item["regrets"] == sorted(item["regrets"]) for item in train_lists)
    assert all(
        all(train_files[candidate] != train_files[item["query_id"]] for candidate in item["candidate_ids"])
        for item in train_lists
    )
    loaded = SelectionListwiseDataset(
        output / "train_datasets.jsonl",
        output / "train_listwise.jsonl",
    )
    assert len(loaded) == 30
    assert loaded[0]["query"].time_series_contract.declared_channel_count == 2
    with pytest.raises(FileExistsError):
        build_grouped_artifacts(source, output)


def test_grouped_plan_rejects_file_and_segment_crossover(tmp_path):
    source = tmp_path / "training.jsonl"
    _write_training(source, shared_file=True)

    with pytest.raises(SplitLeakageError, match="files=.*shared.csv"):
        plan_grouped_artifacts(source)


def test_grouped_plan_requires_all_fixed_validation_groups(tmp_path):
    source = tmp_path / "training.jsonl"
    source.write_text(json.dumps(_record(0, "TrainOnly")) + "\n")

    with pytest.raises(SplitLeakageError, match="missing fixed validation groups"):
        plan_grouped_artifacts(source)
