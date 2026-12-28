"""Offline SkillReranker for retrieval-stage score fusion."""

from __future__ import annotations

from dataclasses import replace

from .memory_types import RetrievedCase, candidate_family
from .skills import OfflineSkillHub, SelectionSkill, dataset_signature


class SkillReranker:
    """Fuse normalized retrieval and frozen-skill scores without mutating SkillHub."""

    def __init__(
        self,
        skillhub: OfflineSkillHub,
        *,
        alpha: float = 0.3,
        top_k_candidates: int = 5,
        min_skill_confidence: float = 0.0,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.skillhub = skillhub
        self.alpha = float(alpha)
        self.top_k_candidates = int(top_k_candidates)
        self.min_skill_confidence = float(min_skill_confidence)

    def rerank(
        self,
        cases: list[RetrievedCase],
        query_meta_features: dict,
        query_file_name: str = "",
    ) -> list[RetrievedCase]:
        if len(cases) < 2 or self.alpha <= 1e-12:
            return list(cases)
        matched = self._matched_skills(query_meta_features, query_file_name)
        if not matched:
            return list(cases)
        retrieval = _min_max([case.retrieval_score for case in cases])
        skill = _min_max([self._skill_score(case, matched) for case in cases])
        fused = [(1.0 - self.alpha) * base + self.alpha * extra for base, extra in zip(retrieval, skill)]
        order = sorted(range(len(cases)), key=lambda index: (-fused[index], index))
        return [replace(cases[index], retrieval_score=float(fused[index])) for index in order]

    def _matched_skills(self, meta: dict, file_name: str) -> list[SelectionSkill]:
        query_signature = dataset_signature(meta, file_name)
        scored: list[tuple[float, int, str, SelectionSkill]] = []
        for skill in self.skillhub.skills:
            if skill.confidence < self.min_skill_confidence:
                continue
            if skill.skill_type not in {"selection_pattern", "failure_pattern"}:
                continue
            if not skill.signature:
                continue
            match = sum(query_signature.get(key) == value for key, value in skill.signature.items()) / len(skill.signature)
            if match > 0:
                scored.append((0.6 * match + 0.4 * skill.confidence, skill.support_count, skill.skill_id, skill))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [item[-1] for item in scored]

    def _skill_score(self, case: RetrievedCase, skills: list[SelectionSkill]) -> float:
        families = {candidate_family(item).lower() for item in case.top_candidates[: self.top_k_candidates]}
        score = 0.0
        for skill in skills:
            if skill.skill_type == "selection_pattern":
                for preference in skill.preferred_models:
                    if candidate_family(str(preference.get("model", ""))).lower() in families:
                        strength = float(skill.metrics.get("calibrated_strength", skill.confidence))
                        score += strength * float(preference.get("support_rate", 0.0))
            elif skill.skill_type == "failure_pattern":
                for avoided in skill.avoided_models:
                    if candidate_family(str(avoided.get("model", ""))).lower() in families:
                        score -= skill.confidence * float(avoided.get("failure_rate", 0.0))
        return score / max(len(skills), 1)


def _min_max(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-12:
        return [0.0] * len(values)
    return [(value - low) / (high - low) for value in values]
