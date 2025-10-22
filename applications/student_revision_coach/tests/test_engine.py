"""Unit tests for the revision assistant prompt building."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pytest

from student_revision_coach.engine import GenerationConfig, RevisionAssistant


@dataclass
class PromptRecorder:
    response: str = "OK"

    def __post_init__(self) -> None:
        self.prompts = []

    def generate(self, prompt: str, *, max_new_tokens: Optional[int] = None) -> str:
        self.prompts.append((prompt, max_new_tokens))
        return self.response


@pytest.fixture()
def assistant() -> RevisionAssistant:
    return RevisionAssistant(generator=PromptRecorder())


def test_summary_prompt_mentions_subject_and_bullets(assistant: RevisionAssistant) -> None:
    assistant.generate_summary("Biologie", "Les cellules sont constituées de membranes.", bullet_points=4)
    prompt, tokens = assistant.generator.prompts[-1]
    assert "Biologie" in prompt
    assert "4 concise bullet points" in prompt
    assert "membranes" in prompt
    assert tokens is None


def test_flashcard_prompt_includes_focus(assistant: RevisionAssistant) -> None:
    assistant.generate_flashcards(
        "Physique",
        "Les lois de Newton décrivent le mouvement.",
        card_count=3,
        focus=["lois de Newton", "exemples"],
    )
    prompt, _ = assistant.generator.prompts[-1]
    assert "3 numbered flashcards" in prompt
    assert "lois de Newton" in prompt
    assert "exemples" in prompt


def test_quiz_prompt_includes_topics_and_difficulty(assistant: RevisionAssistant) -> None:
    assistant.generate_quiz(
        "Histoire",
        ["Révolution française", "Congrès de Vienne"],
        question_count=7,
        difficulty="hard",
    )
    prompt, _ = assistant.generator.prompts[-1]
    assert "hard difficulty quiz" in prompt
    assert "7 numbered questions" in prompt
    assert "Révolution française" in prompt


def test_study_plan_prompt_uses_days_and_minutes(assistant: RevisionAssistant) -> None:
    assistant.generate_study_plan(
        "Mathématiques",
        ["Algèbre", "Géométrie"],
        days_until_exam=10,
        daily_minutes=90,
        learning_goals=["Maîtriser les polynômes"],
    )
    prompt, _ = assistant.generator.prompts[-1]
    assert "10 day(s)" in prompt
    assert "90 minutes" in prompt
    assert "Maîtriser les polynômes" in prompt


def test_generation_config_defaults() -> None:
    config = GenerationConfig()
    assert config.max_new_tokens == 256
    assert config.temperature == 0.7
    assert config.top_p == 0.9
