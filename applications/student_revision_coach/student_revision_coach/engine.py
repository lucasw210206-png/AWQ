"""Core AI-powered study helper functionality."""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent
from typing import Optional, Protocol, Sequence


class TextGenerator(Protocol):
    """Protocol describing text generation backends."""

    def generate(self, prompt: str, *, max_new_tokens: Optional[int] = None) -> str:
        """Generate text for the given prompt."""


@dataclass
class GenerationConfig:
    """Configuration for the text generator backend."""

    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9


class HuggingFaceTextGenerator:
    """Text generator built on top of Hugging Face transformers."""

    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        *,
        config: Optional[GenerationConfig] = None,
        device: Optional[int] = None,
        **pipeline_kwargs,
    ) -> None:
        try:
            from transformers import pipeline  # type: ignore import-not-found
        except ImportError as exc:  # pragma: no cover - exercised only when dependency missing
            raise RuntimeError(
                "La dépendance 'transformers' est requise pour utiliser HuggingFaceTextGenerator. "
                "Installez-la avec 'pip install transformers'."
            ) from exc

        self._config = config or GenerationConfig()
        pipeline_params = {
            "model": model_name,
            **pipeline_kwargs,
        }
        if device is not None:
            pipeline_params["device"] = device
        self._generator = pipeline("text2text-generation", **pipeline_params)

    def generate(self, prompt: str, *, max_new_tokens: Optional[int] = None) -> str:
        tokens = max_new_tokens or self._config.max_new_tokens
        result = self._generator(
            prompt,
            max_new_tokens=tokens,
            temperature=self._config.temperature,
            top_p=self._config.top_p,
        )
        return result[0]["generated_text"].strip()


@dataclass
class RevisionAssistant:
    """High-level helper that builds prompts for various revision tasks."""

    generator: TextGenerator

    def generate_summary(
        self,
        subject: str,
        notes: str,
        *,
        bullet_points: int = 5,
    ) -> str:
        """Produce a condensed summary of the supplied notes."""

        prompt = dedent(
            f"""
            You are an experienced tutor helping a student revise {subject}.
            Summarise the study notes below into {bullet_points} concise bullet points.
            Highlight the most examinable formulas, definitions or events.

            Study notes:
            {notes.strip()}
            """
        ).strip()
        return self.generator.generate(prompt)

    def generate_flashcards(
        self,
        subject: str,
        notes: str,
        *,
        card_count: int = 6,
        focus: Optional[Sequence[str]] = None,
    ) -> str:
        """Create flashcard-style question and answer pairs."""

        focus_text = "" if not focus else ", ".join(focus)
        focus_clause = (
            "Focus on the following key areas: " + focus_text
            if focus_text
            else "Cover the most examinable facts."
        )
        prompt = dedent(
            f"""
            You are creating spaced-repetition flashcards for a student revising {subject}.
            Generate {card_count} numbered flashcards in the format 'Q: ...' and 'A: ...'.
            Ensure each flashcard targets a single concept, definition or example. {focus_clause}

            Base the flashcards on these notes:
            {notes.strip()}
            """
        ).strip()
        return self.generator.generate(prompt)

    def generate_quiz(
        self,
        subject: str,
        topics: Sequence[str],
        *,
        question_count: int = 5,
        difficulty: str = "medium",
    ) -> str:
        """Generate a short formative assessment for the student."""

        topic_line = ", ".join(topics) if topics else "the core concepts"
        prompt = dedent(
            f"""
            You are an examiner preparing a {difficulty} difficulty quiz for {subject}.
            Create {question_count} numbered questions covering {topic_line}.
            Provide an answer key after the questions so the student can self-mark.
            Mix question formats where appropriate (multiple choice, short answer, explanation).
            Ensure the quiz emphasises deep understanding over rote memorisation.
            """
        ).strip()
        return self.generator.generate(prompt)

    def generate_study_plan(
        self,
        subject: str,
        topics: Sequence[str],
        *,
        days_until_exam: int,
        daily_minutes: int,
        learning_goals: Optional[Sequence[str]] = None,
    ) -> str:
        """Create a structured study plan for the upcoming exam."""

        topic_line = ", ".join(topics) if topics else "the syllabus"
        goals_line = (
            "Key personal goals: " + ", ".join(learning_goals)
            if learning_goals
            else ""
        )
        prompt = dedent(
            f"""
            You are an educational coach designing a study plan for {subject}.
            The exam is in {days_until_exam} day(s) and the student can study {daily_minutes} minutes per day.
            Plan revision blocks that cover {topic_line} and include spaced review.
            {goals_line}
            Present the plan as a day-by-day schedule with actionable tasks and reflection prompts.
            """
        ).strip()
        return self.generator.generate(prompt)


__all__ = [
    "GenerationConfig",
    "HuggingFaceTextGenerator",
    "RevisionAssistant",
    "TextGenerator",
]
