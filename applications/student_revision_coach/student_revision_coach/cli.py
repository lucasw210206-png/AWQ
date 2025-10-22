"""Command-line interface for the student revision coach."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Optional

from .engine import GenerationConfig, HuggingFaceTextGenerator, RevisionAssistant


def _read_text_argument(value: Optional[str], file_path: Optional[str]) -> str:
    if value and file_path:
        raise ValueError("Specify either inline text or a file path, not both.")
    if file_path:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Le fichier fourni est introuvable: {file_path}")
        return path.read_text(encoding="utf-8")
    if value:
        return value
    raise ValueError("Aucun contenu fourni. Utilisez --notes ou --notes-file.")


def _parse_topics(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [topic.strip() for topic in raw.split(",") if topic.strip()]


def _parse_goals(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [goal.strip() for goal in raw.split(";") if goal.strip()]


def _build_assistant(args: argparse.Namespace) -> RevisionAssistant:
    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    generator = HuggingFaceTextGenerator(
        model_name=args.model,
        config=config,
        device=args.device,
    )
    return RevisionAssistant(generator)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="student-revision-coach",
        description=(
            "Assistant de révision pour étudiants utilisant un modèle open-source de la "
            "plateforme Hugging Face."
        ),
    )
    parser.add_argument(
        "--model",
        default="google/flan-t5-base",
        help="Nom du modèle Hugging Face à utiliser (par défaut: google/flan-t5-base).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Nombre maximal de tokens générés par réponse.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Température pour le décodage.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p (nucleus sampling).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Indice du device CUDA à utiliser. Laisser vide pour CPU.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    summary_parser = subparsers.add_parser("summary", help="Résumer des notes de cours.")
    summary_parser.add_argument("--subject", required=True, help="Matière étudiée.")
    summary_parser.add_argument("--notes", help="Notes sous forme de texte brut.")
    summary_parser.add_argument(
        "--notes-file",
        help="Chemin vers un fichier contenant les notes.",
    )
    summary_parser.add_argument(
        "--bullet-points",
        type=int,
        default=5,
        help="Nombre de points clés à générer.",
    )

    flash_parser = subparsers.add_parser("flashcards", help="Créer des flashcards Q/R.")
    flash_parser.add_argument("--subject", required=True, help="Matière étudiée.")
    flash_parser.add_argument("--notes", help="Notes sous forme de texte brut.")
    flash_parser.add_argument("--notes-file", help="Fichier contenant les notes.")
    flash_parser.add_argument(
        "--count",
        type=int,
        default=6,
        help="Nombre de flashcards à générer.",
    )
    flash_parser.add_argument(
        "--focus",
        help="Liste de thèmes à privilégier, séparés par des virgules.",
    )

    quiz_parser = subparsers.add_parser("quiz", help="Générer un quiz de révision.")
    quiz_parser.add_argument("--subject", required=True, help="Matière étudiée.")
    quiz_parser.add_argument(
        "--topics",
        help="Thèmes du quiz, séparés par des virgules.",
    )
    quiz_parser.add_argument(
        "--count",
        type=int,
        default=5,
        help="Nombre de questions à générer.",
    )
    quiz_parser.add_argument(
        "--difficulty",
        choices=["easy", "medium", "hard"],
        default="medium",
        help="Niveau de difficulté du quiz.",
    )

    plan_parser = subparsers.add_parser("plan", help="Créer un plan de révision personnalisé.")
    plan_parser.add_argument("--subject", required=True, help="Matière étudiée.")
    plan_parser.add_argument(
        "--topics",
        help="Liste des chapitres à couvrir, séparés par des virgules.",
    )
    plan_parser.add_argument(
        "--days",
        type=int,
        required=True,
        help="Nombre de jours restants avant l'examen.",
    )
    plan_parser.add_argument(
        "--daily-minutes",
        type=int,
        required=True,
        help="Temps disponible chaque jour (en minutes).",
    )
    plan_parser.add_argument(
        "--goals",
        help="Objectifs personnels séparés par des points-virgules.",
    )

    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = create_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        assistant = _build_assistant(args)
    except (ImportError, RuntimeError) as exc:
        parser.error(str(exc))

    if args.command == "summary":
        notes = _read_text_argument(args.notes, args.notes_file)
        output = assistant.generate_summary(
            args.subject,
            notes,
            bullet_points=args.bullet_points,
        )
    elif args.command == "flashcards":
        notes = _read_text_argument(args.notes, args.notes_file)
        output = assistant.generate_flashcards(
            args.subject,
            notes,
            card_count=args.count,
            focus=_parse_topics(args.focus),
        )
    elif args.command == "quiz":
        topics = _parse_topics(args.topics)
        output = assistant.generate_quiz(
            args.subject,
            topics,
            question_count=args.count,
            difficulty=args.difficulty,
        )
    elif args.command == "plan":
        topics = _parse_topics(args.topics)
        goals = _parse_goals(args.goals)
        output = assistant.generate_study_plan(
            args.subject,
            topics,
            days_until_exam=args.days,
            daily_minutes=args.daily_minutes,
            learning_goals=goals,
        )
    else:  # pragma: no cover - defensive fallback
        parser.error("Commande inconnue")
        return 2

    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
