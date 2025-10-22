# Student Revision Coach

Cette application CLI aide les étudiants à préparer leurs examens en s'appuyant sur un modèle de langage open-source disponible gratuitement sur [Hugging Face](https://huggingface.co/). Elle peut générer :

- des résumés de notes de cours,
- des jeux de flashcards,
- des quiz auto-corrigés,
- des plans de révision personnalisés.

Le modèle utilisé par défaut est [`google/flan-t5-base`](https://huggingface.co/google/flan-t5-base), un modèle `T5` open-source pouvant être téléchargé et exécuté localement sans frais de licence.

## Installation

1. Créez et activez un environnement virtuel Python 3.9+.
2. Installez les dépendances :

   ```bash
   pip install -r requirements.txt
   ```

   > **Astuce :** Suivez les instructions officielles de [PyTorch](https://pytorch.org/get-started/locally/) pour installer une version optimisée pour votre plateforme avant d'exécuter la commande précédente.

## Utilisation

Le point d'entrée principal est le module `student_revision_coach`. Après téléchargement du modèle lors de la première exécution, l'application fonctionne entièrement en local.

### Résumer des notes

```bash
python -m student_revision_coach summary \
  --subject "Biologie" \
  --notes-file notes_biologie.txt \
  --bullet-points 6
```

### Générer des flashcards

```bash
python -m student_revision_coach flashcards \
  --subject "Histoire" \
  --notes "Dates clés de la Révolution française : 1789, 1792, 1799" \
  --count 5 \
  --focus "Révolution française,Constitution"
```

### Préparer un quiz

```bash
python -m student_revision_coach quiz \
  --subject "Mathématiques" \
  --topics "Probabilités,Statistiques" \
  --count 6 \
  --difficulty hard
```

### Construire un plan de révision

```bash
python -m student_revision_coach plan \
  --subject "Physique" \
  --topics "Optique,Mécanique" \
  --days 14 \
  --daily-minutes 90 \
  --goals "Comprendre la diffraction;Maîtriser les équations de mouvement"
```

## Tests

Les tests unitaires vérifient la construction des invites envoyées au modèle.

```bash
pytest
```

## Personnalisation

- Changez de modèle avec `--model` pour utiliser n'importe quel modèle `text2text-generation` compatible Hugging Face.
- Ajustez `--temperature`, `--top-p` ou `--max-new-tokens` pour contrôler la créativité des réponses.

## Limites

- Les modèles T5 génèrent du texte séquentiel ; pour un meilleur respect de formats stricts (JSON, CSV), privilégiez des modèles plus spécialisés.
- Les réponses dépendent fortement de la qualité des notes fournies.
