# Skill : Ajout de fonctionnalité

## Objectif
Intégrer une nouvelle fonctionnalité de manière modulaire, testable et rétrocompatible sans dupliquer de logique métier entre backend et frontend.

## Déclencheurs
- Demande d'évolution produit (ex. CPM, Baseline vs Réel, WBS, export ICS/JSON).

## Procédure
1. **Vérifier l'existant** : contrôler dans `core/`, `render/`, `api/` et `app.py` que la fonctionnalité n'existe pas déjà.
2. **Concevoir dans la couche pure** :
   - Calculs de dates/calendrier → `core/dates.py`
   - Schéma, normalisation, validation → `core/validation.py`
   - Lecture/écriture de fichiers → `core/io.py`
   - Règles de planification, KPIs, filtres → `core/planning.py`
   - Rendu/export Matplotlib → `render/gantt.py`
3. **Exposer dans l'API** :
   - Implémenter la logique dans `api/service.py` (sans dépendance FastAPI).
   - Mettre à jour les modèles Pydantic (compatibles v1 `.dict()` et v2 `.model_dump()`) et routes dans `api/main.py`.
4. **Brancher le frontend (`web/`)** :
   - Aucun calcul métier côté JS : consommer la réponse `/api/compute`.
   - Construire le DOM via `textContent`/`createElement` (zéro `innerHTML` non échappé).
   - Respecter l'accessibilité clavier et les thèmes clair/sombre (`:root` / `[data-theme="dark"]`).
5. **Couvrir par des tests** dans `tests/test_core.py` et `tests/test_api.py` (cas nominal, cas limite, cas d'erreur).
6. **Exécuter le skill `non-regression.md`**.

## Critères d'acceptation
- Logique pure testable indépendamment de FastAPI et Streamlit.
- Contrat API aligné entre `api/main.py`, `api/service.py` et `web/app.js`.
- Tests unitaires ajoutés et verts.
