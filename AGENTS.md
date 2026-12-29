# AGENTS.md — ProjectTimeline

Guide opérationnel léger pour collaborer sur **ProjectTimeline** (planification Gantt).

## 1. Architecture réelle
```text
ProjectTimeline/
├── core/                  # Logique métier pure partagée (0 import streamlit/fastapi)
│   ├── dates.py           # Calendrier ouvré, durées, formatters sûrs
│   ├── validation.py      # Normalisation schémas, signature fichier, éditeurs
│   ├── io.py              # Import CSV/XLSX (;/,/\t, UTF-8-SIG/CP1252, %), export XLSX
│   └── planning.py        # Filtres (jalons liés), KPIs pondérés, couleurs stables
├── render/
│   └── gantt.py           # Helpers Matplotlib, export_figure_bytes (PNG/SVG/PDF)
├── tests/
│   ├── test_core.py       # Tests unitaires core/ et render/ (unittest/pytest)
│   └── test_api.py        # Tests api/service.py + TestClient conditionnel
├── docs/skills/           # Procédures réutilisables (non-régression, feature, bug)
├── example_tasks.csv      # Jeu d'exemple partagé (tâches + jalons liés M1/M2)
├── legacy_streamlit/      # Interface Streamlit legacy préservée
│   ├── app.py             # Application Streamlit (1 865 lignes + sys.path racine)
│   ├── requirements.txt   # Dépendances cœur & Streamlit
│   └── RUN_app_MAC.command
└── web_app/               # Nouvelle version Web (FastAPI + Plotly.js)
    ├── api/               # service.py (pur) + main.py (FastAPI + StaticFiles)
    ├── web/               # index.html, styles.css, app.js (0 calcul métier JS)
    ├── requirements-api.txt
    └── RUN_app_v2_MAC.command
```

## 2. Commandes exactes
```bash
# Installation (cœur / Streamlit)
pip install -r legacy_streamlit/requirements.txt

# Installation (API FastAPI + Web Plotly.js)
pip install -r web_app/requirements-api.txt

# Lancement v2 (FastAPI + Plotly.js sur http://127.0.0.1:8000)
./web_app/RUN_app_v2_MAC.command
# ou : PYTHONPATH=. uvicorn api.main:app --app-dir web_app --reload

# Lancement legacy (Streamlit)
./legacy_streamlit/RUN_app_MAC.command
# ou : streamlit run legacy_streamlit/app.py

# Vérifications et tests
python3 -m py_compile legacy_streamlit/app.py core/*.py render/*.py web_app/api/*.py tests/*.py
python3 -m unittest -v
node --check web_app/web/app.js
bash -n legacy_streamlit/RUN_app_MAC.command web_app/RUN_app_v2_MAC.command
```

## 3. Règles métier & garde-fous figés
- **Jours ouvrés** : calcul exclusivement via `numpy.busdaycalendar` (week-ends, jours fériés, congés).
- **Activités de 1 jour ≠ jalons** : séparation stricte sur `milestone == 1` (jamais `start == end`).
- **Jalons liés** : `group` et `depends_on` conservés sur les jalons ; les flèches `tâches ↔ jalons` sont tracées, les jalons héritent de la couleur de leur groupe et restent visibles sous filtre.
- **CSV français & Excel `%`** : auto-détection du séparateur sur la première ligne non vide (`;`, `,`, `\t`), fallback `utf-8-sig` → `utf-8` → `cp1252`, conversion des colonnes Excel `%` en `0–100` (clampées avec warnings à l'import v2) et désambiguïsation des IDs dupliqués.
- **Ligne « Aujourd'hui »** : tracée uniquement si `x_min <= today <= x_max`, avec `clip_on=True`.
- **Exports 1 clic** : XLSX multi-feuilles, CSV UTF-8-SIG, PNG (150/200/300 DPI), SVG et PDF vectoriels (tiges lollipops + table de décodage jalons sous le Gantt).
- **Mémoire Matplotlib** : toujours fermer la figure dans `try ... finally: plt.close(fig)`.
- **Sécurité frontend** : aucun calcul métier dupliqué en JS ; aucun `innerHTML`, `outerHTML`, `document.write` ou `eval` avec des données utilisateur.
- **Isolation** : zéro import `streamlit` dans `core/` et `render/` ; zéro import `fastapi`/`streamlit` dans `web_app/api/service.py`.

## 4. Rôles agentiques (3 profils)
| Rôle | Mission & périmètre | Critères d'acceptation |
|---|---|---|
| **Backend & Calcul** | `core/`, `render/`, `web_app/api/`, `tests/` | Fonctions pures isolées, contrat API respecté, `py_compile` + `unittest` OK |
| **Frontend & UX** | `web_app/web/` | Accessibilité clavier, thèmes clair/sombre, 0 calcul métier JS, 0 sink DOM dangereux, `node --check` OK |
| **V&V / Qualité** | Lecture seule transversale | Contre-vérification indépendante, preuve par test/scan, statuts normalisés sans faux positif |

## 5. Workflow & statuts normalisés
1. **Audit / cadrage** : lire le code réel, citer `fichier:ligne`, vérifier l'existant avant de proposer.
2. **Modification ciblée** : un fichier/périmètre clair par rôle, zéro refonte non demandée.
3. **Vérification** : exécuter `py_compile`, `unittest`, `node --check`, `bash -n`.
4. **Statuts obligatoires** :
   - `implémenté et vérifié` — code en place et prouvé par test/exécution.
   - `partiellement vérifié` — syntaxe/lecture OK, mais test d'exécution incomplet (ex. dépendance absente).
   - `non vérifié` — livré sans exécution dans l'environnement cible.
   - `non implémenté` — proposé/planifié mais pas encore codé.
   - `bloqué` — empêché par une contrainte externe documentée.

## 6. Faits vérifiés vs Décisions vs Propositions futures
- **Faits vérifiés** :
  - `core/`, `render/`, `web_app/api/service.py`, `tests/test_core.py`, `tests/test_api.py` (`TestApiService`), `web_app/web/` : `implémenté et vérifié` (30 tests OK, 1 skippé).
  - `web_app/api/main.py` (`TestFastApiEndpoints`) : `partiellement vérifié` (`fastapi`/`httpx` non installés dans le sandbox).
  - Rendu navigateur live (`uvicorn` + CDN Plotly.js) : `non vérifié`.
- **Décisions validées** :
  - Option B : vue interactive **Plotly.js** via **FastAPI** (`web_app/`) + exports HD **Matplotlib** (`PNG/SVG/PDF`).
  - `legacy_streamlit/app.py` reste intact comme interface legacy fonctionnelle.
- **Propositions futures** (`non implémenté`) :
  - Chemin critique (CPM) & marges, validation DAG (cycles), Baseline vs Réel.
  - WBS / groupes pliables & barres récapitulatives, dépendances FS/SS/FF/SF + lag/lead.
  - Sauvegarde/chargement JSON complet, Undo/Redo, export ICS, import/export MS Project XML.
