# ProjectTimeline

Application de génération et de pilotage de diagrammes de Gantt (calendrier ouvré, jours fériés, congés, jalons liés, dépendances, annotations et exports HD).

## Architecture modulaire
- **`core/`** : logique métier pure partagée sans dépendance UI (`dates.py`, `validation.py`, `io.py`, `planning.py`).
- **`render/gantt.py`** : helpers Matplotlib et export multi-format (`PNG`, `SVG`, `PDF`).
- **`web_app/`** : nouvelle application **FastAPI + Plotly.js** (`api/`, `web/`, `requirements-api.txt`, `RUN_app_v2_MAC.command`).
- **`legacy_streamlit/`** : interface **Streamlit** legacy (`app.py`, `requirements.txt`, `RUN_app_MAC.command`).
- **`tests/`** : tests de non-régression `unittest` / `pytest` (`test_core.py`, `test_api.py`).

Voir **[AGENTS.md](AGENTS.md)** pour les règles métier figées, les rôles et le workflow de validation, et [`docs/skills/`](docs/skills/) pour les procédures opérationnelles.

## Installation & Lancement

### Nouvelle interface : FastAPI + Plotly.js (recommandé)
```bash
pip install -r legacy_streamlit/requirements.txt -r web_app/requirements-api.txt
./web_app/RUN_app_v2_MAC.command
# ou manuellement :
PYTHONPATH=. uvicorn api.main:app --app-dir web_app --host 127.0.0.1 --port 8000 --reload
```
Ouvrir ensuite `http://127.0.0.1:8000`.

### Interface legacy : Streamlit
```bash
pip install -r legacy_streamlit/requirements.txt
./legacy_streamlit/RUN_app_MAC.command
# ou manuellement :
streamlit run legacy_streamlit/app.py
```

## Tests & vérifications
```bash
python3 -m py_compile legacy_streamlit/app.py core/*.py render/*.py web_app/api/*.py tests/*.py
python3 -m unittest -v
node --check web_app/web/app.js
bash -n legacy_streamlit/RUN_app_MAC.command web_app/RUN_app_v2_MAC.command
```

## Formats de données & fonctionnalités clés

### Marqueurs & couleurs de jalons
`example_tasks.csv` inclut une colonne optionnelle `marker` correspondant aux [symboles Matplotlib](https://matplotlib.org/stable/api/markers_api.html) :
- `v` — triangle bas (défaut)
- `o` — cercle
- `s` — carré
- `^` — triangle haut

Les jalons conservent `group` et `depends_on` : les liens `tâches ↔ jalons` sont tracés et préservés sous filtre de groupe. En v2 (`web_app/`), les jalons héritent de la couleur de leur groupe, sont ancrés par des tiges verticales (« lollipops ») et sont décodés dans une table compacte sous le Gantt.

### Exports 1 clic
- **Excel** (`donnees.xlsx`) multi-feuilles (`planning`, `inputs`, `leave_zones`, `jours_feries`, `group_colors`).
- **CSV** (`planning.csv`, UTF-8-SIG).
- **PNG** (150/200/300 DPI), **SVG** et **PDF** vectoriels via Matplotlib.

### Imports CSV & Excel multi-feuilles
- **CSV** : auto-détection du séparateur (`,`, `;`, `\t`) et encodage (`utf-8-sig`, `utf-8`, `cp1252`).
- **Excel (`donnees.xlsx`)** : conversion automatique de la colonne `progress` si formatée en `%` (`0%`) ; les valeurs hors `[0, 100]` et les IDs dupliqués sont signalés par des avertissements à l'import v2.
