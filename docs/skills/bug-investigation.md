# Skill : Investigation de bug

## Objectif
Identifier la cause racine d'un bug de manière factuelle (fichier:ligne exact + preuve reproductible) et appliquer un correctif minimal couvert par un test de non-régression.

## Déclencheurs
- Anomalie de calcul, crash à l'import/export, bug d'état Streamlit/JS ou défaut visuel du Gantt.

## Procédure
1. **Reproduire** le symptôme avec un script minimal (en mode headless `Agg` pour tout bug Matplotlib).
2. **Localiser la cause racine** avec références exactes `fichier:ligne` dans :
   - `core/` (règle métier, parsing, validation, dates)
   - `render/` ou `api/service.py` (coordonnées, transforms, `clip_on`, `bbox_inches="tight"`, `plt.close`)
   - `web/app.js` (race condition `AbortController`, état formulaire, rendu Plotly)
   - `app.py` (ordre d'exécution des widgets Streamlit et clés `st.session_state`)
3. **Vérifier les angles morts fréquents** :
   - Encodage/séparateur CSV (`;`, `cp1252`, BOM `utf-8-sig`, fichier 1 colonne).
   - Dates `NaT`/`None` ou hors de `[x_min, x_max]`.
   - Clés de widgets Streamlit non versionnées après changement de fichier importé.
   - Collisions de labels (titres au-dessus des barres, dates de jalons, inputs vs axe supérieur).
4. **Corriger de façon chirurgicale** sans refonte hors périmètre.
5. **Ajouter un test de non-régression** qui échoue avant correctif et passe après.
6. **Valider** avec `docs/skills/non-regression.md` (et une inspection visuelle PNG pour tout bug graphique).

## Critères d'acceptation
- Cause racine prouvée et documentée.
- Correctif minimal, aucun effet de bord.
- Test de non-régression passant en environnement headless.
