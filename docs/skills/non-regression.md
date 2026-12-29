# Skill : Non-régression

## Objectif
Garantir qu'une modification dans `core/`, `render/`, `api/`, `web/` ou `app.py` ne casse aucune règle métier, aucun contrat API ni aucun rendu existant.

## Déclencheurs
- Avant de clôturer toute modification de code.
- Après une refactorisation ou une correction de bug.

## Procédure
1. Vérifier l'isolation des couches :
   ```bash
   grep -rn "streamlit" core/ render/ api/service.py || echo "OK"
   grep -rn "innerHTML\|outerHTML\|document\.write\|eval(" web/app.js || echo "OK"
   ```
2. Compiler tous les fichiers Python :
   ```bash
   python3 -m py_compile app.py core/*.py render/*.py api/*.py tests/*.py
   ```
3. Exécuter la suite de tests automatisés :
   ```bash
   python3 -m unittest -v
   ```
4. Vérifier la syntaxe JavaScript :
   ```bash
   node --check web/app.js
   ```
5. Contrôler les invariants métier sensibles :
   - Tâches de 1 jour (`start == end`) avec `milestone=0` restent des activités.
   - Jalons liés (`M1` ↔ `T2,T3,T4` dans `example_tasks.csv`) conservent `group`/`depends_on` et leurs flèches.
   - CSV français (`;`, `utf-8-sig`, `cp1252`) et CSV 1 colonne (`date`) sont lus proprement.
   - Ligne « Aujourd'hui » hors plage ne dilate pas `xlim` ni l'export PNG/SVG/PDF.
   - `plt.close(fig)` est dans un bloc `try ... finally`.

## Critères d'acceptation
- Exit code `0` sur `py_compile`, `unittest` et `node --check`.
- Aucune régression silencieuse sur `example_tasks.csv` ni `demo_dataframe()`.
- Tout test skippé (ex. `TestFastApiEndpoints`) est signalé avec le statut `partiellement vérifié`.
