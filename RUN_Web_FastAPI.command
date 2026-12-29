#!/bin/bash
# Lance la nouvelle application ProjectTimeline v2 (FastAPI + Plotly.js)
# depuis un double-clic dans le Finder.

if [ -f "$HOME/.zprofile" ]; then
  source "$HOME/.zprofile"
elif [ -f "$HOME/.bash_profile" ]; then
  source "$HOME/.bash_profile"
fi

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)" || exit 1
APP_DIR="$ROOT_DIR/web_app"
cd "$APP_DIR" || exit 1

# Active un environnement virtuel local s'il existe.
if [ -f "$ROOT_DIR/.venv/bin/activate" ]; then
  source "$ROOT_DIR/.venv/bin/activate"
elif [ -f "$ROOT_DIR/venv/bin/activate" ]; then
  source "$ROOT_DIR/venv/bin/activate"
fi

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="$(command -v python3 || command -v python)"
if [ -z "$PYTHON_BIN" ]; then
  echo "Erreur : Python 3 introuvable."
  read -r -p "Appuyez sur Entrée pour fermer..."
  exit 1
fi

# Vérifie les dépendances API et installe si absentes.
if ! "$PYTHON_BIN" -c "import fastapi, uvicorn, multipart" >/dev/null 2>&1; then
  echo "Les dépendances API ne sont pas encore installées (web_app/requirements-api.txt)."
  echo "Installation en cours..."
  if ! "$PYTHON_BIN" -m pip install -r "$APP_DIR/requirements-api.txt"; then
    echo "Erreur lors de l'installation des dépendances."
    read -r -p "Appuyez sur Entrée pour fermer..."
    exit 1
  fi
fi

URL="http://127.0.0.1:8000"
echo "Démarrage de ProjectTimeline v2 sur $URL"
echo "Fermez cette fenêtre (ou faites Ctrl+C) pour arrêter le serveur."

(sleep 2 && open "$URL") &

"$PYTHON_BIN" -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
STATUS=$?
if [ $STATUS -ne 0 ]; then
  echo "Le serveur s'est arrêté avec le code $STATUS."
  read -r -p "Appuyez sur Entrée pour fermer..."
fi
exit $STATUS
