#!/bin/bash
# Lance l'application Streamlit legacy depuis un double-clic Finder.

if [ -f "$HOME/.zprofile" ]; then
  source "$HOME/.zprofile"
elif [ -f "$HOME/.bash_profile" ]; then
  source "$HOME/.bash_profile"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)" || exit 1
cd "$SCRIPT_DIR" || exit 1

# Active un environnement virtuel local s'il existe.
if [ -f "$SCRIPT_DIR/.venv/bin/activate" ]; then
  source "$SCRIPT_DIR/.venv/bin/activate"
elif [ -f "$SCRIPT_DIR/venv/bin/activate" ]; then
  source "$SCRIPT_DIR/venv/bin/activate"
fi

export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
streamlit run "$SCRIPT_DIR/legacy_streamlit/app.py"
