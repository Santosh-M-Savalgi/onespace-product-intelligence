#!/usr/bin/env bash
# Launch the Product Intelligence web app.
cd "$(dirname "$0")" || exit 1
exec python -m streamlit run app/Home.py "$@"
