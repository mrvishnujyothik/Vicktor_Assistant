#!/bin/sh
# Starts the local Hindsight memory server for Vicktor and Doom (127.0.0.1 only; Ollama does the fact extraction, nothing leaves the Mac).
# Needs: .venv-memory (pip install hindsight-all==1.3.3) and Ollama running with the qwen3.5:2b model.
cd "$(dirname "$0")/.." || exit 1
export HINDSIGHT_API_LLM_PROVIDER=ollama HINDSIGHT_API_LLM_MODEL="${HINDSIGHT_MODEL:-qwen3.5:2b}"
exec .venv-memory/bin/hindsight-api --host 127.0.0.1 --port 8888
