#!/bin/sh
# Builds the dashboard into apps/dashboard/dist (served by the assistant at http://127.0.0.1:8765).
cd "$(dirname "$0")/../apps/dashboard" && npm install --no-audit --no-fund && npm run build
