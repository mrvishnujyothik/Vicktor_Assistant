#!/bin/sh
# Saves your Anthropic API key to .env (git-ignored, owner-only). Input is hidden; the key is never echoed or logged.
cd "$(dirname "$0")/.." || exit 1
printf "Paste your Anthropic API key (hidden), then press Enter: "
stty -echo; read -r KEY; stty echo; printf "\n"
[ -z "$KEY" ] && { echo "No key entered; nothing changed."; exit 1; }
case "$KEY" in sk-ant-*) ;; *) echo "Note: that does not look like an Anthropic key (expected to start with sk-ant-). Saving anyway." ;; esac
umask 077
grep -v '^ANTHROPIC_API_KEY=' .env 2>/dev/null > .env.tmp
printf 'ANTHROPIC_API_KEY=%s\n' "$KEY" >> .env.tmp && mv .env.tmp .env
echo "Saved to .env (git-ignored)."
