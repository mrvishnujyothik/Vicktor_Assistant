# What was taken from OpenJarvis

OpenJarvis (Apache-2.0, ~200,000 lines, built around Ollama and its own agent framework) was studied, not merged. Adding it
would have replaced Vicktor's structure, so only three small ideas were rewritten in Vicktor's own style. No OpenJarvis code
is included; the pattern families and the credential token shapes are credited here.

| Idea | OpenJarvis source | Vicktor version |
|---|---|---|
| Prompt-injection guard | `security/injection_scanner.py` | `backend/security/injection_guard.py`: "ignore all previous instructions" and similar, blocked only when the voice is not clearly yours |
| Credential stripping | `security/credential_stripper.py` | `strip_credentials()` in `backend/memory/store.py`: key-shaped strings are removed before text reaches Claude; Slack, GitHub gho_ and Bearer shapes added to the secret check |
| Persistent scheduler | `scheduler/` | `backend/automation/reminders.py`: "remind me in 20 minutes to stretch", "remind me at 5:30 pm to…", "what are my reminders", "clear my reminders"; survives restarts; spoken if he is mid-conversation, otherwise a quiet note and a macOS notification |

Looked at and left for later: memory extraction (`memory/extractor.py`), conversation compression (`sessions/compression.py`),
rate limiter, skills, evals. Tests: `tests/test_openjarvis_ideas.py`.
