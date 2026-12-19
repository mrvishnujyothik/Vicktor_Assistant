# Hard boundaries (Section 19) - what is built, what is proven, what is not

The program cannot loosen these limits. Only you can, by hand, outside the program.

## Turn the policy on (you do this once, by hand; nothing in this project can do it for you)
```bash
mkdir -p ~/.doom-policy && cp docs/policy.example.yaml ~/.doom-policy/policy.yaml
shasum -a 256 ~/.doom-policy/policy.yaml | cut -d' ' -f1 > ~/.doom-policy/policy.sha256
chmod 444 ~/.doom-policy/policy.yaml ~/.doom-policy/policy.sha256 && chmod 555 ~/.doom-policy
```
Until that exists, Vicktor and Doom run normally but self-improvement is **off** (fail closed). If the file is edited later its
hash no longer matches and self-improvement switches off again until you re-pin it.

## What the code enforces
| Rule | Where |
|---|---|
| Unknown host is blocked; billing and payment sites and paths (billing, subscription, checkout, payment, invoice, plan) are blocked for everyone | `backend/policy/gateway.py` (floor compiled in `policy.py`) |
| One gateway: no other module may use an HTTP client, socket, browser launcher, curl or wget | `tests/test_boundaries.py` scans the tree |
| Gmail send/modify scopes, classic or over-reaching GitHub tokens, any social-media credential: integration refused | `credential_audit.py`, run at boot and hourly |
| Card numbers (Luhn), UPI ids, bank details, live payment keys in `.env`, `config/`, or the environment: self-improvement off | `credential_audit.py` |
| Cookies for payment domains in the assistant's own browser profile are deleted | `scrub_browser_profile` |
| Writes on Gmail, GitHub, social need a one-time, 5-minute token for that exact preview | `approvals.py`, `gateway.external_write` |
| The improvement engine may not touch the policy, gateway, audit log or these tests | `NEVER` in `self_improver.py` |

## Not proven here
- **Separate `doom` OS user** that cannot write the policy: not created (needs your admin password). Today the program runs as you,
  so the read-only mode and hash pin stop accidents and software edits, not a deliberate `chmod` by the same account.
- The macOS keychain is not scanned.
- Gmail/GitHub token probes are implemented and unit-tested with fake responses; no real token exists to try them on.
