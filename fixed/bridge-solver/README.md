# Fixed — Bridge Problems 2–7 & Isolated Solver Container

Benchmarked in the isolated `solver` sub-container (`Dockerfile.solver`, `network_mode: "none"`, `read_only: true`, zero `.env`, zero `agy` quota) using `scripts/experiment_approaches.py`.

Run anytime with:

```powershell
docker compose --profile solver build solver
docker compose --profile solver run --rm solver
```

## Approach Comparisons (Linux `python 3.11.18`)

### Problem 2 — False HTTP `200` on CLI failure
| Approach | False successes | False failures | Error detail kept | Avg overhead | Decision |
|---|---:|---:|---:|---:|---|
| `A1_legacy_rc_and_empty` | 5 | 0 | 0/5 | 5.1 µs | Rejected — speaks errors aloud |
| `A2_rc_only` | 3 | 0 | 2/5 | 4.4 µs | Rejected — misses `rc=0` error statuses & non-JSON |
| **`A3_rc_plus_allowlist_strict`** | **0** | **0** | **5/5** | **4.4 µs** | **Selected** |

### Problem 4 — Orphan child pipes on timeout / cancel (350 ms timeout)
| Approach | Timeout return | Grandchild survived timeout | Benign helper killed on `rc=0` | Decision |
|---|---:|---|---|---|
| `B1_direct_kill_only` | 1355.1 ms | `true` | `false` | Rejected — leaks pipe-holding helpers |
| **`B2_pgid_on_error_only`** | **357.0 ms** | **`false`** | **`false`** | **Selected** |
| `B3_always_kill_pgid` | 355.8 ms | `false` | `true` | Rejected — kills healthy helpers on normal exit |

### Problem 5 — `default_conversation_id` race & `/reset` resurrection
| Approach | 2nd caller latency | 2nd status | `/reset` resurrected | Race overwrite | Explicit ID blocked | Decision |
|---|---:|---:|---|---|---|---|
| `C1_no_epoch_no_lock` | 50.5 ms | 200 | `true` | `true` | `false` | Rejected — state corruption |
| `C2_epoch_plus_lock_wait` | 301.0 ms | 200 | `false` | `false` | `false` | Rejected — stalls caller 15–120s on real `agy` |
| **`C3_epoch_plus_409_fast_fail`** | **5.2 ms** | **409** | **`false`** | **`false`** | **`false`** | **Selected** |

## Synced Verification

- **Problem 3:** NUL prompt → `400 invalid_prompt`, 140 KB UTF-8 prompt → `413 prompt_too_long`.
- **Problem 6:** Client errors (`400`/`409`/`413`/`429`/`501`) keep `/ready` at `200` and `consecutive_failures=0`; 3 upstream failures flip `/health` `degraded=true` (still `200`) and `/ready` to `503`; next `200` restores `/ready` to `200`.
- **Problem 7:** Deeply nested JSON (`RecursionError`) → `400 invalid_json`; `Transfer-Encoding: chunked` → `501 unsupported_encoding`; invalid env vars fail fast with `ValueError` (exit code `2`); `/metrics` stays intentionally unauthenticated on `127.0.0.1` / `voice-net` (documented).
- Host verification: `pytest -q`: **172 passed** · `ruff check .`: clean · `mypy src`: clean (46 files).

Raw container output: `experiment_results.json`.
