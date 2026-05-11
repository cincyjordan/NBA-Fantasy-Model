# FOPC documentation (recovered / replacement)

**What happened:** `docs/fopc.md` was removed when untracked files were deleted (`git clean`). This path did **not** appear in Cursor’s **Local History** on this machine, so the **exact** prior `fopc.md` body could not be restored byte-for-byte.

**What was restored instead:**

| Artifact | Source |
|----------|--------|
| `src/features/age_fopc_rules.py` | Cursor Local History (`User/History/7ac4c621/RQ1k.py`) |
| `src/features/player_role_fopc.py` | Cursor Local History (`User/History/-75589252/3eD2.py`, latest snapshot) |
| `docs/fopc_outcomes_injury_and_player_role.md` | Recovered from a saved Cursor agent transcript (full file write) |

Use **`docs/fopc_outcomes_injury_and_player_role.md`** for a structured, outcome-level description of **injury** and **player role** FOPC (predicates, branches, labels, and how outputs are derived).

For **age** FOPC, the rules live in `src/features/age_fopc_rules.py` (age-band predicates, deltas, risk level).

For **injury** implementation details and the live rule tree, see `src/features/injury_fopc_rules.py`.

---

If you still have the old `fopc.md` elsewhere (email, another PC, cloud sync, Windows **File History** / **Previous Versions** on `Documents\nba_fantasy_model\docs`), copy it back over this file and delete this stub header if you prefer.
