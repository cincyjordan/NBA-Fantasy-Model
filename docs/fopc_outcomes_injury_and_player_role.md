# FOPC outcomes: `injury_fopc_rules.py` and `player_role_fopc.py`

This document enumerates **outputs** and **how they are derived** from the implemented predicates and rules. File paths refer to `src/features/injury_fopc_rules.py` and `src/features/player_role_fopc.py`.

---

## Part A — Injury FOPC (`injury_fopc_rules.py`)

### A.1 FOPC predicates (truth over entities)

Let `d` be an event date and `n` be injury notes (string).

| Predicate | Definition (as implemented) |
|-------------|----------------------------|
| `OffSeason(d)` | `month(d) ∈ {6,7,8,9}` |
| `InSeason(d)` | `month(d) ∈ {10,11,12,1,2,3,4,5}` |
| `NearTrainingCamp(d)` | Aug 15–Oct 15 inclusive (month/day logic: Aug from day ≥15; all of Sep; Oct through day ≤15) |
| `PreSeasonRelevant(d)` | Jun–Sep any day, **or** Oct with `day ≤ 19` (used by filters, not by `rule_probabilities` directly) |
| `Surgery(n)` | `n` lowercased contains any of `{"surgery","arthroscopic","repair"}` |
| `Severe(n)` | `n` contains a season-ending phrase **or** any `MAJOR_PROCEDURE_KEYWORDS` (ACL, Achilles, patellar tendon, torn meniscus, surgery to repair/on, arthroscopic surgery, etc.) |
| `Achilles(n)` | `"achilles" ∈ lower(n)` |
| `ACL_or_similar(n)` | any of `acl`, `patellar tendon`, `torn meniscus` in `lower(n)` |
| `NonSoftTissue(n)` | fracture/broken/shin/tibia/fibula keywords in `lower(n)` |
| `PlacedOnIL` (row filter in `load_injury_facts`) | `"placed on IL" ∈ notes` and `"activated from IL" ∉ notes` |
| `Returned(player, team, this_row)` | ∃ activation row for same `(player, team)` with `activation_date > placement_date` |

Row inputs to `rule_probabilities` include booleans: `off_season`, `in_season`, `near_training_camp`, `has_surgery`, `severe`, `returned`, plus `notes` and `date` (for month).

---

### A.2 Risk levels and the numeric outcome tuple

Each injury row maps to a **risk level** `L ∈ {0,1,2,3,4,5}` and three probabilities:

\[
\text{Output} = (P_{\text{production}}, P_{\text{minutes}}, P_{\text{extra\_miss}}, L)
\]

where \((P_{\text{production}}, P_{\text{minutes}}, P_{\text{extra\_miss}}) = \text{RISK\_LEVEL\_PROBS}[L]\) after the rule selects `L`.

| \(L\) | Meaning (docstring) | \((P_{\text{prod}}, P_{\text{mins}}, P_{\text{miss}})\) |
|------|---------------------|--------------------------------------------------------|
| 0 | No material carryover | `(0.00, 0.00, 0.00)` |
| 1 | Near-zero | `(0.05, 0.08, 0.10)` |
| 2 | Low | `(0.18, 0.22, 0.25)` |
| 3 | Moderate | `(0.42, 0.48, 0.52)` |
| 4 | High | `(0.68, 0.72, 0.75)` |
| 5 | Without uncertainty / severe | `(0.92, 0.95, 0.96)` |

**FOPC-style summary of the mapping:**

\[
(P_{\text{prod}}, P_{\text{mins}}, P_{\text{miss}}) = f_{\text{risk}}(L), \quad f_{\text{risk}}(L) = \text{RISK\_LEVEL\_PROBS}[L]
\]

---

### A.3 `rule_probabilities` — full decision procedure

Let:

- `off` ≡ `off_season`, `inc` ≡ `in_season`, `near` ≡ `near_training_camp`
- `surgery` ≡ `has_surgery`, `severe` ≡ `severe`, `ret` ≡ `returned`
- `month` = calendar month of `date` (integer 1–12)
- `ach` = `Achilles(notes)`, `acl` = `ACL_or_similar(notes)`, `nst` = `NonSoftTissue(notes)`

#### Branch 0 — Non–soft-tissue (bone / shin, etc.)

If `nst`:

1. If `inc`: **L = 1**
2. Else (off-season / early context without `inc` for that row’s calendar rules): **L = 3** if `(severe ∨ surgery)`, else **L = 2**

Then return \((f_{\text{risk}}(L), L)\). **No further branches run.**

#### Branches 1–7 — soft-tissue path (`¬nst`)

Initialize **L = 1** (default near-zero).

Evaluate **first matching** clause below (order is fixed in code):

| # | Condition | Selected \(L\) | Notes |
|---|-----------|----------------|-------|
| 1 | `off ∧ near ∧ surgery` | If `ach` → **5**. Else if `acl` → **4** if `month ∈ {9,10}` else **5**. Else → **4** | Off-season + near camp + procedure |
| 2 | `off ∧ surgery ∧ ¬near` | **3** | Off-season surgery not in “near camp” window |
| 3 | `off ∧ ¬surgery ∧ near` | **3** | Off-season, camp-adjacent, no surgery keyword |
| 4 | `inc ∧ severe ∧ ret` | If `surgery` → **4** (Achilles and non-Achilles both use 4 here). If `¬surgery` → **0** | Returned from IL; no-surgery severe → healed, no carryover |
| 5 | `inc ∧ severe ∧ ¬ret` | If `¬surgery` → **3**. If `surgery`: `ach`→**5**; `acl`→**4** if `month ∈ {10,11}` else **5**; else → **4** | Season-ending / major; still on IL path |
| 6 | `inc ∧ ¬severe ∧ ret` | **1** | In-season, not severe, returned |
| 7 | `inc ∧ ¬severe ∧ ¬ret` | **2** | In-season, not severe, not yet returned |

If **none** of rows 1–7 match, **L remains 1**.

Finally return \((f_{\text{risk}}(L), L)\).

---

### A.4 Possible outcomes of `rule_probabilities` (per row)

The tuple is always one of the six probability triples above plus \(L\). **Achievable \(L\) values:**

- **L = 0**: soft tissue, `inc ∧ severe ∧ ret ∧ ¬surgery` (branch 4).
- **L = 1**: default soft-tissue; non-soft `inc`; branch 6; or no branch matched.
- **L = 2**: non-soft, mild branch; branch 7.
- **L = 3**: non-soft moderate; branches 2, 3, 5 (severe, no surgery); branch 5 start.
- **L = 4**: many branches (non-soft severe, ACL timing, generic surgery cases, etc.).
- **L = 5**: Achilles-heavy paths; early ACL-like timing; branch 1 with `ach` or `acl` (non-Sept/Oct).

---

### A.5 Downstream aggregation (`build_injury_rule_features`)

After `filter_for_preseason_prediction` and `add_rule_probabilities_to_facts`:

1. Rows with **L = 0** are **dropped** before aggregation (“no carryover”).
2. Per **player**, the pipeline aggregates remaining events with **max** on \(P_{\text{prod}}, P_{\text{mins}}, P_{\text{miss}}, L\), **mean** on the same probabilities, counts, and sum of a flag `_offseason_surgery_near_camp = off ∧ near ∧ surgery`.

So **player-level** “outcomes” are **scalar features** (max/mean risks), not a single discrete label.

---

### A.6 Pre-season filter (`filter_for_preseason_prediction`)

For target season ending year \(Y\) (e.g. 2024 for 2023–24):

Include row if **either**:

1. **Pre-season window:** `year(date) = Y` and `PreSeasonRelevant(date)` (Jun 1–Oct 19 of year \(Y\) per implementation), or  
2. **Prior in-season severe/surgery:** `InSeason(date)` and `(severe ∨ surgery)` and date in Oct \((Y-1)\) through May \(Y\) (spanning two calendar years).

Otherwise exclude. This does not change \((P_{\cdot}, L)\) formulas; it only restricts which rows enter aggregation.

---

## Part B — Player role / movement FOPC (`player_role_fopc.py`)

### B.1 Constants (thresholds)

| Symbol | Value | Role |
|--------|-------|------|
| `ALPHA_USAGE` | 29.0 | “Alpha” usage (% points) |
| `CREATOR_USAGE` | 24.0 | “Creator” usage (% points) |
| `USAGE_CROWDING_TOP3` | 78.0 | Projected top-3 usage sum threshold for crowding |
| `TEAM_CONTEXT_STABLE_TOP3_DELTA` | 8.0 | \(\Delta\) for “stable offensive shape” |
| `HIGH_UNCERT_MIN_PRIOR_GP` | 20 | Below this, `high_uncertainty` |
| `TARGET_STINT_MIN_GAMES_FOR_TARGET_RANK` | 15 | Min prior GP on opening team to use stint USG% |
| `TARGET_STINT_MIN_MPG_FOR_TARGET_RANK` | 8.0 | Min MPG on that stint for rank usage |

Usage values in data are **percentage points** (e.g. 29.0 = 29%).

---

### B.2 Core predicates (per player–target team row)

Let:

- `prev_team` = primary team from prior season rollup (or top stint).
- `team` = target opening-day team from `opening_day_rosters_{target}.csv`.
- `same_team` ≡ `(prev_team = team)` (both normalized uppercase).
- `changed_team` ≡ `(prev_team` set and `≠ team)`.
- `new_player` ≡ `prev_team` missing (no prior row).
- `prev_rank` / `tgt_rank` = option ranks (1 = highest usage among **eligible** players on that team); **99 = unknown / ineligible** (not ranked).

**Option rank** (eligible-only ranking):

- Sort eligible players on a team by usage descending; rank 1 = highest.
- Players not in the eligible set get no rank → mapped to **99** in code.

**Role movement** (only when `¬new_player` and `prev_rank < 99` and `tgt_rank < 99`):

\[
\text{role\_up} \equiv \text{tgt\_rank} \le \text{prev\_rank} - 1
\]
\[
\text{role\_down} \equiv \text{tgt\_rank} \ge \text{prev\_rank} + 1
\]
\[
\text{role\_stable} \equiv \text{neither up nor down (includes same rank or rank change of 0 in the else branch — i.e. not ≤−1 or ≥+1)}
\]

**Special case:** if `same_team ∧ ¬new_player` and the rank branch did not set up/down (e.g. unknown ranks), code sets **`role_stable = True`** (conservative).

**Team context stability:**

Let \(T_{\text{prev}} = \texttt{top3\_usage\_sum}\) for `prev_team` from `roster_roles_teams_{prev}.csv`, and \(T_{\text{tgt}}\) = sum of the **top three** `prior_usage_for_target_rank` values among players on this target team (from opening roster).

\[
\text{team\_context\_stable} \equiv
\bigl(T_{\text{prev}} \text{ not NaN}\bigr) \land
\bigl(T_{\text{tgt}} \text{ not NaN}\bigr) \land
\bigl(\lvert T_{\text{prev}} - T_{\text{tgt}} \rvert \le 8.0\bigr)
\]

**High uncertainty:**

\[
\text{high\_uncertainty} \equiv
\text{new\_player} \lor
\text{NaN}(\text{prior\_usage}) \lor
\text{NaN}(\text{prior\_gp}) \lor
(\text{prior\_gp} < 20) \lor
(\text{tgt\_rank} \ge 99)
\]

**Target roster incomplete:**

\[
\text{target\_roster\_incomplete} \equiv (\#\text{ distinct teams on opening roster} < 30)
\]

---

### B.3 BASE rule — `_build_base_rule` (exactly one primary label)

Evaluation order: **first match wins.**

| Priority | Condition | `prod` | `mins` | `gp` | `uncert` | **label** |
|----------|-----------|--------|--------|------|----------|-----------|
| 1 | `target_roster_incomplete` | 0 | 0 | 0 | 0.80 | `roster_incomplete_neutral` |
| 2 | `new_player ∨ high_uncertainty` | −0.03 | −0.05 | 0 | 0.60 | `new_or_uncertain` |
| 3 | `same_team ∧ team_context_stable ∧ role_stable` | 0 | 0 | 0 | 0.10 | `same_team_stable` |
| 4 | `same_team ∧ role_up` | +0.05 | +0.04 | 0 | 0.20 | `same_team_role_up` |
| 5 | `same_team ∧ role_down` | −0.06 | −0.05 | 0 | 0.25 | `same_team_role_down` |
| 6 | `changed_team ∧ role_stable ∧ team_context_stable` | −0.01 | −0.01 | 0 | 0.30 | `changed_team_stable_role` |
| 7 | `changed_team ∧ role_up` | +0.04 | +0.05 | 0 | 0.35 | `changed_team_role_up` |
| 8 | `changed_team ∧ role_down` | −0.09 | −0.07 | 0 | 0.40 | `changed_team_role_down` |
| 9 | (else) | 0 | 0 | 0 | 0.45 | `fallback_neutral` |

`gp` is always **0** (role FOPC does not adjust games played at base or after overlays).

**Interpretation:** `prod` and `mins` are **fractional deltas** on priors (e.g. −0.05 = −5%).

---

### B.4 Team-level overlay predicates (computed once per target team)

For each `team`:

- `incoming` = players on target opening roster **not** on prior-season same team.
- `incumbents` = on both target and prior same team.
- `projected_top3` = sum of largest three `prior_usage_for_target_rank` among target players (known usages only).
- `incoming_alpha` = ∃ incoming player with usage ≥ `ALPHA_USAGE`.
- `incumbent_creator_count` = count of incumbents with usage ≥ `CREATOR_USAGE`.
- `usage_crowding` ≡  
  `incoming_alpha ∧ (incumbent_creator_count ≥ 1) ∧ (projected_top3 ≥ USAGE_CROWDING_TOP3)`.

Also: `target_has_no_alpha` = no target player ≥ `ALPHA_USAGE`; `target_weak_creator_core` = at most one creator-level player on full target roster.

**Per-player flags:**

- `is_incoming_player`, `is_incumbent` from sets above.
- `usage_for_target_context` = `prior_usage_for_target_rank` when present, else `prior_usage`.
- `is_incoming_alpha` ≡ incoming **and** `usage_for_target_context ≥ ALPHA_USAGE`.
- `incoming_creator` ≡ incoming **and** `usage_for_target_context ≥ CREATOR_USAGE`.
- `becomes_alpha` ≡ `changed_team ∧ incoming_creator ∧ target_has_no_alpha`.

---

### B.5 Overlays (applied after BASE; can stack)

Unless `target_roster_incomplete`, **crowding** overlay may apply:

| Condition | Δ prod | Δ mins | Label token appended |
|-----------|--------|--------|----------------------|
| `usage_crowding ∧ is_incumbent ∧ tgt_rank = 2` | −0.07 | −0.03 | `crowd_rank2` |
| `usage_crowding ∧ is_incumbent ∧ tgt_rank = 1` | −0.04 | −0.02 | `crowd_rank1` |
| `usage_crowding ∧ is_incoming_alpha` | −0.05 | −0.02 | `crowd_incoming_alpha` |
| `usage_crowding ∧ tgt_rank ≥ 3` (and none of the above matched in elif chain for that row) | −0.02 | −0.03 | `crowd_depth` |

**Promotion overlay** (if `becomes_alpha ∧ ¬target_roster_incomplete`):

- Δ prod += **+0.08**, Δ mins += **+0.05**
- `uncertainty = max(0.15, uncertainty − 0.05)`
- Append `promoted_alpha`
- If also `target_weak_creator_core`: Δ prod += **+0.03**, Δ mins += **+0.02**, append `promoted_alpha_strong`

**Final clipping:**

\[
\text{prod\_delta} \leftarrow \mathrm{clip}(\text{prod\_delta}, -0.25, 0.20),\quad
\text{mins\_delta} \leftarrow \mathrm{clip}(\text{mins\_delta}, -0.20, 0.20),\quad
\text{uncertainty} \leftarrow \mathrm{clip}(\text{uncertainty}, 0, 1)
\]

---

### B.6 Derived outputs per row

- `mv_prod_delta`, `mv_mins_delta`: BASE + overlays after clip.
- `mv_gp_delta`: always **0**.
- `mv_uncertainty`: BASE uncertainty, then possibly reduced by promotion overlay, then clipped.
- `movement_risk_level` = `_to_risk_level(mv_uncertainty)`:

| `mv_uncertainty` | `movement_risk_level` |
|------------------|------------------------|
| &lt; 0.15 | 0 |
| &lt; 0.25 | 1 |
| &lt; 0.35 | 2 |
| &lt; 0.50 | 3 |
| &lt; 0.70 | 4 |
| ≥ 0.70 | 5 |

- `mv_rule_label` = `base_label` optionally followed by `|overlay_token|...` in order overlays fired.

---

### B.7 “Every possible outcome” for `mv_rule_label`

**Base component** is exactly one of:

`roster_incomplete_neutral`, `new_or_uncertain`, `same_team_stable`, `same_team_role_up`, `same_team_role_down`, `changed_team_stable_role`, `changed_team_role_up`, `changed_team_role_down`, `fallback_neutral`.

**Optional suffix tokens** (any subset that the logic allows on a single row, typically 0–2 overlay types):

- From crowding: `crowd_rank2`, `crowd_rank1`, `crowd_incoming_alpha`, `crowd_depth` (mutually exclusive branches per row — at most **one** crowding token).
- From promotion: `promoted_alpha` and possibly `promoted_alpha_strong` (the latter only with the former).

**Example composite labels:**

- `same_team_stable`
- `changed_team_role_down|crowd_rank2`
- `changed_team_stable_role|promoted_alpha|promoted_alpha_strong`

The Cartesian product of all base labels with all valid overlay combinations is **not** equally likely; this section lists **allowed tokens** and **composition rules** as implemented.

---

### B.8 FOPC-style formula summary (player role)

Let \(\Delta_p^{\text{base}}, \Delta_m^{\text{base}}, u^{\text{base}}\) come from the BASE table (B.3). Let \(C_p, C_m\) be crowding deltas from at most one crowding branch (B.5), and \(A_p, A_m, \Delta u\) from promotion (0 if not `becomes_alpha`).

\[
\Delta_p = \mathrm{clip}\bigl(\Delta_p^{\text{base}} + C_p + A_p,\ -0.25,\ 0.20\bigr),\quad
\Delta_m = \mathrm{clip}\bigl(\Delta_m^{\text{base}} + C_m + A_m,\ -0.20,\ 0.20\bigr)
\]

\[
u = \mathrm{clip}\bigl(u^{\text{base}} + \Delta u,\ 0,\ 1\bigr), \quad
\text{where } \Delta u = 0 \text{ or, if promoted, } \max(0.15, u^{\text{base}} - 0.05) - u^{\text{base}}
\]

(\(\Delta u\) is applied as a single reassignment in code: `uncertainty = max(0.15, uncertainty - 0.05)` after promotion.)

Games played:

\[
\Delta_{\text{gp}} = 0
\]

---

## Revision note

Behavior matches the Python sources at the time this document was generated. If predicates or thresholds change, update this file alongside the code.
