# Conversion Hook Audit — Post-Closure (Read-Only)

Generated 2026-12-26 · **read-only**: code/config search only; **no implementation, no protected edits, no live games, no promotion, `gate.json` untouched**.

## Verdict

**EXISTS / ABSENT: ABSENT.** There is **no existing approved inference hook** in the bridge or live play path that prioritizes lethal conversion when an enemy princess tower is `< 1000` HP.

**Conversion-guardrail status: BLOCKED** under standing constraints (no protected edits, no new unapproved hook implementation, no third training without a new hypothesis + explicit owner approval). A tower-HP-conditional conversion guard would require new code in the protected bridge/debug-server path (or an approved new subclass) plus owner approval for any live trial.

## Exact existing flags / hooks searched

| Flag / hook | Exact location | Trigger | Uses enemy princess `<1000` HP? |
|---|---|---|---|
| `--fl-gate-bias` / `gate_bias` (`FIRSTLIGHT_GATE_BIAS`) | `hog26/firstlight_bridge.py:1200`, `hog26/play_live.py:277,447,759` | constant ACT-gate logit bias all game | **No** |
| `--fl-ot-gate-bias` / `ot_gate_bias` + `active_gate_bias()` | `hog26/firstlight_bridge.py:1221,1359-1380`, `hog26/play_live.py:294,447,759` | `tick >= 3600` or explicit frame `overtime` flag only (closest existing OT hook, **time-gated not HP-gated**); `null` in all live climb `run_config.json` | **No** |
| `--fl-sample` / `sample` (`FIRSTLIGHT_SAMPLE`) | `hog26/firstlight_bridge.py:1215-1216,1257`, `hog26/play_live.py:447` | stochastic decode | **No** |
| `--anti-leak-ticks` / `AntiLeakGuard` | `hog26/firstlight_bridge.py:1042,1085,1251,3280` (live default 40) | gate WAIT with no hand change for N ticks → forced ACT | **No** |
| `--bridge-defense-ticks` / `BridgeDefenseGuard` | `hog26/firstlight_bridge.py:1135,1175,1251,3267` (live 0) | fresh enemy troop in bridge zone | **No** |
| `--counter-efficiency` / `_apply_counter_efficiency()` | `hog26/firstlight_bridge.py:3393`, `hog26/counter_efficiency.py` (OFF; shimmed off in `hog26/diag_eval_compat.py:43-48`) | suppress redundant ≥3-elixir defensive stack near same card | **No** |
| `--fl-commit-sync` / `SyncedFirstLightBridge` | `hog26/play_live.py:287-308`, `hog26/synced_firstlight_bridge.py:199-210` (ON) | commit executed action to `fl_debug_server`; refusal/rollback reconciliation | **No** |
| `--fl-hero-coding` (`off`/`shadow`/`on`), `--hero-abilities`, `--ability-*` | `hog26/firstlight_bridge.py:1232-1238`, `hog26/play_live.py:715-748` | hero/evo observation coding; ADB ability taps | **No** |
| `forced_actions` / `commit_action` | `hog26/fl_debug_server.py:123,380`, `hog26/firstlight_bridge.py:3254-3287` | server's model argmax legal candidate + tile under forced ACT gate; replayed by timing overrides only, never substitutes a policy | **No** |

### Where `tower_hp` appears (all non-decision uses)

`hog26/firstlight_bridge.py`:
- `:773` `decision_context()` — diagnostic/training context serialization only.
- `:1459-1465`, `:1980-2017`, `:2626-2637` — frame/observation building, L16→L11 tower HP rescale, `king_active` derivation, tower entity features, `tower_ids`.
- `:677` — state-change hash for `_replay_pending`.

`hog26/fl_tournament.py:57` — frame conversion. No threshold branch on enemy princess HP `<1000` anywhere in `firstlight_bridge.py`, `play_live.py`, `synced_firstlight_bridge.py`, `fl_debug_server.py`, `live_run_manifest.py`, or `counter_efficiency.py`.

### Approved live configuration check

All climb `artifacts/matches/task20E_climb_b*/run_config.json` share: `fl_gate_bias 0.5`, `fl_ot_gate_bias null`, `fl_sample false`, `anti_leak_ticks 40`, `bridge_defense_ticks 0`, `counter_efficiency false`, `fl_commit_sync true`, `fl_hero_coding off`, `bridge_class SyncedFirstLightBridge`. No tower-HP-conditional conversion flag exists or is enabled.

## Standing constraints / disposition

- `artifacts/Everlight_blue_league_r3/PHASE2A_IMPLEMENTATION_REPORT.md:266` ("Proposed protected patches (for approval — none applied)") and `PHASE1_DEEP_INVESTIGATION.md:625` ("Requires editing protected bridge (approval-gated)") document that bridge/server changes are approval-gated.
- Task-22 closure standing rule: no third training without a genuinely new hypothesis + owner approval; r3 remains live default.
- Therefore: **no code was written or modified**; a lethal-conversion guardrail is **BLOCKED** pending an owner-approved design and implementation outside this read-only audit.
