# P6 — OT definition reconciliation (Task 20E)

Two different quantities were both called "OT" in earlier reports:

1. **OT game (canonical)**: a finished game whose last tick ≥ 3600
   (regulation is ticks [0,3600) at 20 Hz = 180 s). This is the definition
   used for OT/regulation WR splits everywhere in Task 20/20D/20E reports.
   - Indexed r3 live: 27/30 games OT (90.0%), OT-WR 44.4%, n=27.
   - Stage C live: 38/40 OT (95.0%).
   - Sim (Stage A/B/20D): 97–100% of games per arm.

2. **OT-phase play divergence (replay regression 19.6)**: games whose
   *replayed play sequence* changes when the pre-19.3 phase rule
   (frame.overtime only) is restored vs the tick-derived rule.
   - 13/30 indexed games play-divergent (43%); 14/31 including the
     interrupted `.partial` canary game.
   - This measures how often the *fix changes decisions*, not how often
     games reach OT. A game can reach OT (definition 1) yet replay
     identically (the phase string changes but the argmax does not), and
     divergence cascades after the first differing decision.

Canonical going forward: **OT game = last_tick ≥ 3600**. Report the
play-divergence metric only when discussing the 19.3 fix's effect size,
and always label it "play-divergent games", never "OT games".
