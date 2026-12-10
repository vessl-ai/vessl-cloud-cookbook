# Attempt protocol

<!-- Adapted from the Apache-2.0 lean-open-problems tools; see NOTICE. -->

Goal: a Lean 4 proof, accepted by `verify.sh`, of the target statement — proved exactly as written,
with the statement source untouched. The Lean kernel is the only judge.

## Layout (per task `<task>`, per worker `<worker>`)

    $SWARM_HOME/attempts/<task>/<worker>/Solution.lean   candidate final proof
    $SWARM_HOME/attempts/<task>/<worker>/NOTES.md        what you tried, where it broke, what next
    $SWARM_HOME/attempts/<task>/PASSED.lean              written by the controller after a PASS

Your working directory is already `attempts/<task>/<worker>/`.

## Rules
1. Never edit the target statement or anything under `$LEAN_PROJECT`.
2. `Solution.lean` is a single self-contained file:

       import Mathlib            -- or: import <problem module>
       namespace FrontierAttempt
       ... helper lemmas ...
       theorem solution : <the target statement, same type> := ...
       end FrontierAttempt

   No `sorry`, `axiom`, `native_decide`, macros or metaprogramming (see the banned list in
   `verify.sh`). `decide` / `simp` / `omega` / `norm_num` are fine.
3. Iterate with `lean_check.sh <file>` (sorry allowed). The only thing that counts as success is
   `verify.sh <challenge> <decl> Solution.lean` printing `VERDICT: PASS`. Paste the verdict line
   verbatim in your report. Never report a proof you did not run through it.
4. Before stopping, write `NOTES.md`: what you tried, exactly where it broke (the Lean goal or the
   mathematical obstruction), and what you would try next. Dead ends are as valuable as lemmas.
5. If the statement is provable only through a formalization artefact (junk value, vacuous
   quantifier), say so explicitly — that is a bug report, not a solution.

## Two challenge modes
- **Standalone challenge file**: `verify.sh path/to/Challenge.lean decl Solution.lean`. The solution
  does `import Mathlib` and restates any definitions with identical bodies inside
  `namespace FrontierAttempt`. A restated definition with a different body fails the type check.
- **Repo module**: `verify.sh 'Some.Module' Ns.decl Solution.lean`; the solution imports that module.

Search aids: `rg` over `$LEAN_PROJECT/.lake/packages/mathlib`, and `exact?` / `apply?` / `simp?` inside Lean.
