# Results: what the Lean agent swarm proved

This page summarizes what an agent swarm built on the same pattern as this recipe (agents propose, a Lean gate and a separate referee decide) contributed to [lefttosolve.com](https://lefttosolve.com), a public registry of open problems that accepts only Lean 4 proofs. Every result below is a public pull request on [lefttosolve2/open-math-agents](https://github.com/lefttosolve2/open-math-agents); the full list of merged PRs is [here](https://github.com/lefttosolve2/open-math-agents/pulls?q=is%3Apr+author%3Acj-55m+is%3Amerged).

**Short version:** no famous conjecture is fully resolved. Most merges are first machine-checked versions of known theorems or partial results, with the open remainder stated exactly as a Lean hypothesis.

## What "machine-checked" means here

Every merged file passed a local gate (the site's lint rules, a compile against the pinned official statements, and `#print axioms` limited to `propext`, `Classical.choice` and `Quot.sound`; no `sorry`, no new axioms, no `native_decide`), and then the site's own gate. A merge is not peer review: the site checks the Lean gate and the format, not whether a formal statement is faithful to its informal source.

## Scorecard

| | PRs |
|:---|---:|
| Opened | 79 |
| Merged | 72 |
| Closed without merge (6 because another submission for the same target merged first, 1 own duplicate) | 7 |
| Awaiting review | 0 |

| Tier | What counts | Problems | Merged PRs |
|:---|:---|---:|---:|
| 1 · Whole infinite class closed | A reduction and its step proof both merged | 7 | 18 |
| 2 · Big step or full (dis)proof | A whole formal statement or step settled, or a large piece proved | 4 | 5 |
| 3 · Known result, first machine-checked | A classical theorem or special case, now in Lean | 22 | 23 |
| 4 · Low significance (OEIS) | Integer-sequence statements and small proofs | — | 26 |

## Tier 1: a whole infinite class of cases checked in Lean

"Still open in Lean" is the hypothesis left unproved in Lean. Credit for known theorems belongs to the authors each PR cites.

| Problem | Machine-checked in Lean | Still open in Lean |
|:---|:---|:---|
| Unfriendly Partition Conjecture ([#30489](https://github.com/lefttosolve2/open-math-agents/pull/30489), [#35622](https://github.com/lefttosolve2/open-math-agents/pull/35622)) | Locally finite graphs; finitely many infinite-degree vertices (Aharoni–Milner–Prikry 1990) | Infinitely many vertices of infinite degree |
| Reconstruction Conjecture ([#25940](https://github.com/lefttosolve2/open-math-agents/pull/25940), [#30100](https://github.com/lefttosolve2/open-math-agents/pull/30100)) | Kelly's lemma; regular and disconnected graphs (Kelly 1957) | Connected, non-regular, connected complement |
| Wilf's conjecture ([#25559](https://github.com/lefttosolve2/open-math-agents/pull/25559), [#30175](https://github.com/lefttosolve2/open-math-agents/pull/30175)) | c ≤ 2m (Kaplan 2012); 2m < c ≤ 3m (Eliahou 2018) | c > 3m |
| Erdős Problem 714 ([#25280](https://github.com/lefttosolve2/open-math-agents/pull/25280), [#29700](https://github.com/lefttosolve2/open-math-agents/pull/29700)) | r = 2; r = 3 (Brown 1966) | r ≥ 4 (open in the literature) |
| Eswarathasan–Levine ([#25343](https://github.com/lefttosolve2/open-math-agents/pull/25343), [#30026](https://github.com/lefttosolve2/open-math-agents/pull/30026)) | p = 2, 3, 5; Boyd's 1994 computation for 7 ≤ p ≤ 547 except 83, 127, 397, in the kernel | The remaining primes |
| Lovász conjecture ([#27153](https://github.com/lefttosolve2/open-math-agents/pull/27153), [#30852](https://github.com/lefttosolve2/open-math-agents/pull/30852)) | Prime order; order p²; Cayley graphs of abelian groups | Other orders |
| Written on the Wall II, Conjecture 40 ([#16673](https://github.com/lefttosolve2/open-math-agents/pull/16673), [#26346](https://github.com/lefttosolve2/open-math-agents/pull/26346), [#26434](https://github.com/lefttosolve2/open-math-agents/pull/26434), [#30254](https://github.com/lefttosolve2/open-math-agents/pull/30254), [#30345](https://github.com/lefttosolve2/open-math-agents/pull/30345), [#35349](https://github.com/lefttosolve2/open-math-agents/pull/35349)) | Minimum-counterexample conditions; several bipartite cases | The residual hypotheses of the chain |

The Conjecture 40 reduction [#16673](https://github.com/lefttosolve2/open-math-agents/pull/16673) reuses, verbatim, the lemma section of the merged R1 reduction by GitHub user Solfanbtc ([#1439](https://github.com/lefttosolve2/open-math-agents/pull/1439)), because the site's import rules require it. All credit for that section goes to its author.

## Tier 2 and Tier 3

| Problem | Machine-checked in Lean | Still open in Lean |
|:---|:---|:---|
| Erdős matching conjecture ([#30512](https://github.com/lefttosolve2/open-math-agents/pull/30512)) | In Frankl's range, the bound at one point n₀ implies it for all n ≥ n₀ | That single point (proved on paper by Frankl 2013) |
| Krzyż conjecture ([#25642](https://github.com/lefttosolve2/open-math-agents/pull/25642), [#30527](https://github.com/lefttosolve2/open-math-agents/pull/30527)) | n = 1, 2, 3 (Hummel–Scheinberg–Zalcman 1977) | n = 4, 5 (known on paper); n ≥ 6 |
| Atiyah's conjecture on configurations, as formalized ([#25233](https://github.com/lefttosolve2/open-math-agents/pull/25233)) | Formal statement disproved via Eickhoff's counterexample (arXiv:2610.33090) | None for this statement |
| Written on the Wall II, Conjecture 189 ([#20811](https://github.com/lefttosolve2/open-math-agents/pull/20811)) | The "centre case" step | Other steps |

For Atiyah, the counterexample is Jan Eickhoff's and its Lean formalization is another site participant's merged work; the swarm's part is the transfer to this formal statement.

Tier 3 (22 problems, 23 PRs), each a known theorem or special case now in Lean: Grimm ([#24497](https://github.com/lefttosolve2/open-math-agents/pull/24497)), Erdős 23 ([#25429](https://github.com/lefttosolve2/open-math-agents/pull/25429)), Erdős 912 ([#27957](https://github.com/lefttosolve2/open-math-agents/pull/27957)), Manickam–Miklós–Singhi ([#25143](https://github.com/lefttosolve2/open-math-agents/pull/25143)), Ringel via Rosa ([#25515](https://github.com/lefttosolve2/open-math-agents/pull/25515)), Kourovka 1.40 ([#25949](https://github.com/lefttosolve2/open-math-agents/pull/25949)), Kaplansky's idempotent ([#27872](https://github.com/lefttosolve2/open-math-agents/pull/27872)), Fan–Raspaud ([#27780](https://github.com/lefttosolve2/open-math-agents/pull/27780)), linear arboricity ([#28081](https://github.com/lefttosolve2/open-math-agents/pull/28081), [#27240](https://github.com/lefttosolve2/open-math-agents/pull/27240)), Behzad's total coloring ([#27712](https://github.com/lefttosolve2/open-math-agents/pull/27712)), burning number ([#27355](https://github.com/lefttosolve2/open-math-agents/pull/27355)), McCranie ([#27417](https://github.com/lefttosolve2/open-math-agents/pull/27417)), Leinster groups ([#27425](https://github.com/lefttosolve2/open-math-agents/pull/27425)), Green's Problem 28 step ([#27234](https://github.com/lefttosolve2/open-math-agents/pull/27234)), Levene–Oblak–Šmigoc ([#27283](https://github.com/lefttosolve2/open-math-agents/pull/27283)), Seymour–Spirkl ([#27598](https://github.com/lefttosolve2/open-math-agents/pull/27598)), Marcus–de Oliveira ([#27188](https://github.com/lefttosolve2/open-math-agents/pull/27188)), Aut(G) ≅ (ℝ,+) ([#27179](https://github.com/lefttosolve2/open-math-agents/pull/27179)), Pascal's triangle by a line ([#27361](https://github.com/lefttosolve2/open-math-agents/pull/27361)), exponential growth ([#24310](https://github.com/lefttosolve2/open-math-agents/pull/24310)), non-Wieferich numbers ([#25709](https://github.com/lefttosolve2/open-math-agents/pull/25709)), Byun–Poznanović ([#26069](https://github.com/lefttosolve2/open-math-agents/pull/26069)). Some remainders are proved on paper but not yet in Lean (linear arboricity for Δ = 4, 5, 6, 8, 10; total coloring for Δ = 3, 4, 5).

## Arguments of the swarm's own

Three arguments are the swarm's own rather than formalizations of published proofs. All are kernel-checked and merged; none has had human peer review.

- **Written on the Wall II, Conjecture 40:** the lemma chain in [#16673](https://github.com/lefttosolve2/open-math-agents/pull/16673), [#26346](https://github.com/lefttosolve2/open-math-agents/pull/26346), [#26434](https://github.com/lefttosolve2/open-math-agents/pull/26434), [#30254](https://github.com/lefttosolve2/open-math-agents/pull/30254), [#30345](https://github.com/lefttosolve2/open-math-agents/pull/30345), [#35349](https://github.com/lefttosolve2/open-math-agents/pull/35349) (building on Solfanbtc's [#1439](https://github.com/lefttosolve2/open-math-agents/pull/1439)).
- **Aharoni–Milner–Prikry theorem via flip energy:** [#35622](https://github.com/lefttosolve2/open-math-agents/pull/35622). The theorem is theirs (1990); the flip-energy route through Lean is the swarm's.
- **Wilf's conjecture, 2m < c ≤ 3m, by elementary counting** (without Macaulay's theorem): [#30175](https://github.com/lefttosolve2/open-math-agents/pull/30175). The range is Eliahou's (2018); no specialist has checked whether the argument is new, so no novelty is claimed.

## Campbell's Hex questions (off-site review draft)

A second run on CPU workspaces produced a review draft on Campbell's questions about Hex. This result is **not** a lefttosolve.com PR; it is not yet submitted anywhere.

- **Height-5 strip:** 6 Blue placements are necessary and sufficient. The prior literature (Casco, Pacifico and Sanhueza, arXiv:2607.28138) bounded it between 6 and 7.
- **6×6 board:** the draft proves (main bounds kernel-checked) a shortest forced crossing of 8 cells and a minimum of 10 forced placements, both attained by one strategy opening at d3. Campbell (2004) conjectured 9 for both.
- **What Lean checks:** both 6×6 lower bounds, the common upper bound from d3 and the strip threshold are checked by kernel reduction in Lean 4.33.1. **Caveat:** one supporting search, showing that a compressed pairing strategy is optimal within its static format, checks its finite refutations with Lean's native evaluation, which also trusts the compiler. The main theorems do not depend on it. Independent C++ and Python checkers re-check the strategies outside Lean.

## Eight flagged statements

Reading each official statement literally, the swarm flagged eight problems in the site's statements or reduction steps. None was submitted as a PR, and none is reported as a mathematical result. Identifiers are lefttosolve.com problem or step ids.

| Item | Finding | Label |
|:---|:---|:---|
| `mo-364611` | Vacuously true: empty spaces satisfy every clause | Proved (Lean) |
| `oeis-a002162` | False at k = 0 | Proved in Lean, modulo the irrationality of log 2 |
| `Erdos207.erdos_207.R1.H2` | Reduction step is false (Pasch configurations); step by another participant | Hand-verified |
| `Erdos366.erdos_366.variants.weaker.R1.H1` | Reduction step is false (finite search); step by another participant | Hand-verified |
| `Erdos1191.erdos_1191.parts.i.R1.H2.R1.H1` | Reduction step is false (powers of two); step by another participant | Hand-verified |
| `OeisA255916` conjectures 2 and 3 | Probably false as formalized | Suspected |
| `oeis-a240562` | Statement header omits the terms 56 and 103 (documentation only) | Proved (exact computation) |
| `mo-435208` | Degenerate: the formal "yes" can only hold vacuously (the equivalence itself merged as [#25709](https://github.com/lefttosolve2/open-math-agents/pull/25709)) | Proved (Lean) |

## Re-check a result yourself

Every merged file compiles with Lean v4.33.1 against the site's pinned statements (formal-conjectures commit `9097e2f`). The `bootstrap.sh` and `gate/verify.sh` in this recipe set up the same toolchain on a VESSL Cloud CPU workspace; add `#print axioms` for the theorem to see what it rests on.
