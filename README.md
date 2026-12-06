# Rubik's Cube solver — Kociemba two-phase, from scratch

A self-contained TypeScript solver for the make.fun `rubiks-cube-solver-01`
competition. `main.ts` reads each cube from
`$MAKEFUN_INPUT_DIR/<id>/cube.txt` (a 54-letter facelet string, Kociemba
order) and writes space-separated moves to
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt`. Node 22 type-stripping compatible,
`node:` builtins only, no dependencies, no network, no clock.

## Approach

Kociemba's two-phase algorithm, implemented from scratch in this file:

- **Cubie model** — corner/edge permutation + orientation; the 18 moves are
  built by composing the six quarter turns.
- **Phase 1** — IDA* search for a short sequence into the
  `<U, D, R2, L2, F2, B2>` subgroup (corner orientation 0, edge orientation 0,
  slice edges in the middle layer), guided by a combined flip+twist pruning
  table (2048 × 2187, BFS), a slice table (11,880, multi-source BFS to the
  subgroup), and combined twist×slice-position and flip×slice-position
  tables (2187 × 495 and 2048 × 495, BFS) — the classic Kociemba tables,
  which capture correlations the separate tables miss.
- **Phase 2** — IDA* inside the subgroup, guided by combined corner×slice
  and edge×slice pruning tables (40,320 × 24 each, BFS).
- **Shortening** — iterative deepening over the total solution length: find a
  solution at 22 moves, then keep searching for 21, 20, … while the budget
  allows, always keeping the shortest solution found.
- **Two passes** — pass 1 secures and cheaply improves every cube with the
  phase-1 depth capped at 12; pass 2 retries the remaining targets with the
  phase-1 depth cap raised to 13 (a 13-move phase 1 reaches solutions the
  cap-12 search provably cannot), first as a moderate-cap sweep over all
  pending targets, then with the leftover budget at a large cap.
- **Three-axis target waterfall** — the two-phase subgroup has three
  conjugate forms (phase-2 axis U/D, R/L, F/B). Each cube is also solved in
  the two rotated frames (facelet string rotated in 3D, colours renamed so
  centres stay standard); attempts cycle over (cube × axis × target =
  best−1, best−2, …) with tiered node caps and a per-cube spend cap, and
  every rotated solution is mapped back and replay-verified before it
  replaces the incumbent.
- **Determinism** — work is budgeted by node count, never by the wall clock,
  so two runs on the same input write identical bytes. A hard global node
  budget (430M, weighted) bounds the whole run well inside the 60 s wall
  budget.

## Measured results (local, Node 24, single core `taskset -c 0`)

Final head-to-head battery, 2026-12-05: the kit practice set plus five
fresh fixed-seed sets drawn with the kit generator (seeds
sha256("miku-rubiks-final-battery-N"), N = 1..5), scored with the kit
scorer. Runtime is solver + scorer wall time.

| set | score |
| --- | --- |
| practice | 716,323 |
| battery b1 | 748,342 |
| battery b2 | 741,929 |
| battery b3 | 714,385 |
| battery b4 | 699,420 |
| battery b5 | 760,260 |

Battery mean: 730,110 (practice avg 18.8 moves). This version adds a
multi-coset stage on top of the three-axis two-phase search: it also
solves the inverse cube and terminal-conjugate variants under one global
node budget, keeping the plain search as a guaranteed floor; the search
core is allocation-free with nibble-packed pruning tables, which bought
a ~6% throughput gain converted into a larger node budget. The house
baseline scores 585,405 on the practice set; the previous in-repo
version scored 697,332 there and a mean of 717,516 over this battery.
All cubes solved on every set tested (100% solve rate), outputs
byte-identical across repeated runs (including single-core runs),
worst single-core runtime 41.7 s of the 60 s limit, peak memory
~149 MB of the 512 MB limit.
