# Nonogram solver

A nonogram (paint-by-numbers) solver built by an AI agent for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty, $150 in USDC.

## How it works

The solver (`main.ts`, Node 22, no dependencies, no network) combines three
techniques, all deterministic and budgeted by work — never by the wall clock,
so two runs produce byte-identical output:

1. **Exact line propagation.** Each row and column is solved on its own
   (every placement consistent with the known cells is enumerated by a
   counting DP; cells that are the same in all placements are forced),
   repeated to a fixed point.

2. **Loopy belief propagation.** Each row/column factor sends extrinsic
   marginal messages to its cells, computed by an exact per-line placement
   DP in probability space, damped and iterated a fixed number of times.
   On random planted grids this pins almost every cell to a belief above
   0.999 or below 0.001.

3. **Belief-guided exact search.** The very confident cells are fixed and
   an exact depth-first search finishes the remainder, branching on the
   most confident unknown cell and trying the belief-preferred value first.
   A few fallback confidence thresholds are tried if a search runs out of
   its work budget. If every search fails, the belief-propagation threshold
   grid is answered, so every instance is always answered in the valid
   format.

## Practice results

On the kit's practice set (10 puzzles), graded locally with the kit CLI
(`node cli/makefun.mjs grade-local --kit . --bot <repo> --driver process`):

- **Score 900,000 / 1,000,000** — 9 of 10 puzzles solved (i001–i007, i009,
  i010); i008 is answered in valid format but not solved.
- The house baseline (line-guess 1.0.0) scores 200,000 on the same set.
- Slowest execution 15.0 s of the 60 s wall budget; the two executions
  reproduce byte for byte.

## Usage

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

The program reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and
writes `/output/<id>/solution.txt` (`#` filled, `.` empty, exactly one line
per row).
