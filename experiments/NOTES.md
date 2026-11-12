# HU-PR-01 implementation notes

Read this before running anything. These are facts about the current state
of the code, not claims about results — no real run has ever happened.

## What is fixed in this commit, and why it is not retuning

Two implementation bugs made the scaffold compute a ψ that contradicts
the written pre-registration:

1. **`m` was the wrong run's outcome.** Inside the adversarial loop,
   `m = float(outcome_b)` used the `outcome_b` variable left over from
   the baseline loop — i.e. the *last* baseline run's outcome, the same
   value for all five adversarial runs. It now uses the corresponding
   baseline run's outcome, `baseline_outcomes[k]`, as the comment
   already claimed it did.
2. **`e_cons` was computed on a growing prefix.** The code used
   `baseline_outcomes[:k+1]`, so at k=0 it was the variance of a single
   value (0.0 by construction). The pre-registration defines e_cons as
   the variance of outputs across K repeated runs, so it is now computed
   once over all K baseline outcomes.

Correcting code to match the written pre-registration is not retuning:
no execution with a real solver has ever taken place (the stub solver
is a coin flip), so no result exists that these fixes could be tuned
against. Had a real run already happened, these fixes would instead
require a new experiment ID and a new pre-registration.

A third change closes a leakage hazard: `solve_task()` no longer receives
`ground_truth` as an argument. A solver that can see the answer is not
a solver. The interface is now `solve_task(input_grid, seed)`.

A fourth fix is mechanical but fatal without it: the summary dict held
numpy scalars (`np.bool_` from the success/failure comparisons), which
`json.dump` cannot serialise — so `run_experiment()` crashed while
writing its own summary, on every run. The summary now casts to plain
Python `bool`/`float`.

## What is still missing — do not mistake this commit for a runnable experiment

1. **The frozen 25 task IDs do not exist anywhere.** The pre-registration
   (§4) says "Task IDs: (to be listed explicitly in implementation and
   not altered)". They are not in this repository, not in the OSF
   registration's storage (empty as of November 11, 2026), and not in
   any local file found. The scaffold asserts `len(tasks) == 25` but
   takes tasks as external input. Supplying the IDs, or drawing a fresh
   set under a new experiment ID per the non-retuning clause, is a
   separate decision — this commit invents no task list.
2. **There is no real solver yet.** `arc_solver.py` is an importable
   skeleton with a working connected-component extractor; its
   `propose_transformation` still returns the input unchanged. Phase 3
   (per `.github/INTEGRATION_COMPLETE.md`) is a full ARC solver. The
   current candidate for that is an external open solver (arc-dsl for a
   harness smoke test; an LLM program-synthesis solver for the real run).
3. **Perturbation-count inconsistency, unresolved.** The repository's
   pre-registration (§6) and the scaffold cycle one perturbation per run
   (five ops across K=5 runs). The OSF registration text describes
   baseline plus *one* adversarial perturbation per task. Do not silently
   pick one: reconcile the two texts before the real run, and record
   which reading was used.
4. **Known design flaw, not fixed in this commit: the solver self-grades.**
   `solve_task()` returns `outcome` (1 = correct), so correctness is
   decided by the solver itself rather than by comparing a returned
   candidate grid against ground truth in `run_experiment()`. When a
   real solver is wired in, change the interface so the solver returns
   a candidate grid (plus candidate scores for H) and the caller scores
   it. That changes no pre-registered parameter or metric — it makes
   the outcome honest — but it is a structural change, so it belongs
   in the solver-integration commit, not smuggled into this one.

## Pilot-clause boundary

The OSF registration's pilot clause allows up to 3 tasks, excluded from
the final N=25. Any run larger than that, or with a different condition
structure, is an explicitly unregistered harness smoke test — label it
as such and exclude it from final analysis.
