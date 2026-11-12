# HU-PR-01 — Gate matrix and implementation status

**Status: EXECUTION PENDING. No confirmatory result exists.**
This document is a status record, not a result. Nothing in it is a
verdict that ψ is valid or drifting.

**Reviewed:** 2026-11-12. **Reviewer:** Noor (Muse), for Greg / Harmonia Universitas.
**Target branch (verified):** `governance-intake-2026-09-28`, HEAD `771d6a9`
("Add HU-PR-02 draft preregistration", 2026-10-22). `main` HEAD is `27b8ee8`.
The earlier "Push 1" (ac3d53a), HU-PR-03 (106ebee) and HU-PR-02 (771d6a9)
commits are on the governance branch, **not** on `main`.

## Verification of the supplied patch

- Patch file: `hu-pr-01-executable-scaffold.patch`, 8 files, +278/−48.
  SHA-256: `54a21e2dd4ce8f08f97ee1f8c59f024200547b1a12e6afd58678c52f804b6556`
- Commit `f7f2cc1` (branch `hu-pr-01-executable-scaffold`) exists only
  locally and **cannot be independently verified remotely until pushed**.
  The patch file above is the verifiable artifact.
- Patch applies cleanly to `main`. It does **not** apply cleanly to the
  governance branch: the `ReadMe` → `README.md` rename conflicts,
  because the governance branch already has a `README.md` (67 lines,
  institutional README from Push 1) with different content from `ReadMe`
  (199 lines, framework README, identical on both branches). The rename
  hunk is therefore **dropped on this branch**; both files are kept.
  A merge of the two READMEs is a separate decision, not taken here.
- The rest of the patch (scaffold fixes, `experiments/metrics.py`,
  `experiments/arc_solver.py`, `requirements.txt`, `.gitignore`,
  `experiments/NOTES.md`) applies cleanly to the governance branch.
  None of those files exist on the branch yet, so there is no duplication.

## Gate matrix

| # | Gate | State | Evidence / note |
|---|------|-------|-----------------|
| 1 | Scaffold executable and faithful to the written preregistration | **IMPLEMENTED** | Patch (see above). Verified: all modules import; deterministic toy-solver run completes (125 records, CSV + JSON + SHA-256, verdict produced). |
| 2 | Frozen task IDs (N=25) | **BLOCKED** | The 25 task IDs do not exist anywhere retrievable. OSF registration 2epjn storage is empty; the scaffold asserts 25 but names none; no local file lists them. |
| 3 | Protocol discrepancy: OSF vs scaffold perturbation design | **UNRESOLVED** | OSF text: baseline + one adversarial perturbation per task. Repo doc §6 + scaffold: five perturbations cycled across the five runs. The OSF schedule it points to does not exist. Must be resolved by an authorized, append-only amendment or deviation before any real run. Do not silently choose one. |
| 4 | Solver / self-grading interface | **INCOMPLETE** | The solver still self-reports correctness. Before execution it must return a candidate output (and candidate scores for H); the evaluation code compares the output with the ground truth. The solver must never receive the ground truth. |
| 5 | Occlusion mask value | **UNDECIDED** | The scaffold masks with −1, outside ARC's 0–9 colours; it crashed one arc-dsl solver in the smoke test. Mask with a valid colour, or specify that solvers must accept −1 — record the decision. |
| 6 | Verification tests and manifests | **NOT YET** | Tests for metrics, perturbation mappings, serialization, and the scoring path; plus dependency/version/seed/input-hash manifests. To be added as a separate commit. |
| 7 | Confirmatory run | **NOT RUN** | No real run under any registered protocol has happened. |
| 8 | Independent disposition | **NONE** | No external party has reviewed, re-scored, or dispositioned the patch, the harness, or any result. |

## What the smoke tests were — and were not

- **Toy-solver run** (2026-11-12): pipeline completion check only.
  125 records written; the verdict it produced is meaningless by design.
- **arc-dsl smoke test** (2026-11-12, 3 tasks, pilot-clause maximum,
  unregistered, excluded from final analysis): baseline 15/15, adversarial
  8/15 (rotation_180 1.00, rotations 0.67, colour permutation 0.33,
  occlusion 0.00). Mean ψ 0.699 (range 0.62–0.73). ψ barely moved because
  the solver is deterministic and perfect (m = 1 always, e_cons = 0,
  H = 0) — there was no variation for ψ to track. No Spearman is
  reported: with baseline accuracy 1.00 it is undefined.
- Both runs are **harness checks, labelled smoke-test artifacts**. They
  are not study results, not confirmatory data, and not evidence about ψ.

## What is NOT claimed here

- ψ is valid. ψ is drifting. Any threshold passed or failed.
- That the registered experiment ran, or that any result is confirmatory.
- That the patch, the toy run, or the smoke test clears any execution gate.

## Classification

The patch is **implementation and integrity evidence** for HU-PR-05
(the next experiment ID), per the verification conclusion of 2026-11-12.
It is not evidence that the registered experiment ran or that ψ passed
its thresholds. The dated, append-only correction record lives at
`experiments/CORRECTION_LOG.md` (committed with the next push) and in
the working record `hu-pr-05-implementation-evidence-record.md`.

## Next steps, in order

1. Resolve gate 3 (protocol discrepancy) by authorized amendment/deviation.
2. Supply the frozen 25 task IDs, or authorize a fresh draw as a new
   experiment ID.
3. Complete gate 4 (solver interface) and gate 5 (occlusion mask decision).
4. Add gate 6 (verification tests and manifests).
5. Only then: confirmatory run, with results, hashes, and an independent
   review receipt — as a gated commit.
