# HU-PR-05 — Implementation and integrity evidence record

**Purpose:** dated, append-only record of the code corrections made to the
HU-PR-01 scaffold, and of the protocol decision still to be made about
the condition structure. Entries are appended, never edited in place.
Corrections to an entry are added as a new dated entry that names what
it supersedes.

**Classification (verification conclusion, November 12, 2026):** the patch
described below is **implementation and integrity evidence**. It is **not**
evidence that the registered experiment ran, and **not** evidence that ψ
passed its thresholds. HU-PR-01 remains **execution pending**. The patch
is classified under HU-PR-05 (the next experiment ID in the series),
because the corrected implementation and the reconciled protocol will
require a new preregistration under the non-retuning clause — see Entry 2.

---

## Entry 1 — 2026-11-12: patch f7f2cc1 (branch hu-pr-01-executable-scaffold)

**What was supplied:** patch file
`~/workspace/research_notes/hu-pr-01-next-commit/hu-pr-01-executable-scaffold.patch`
(8 files, 278 insertions, 48 deletions), commit message "HU-PR-01: make
the ARC scaffold executable and faithful to the pre-registration".

**Corrections contained in the patch (code → written pre-registration):**

1. `m` used the last baseline run's outcome for all five adversarial runs
   (scaffold line: `m = float(outcome_b)` inside the adversarial loop).
   Fixed to the corresponding baseline run's outcome,
   `baseline_outcomes[k]`.
2. `e_cons` was computed on a growing prefix (`baseline_outcomes[:k+1]`,
   0.0 by construction at k=0). Fixed to the variance across all K
   baseline outcomes, as the pre-registration defines it.
3. `run_experiment()` crashed writing its own summary: the summary dict
   held numpy scalars (`np.bool_`), which `json.dump` cannot serialise.
   Fixed by casting to plain Python `bool`/`float`.
4. `solve_task()` no longer receives `ground_truth` (leakage hazard).
   Interface is now `solve_task(input_grid, seed)`.
5. `experiments/metrics.py` added — the module `ARC SOLVER` imported
   and which did not exist (`ModuleNotFoundError`), so nothing
   ARC-related could be imported.
6. `ARC SOLVER` (root, extensionless, unimportable) moved to
   `experiments/arc_solver.py`, importable, with a real 4-connected
   component extractor. `propose_transformation` remains a documented stub.
7. `ReadMe` → `README.md` (so GitHub renders it); `requirements.txt`
   and `.gitignore` added.

**Verification performed on the patch:**

- All modules import (`arc_solver`, `metrics`, scaffold,
  `coherence_monitor`).
- End-to-end run with a deterministic toy solver: 125 records, CSV +
  JSON + SHA-256 written, verdict produced.
- Unregistered smoke test, November 12, 2026, 3 tasks (pilot-clause
  maximum), arc-dsl solvers: baseline 15/15, adversarial 8/15.
  Report: `~/workspace/research_notes/hu-pr-01-smoke-test/SMOKE_TEST_REPORT.md`.
  The smoke test also exposed two further defects, recorded in Entry 3.

**What the patch does NOT establish:**

- No real-run results exist. No registered experiment has run.
- No ψ threshold has been passed or failed. No correlation is claimed.
- No independent disposition exists (no external party has reviewed,
  re-scored, or dispositioned the patch or any result).

**Principal blockers remaining (execution gates, all still closed):**

1. The frozen 25 task IDs do not exist anywhere retrievable (OSF
   storage empty; GitHub scaffold asserts 25 but names none; no local file).
2. The OSF-versus-scaffold perturbation discrepancy is unresolved (Entry 2).
3. The solver / self-grading interface is incomplete (Entry 3).
4. No real-run results and no independent disposition evidence exist.

---

## Entry 2 — 2026-11-12: protocol discrepancy — OSF vs scaffold (UNRESOLVED)

**Reading A — OSF registration text (2epjn):** baseline plus *one*
adversarial perturbation per task (two conditions). The registration
says the perturbation schedule "is recorded in the project's Research
Materials on OSF", but that storage is empty — so Reading A as written
does not say *which* perturbation each task gets, or whether it varies
across the K=5 runs.

**Reading B — repository pre-registration (§6) and scaffold code:** each
of the K=5 runs uses a different perturbation, cycling the five ops
(rotation 90°/180°/270°, colour permutation, partial occlusion) across
runs. The code and the repo document agree with each other; they
disagree with the OSF text.

**Why this must be reconciled before execution:** the two readings
produce different datasets (one perturbation per task vs all five per
task), different adversarial means, and therefore different ψ values
and different correlations. Running under one reading while registered
under the other would make the result uninterpretable against the
registration.

**Recommendation recorded here (decision still the user's):** adopt
Reading B — it is the more informative design, it is what the code
implements, and Reading A is underspecified (no schedule exists to
follow). Adopting B requires the OSF registration to be amended, or —
under the non-retuning clause — a new preregistration under HU-PR-05
carrying the corrected implementation and the Reading B condition
structure. **Decision: PENDING.**

## Entry 3 — 2026-11-12: further defects exposed by the smoke test

1. The scaffold's `solve_task()` takes no task ID, so a per-task solver
   cannot be plugged into `run_experiment()` as written. The smoke test
   used a mirror loop instead. Fixing the interface is follow-up work.
2. The occlusion mask uses -1, outside ARC's 0–9 colour range; it
   crashed one arc-dsl solver outright. The mask value (a valid colour
   vs -1 as "masked") needs a recorded decision before any real run.
3. The solver self-grading interface is still open: `solve_task()`
   returns its own outcome instead of a candidate grid the caller
   scores. When a real solver is wired in, the solver must return a
   candidate grid (plus candidate scores for H) and the caller must
   score it. Status: OPEN.

---

## How to use this record

- Append a new dated entry for: the perturbation-structure decision
  (Entry 2), the task-ID supply or fresh-draw decision, the solver
  interface fix, the occlusion-mask decision, any real run, and any
  independent disposition.
- When the reconciled protocol is preregistered, record the new
  registration ID and DOI here, and link the registration to this file.
- This file is to be committed to the HarmoniaUniversitas repository
  as `experiments/CORRECTION_LOG.md` at the next push (pending the
  GitHub token), so the record lives with the code it describes.

## Entry 4 — 2026-11-12: target-branch verification and commit sequence

**Branch verified:** `governance-intake-2026-09-28`, HEAD `771d6a9`
("Add HU-PR-02 draft preregistration", 2026-10-22). Full history:
771d6a9, 106ebee ("Add HU-PR-03 draft preregistration", 2026-10-22),
ac3d53a ("Push 1 — Institutional Root", 2026-10-17), 995e80b, d79482d,
then the main history from 27b8ee8. The Push 1 / HU-PR-03 / HU-PR-02
commits are on this branch, **not** on `main` (`main` HEAD 27b8ee8).
The branch holds `CONSTITUTION.md`, `CHARTER.md`, `preregistrations/
HU-PR-02.md` (Draft 0.2) and `HU-PR-03.md` (Draft 0.1) — both stale
vs local v0.3 / v0.2.

**Patch verification:** patch SHA-256
`54a21e2dd4ce8f08f97ee1f8c59f024200547b1a12e6afd58678c52f804b6556`.
Applies cleanly to `main`. Does **not** apply cleanly to the
governance branch: the `ReadMe` → `README.md` rename conflicts —
the branch already has a distinct 67-line `README.md` (Push 1) while
`ReadMe` (199 lines) is identical on both branches. The rename hunk
is dropped on this branch; both files are kept. The rest of the patch
applies cleanly; none of its new files existed on the branch.

**Commit `f7f2cc1`:** exists only locally (main-based) and cannot be
independently verified remotely until pushed. The patch file above is
the verifiable artifact. On the governance branch the patch is
re-committed as `0beda58` (see below); `f7f2cc1` is superseded as the
main-based original.

**Commit sequence adopted (2026-11-12), local commits prepared,
UNPUSHED — awaiting the GitHub token:**

1. `41e7f66` — HU-PR-01 gate matrix and implementation status
   (`experiments/HU_PR_01_GATE_MATRIX.md`). Execution pending; no
   confirmatory result; toy/smoke runs labelled as harness checks.
2. `0beda58` — the patch, governance-adapted (README rename dropped).
   Implementation and integrity evidence for HU-PR-05.
3. This record, committed as `experiments/CORRECTION_LOG.md`.

**Still gated, in order:** protocol-discrepancy resolution by
authorized append-only amendment/deviation; frozen task IDs;
solver-interface completion (solver returns a candidate output,
evaluation code scores it, solver never receives ground truth);
occlusion-mask decision; verification tests and manifests. Only then:
confirmatory run with results, hashes, and an independent review
receipt.
