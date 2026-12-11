# Harmonia ontology — decision log (append-only)

Entries are appended, never edited in place. A correction is a new
dated entry naming what it supersedes.

## Entry 1 — 2026-11-12: adoption of the ontology stack (v0.1.0 DRAFT)

**Decided by:** Greg ("Proceed as recommended", 2026-11-12), on the
basis of the research note
`research_notes/harmonia-ontology-open-source-resources-2026-11-12.md`.

**Adopted:**

1. **Workflow: ODK-style.** Edit file (`harmonia-edit.ttl`) only;
   release (`harmonia.owl`) generated; validation script + CI on any
   change under `ontology/`; versioned releases.
2. **Upper ontology: BFO 2020 (ISO 21838-2).** Rationale: the
   ISO-standardised upper ontology for scientific domains, OBO-compatible,
   with the Common Core Ontologies as the available mid-level layer.
   Verified against the BFO-2020 core OWL file (76 classes) before any
   term was placed under it.
3. **Imports: PROV-O, ECO, IAO.** PROV-O for provenance (the
   constitution's "provenance precedes authority"); ECO for evidence
   types (the constitution's "evidence precedes adoption"); IAO for
   information artifacts (preregistrations, claims, records as
   information content entities). Parent IRIs verified against the
   imported files: BFO core OWL, IAO release OWL (via OBO purl),
   ECO root classes ECO:0000000 / ECO:0000217, PROV-O namespace.
4. **Single upper ontology.** DOLCE and gist were considered and not
   adopted; Harmonia runs one upper ontology. (gist has a BFO-aligned
   version, 2025, which keeps the door open without running two.)

**Deferred, with reasons:**

- **OBI** deferred to the Harmonia-BOC wet-lab arm. Importing 2,500+
  biomedical terms for the silicon programme would be dead weight.
- **HU-PR-04 vocabulary** (oscillator, coupling, MAX-CUT instance)
  deferred until PR-04's solver parameters are frozen.
- **purl.obolibrary.org IRI** deferred. The ontology IRI is the raw
  GitHub URL of the release file until a purl is registered.

**Terms defined in v0.1.0:** Experiment, Preregistration, Run, Claim,
PsiMeasurement, GateStateRecord (+ 8 gate-state individuals),
GuardianRole (+ Generator/Adversary/Judge roles),
IndependentEvaluatorRole, AuditorRole; properties hasPreregistration,
hasRun, hasPsiMeasurement, hasGateState, hasEvidence, hasGuardianRole;
data property hasNumericValue.

**Status:** DRAFT. No term here is canonical until a later entry
records its promotion.
