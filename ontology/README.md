# Harmonia Universitas ontology

**Version:** 0.1.0 DRAFT. **Status:** draft, not registered, not adopted
as canonical anywhere. Terms defined here are proposals until the
decision log records their adoption.

## What this is

The domain ontology for the Harmonia Universitas programme: experiments,
preregistrations, runs, claims, psi measurements, gate states, and the
Guardian Triad. It sits under **BFO 2020** (ISO 21838-2) and imports
**PROV-O** (provenance), **ECO** (evidence types), and **IAO**
(information artifacts). OBI is deliberately **not** imported here — it
belongs to the Harmonia-BOC wet-lab arm, when that work starts.

It exists to satisfy the constitution's ontology requirements:

- "The ontology defines" — this file fixes what the programme's terms mean.
- "Meaning changes under governance" — changes go through the decision
  log below, with lineage and impact noted.
- "Provenance precedes authority" — PROV-O is imported, not reinvented.
- "Evidence precedes adoption" — ECO evidence types are the vocabulary
  for what supports a claim.
- "Uncertainty travels with the claim" — a `harmonia:Claim` carries its
  evidence type, assertion method, and uncertainty by definition.

## Layout

| File | What it is |
|---|---|
| `harmonia-edit.ttl` | **The only file edited by hand.** Turtle, the source of truth. |
| `harmonia.owl` | Release artifact, generated from the edit file. Never edit directly. |
| `DECISION_LOG.md` | Append-only record of adoption decisions. |
| `validate.py` | Checks the edit file parses and meets the house rules. |
| `Makefile` | `make validate`, `make release`. |
| `.github/workflows/ontology-ci.yml` | CI: runs validation on any change under `ontology/`. |

## Workflow (ODK-style, simplified)

1. Edit **only** `harmonia-edit.ttl`.
2. Every class and property gets an `rdfs:label` and an
   `IAO:0000115` definition, in Aristotelian form where possible
   ("an X is a Y that ..."). No term without a definition.
3. Parent classes come from BFO, IAO, ECO, or PROV-O — verified
   against the imported files, not from memory. New Harmonia terms
   subclass existing ones; never redefine an imported term.
4. Run `make validate` before committing. It checks: the file parses;
   every Harmonia class/property has a label and a definition; every
   parent IRI is local or in an imported namespace; the subclass graph
   has no cycles; the gate-state individuals exist.
5. Release: `make release` regenerates `harmonia.owl` (RDF/XML) from
   the edit file (via ROBOT when installed, else via the bundled
   conversion). Bump `owl:versionInfo` and append a decision-log entry.
6. Any adoption decision — a new upper ontology, a new import, a term
   promoted from draft to canonical — goes in `DECISION_LOG.md` as a
   new dated entry. Entries are appended, never edited in place.

## Adding a term

1. Find the right parent in BFO / IAO / ECO / PROV-O first. If none
   fits, say so in the decision log — do not force a fit.
2. Add the class with label, definition, and a source comment naming
   where the definition comes from (a preregistration, the README, a
   gate-matrix entry — never "intuition").
3. Add the decision-log entry.
4. Validate, then commit.

## What is deliberately not here (v0.1.0)

- OBI (deferred to the BOC arm).
- Any term for the Ising / time-crystal programme (HU-PR-04) — its
  vocabulary (oscillator, coupling, MAX-CUT instance) belongs in a
  later version, once PR-04's solver parameters are frozen.
- A purl.obolibrary.org IRI. The ontology IRI is currently the raw
  GitHub URL of the release file; registering a purl is a later
  decision, not assumed.
