# SECURITY — Harmonia Universitas

Version: 1.0
Status: Active
Contact: nygreggraz2018@gmail.com

---

## 1. Scope

This policy covers:

- Integrity of institutional artifacts (claims, evidence, decisions,
  preregistrations, releases)
- Identity and lineage of agents and contributors
- Provenance records and hash manifests
- Runtime and release security
- Incident response and revocation

## 2. Reporting a Vulnerability

Report security issues to **nygreggraz2018@gmail.com** with subject
line `[HU SECURITY]`.

Include:
- Affected artifact or component
- Description of the issue
- Reproduction steps, if applicable
- Whether any outcome labels or confirmatory data may have been exposed

Do not disclose publicly before coordination.

## 3. Incident Response

On confirmed incident:

1. **Contain** — revoke affected credentials, freeze affected artifacts
2. **Record** — create an incident record with timestamp, IDs, and scope
3. **Notify** — inform affected parties and reviewers
4. **Remediate** — restore from verified backup or reissue artifacts
5. **Review** — post-incident review with documented findings
6. **Update** — revise controls and, if needed, the constitution

All incidents remain in the incident ledger. None are deleted.

## 4. Revocation

Artifacts and agent credentials may be revoked. Revocation is:

- Pre-authorized for emergencies
- Recorded in the revocation registry
- Reversible only through authorized governance review

## 5. Integrity Controls

- Signed commits and tagged releases where possible
- SHA-256 manifests for release packages
- Hash and provenance records for every consequential artifact
- Periodic verification of stored artifacts against their manifests

## 6. Supply Chain

- Dependencies are pinned and inventoried
- SBOMs are produced for releases where feasible
- Licenses are reviewed before adoption
- Alternatives are documented for critical dependencies

## 7. Non-Claim

This policy does not certify any artifact as safe, secure, or fit for
deployment. It defines institutional process only.
