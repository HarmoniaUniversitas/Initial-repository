#!/usr/bin/env python3
"""Validate harmonia-edit.ttl against the house rules.

Checks:
 1. The file parses as Turtle.
 2. Every harmonia: class and property has an rdfs:label and an
    IAO:0000115 definition.
 3. Every superclass / domain / range IRI is either defined locally
    or in an imported namespace (bfo, iao, eco, prov, owl, rdfs, xsd).
 4. The subclass graph has no cycles.
 5. The eight gate-state individuals exist and are typed
    harmonia:GateStateRecord.
 6. The ontology header carries a version and an imports list.

Usage: python3 validate.py [path-to-edit-file]
Exit code 0 = pass, 1 = fail.
"""

import sys
from rdflib import Graph, Namespace, RDF, RDFS, OWL, URIRef

HARMONIA = Namespace(
    "https://raw.githubusercontent.com/HarmoniaUniversitas/"
    "Initial-repository/governance-intake-2026-09-28/ontology/harmonia.owl#"
)
IAO_DEF = URIRef("http://purl.obolibrary.org/obo/IAO_0000115")
ALLOWED_PREFIXES = (
    "http://purl.obolibrary.org/obo/BFO_",
    "http://purl.obolibrary.org/obo/IAO_",
    "http://purl.obolibrary.org/obo/ECO_",
    "http://www.w3.org/ns/prov#",
    "http://www.w3.org/2002/07/owl#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/2001/XMLSchema#",
    str(HARMONIA),
)
GATE_STATES = [
    "implemented", "blocked", "unresolved", "incomplete",
    "undecided", "notYet", "notRun", "noneRecorded",
]


def main(path: str) -> int:
    errors = []
    g = Graph()
    try:
        g.parse(path, format="turtle")
    except Exception as exc:  # noqa: BLE001 - report, don't crash
        print(f"FAIL: {path} does not parse: {exc}")
        return 1
    print(f"parsed {path}: {len(g)} triples")

    harmonia_terms = [
        s for s in set(g.subjects(RDF.type, OWL.Class))
        | set(g.subjects(RDF.type, OWL.ObjectProperty))
        | set(g.subjects(RDF.type, OWL.DatatypeProperty))
        if str(s).startswith(str(HARMONIA))
    ]
    for term in sorted(harmonia_terms, key=str):
        labels = list(g.objects(term, RDFS.label))
        defs = list(g.objects(term, IAO_DEF))
        if not labels:
            errors.append(f"{term} has no rdfs:label")
        if not defs:
            errors.append(f"{term} has no IAO:0000115 definition")

    local = {str(s) for s in g.subjects()}
    for pred in (RDFS.subClassOf, RDFS.domain, RDFS.range):
        for s, o in g.subject_objects(pred):
            if isinstance(o, URIRef) and str(o) not in local:
                if not str(o).startswith(ALLOWED_PREFIXES):
                    errors.append(
                        f"{s} {pred.split('#')[-1]} -> {o}: "
                        "not local and not in an imported namespace"
                    )

    # Cycle check over the local subclass graph.
    parents = {}
    for s, o in g.subject_objects(RDFS.subClassOf):
        if str(s).startswith(str(HARMONIA)) and str(o).startswith(str(HARMONIA)):
            parents.setdefault(str(s), set()).add(str(o))

    def reaches(start: str, target: str, seen: set) -> bool:
        if start == target:
            return True
        if start in seen:
            return False
        seen.add(start)
        return any(reaches(p, target, seen) for p in parents.get(start, ()))

    for child, ps in parents.items():
        for p in ps:
            if reaches(p, child, set()):
                errors.append(f"subclass cycle involving {child} and {p}")

    for name in GATE_STATES:
        ind = HARMONIA[name]
        if (ind, RDF.type, HARMONIA.GateStateRecord) not in g:
            errors.append(f"gate-state individual harmonia:{name} missing")

    ontologies = list(g.subjects(RDF.type, OWL.Ontology))
    if not ontologies:
        errors.append("no owl:Ontology header")
    else:
        for o in ontologies:
            if not list(g.objects(o, OWL.versionInfo)):
                errors.append("ontology header has no owl:versionInfo")
            if not list(g.objects(o, OWL.imports)):
                errors.append("ontology header has no owl:imports")

    if errors:
        print(f"FAIL: {len(errors)} problem(s)")
        for e in errors:
            print("  -", e)
        return 1
    print(
        f"PASS: {len(harmonia_terms)} Harmonia terms, "
        f"{len(GATE_STATES)} gate states, no cycles, "
        "all parents in imported namespaces"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "harmonia-edit.ttl"))
