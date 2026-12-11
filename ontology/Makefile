# Harmonia ontology — build targets
# Edit file only: harmonia-edit.ttl. Release: harmonia.owl (generated).

EDIT = harmonia-edit.ttl
RELEASE = harmonia.owl

.PHONY: validate release clean

validate:
	python3 validate.py $(EDIT)

release: validate
	@if command -v robot >/dev/null 2>&1; then \
		robot convert --input $(EDIT) --output $(RELEASE); \
	else \
		python3 -c "from rdflib import Graph; g = Graph(); g.parse('$(EDIT)', format='turtle'); g.serialize('$(RELEASE)', format='xml'); print('release written via rdflib (ROBOT not installed)')"; \
	fi

clean:
	rm -f $(RELEASE)
