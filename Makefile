PYTHON ?= python3
SITE_OUT ?= _site
SCORER_SRC ?= .scorer_src

.PHONY: site test scan shards-check clean

# Build the site with the in-browser scorer, as the Pages workflow does.
site:
	rm -rf $(SCORER_SRC)
	$(PYTHON) scripts/assemble_scorer.py --out $(SCORER_SRC)
	$(PYTHON) src/export_static_site.py --out $(SITE_OUT) --publish-scorer $(SCORER_SRC)
	rm -rf $(SCORER_SRC)
	@echo "serve with: $(PYTHON) -m http.server -d $(SITE_OUT) 8000"

test:
	$(PYTHON) -m pytest -q src/tests
	$(PYTHON) -m pytest -q tests

scan:
	$(PYTHON) src/check_public_repo.py .
	$(PYTHON) src/check_public_repo.py . --git-tree

shards-check:
	$(PYTHON) scripts/assemble_scorer.py --check

clean:
	rm -rf $(SITE_OUT) $(SCORER_SRC)
