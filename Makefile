SPHINXOPTS    ?= -n -W --keep-going
PYTHON        ?= python3
SPHINXBUILD   ?= $(PYTHON) -m sphinx
SOURCEDIR     = source
BUILDDIR      = build

help:
	@$(PYTHON) -c "import sphinx" >/dev/null 2>&1 || { \
		echo "Sphinx is not installed. Run: $(PYTHON) -m pip install -r docs/requirements.txt" >&2; \
		exit 1; \
	}
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help docs docs-clean Makefile

docs: html

docs-clean: clean

%: Makefile
	@$(PYTHON) -c "import sphinx" >/dev/null 2>&1 || { \
		echo "Sphinx is not installed. Run: $(PYTHON) -m pip install -r docs/requirements.txt" >&2; \
		exit 1; \
	}
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
