.PHONY: all test clean

all:
	python scripts/run_all.py

test:
	python scripts/smoke_test.py

clean:
	@echo "Generated data are versioned for peer review; remove them manually only if intended."
