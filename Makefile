PYTHON ?= python3

.PHONY: test demo figures quick simulate

test:      ## 22 unit tests, about 10 s
	$(PYTHON) -m unittest -v

demo:      ## pure noise looks predictive when features are chosen first, about 20 s
	$(PYTHON) examples/selection_bias_demo.py

figures:   ## all figures from the results in results/, about 10 s
	$(PYTHON) make_figures.py

quick:     ## smoke test of all four experiments, under a minute
	$(PYTHON) run_simulation.py all --quick

simulate:  ## the full study, about 1.5 h on 8 cores (writes results/*.csv)
	$(PYTHON) run_simulation.py all
