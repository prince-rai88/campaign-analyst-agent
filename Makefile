PYTHON ?= python3
PYTHONPATH := src

.PHONY: test list-sample run-sample ui clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

list-sample:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m campaign_analyst --data-dir examples/sample_campaign --list-requests

run-sample:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m campaign_analyst \
		--data-dir examples/sample_campaign \
		--output outputs/sample_recommendations.csv \
		--traces-dir outputs/traces \
		--cache-dir outputs/cache \
		--validate

ui:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m campaign_analyst.web --data-dir examples/sample_campaign --port 8000

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find src tests -type d -name "__pycache__" -exec rm -rf {} +
