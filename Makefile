.PHONY: install dev run test index clean

install:      ## Install runtime dependencies
	pip install -r requirements.txt

dev:          ## Install dev/test dependencies
	pip install -r requirements-dev.txt

run:          ## Start the voice bot (open http://localhost:7860)
	python bot.py

test:         ## Run the test suite
	pytest -q

index:        ## Rebuild the FAISS knowledge-base index
	python -c "from rag.ingest import ingest_knowledge_base as f; f(force_rebuild=True)"

clean:        ## Remove generated artifacts
	rm -rf data/faiss_index .pytest_cache
