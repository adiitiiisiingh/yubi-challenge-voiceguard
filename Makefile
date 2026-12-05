# One command: `make run`  (builds the pinned container and runs the full demo, < 3 minutes)
IMAGE ?= voiceguard:1.0.0

.PHONY: run run-local test bench docker-build clean agent-demo

run: docker-build
	docker run --rm $(IMAGE)

docker-build:
	docker build -t $(IMAGE) .

# Same demo without Docker (needs only Python 3.11/3.12; no third-party runtime deps)
run-local:
	PYTHONPATH=src python3 -m voiceguard.cli demo

test:
	pip install -r requirements.lock && PYTHONPATH=src python3 -m pytest

bench:
	PYTHONPATH=src python3 -m voiceguard.cli demo --calls 1000000 --out out/bench

# Offline demo of the optional agent layer (mock model, no API key)
agent-demo:
	PYTHONPATH=src python3 -m voiceguard.cli audit data/sample_calls.jsonl --log out/agent_demo.log
	PYTHONPATH=src python3 -m voiceguard.cli review data/sample_calls.jsonl --log out/agent_demo.log --cache out/agent_demo_cache.jsonl --mock --max-calls 100

clean:
	rm -rf out .pytest_cache .hypothesis
