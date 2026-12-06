IMAGE ?= yubi-bondengine:1.0.0
N ?= 50000

.PHONY: run docker-run local test bench clean

## One command: build the container and run tests + pipeline + benchmark end-to-end (< 3 min)
run: docker-run

docker-run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

## Same thing without Docker (Python >= 3.11): isolated venv from the pinned lockfile
local:
	python3 -m venv .venv
	.venv/bin/pip install -q --no-deps -r requirements.lock
	PYTHONPATH=src .venv/bin/python -m pytest -q
	PYTHONPATH=src .venv/bin/python -m bondengine all --data data --out out --n $(N)

test:
	PYTHONPATH=src python3 -m pytest -q

bench:
	PYTHONPATH=src python3 -m bondengine bench --n $(N)

clean:
	rm -rf .venv out .pytest_cache .hypothesis
