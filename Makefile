IMAGE ?= yubi-bond-engine:1.0.0
DOCKER_USER := $(shell id -u 2>/dev/null || echo 10001):$(shell id -g 2>/dev/null || echo 10001)

.PHONY: run build test test-thorough fuzz bench local-setup local-run local-test clean

## One command: build the image and run the full demo (pipeline + fuzzer + benchmarks).
run: build
	mkdir -p out
	docker run --rm --user "$(DOCKER_USER)" -v "$(CURDIR)/out:/app/out" $(IMAGE) demo

build:
	docker build -t $(IMAGE) .

## Invariant / property / parity suite inside the container.
test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest

## 2,000 Hypothesis examples per property instead of 150 (~1-2 min).
test-thorough: build
	docker run --rm -e HYPOTHESIS_PROFILE=thorough --entrypoint python $(IMAGE) -m pytest

fuzz: build
	mkdir -p out
	docker run --rm --user "$(DOCKER_USER)" -v "$(CURDIR)/out:/app/out" $(IMAGE) fuzz --generations 100 --population 96

bench: build
	mkdir -p out
	docker run --rm --user "$(DOCKER_USER)" -v "$(CURDIR)/out:/app/out" $(IMAGE) bench

## Without Docker (Python 3.12+).
local-setup:
	python -m venv .venv && .venv/bin/pip install --require-hashes --no-deps -r requirements-dev.lock

local-run:
	PYTHONPATH=src .venv/bin/python -m bondengine demo

local-test:
	.venv/bin/python -m pytest

clean:
	rm -rf out
