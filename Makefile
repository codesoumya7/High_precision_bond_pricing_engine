.PHONY: run build test bench lint clean help

IMAGE_NAME := yubi-bond-engine
IMAGE_TAG := latest
DOCKER_IMAGE := $(IMAGE_NAME):$(IMAGE_TAG)
PYTHON := python3
DOCKER := docker

# Build the container and run the end-to-end sample workflow.
run: build
	$(DOCKER) run --rm \
		--name yubi-bond-engine-run \
		-v "$(CURDIR)/output:/app/output" \
		$(DOCKER_IMAGE)

# Build the pinned production image.
build:
	$(DOCKER) build --pull -t $(DOCKER_IMAGE) .

# Run the automated test suite.
test:
	$(PYTHON) -m pytest tests/ -v

# Run measured scalar and vectorized performance benchmarks.
bench:
	$(PYTHON) -m src.benchmark

# Check source and test code with Ruff.
lint:
	$(PYTHON) -m ruff check src/ tests/

# Remove generated outputs and local test/lint caches.
clean:
	rm -f output/*.csv output/*.json
	rm -rf .pytest_cache .hypothesis .ruff_cache

help:
	@echo "Available commands:"
	@echo "  make run    - Build Docker image and run complete demo"
	@echo "  make build  - Build Docker image"
	@echo "  make test   - Run automated tests"
	@echo "  make bench  - Run performance benchmarks"
	@echo "  make lint   - Check code style"
	@echo "  make clean  - Remove generated output files"
