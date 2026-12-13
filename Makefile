# mmrag — convenience wrapper around `uv` that pins the venv to
# `.venv.nosync/`. The `.nosync` suffix tells macOS iCloud Drive to skip the
# directory entirely, which is required when this repo lives under
# ~/Desktop or ~/Documents (both of which iCloud syncs by default).
#
# Without `.nosync`, iCloud sets the macOS `UF_HIDDEN` flag on .pth files,
# which Python 3.13 then silently skips in `site.py` — and your editable
# install becomes invisible. See CLAUDE.md "Gotchas" for the full story.
#
# Always invoke uv via `make` (or export UV_PROJECT_ENVIRONMENT=.venv.nosync
# in your shell). Plain `uv sync` will work but bypass the .nosync trick.

export UV_PROJECT_ENVIRONMENT := .venv.nosync

# Every `uv run` must request the extras explicitly. uv >=0.5 auto-syncs the
# environment to the project's DEFAULT deps on each `uv run`, silently
# UNINSTALLING whatever `make sync-m3` added (torch, open-clip, Pillow, ...).
# The default schema needs sqlite-vec, so sqlite-vec is a core dependency; the
# visual pipeline still needs the m3-visual extra. Keep all run targets on the
# same full extra set so `uv run` does not thrash the venv by repeatedly
# stripping and reinstalling visual dependencies. (uv 0.11 has no `[tool.uv]
# default-extras`, so this can't move into pyproject.toml without demoting the
# extras to non-distributable dependency-groups.)
UV_RUN := uv run --extra dev --extra m3-visual

.PHONY: help sync sync-dev sync-m3 test test-lite lint format clean init-db serve-api serve-mcp serve-mcp-http check-mcp worker eval eval-scenes eval-full bench-vlm bench-vlm-corpus bench-vlm-html docker-build docker-up docker-pi-config docker-pi-up docker-pi-down docker-pi-logs

help:
	@echo "Targets:"
	@echo "  make sync        # uv sync (runtime deps only)"
	@echo "  make sync-dev    # uv sync --extra dev (runtime + test deps)"
	@echo "  make sync-m3     # uv sync --extra dev --extra m3-visual (runtime + M3 deps)"
	@echo "  make test-lite   # offline local checks with installed dependencies"
	@echo "  make test        # full suite, may download models"
	@echo "  make lint        # uv run ruff check src tests"
	@echo "  make format      # uv run ruff format src tests"
	@echo "  make init-db     # create the SQLite store at MMRAG_DATA_DIR"
	@echo "  make serve-api   # FastAPI on :8765"
	@echo "  make serve-mcp   # FastMCP over stdio"
	@echo "  make serve-mcp-http # FastMCP Streamable HTTP on :8766"
	@echo "  make check-mcp   # validate the deployed MCP service"
	@echo "  make worker      # drain the job queue"
	@echo "  make eval        # deterministic retrieval eval (smoke dataset)"
	@echo "  make eval-scenes # scene-level eval — use this to judge a retrieval change"
	@echo "  make eval-full   # ingest public-URL eval media, then full eval (slow)"
	@echo "  make clean       # remove venv + caches"
	@echo "  make docker-build"
	@echo "  make docker-up"
	@echo "  make docker-pi-config # validate Pi/tailnet compose config"
	@echo "  make docker-pi-up     # start MCP + worker Pi/tailnet stack"
	@echo "  make docker-pi-down"
	@echo "  make docker-pi-logs"

sync:
	uv sync

sync-dev:
	uv sync --extra dev

sync-m3:
	uv sync --extra dev --extra m3-visual

test-lite:
	HF_HUB_OFFLINE=1 $(UV_RUN) --offline --no-sync python -m pytest -q -m "not m3_visual and not real_asr"

test:
	$(UV_RUN) pytest -q

lint:
	$(UV_RUN) ruff check src tests

format:
	$(UV_RUN) ruff format src tests

init-db:
	$(UV_RUN) mmrag init-db

serve-api:
	$(UV_RUN) mmrag serve-api

serve-mcp:
	$(UV_RUN) mmrag serve-mcp

serve-mcp-http:
	$(UV_RUN) mmrag serve-mcp-http

check-mcp:
	$(UV_RUN) mmrag check-mcp-health

worker:
	$(UV_RUN) mmrag worker

eval:
	$(UV_RUN) mmrag eval --dataset eval/smoke.jsonl --ingest

eval-scenes:
	$(UV_RUN) mmrag eval --dataset eval/scenes.jsonl --mode hybrid --top-k 10

eval-full:
	$(UV_RUN) mmrag eval --dataset eval/full.jsonl --ingest

# VLM captioning benchmark (MM-RAG-jyq). Corpus first, then the sweep.
bench-vlm-corpus:
	$(UV_RUN) python scripts/vlm_bench.py --build-corpus eval/vlm-frames.jsonl

bench-vlm:
	$(UV_RUN) python scripts/vlm_bench.py --all --out /tmp/mmrag-vlm-bench

bench-vlm-html:
	$(UV_RUN) python scripts/vlm_bench.py --dump-html /tmp/mmrag-vlm-bench/captions.html --out /tmp/mmrag-vlm-bench

clean:
	rm -rf .venv.nosync .pytest_cache .ruff_cache

docker-build:
	docker build -t mmrag:0.1.0 .

docker-up:
	docker compose up

docker-pi-config:
	docker compose -f docker-compose.pi.yml config

docker-pi-up:
	docker compose -f docker-compose.pi.yml up -d

docker-pi-down:
	docker compose -f docker-compose.pi.yml down

docker-pi-logs:
	docker compose -f docker-compose.pi.yml logs -f
