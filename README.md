# mmrag

> **Edge-optimized multimodal RAG over video, audio, and images — exposed as an MCP server.**
> Ingest a YouTube Short, a TikTok, a Reels link, or a local screen recording.
> Get back a searchable transcript, a scene map, OCR, and evidence packs
> sitting on top of a single SQLite file. Optional synthesis can call Gemma 4
> via Ollama. Runs on your Mac. Designed to also run
> on a Raspberry Pi.

`mmrag` is a single self-hosted process that turns raw video into something an
AI agent can actually reason about. It's deliberately small, MIT-licensed, and
biased toward retrieval over brute-force frame inference — so the "smart"
multimodal model only sees the few seconds that actually matter.

> **Status: v0.1.0 (M6 Pi deploy path shipped).**
> Stages 1–8 wired end-to-end: fetch → normalize → scene_detect → transcribe
> → frame_sample → ocr → caption → embed, with deterministic scene summaries
> at stage 9.
> `ask` is evidence-first by default, with
> request-time synthesis opt-in. Streamable HTTP MCP is the shared-network
> transport. See the [roadmap](#roadmap).

---

## Why does this exist?

When an agent sees a Reels link or a screen recording, it usually has nothing
to work with. It can read the post caption. It can maybe describe a thumbnail.
It cannot tell you what was actually said, what was on screen at 00:42, or
which clip in your library is the one where the onboarding modal appears.

`mmrag` fills that gap with a deliberately small set of moving parts:

- **One SQLite file** — assets, jobs, scenes, transcripts, OCR, vectors, FTS.
  No Qdrant, no Milvus, no Postgres. `sqlite-vec` lives inside the same DB.
- **Retrieval first, reasoning second** — `mmrag` doesn't shove a 10-minute
  video into a multimodal model. It splits the video into scenes, transcribes
  the audio with `onnx-asr`, OCRs sampled frames, and embeds everything
  into a hybrid (vector + BM25) index. `ask` returns the top-k retrieved
  evidence by default; only `synthesize=true` hands that evidence to Gemma 4
  for a final answer.
- **MCP-native** — five sharp tools: `ingest`, `ask`, `search`, `densify`,
  `status`. Wire
  them into Claude Code, Claude Desktop, or any MCP client.
- **MIT-clean** — every Python dependency is MIT, Apache-2, BSD, or
  public-domain. No GPL/AGPL. The two non-Python pieces (ffmpeg, Ollama+Gemma
  weights) are required system installs, not bundled.

---

## What works today

- ✅ `ingest(local_file)` — sync, full pipeline through ffmpeg normalize, asset row populated with `content_hash`, `duration_s`, `fps`, `width`, `height`, `mezzanine_path`, `audio_path`
- ✅ `ingest(url)` via `yt-dlp` — best-effort URL fetch (any `yt-dlp`-supported source)
- ✅ `ingest` job model is **sync-if-fast, async-if-slow**: blocks for up to `wait_ms` (default 30000) and returns either a finished result or a `job_id` to poll
- ✅ Idempotent by content hash — re-ingesting the same file under a different URL is a no-op
- ✅ `status(job_id)` returns the live stage + progress fraction + error info
- ✅ Crash-resumable pipeline — `jobs.stage` reports the active stage, while
  `pipeline_state_json.last_completed_stage` drives safe resume/retry
- ✅ FastMCP stdio server with all 5 tools registered
- ✅ FastMCP Streamable HTTP server with shared bearer-token auth for private-network use
- ✅ FastAPI REST mirror on `:8765` with the same surface
- ✅ Background worker (`mmrag worker`) that drains the job queue
- ✅ Every job runs in a child process (`mmrag run-job <id>`) that exits with the
  job, so pipeline models leave no residue in the long-lived MCP/worker
  processes — measured 36 MB → 36 MB across an ingest, vs 36 MB → 1250 MB
  in-process (torch does not give memory back on `del`)
- ✅ SQLite WAL store with migration runner
- ✅ Subprocess wrapper with `SIGTERM → SIGKILL` escalation for hung ffmpeg/ASR
- ✅ Pluggable `ModelProvider` slot for the eventual VLM swap
- ✅ Pydantic schema contract tests for every MCP tool's input/output
- ✅ Pytest end-to-end tests with auto-generated ffmpeg lavfi fixtures
- ✅ `ingest(..., profile="transcript_only")` skips frame sampling, OCR, and
  captioning for bulk runs where the speech is the point — scene structure and
  transcript embeddings still land, so transcript search is unaffected
- ✅ `densify(asset_id, time_range, interval_s)` re-samples an already-ingested
  range at higher frame density and re-indexes it (frame stride is otherwise
  fixed at ingest), so an agent can look closer after search localizes a moment
- ✅ `ask(...)` returns rich evidence packs by default (`answer=null`) and can
  synthesize through Ollama/Gemma when `synthesize=true`, or through a local
  MiniCPM-V-4.6 that also sees the retrieved frames
  (`MMRAG_SYNTHESIZE_PROVIDER=minicpm`, workstation-only at ~5.9 GB resident)
- ✅ Stage 8 writes deterministic per-scene summaries to `scenes.summary` and
  the `content_items` projection
- ✅ `ingest(local_document)` for Markdown, HTML, TXT, DOCX, and PDF text
  extraction into the same `content_items` retrieval path.
- ✅ `search(...)` supports `fts`, `vector`, `hybrid`, and `hybrid_graph`
  modes over transcript, OCR, document content, vectors, and graph neighbors.
- ✅ Lightweight SQLite graph tables (`nodes`, `edges`) over assets, content
  items, scenes, frames, segments, and topics.
- ✅ Optional vector backend protocol with SQLite default and a Qdrant
  selection hook for self-hosted experiments.
- ✅ Scenes with neither speech nor on-screen text get a Florence-2 caption at
  ingest, indexed into FTS and surfaced as evidence (`MMRAG_CAPTION_ENABLED=false`
  to skip the 469 MB download)
- ✅ Pi / self-hosted Docker Compose path for MCP HTTP + worker, with no bundled
  Ollama/Gemma dependency. The MCP service enqueues ingests and the worker
  owns pipeline execution in this profile.

---

## Quickstart (Mac)

```bash
brew install ffmpeg                   # required system binary (LGPL, not bundled)
brew install tesseract                # required for OCR stage (Apache-2, not bundled)

git clone <this repo>
cd MM-RAG
make sync-dev                         # uses Python 3.13 by default; installs runtime + dev deps
# For the M3 visual pipeline (frame sampling, OCR, SigLIP embeddings):
make sync-m3                          # adds torch, open-clip-torch, Pillow, etc.
make init-db                          # creates ~/.local/share/mmrag/mmrag.db
make serve-api &                      # FastAPI REST on http://127.0.0.1:8765
make serve-mcp-http &                 # Streamable HTTP MCP on http://127.0.0.1:8766/mcp
make worker &                         # drains the job queue

# Smoke test against the checked-in fixture
curl -s -X POST http://127.0.0.1:8765/ingest \
  -H 'content-type: application/json' \
  -d "{\"source\":\"$PWD/tests/fixtures/sample.mp4\",\"wait_ms\":15000}" | jq
```

> **Why `make` instead of `uv` directly?** The Makefile pins
> `UV_PROJECT_ENVIRONMENT=.venv.nosync` so the virtualenv lives in a
> directory iCloud Drive ignores. Without that, iCloud sets the macOS
> `UF_HIDDEN` flag on `.pth` files, which Python 3.13 silently skips, and
> the editable install becomes invisible. If your project root is *not*
> inside an iCloud-synced directory, `uv sync` directly works fine —
> see CLAUDE.md "Gotchas" for the full story.

You'll get back something like:

```json
{
  "status": "done",
  "asset_id": "999562c5-ba0f-4281-9d6e-e79e795999bd",
  "job_id":   "fceef714-54b6-441e-9ec9-ec74921fac97",
  "summary":  null,
  "error":    null
}
```

And then:

```bash
curl -s http://127.0.0.1:8765/asset/<asset_id> | jq
```

shows the populated asset row, including the `mezzanine_path` and `audio_path`
on disk under `~/.local/share/mmrag/assets/<content_hash>/`.

### Run the tests

For local development and agent work, run `make test-lite` in an existing
development environment. It disables Hugging Face downloads and uv sync,
skips the M3 visual group and skips tests using real speech recognition.
It still runs the mocked transcription tests. CI installs dependencies first,
then runs this target in a separate Linux network namespace with empty
Hugging Face and Torch caches. The job fails if either cache gains files.

Run `make test` in CI or when you explicitly want the full integration suite.
It can download model weights on first use. For changes to vision or speech,
check the full suite before relying on those features.

Test fixtures (a 3 s `mp4`, a 3 s `wav`, a 320×240 `png`) are generated on
first run via `ffmpeg lavfi` sources into `tests/fixtures/` and gitignored.

---

## MCP tool surface

```
ingest(source, wait_ms=30000, profile="full")
  → { status, asset_id, job_id, summary, error }
  profile="transcript_only" skips frame sampling, OCR, and captioning

ask(question, asset_id=None, time_range=None, top_k=5,
    model=None, synthesize=False)
  model is ignored unless synthesize=true; None uses the configured default
  → { answer, evidence: [{ asset_id, content_item_id, scene_id, start_s, end_s,
                           source_stream, snippet, score, summary,
                           ocr_snippet, transcript_snippet, coverage_note }],
      confidence }

search(query, asset_id=None, time_range=None, top_k=10,
       mode="hybrid"|"vector"|"fts"|"hybrid_graph")
  # "hybrid" is the one to use. "hybrid_graph" currently trades precision
  # (0.295 -> 0.270) for no recall or MRR gain — see eval/README.md.
  → { hits: [{ asset_id, content_item_id, scene_id, frame_id, start_s, end_s,
               score, snippet, source_stream, coverage_note }] }

densify(asset_id, time_range, interval_s=0.5, wait_ms=60000)
  → { status, asset_id, job_id, frames_added, error }

status(job_id)
  → { status, stage, progress, asset_id, error }
```

`densify` is the "look closer" move: frame stride is fixed at ingest, so once
`search` or `ask` localizes a moment, `densify` re-samples that range every
`interval_s` seconds, OCRs and embeds the new frames, and writes them into the
same index. Re-run the query afterwards. It is a re-index, not a request-time
model call.

`coverage_note` is set only when the hit's scene is thinly sampled for its
duration (under one frame per 5 s on a scene of 6 s or more), usually because
near-duplicate dedup collapsed a static shot. It tells the consuming agent the
difference between "there is little here" and "the pipeline only looked once",
and names `densify` as the fix. Phrase `vector`-mode queries as declarative
scene descriptions ("a person writing on a whiteboard"), not questions — the
SigLIP text tower was trained against image captions.

**REST-only (intentionally not exposed to MCP):** `reindex`, `retry`,
`delete_asset`, `bulk_import`. These are admin moves; agents shouldn't have
those buttons.

### Wiring it into Claude Code / Claude Desktop

Add to your client's MCP config:

```json
{
  "mcpServers": {
    "mmrag": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/MM-RAG",
               "--extra", "m3-visual", "mmrag", "serve-mcp"]
    }
  }
}
```

> Keep `--extra m3-visual` in the args. `uv run` re-syncs the environment to
> the project's *default* dependencies on every invocation, so a bare
> `uv run ... mmrag serve-mcp` silently uninstalls torch and open-clip and
> takes the frame/OCR/caption pipeline down with it. Drop the extra only if
> you deliberately want a transcript-only install.

Then in the chat: *"Ingest <some YouTube URL>, then ask what happens at the
30-second mark."*

### Shared private-network MCP server

`serve-mcp-http` exposes the same five MCP tools over FastMCP's
Streamable HTTP transport. Loopback binds are allowed without a token for
local development; any non-loopback bind requires `MMRAG_MCP_TOKEN`.

```bash
export MMRAG_MCP_HOST=0.0.0.0
export MMRAG_MCP_PORT=8766
export MMRAG_MCP_PATH=/mcp
export MMRAG_MCP_PUBLIC_URL=http://mmrag.internal:8766
export MMRAG_MCP_TOKEN='shared-secret'
make serve-mcp-http
```

Discovery metadata is public at `/.well-known/mcp-resource`; the MCP
endpoint itself expects `Authorization: Bearer <MMRAG_MCP_TOKEN>`. The
FastAPI REST server remains an admin/debug mirror, not the shared agent
transport.

`mmrag` takes no position on how that private network is built — a VPN
mesh (Tailscale, WireGuard, Nebula), a LAN, or an SSH tunnel all work.
The bearer token is the access control; the network is your perimeter.
Do not expose the MCP port to the public internet.

### Raspberry Pi / self-hosted Docker deploy

The Pi deployment is MCP-first: one shared private-network service on port `8766`
plus a worker draining the same SQLite volume. It includes the visual
retrieval stack (`m3-visual`, ffmpeg, Tesseract) but does not bundle Ollama,
Gemma weights, or the optional `reasoning` extra. The Pi Compose file sets
`MMRAG_INGEST_INLINE=false`, so `mmrag-mcp` stays a transport/queue service
and `mmrag-worker` runs the heavy ingest pipeline. It also sets
`MMRAG_QUERY_VECTOR_ENABLED=false`, so hybrid MCP queries use FTS/content
search without loading the SigLIP/open_clip model in the transport process.

Local loopback validation:

```bash
export MMRAG_MCP_TOKEN='dev-secret'
export MMRAG_MCP_PUBLIC_URL=http://127.0.0.1:8766
make docker-pi-config
make docker-build
make docker-pi-up
curl -s http://127.0.0.1:8766/.well-known/mcp-resource | jq
make docker-pi-down
```

Private-network example:

```bash
export MMRAG_MCP_TOKEN='shared-secret'
export MMRAG_PUBLISH_HOST='<server-private-ip>'
export MMRAG_MCP_PUBLIC_URL='http://<server-private-ip>:8766'
make docker-pi-up
```

`MMRAG_MCP_TOKEN` is required because the container binds MCP to
`0.0.0.0`. Do not publish the REST mirror in this stack; keep REST local for
admin/debug workflows.

A deployed instance looks like:

- Host: a self-hosted server on your private network
- Discovery: `http://<server-ip>:8766/.well-known/mcp-resource`
- MCP endpoint: `http://<server-ip>:8766/mcp`
- Token: `MMRAG_MCP_TOKEN` in the checkout's `.env` on the server
- Services: `mmrag-init` applies migrations, `mmrag-mcp` exposes MCP only,
  and `mmrag-worker` runs ingest jobs from the shared `/data` volume
- MCP clients connect over Streamable HTTP with the bearer token supplied
  via environment

A production burn-in against a live endpoint was validated with a real
YouTube ingest (145 scenes, 143 transcript segments, 354 frames, 642
content items, populated sqlite-vec and graph rows), and MCP `status`,
`search`, and `ask(synthesize=false)` all survived a service restart.

Post-restart health check:

```bash
export MMRAG_MCP_TOKEN='shared-secret'   # or export MCP_MMRAG_API_KEY
make check-mcp
```

The check verifies discovery metadata, the authenticated MCP tool surface,
`status`, scoped `search`, and evidence-first `ask`.
Keep token values outside repo files and shell history.

---

## Architecture

```
                ┌─────────────────────────────────────────────┐
                │ MCP server (FastMCP stdio or HTTP)          │
                │ tools: ingest / ask / search /              │
                │        densify / status                     │
                └───────────────┬─────────────────────────────┘
                                │ shared handler implementations
                ┌───────────────▼───────────────┐   ┌─────────────────┐
                │ FastAPI REST mirror           │   │ Worker process  │
                │ POST /ingest /ask /search     │◄──┤ drains job queue│
                │      /densify                 │   │                 │
                │ GET  /asset/{id} /jobs/{id}   │   │ (mmrag worker)  │
                └───────────────┬───────────────┘   └────────▲────────┘
                                │                            │
                ┌───────────────▼────────────────────────────┴────────┐
                │ Pipeline (async, idempotent, phase-1 / phase-2)     │
                │ 1. fetch        (yt-dlp / local)                    │
                │ 2. normalize    (ffmpeg → mp4 mezzanine + 16k mono) │
                │ 3. scene_detect (PySceneDetect)         [M2]        │
                │ 4. transcribe   (onnx-asr Parakeet TDT) [M2]        │
                │ 5. frame_sample (scene midpoint+1fps)   [M3]        │
                │ 6. ocr          (Tesseract PSM 3)       [M3]        │
                │ 7. caption      (Florence-2 captions)   [M3]        │
                │ 8. embed        (SigLIP image+text)     [M3]        │
                │ 9. summarize    (deterministic scene summaries)     │
                └────────────────┬────────────────────────────────────┘
                                 │
                        ┌────────▼─────────┐
                        │ SQLite WAL       │
                        │ + sqlite-vec     │
                        │ + assets/<hash>/ │
                        └────────┬─────────┘
                                 │
                        ┌────────▼─────────────────────────────┐
                        │ Retrieval + optional reasoning       │
                        │ - sqlite-vec ANN on scenes/frames    │
                        │ - FTS5 BM25 on transcript/scenes     │
                        │ - RRF hybrid rerank                  │
                        │ - evidence pack by default           │
                        │ - synthesize=true → Ollama/Gemma     │
                        └─────────────────────────────────────┘
```

### Identity through `content_hash`

Every asset is keyed on the SHA-256 of its canonical mezzanine file. This
means re-ingesting the same video under a different URL is a no-op — the
content hash collapses to the same `assets` row.

### Pluggable VLM slot

`mmrag.providers.base.ModelProvider` is an abstract base class with a single
`generate(messages, config)` method. The default `OllamaProvider` talks to
`gemma4:e4b` / `gemma4:e2b`. Swapping in a future `LLaVAVideoProvider` or
`gemma4:video` is a constructor change, not a rewrite.

---

## License and dependencies

`mmrag` itself is **MIT**. Every Python dependency is MIT, Apache-2, BSD, or
public domain. No GPL/AGPL anywhere in the runtime tree.

| Dep             | License        | Role                            |
|-----------------|----------------|---------------------------------|
| `fastapi`       | MIT            | REST mirror                     |
| `mcp`           | MIT            | FastMCP server                  |
| `pydantic`      | MIT            | I/O contracts                   |
| `pydantic-settings` | MIT        | env-var config                  |
| `httpx`         | BSD-3          | async HTTP client               |
| `structlog`     | Apache-2/MIT   | structured logging              |
| `typer`         | MIT            | CLI                             |
| `yt-dlp`        | Unlicense (PD) | URL fetch                       |
| `uvicorn`       | BSD-3          | ASGI server                     |
| `starlette`     | BSD-3          | ASGI toolkit                    |
| `onnx-asr`      | MIT            | speech-to-text runtime          |
| `scenedetect`   | BSD-3          | scene boundary detection        |
| `sqlite-vec`    | Apache-2       | in-DB vector index              |
| `pypdf`         | BSD-3          | PDF text extraction             |
| `setuptools`    | MIT            | build backend                   |

Three non-Python pieces are required and **not bundled**:

1. **`ffmpeg`** (LGPL) — install via `brew install ffmpeg` /
   `apt install ffmpeg`. LGPL is fine for an MIT Python project as long as
   we don't statically link or redistribute it, and we don't.
2. **`tesseract`** (Apache-2) — install via `brew install tesseract` /
   `apt install tesseract-ocr`. Required for the M3 OCR stage. `mmrag`
   shells out to this system binary via the pipeline subprocess wrapper
   and fails fast with a clear error if it's missing.
3. **Ollama + Gemma 4 weights.** Install Ollama from
   <https://ollama.com/download> and run `ollama pull gemma4:e4b` /
   `ollama pull gemma4:e2b`. Gemma weights are released under Google's
   Gemma terms (not MIT). `mmrag` does not bundle, redistribute, or
   fine-tune them — it merely makes HTTP calls to a local Ollama process
   you already trust.

**Model weights are downloaded, not bundled.** The first `ingest` pulls
Parakeet TDT 0.6b v3 (~640 MB, CC-BY-4.0), SigLIP-base-patch16-256
(~780 MB, Apache-2), Silero VAD (~2 MB, MIT), and — unless
`MMRAG_CAPTION_ENABLED=false` — Florence-2-base (~469 MB, MIT) into the
shared HuggingFace cache. All four permit commercial use; none are
redistributed by this repo. Budget ~1.9 GB of disk on first run.

If you're allergic to those terms, the `ModelProvider` abstraction lets you
plug in any other Ollama-served VLM (e.g. `qwen2-vl`, `minicpm-v`) by
changing one constructor argument.

---

## "Why not X?"

**Why not FluidAudio (or `fluidaudio-rs`) for speech-to-text?** Not a quality
objection — it is a genuinely good project with benchmark regression gates in
CI. It is simply not consumable from Python: no PyPI package, no pyo3/maturin
bindings, and no release binaries (every recent release ships source tags with
empty assets). It also has a hard `macOS 14` / iOS 17 + Apple Silicon floor and
states that Linux and Windows are unsupported, which disqualifies it for a
plugin meant to run anywhere. The useful insight was separating *model* from
*runtime*: FluidAudio is fast because of **Parakeet-the-model** on CoreML, and
the model half is reachable from pure Python through `onnx-asr` with no Swift
toolchain. On the same clip, FluidAudio's CoreML path measured 0.194 s against
0.500 s for a pure-Python MLX Parakeet and 6.961 s for `faster-whisper` — about
2.5x over the Python route, nowhere near enough to justify requiring Xcode.
`fluidaudio-rs` is strictly worse than the Swift original: a thin FFI shim over
the same CoreML models that adds a Rust toolchain on top of the Swift one, drops
the CLI, lags upstream, and ships no LICENSE file. Revisit only if FluidAudio
publishes prebuilt CLI binaries or a PyPI package.

**Why not Qdrant or Milvus?** Because on a Raspberry Pi, a separate vector
daemon is ~half a gig of resident memory you don't have and a second process
you don't want to babysit. `sqlite-vec` lives inside the same SQLite file as
everything else, has no daemon, and graduates to Qdrant the day it actually
groans. (M3 makes this swap a one-liner via the `ModelProvider` pattern.)

**Why no speaker diarization?** `pyannote.audio` is MIT *code*, but the
pretrained diarization models are HuggingFace-gated under non-MIT terms,
which makes it dirty for an MIT project that wants to ship without surprises.
Diarization is deferred to v0.2 via `sherpa-onnx` (Apache-2). For
short-form social content (the primary use case) you rarely care *who* spoke.

**Can the optional synthesis step use something better than Gemma?** Yes —
`MMRAG_SYNTHESIZE_PROVIDER=minicpm` swaps the opt-in `synthesize=true` backend
to a local MiniCPM-V-4.6 (1.3B, Apache-2.0), which had the best caption quality
across both benchmark rounds and, unlike the Ollama text path, can look at the
retrieved frame JPEGs alongside the evidence text. It is strictly opt-in: the
default is unchanged, and `synthesize=false` remains the default at every
layer. It also needs ~5.9 GB resident, so it is a workstation option, not an
edge one — a Pi cannot run it. On Apple silicon the only practical 4-bit route
is MLX, which needs a different runtime and is Apple-only, so it is not wired
in; `MMRAG_SYNTHESIZE_MODEL` lets you point the slot elsewhere.

**Why Gemma 4 and not a "real" video VLM?** Because it runs on the kind of
hardware you actually have. Gemma 4 has hard limits — 30 s of audio, ~60 s of
video frames in a single call — so it can't be the long-video engine on its
own. `mmrag` works around this by retrieving the top-k relevant 5–15 second
moments first and only handing those to Gemma. The architecture has a
pluggable slot for a dedicated video VLM (LLaVA-Video, VideoLLaMA, future
`gemma4:video`) when the temporal reasoning needs more.

**Why are model batches capped at 8?** Because on-device, **peak memory scales
with batch size, not model size** — and the peak, not the average, is what
OOM-kills an edge box. Measured on MPS (fp32): Florence-2-base is 0.23B params
yet peaked at 5.8 GB at batch 8 and 21 GB at batch 32; SmolVLM2-2.2B peaked at
44 GB at batch 1 and **92 GB at batch 8** (see `docs/vlm-selection.md`). The
planned architecture assumes edge deployments and keeps batches small; if your
hardware is generous you can raise the batch in the caption/embed stages, but
budget RAM for the batch-scaled peak, not the model's resident size — and
remember the peak lives in the per-job child process, so
`MMRAG_WORKER_CONCURRENCY` multiplies it.

**Why is `ingest` synchronous if I pass `wait_ms`?** Because most of what
people actually ingest interactively is short-form social content (Reels,
Shorts, TikToks). The 30-second default is enough for the bread-and-butter
case to feel synchronous; long videos correctly fall back to polling without
changing the agent's tool-call shape. Pi / self-hosted Compose disables inline
execution, so `wait_ms` waits for the separate worker instead of doing heavy
work in the MCP server process.

**Why no UI?** Because the MCP tools and the REST mirror are the surface.
A UI would be a separate project layered on top.

---

## Roadmap

Tracked in `bd` (run `bd ready` to see open work). Each milestone is
independently testable; the project pauses for review between them.

| Milestone | Status | Scope |
|-----------|:------:|-------|
| **M1** | ✅ | Walking skeleton: project layout, `uv` + tested/deployed Python 3.13 default, FastMCP + 4 tool stubs, FastAPI mirror, SQLite + migrations, fetch + normalize stages, contract + pipeline tests |
| **M2** | ✅ | Scene detection (PySceneDetect) + transcription (onnx-asr + Parakeet TDT int8, Silero VAD) + FTS5 transcript search |
| **M3** | ✅ | Frame sampling + Tesseract OCR + SigLIP-base-patch16-256 image+text embeddings (768-d) + sqlite-vec hybrid RRF retrieval (FTS transcript / FTS scenes / vec frames / vec transcript). Renamed `shots` → `scenes`. |
| **M4** | ✅ | Evidence packs + synth opt-in: `ask` returns evidence by default, `answer` is nullable, `synthesize=true` calls Ollama/Gemma, `content_items` projects scenes/segments/frames, and stage 8 writes deterministic scene summaries. |
| **M5** | ✅ | Streamable-HTTP MCP transport for a shared self-hosted MM-RAG service, with shared bearer token and discovery metadata |
| **M6** | ✅ | Raspberry Pi / self-hosted deploy path: MCP HTTP + worker Compose stack, token-required non-loopback bind, no bundled Ollama/Gemma |
| **M7** | Dropped | The reference-consumer integration was removed: its receiver was never locatable, so the path was never validated, and an app-specific integration does not belong in a generic plugin |
| **2.x foundation** | ✅ | Document ingestion via `content_items`, graph-aware `hybrid_graph` retrieval, and optional vector backend protocol |

**Deferred** (tracked, not forgotten): speaker diarization, PaddleOCR,
dedicated video VLM, UI/screen-recording mode with dense frame sampling and
scene diffing.

---

## Project layout

```
MM-RAG/
├── pyproject.toml             # uv project, MIT license metadata, setuptools backend
├── README.md
├── LICENSE                    # MIT
├── Dockerfile
├── docker-compose.yml         # Mac REST dev stack
├── docker-compose.pi.yml      # Pi / self-hosted MCP + worker stack
├── docs/
│   └── architecture.md        # in-repo design (slim copy of the planning spec)
├── tests/
│   ├── conftest.py            # generates fixtures via ffmpeg lavfi
│   ├── test_contract.py       # pydantic schema validation for every MCP tool
│   ├── test_pipeline_fetch.py
│   └── test_pipeline_normalize.py
└── src/mmrag/
    ├── cli.py                 # typer: serve-mcp | serve-mcp-http | serve-api | worker | run-job | init-db
    ├── config.py              # pydantic-settings (data_dir, ollama_url, ...)
    ├── logging.py             # structlog setup
    ├── mcp_server.py          # FastMCP stdio + Streamable HTTP app factory
    ├── api.py                 # FastAPI REST mirror
    ├── worker.py              # job-queue drain
    ├── db/
    │   ├── connection.py      # WAL pragma, transaction helpers
    │   ├── migrations.py      # idempotent migration runner
    │   └── sql/
    │       ├── 0001_m1_init.sql
    │       ├── 0002_m2_speech.sql
    │       ├── 0003_m3_visual.sql
    │       ├── 0004_vec_asset_filters.sql
    │       ├── 0005_content_items.sql
    │       ├── 0006_job_runner_leases.sql
    │       ├── 0007_documents_graph.sql
    │       └── 0008_frame_captions.sql
    ├── models/
    │   ├── asset.py
    │   ├── job.py             # JobStatus, Stage enums
    │   └── mcp_io.py          # IngestInput/Output, AskInput/Output, ...
    ├── handlers/
    │   ├── ingest.py          # sync-fast / async-slow branch
    │   ├── ask.py             # evidence packs + synth opt-in
    │   ├── search.py          # FTS/vector/hybrid retrieval
    │   └── status.py
    ├── pipeline/
    │   ├── runner.py          # orchestrates stages, persists state per stage
    │   ├── subprocess_util.py # SIGTERM → SIGKILL escalation
    │   └── stages/
    │       ├── fetch.py       # M1 — yt-dlp / local
    │       ├── normalize.py   # M1 — ffmpeg mezzanine + 16k mono wav
    │       ├── scene_detect.py    # M2 — PySceneDetect ContentDetector
    │       ├── transcribe.py      # M2 — onnx-asr Parakeet TDT int8 + Silero VAD
    │       ├── frame_sample.py    # M3 — scene midpoints + stride sampling
    │       ├── ocr.py             # M3 — Tesseract PSM 3
    │       ├── caption.py         # M3 — Florence-2 captions for silent scenes
    │       ├── embed.py           # M3 — SigLIP-base-patch16-256 (768-d)
    │       ├── document.py        # text extraction into content_items
    │       └── summarize.py       # deterministic per-scene summaries
    └── providers/
        ├── base.py            # ModelProvider ABC
        └── ollama.py          # request-time Ollama chat provider
```

---

## Configuration

All runtime config is via env vars (`MMRAG_*`) or `.env`. See
[.env.example](./.env.example) for the full list. The defaults are
sensible for Mac dev; Pi deployment overrides `MMRAG_OLLAMA_URL`,
`MMRAG_WORKER_CONCURRENCY`, and the data dir.

The one knob worth knowing about up front is `MMRAG_MAX_VIDEO_HEIGHT`
(default `1080`). It caps the resolution yt-dlp downloads, and it is what
decides whether on-screen text is legible at all — at 360p the pixels do not
carry it, and no amount of OCR tuning recovers it. Drop it to `360` or `480`
on bandwidth- or CPU-constrained boxes if you only care about speech.

---

## Contributing

This is a personal project, but the design is documented end-to-end (see
`docs/architecture.md` and the original planning spec) and milestones are
tracked in `bd`. The non-negotiable rules:

1. **Stay MIT-clean.** Every new dependency must be MIT, Apache-2, BSD, or
   public domain. Flag anything else before adding it.
2. **Keep the MCP surface to four tools.** Add admin endpoints to REST, not
   to MCP.
3. **One sharp tool beats five mediocre ones.** Don't bloat the surface to
   wallpaper over a missing feature.
4. **Pipeline stages stay idempotent and resumable.** Crash recovery is a
   first-class requirement, not an afterthought. `jobs.stage` reports the
   active stage; `pipeline_state_json.last_completed_stage` controls resume so
   an interrupted active stage is retried.

---

## License

[MIT](./LICENSE) © 2026 Matthew Wagner
