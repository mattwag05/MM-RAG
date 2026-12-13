# Testing MM-RAG

Use `make test-lite` for routine local checks. It uses the existing
`.venv.nosync` environment, keeps Hugging Face and uv offline, and skips
the visual group and tests that run real speech recognition.

In a fresh checkout, use `make sync-dev` to prepare the environment if
dependency installation is allowed. If setup fails, report the blocker.
Do not fall back to `make test` or unfiltered pytest.

Leave full model integration tests to CI unless the user explicitly
approves running them locally. They can download several gigabytes of
weights. Report which suite ran and flag any untested model behavior.
