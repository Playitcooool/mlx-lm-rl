# Contributing

Contributions are welcome. Keep changes focused, add a regression test for
behavior changes, and update `CHANGELOG.md` for user-visible changes.

## Development

Use Apple Silicon with macOS and install the locked development environment:

```sh
uv sync --dev
```

Run the same checks as CI before opening a pull request:

```sh
uv run ruff format --check src tests
uv run ruff check src tests
uv run python -m unittest discover -v
uv build
```

This project is intended to remain easy to upstream into `mlx-lm`. Prefer its
existing APIs and patterns, avoid unrelated dependencies or abstractions, and
keep commits independently reviewable.
