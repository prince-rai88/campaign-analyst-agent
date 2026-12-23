# Contributing

Contributions are welcome! Please keep changes focused, modular, and covered by offline unit tests.

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Running Tests

All tests run offline against `examples/sample_campaign/` with deterministic stubs:

```bash
make test
# or: PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Guidelines

- Keep deterministic arithmetic and cutoff/budget validation in Python (`analysis/`, `validation/`) rather than delegating math to the LLM.
- Never commit `.env` files, API keys, generated `outputs/`, or local caches.
- Ensure `make test` passes before opening a pull request.
