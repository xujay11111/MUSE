# Contributing

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

If you are working on heavy model-serving or paper-scale workflows, install:

```bash
pip install -r requirements-full.txt
```

## Guidelines

- Keep public commits free of local absolute paths and private credentials
- Do not commit third-party datasets or large model artifacts
- Prefer small sample cases for examples and CI
- Document any new external dependency in `README.md` and `docs/datasets.md`
- Run `python3 scripts/check_release_hygiene.py` and `python3 -m pytest tests` before opening a pull request
