# Contributing to Wisp

## Local Development Setup

1. Start infrastructure containers:
   ```bash
   docker compose up -d postgres valkey litellm
   ```
2. Install backend dependencies in a Python 3.11+ virtual environment:
   ```bash
   cd backend
   pip install -e ".[dev]"
   ```
3. Run database migrations:
   ```bash
   alembic upgrade head
   ```

## Code Quality Checks

Before opening a pull request, make sure all checks pass:

```bash
cd backend
ruff check app tests
pytest -m "not integration"
```

For frontend changes:

```bash
cd console
npm ci && npm run build
```

## Pull Request Guidelines

- Keep PRs focused on a single feature or bug fix.
- Add or update unit tests for every backend behavior change.
- Never commit `.env` files, API keys, or database dumps.
- Keep documentation and UI copy 100% literal to what the code executes.
