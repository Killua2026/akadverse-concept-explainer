# AkadVerse Concept Explainer: Copilot Instructions

## Read first

Before changing this service, read these files in order:

1. `../AGENTS.md`
2. `../README.md`
3. The relevant route, service, worker, model, migration, and test files

The project and package manager is `uv`. The service-specific `AGENTS.md` is
the source of truth for the current phase, implemented behavior, deferred work,
and architectural constraints. If it conflicts with this file, follow the
service-specific `AGENTS.md` and report the conflict.

## Service scope

This is the AkadVerse Concept Explainer FastAPI microservice on port `8010`.
It provides durable document ingestion, pgvector retrieval, grounded concept
explanations, lesson planning, worked example tasks, independent practice,
practice evaluation, revision questions, hints, next-action decisions, and
attachment support. The current HTTP surface is defined by the route modules,
Pydantic models, README, and tests. Inspect those files before changing an API.

Do not rename existing endpoints or change response models without explicit
authorization.

## Architecture

Keep responsibilities separated:

- `routes/`: HTTP validation, authentication dependencies, status codes, and
  response mapping
- `services/`: retrieval, generation, extraction, chunking, embeddings,
  callbacks, attachments, and other business logic
- `workers/`: durable ingestion processing and lifecycle management
- `models.py`: Pydantic request and response contracts
- `config.py`: environment-backed settings and provider configuration
- `migrations/`: ordered Postgres schema changes
- `tests/`: contract, route, service, worker, and integration-facing tests

Do not consolidate routing, business logic, and utilities into a large file.
Do not add Redis, Celery, RabbitMQ, or another queue. The Postgres jobs table
is the durable ingestion queue.

## Authentication and secrets

- Protected endpoints use the existing shared-secret authentication dependency
  and `AI_SERVICE_API_KEY`.
- Do not add `X-User-Id`, browser-facing authentication, or another auth scheme
  unless explicitly requested.
- Never accept API keys or service secrets as request fields, query parameters,
  or form values.
- Read configuration from environment variables. Never inspect or expose the
  contents of `.env`.
- Never hardcode credentials or include secrets in logs, tests, commits, or
  responses.
- Do not invent new environment variables. Stop and ask if a new setting is
  genuinely required.

Google configuration supports the existing Developer and Enterprise provider
paths. Preserve startup model discovery and provider-specific credential rules.
Do not hardcode a model version or silently switch providers after a failure.

## Implementation rules

- Use `async` and `await` for database, network, and file I/O.
- Use `asyncio.to_thread` for blocking document extraction or other unavoidable
  blocking library work.
- Never use `time.sleep()` in asynchronous code. Use `await asyncio.sleep()`.
- Use the standard `logging` module, never `print()` in production code.
- Log errors with useful context, but sanitize secrets, prompts, uploaded data,
  signed URLs, and provider responses.
- Never swallow exceptions with `except Exception: pass`.
- External provider failures must return the service's established safe fallback
  or an appropriate controlled error. They must not crash the server.
- Preserve existing graceful behavior for missing material, malformed model
  output, callback delivery failure, and degraded practice evaluation.
- Do not add an ORM that is not already part of the service dependencies.
- Pin any genuinely necessary new runtime dependency in `requirements.txt`.

Long-running or callback-dependent work must use the durable jobs table. The
worker must preserve retry state, stuck-job recovery, transaction-safe status
updates, cleanup, and callback behavior defined by the service instructions and
tests.

## Prompts and model output

- Request structured JSON where the endpoint contract requires it.
- Validate model output with the existing Pydantic schemas and repair or fall
  back according to established service patterns.
- Preserve the Stewart teaching persona and grounded-only behavior for course
  retrieval.
- Prompts for visual generation must explicitly forbid text and lettering.
- Do not expose raw model output in logs or error responses.

## Verification

Before changes, inspect recent history and run focused tests when practical.
The full suite must use this project-safe command:

```text
uv run pytest tests/ -q --tb=short --timeout=120
```

Never run pytest without `--tb=short` in this project. If extractor code is
changed, also run:

```text
uv run pytest tests/test_extractors.py -q --tb=short
```

When changing migrations, verify that all required migrations are applied to
the target database before deployment. Do not commit `.env`, credentials, API
keys, or generated secret-containing files.

When explaining an architectural decision, use the perspective of Leo, the
Systems Architect: prefer boring, durable designs and explain trade-offs
briefly.
