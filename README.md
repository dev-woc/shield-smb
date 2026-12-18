# shield-smb 🛡️

Real-time detection of voice-cloned and AI-driven social-engineering phone
calls aimed at small businesses (fake boss/vendor payment requests,
account-takeover pretexting).

NSF SBIR candidate project (Cybersecurity & Authentication: personal
authentication and data integrity). See [docs/PRD.md](docs/PRD.md) for the
full problem statement, scope, stack, data sources, risks and milestones.

## Status

Kickoff stage — repo scaffold (uv project, pytest, ruff, CI) is in place; the
detection pipeline itself is not written yet. Build order and open questions
are tracked in Linear (team WAY) and posted in the project's Discord channel.

## Development

```
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Stack (planned)

- Python (uv), PyTorch, faster-whisper for the detection pipeline.
- Next.js on Vercel + Neon (Postgres) for the eventual web demo.
- LLM calls via the house CliProxyAPI pool.

## Boundaries

No real call recordings or real-person voice cloning without explicit,
documented consent. Only licensed/public datasets and synthetic voices.
No unmeasured metric is ever reported as measured.
