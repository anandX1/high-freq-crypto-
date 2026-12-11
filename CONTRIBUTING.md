# Contributing

Thanks for considering a contribution. This project benefits from careful review of its data assumptions, simulation behavior, statistical methods, tests, and documentation. Contributions are welcome from people with different levels of experience.

## Before you start

- Read the [README](README.md) and [research methodology](docs/RESEARCH_METHODOLOGY.md) to understand the project and its assumptions.
- Search existing issues and pull requests before opening a new one.
- For a large change or a change to the research methodology, open an issue first so the scope can be discussed.
- Never include API keys, account information, private data, or large raw market-data archives in an issue or pull request. Use small synthetic fixtures instead.

## Set up a development environment

The project requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/anandX1/high-freq-crypto-.git
cd high-freq-crypto-
uv sync --dev
```

Run the test suite before submitting changes:

```bash
uv run pytest -W error
```

Tests should be deterministic and should not require network access or private market data. If a change needs a new dependency, explain why in the pull request and update both `pyproject.toml` and `uv.lock`.

## Propose and submit a change

1. Open an issue for bugs, research questions, or proposed features when discussion would help.
2. Create a focused branch from `main`.
3. Make the smallest change that addresses the issue and add or update tests where behavior changes.
4. Run `uv run pytest -W error` and include the result in your pull request.
5. Open a pull request describing the motivation, the approach, and any limitations or assumptions.

Pull requests are reviewed on their merits; opening one does not guarantee that it will be merged. Be respectful, explain trade-offs, and be open to requested revisions.

## Ways to help

- Add small regression tests for timestamp normalization, missing or duplicated bars, and boundary conditions in the simulator.
- Improve explanations of point-in-time features, validation assumptions, or how to reproduce a reported result.
- Add benchmarks or diagnostics that help identify slow or fragile parts of the research pipeline.
- Review a proposed change's data assumptions and look for ways it could leak future information.

## Research and testing expectations

For changes that affect data, features, simulations, or evaluation:

- State the time availability of each input and label; prevent future information from entering features or decisions.
- Make units, timezone assumptions, fees, slippage, latency, and fill assumptions explicit.
- Prefer synthetic, minimal test cases that cover edge conditions and reproduce the behavior.
- Keep training, validation, and holdout periods separate. Do not tune against a locked holdout and then present it as untouched.
- Report negative and inconclusive results as carefully as positive results. A backtest is not evidence of future profitability.

For documentation-only or tooling changes, explain what a new contributor can now do more easily.

## Scope and conduct

This is a quantitative research and backtesting project. It does not provide financial advice or guarantee performance, and contributions should not present example strategies as proven profitable. Keep discussions constructive, focused on the work, and welcoming to contributors.
