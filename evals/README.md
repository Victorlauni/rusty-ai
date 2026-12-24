# Regression Evaluation Suite (`evals/`)

Uses `promptfoo` with **100% local deterministic assertions** (no cloud LLM-as-judge calls) targeting the local `llama-server.exe` OpenAI-compatible endpoint (`http://127.0.0.1:8080/v1`).

## Running the Gate (Phase 3+ / Phase 6)

Ensure `llama-server` is running on `127.0.0.1:8080`, then run:

```sh
npx promptfoo eval -c evals/promptfooconfig.yaml -o logs/eval-latest.json
```

Pass `logs/eval-latest.json` into `python scripts/promote_release.py --eval-report logs/eval-latest.json`. Promotion is blocked if the pass rate is below `eval_gate.min_pass_rate` (`0.90`) in `agent-release.yaml`.
