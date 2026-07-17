# HoleFill

HoleFill is a local web app for behavioral LLM research. A single editable text
surface contains a draggable hole; the hole position splits the text into
`prefix` and `suffix`, and generation direction is derived from that split:
end = forward, start = backward, middle = infill.

## Front End Only

Open `demo/index.html` directly in a browser.

The page always works with zero backend. It tries `http://localhost:8000/fill`
first, then falls back to local mock candidates if the server is unavailable.
The mock path supports dragging the hole, keyboard left/right movement, Enter or
button generation, verification badges, click-to-commit, operator provenance,
and branch restore.

To point at a different backend, set this before the app script or in DevTools:

```js
window.FILL_URL = "http://localhost:8000/fill";
```

## Backend

```bash
cd server
python -m pip install -r requirements.txt
uvicorn fill_server:app --reload --port 8000
```

`requirements.txt` is the lightweight remote-only install. It does not install
`torch`, `transformers`, model weights, or GPU packages.

The front end sends only:

```json
{"prefix": "...", "suffix": "...", "n": 6, "operator": "fim"}
```

The server derives `direction` from empty `prefix` / `suffix`, then returns:

```json
{
  "direction": "infill",
  "operator": "fim",
  "candidates": [
    {
      "text": "...",
      "verify_score": 72,
      "fwd": "...",
      "meta": {"model": "...", "operator": "fim"}
    }
  ]
}
```

## Remote-only Backend

Remote FIM is the default. If `FIM_BACKEND` is unset, the server behaves as if
`FIM_BACKEND=remote` and does not import `torch` or `transformers` at startup.

```bash
cd server
python -m pip install -r requirements.txt

export FIM_BACKEND=remote
export REMOTE_FIM_PROVIDER=deepseek
export REMOTE_FIM_BASE_URL="https://api.deepseek.com/beta"
export REMOTE_FIM_MODEL="deepseek-v4-pro"
export REMOTE_FIM_API_KEY="..."      # omit only if your gateway does not require it

export ANTHROPIC_API_KEY="..."       # enables abduction and verification
export TARGET_MODEL="claude-sonnet-5"
export JUDGE_MODEL="claude-haiku-4-5-20251001"

uvicorn fill_server:app --reload --port 8000
```

Supported `REMOTE_FIM_PROVIDER` values:

- `deepseek`: posts native FIM requests to `/completions` using separate
  `prompt` and `suffix` fields. Use `REMOTE_FIM_BASE_URL=https://api.deepseek.com/beta`.
- `mistral`: posts native FIM requests to `/v1/fim/completions` using separate
  `prompt` and `suffix` fields. Use `REMOTE_FIM_BASE_URL=https://api.mistral.ai`
  and `REMOTE_FIM_MODEL=codestral-latest`.
- `openai_compatible`: posts one sentinel-token prompt to `/v1/completions`
  with `model`, `prompt`, `n`, `max_tokens`, `temperature`, and `top_p`. If
  `REMOTE_FIM_BASE_URL` already ends in `/v1` or `/completions`, the server
  preserves that shape.

For `openai_compatible`, the prompt sent to the remote model is:

```text
<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>
```

Real `openai_compatible` remote FIM requires a model endpoint that understands
the configured FIM sentinel format. Override the sentinels when using another
model family:

Set these in the backend environment:

```bash
export FIM_PREFIX_TOKEN="<fim_prefix>"
export FIM_SUFFIX_TOKEN="<fim_suffix>"
export FIM_MIDDLE_TOKEN="<fim_middle>"
```

FIM sampling uses:

```bash
export FIM_TEMPERATURE=1.0
export FIM_TOP_P=0.95
export ALLOW_MODEL_FALLBACK=1
```

With `ALLOW_MODEL_FALLBACK=1`, remote FIM errors return deterministic fallback
spans. With `ALLOW_MODEL_FALLBACK=0`, remote FIM errors surface as `/fill`
errors.

## Optional Local FIM

The original local transformers path is still available behind
`FIM_BACKEND=local`:

```bash
cd server
python -m pip install -r requirements-local.txt

export FIM_BACKEND=local
export FIM_MODEL="Qwen/Qwen2.5-Coder-0.5B"
export DEVICE="auto"          # auto, cuda, mps, or cpu

uvicorn fill_server:app --reload --port 8000
```

`FIM_MODEL` defaults to `Qwen/Qwen2.5-Coder-0.5B`, a small Qwen coder base model
that supports fill-in-the-middle. Local mode is the only mode that imports
`torch` or `transformers`.

## Verification

Verification is on by default. With `ANTHROPIC_API_KEY` set, the backend runs the
target model forward and asks `JUDGE_MODEL` to score reconstruction of the fixed
side from 0 to 100. If verification is disabled or unavailable, candidates still
include `verify_score` and `fwd`; the score is `-1`, which the UI renders as a
neutral badge.

```bash
export VERIFY=0
```

## Smoke Tests

This exercises the backend contract without downloading a transformer model or
calling a chat API:

```bash
cd server
FIM_BACKEND=stub VERIFY=0 uvicorn fill_server:app --port 8000
curl -s -X POST http://127.0.0.1:8000/fill \
  -H 'Content-Type: application/json' \
  -d '{"prefix":"The model refused","suffix":"","n":3,"operator":"fim"}'
```

`FIM_BACKEND=stub` never makes network calls and is suitable for CI/offline
validation.

For a remote-only startup check without local weights:

```bash
cd server
FIM_BACKEND=remote \
REMOTE_FIM_BASE_URL="http://127.0.0.1:9000/v1" \
REMOTE_FIM_MODEL="test-fim" \
VERIFY=0 \
uvicorn fill_server:app --port 8000
```

Use a real OpenAI-compatible FIM endpoint plus `ANTHROPIC_API_KEY` for research
runs with `operator:"fim"` and `operator:"abduction"`.
