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

## Configuration

Set these in the backend environment:

```bash
export FIM_MODEL="Qwen/Qwen2.5-Coder-0.5B"
export TARGET_MODEL="claude-sonnet-5"
export JUDGE_MODEL="claude-haiku-4-5-20251001"
export DEVICE="auto"          # auto, cuda, mps, or cpu
export ANTHROPIC_API_KEY=...  # enables abduction and verification
```

`FIM_MODEL` defaults to `Qwen/Qwen2.5-Coder-0.5B`, a small Qwen coder base model
that supports fill-in-the-middle. Qwen FIM uses:

```text
<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>
```

For another model family, override the sentinel tokens if needed:

```bash
export FIM_PREFIX_TOKEN="<fim_prefix>"
export FIM_SUFFIX_TOKEN="<fim_suffix>"
export FIM_MIDDLE_TOKEN="<fim_middle>"
```

## Verification

Verification is on by default. With `ANTHROPIC_API_KEY` set, the backend runs the
target model forward and asks `JUDGE_MODEL` to score reconstruction of the fixed
side from 0 to 100. If verification is disabled or unavailable, candidates still
include `verify_score` and `fwd`; the score is `-1`, which the UI renders as a
neutral badge.

```bash
export VERIFY=0
```

## Smoke Test Without Models

This exercises the backend contract without downloading a transformer model or
calling a chat API:

```bash
cd server
FIM_MODEL=stub VERIFY=0 uvicorn fill_server:app --port 8000
curl -s -X POST http://127.0.0.1:8000/fill \
  -H 'Content-Type: application/json' \
  -d '{"prefix":"The model refused","suffix":"","n":3,"operator":"fim"}'
```

Use the real `FIM_MODEL`, `TARGET_MODEL`, `JUDGE_MODEL`, and API key for research
runs.
