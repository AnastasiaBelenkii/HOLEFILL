# /goal - HoleFill Remote-Only Inference Retrofit

/goal: Modify the existing HoleFill codebase so the app can run in a resource-constrained
environment where no model weights are present locally. Read `SPEC.md`, `README.md`,
`GOAL.md`, and `server/fill_server.py` first. Preserve the current UI and API contract,
but add a remote-only inference path for every backend function that currently requires
loading a local model.

## Current Constraint
`server/fill_server.py` already uses remote Anthropic calls for `abduction`, target-model
forward verification, and judging. The remaining local-model dependency is the `fim`
operator:

- `op_fim(...)`
- `_op_fim_transformers(...)`
- `_load_fim_bundle(...)`
- helpers coupled to local tokenizer/model generation

The goal is not to redesign HoleFill. Keep the same `/fill` request/response shape and
same direction semantics. The change is to make `fim` usable without `transformers`,
`torch`, a GPU, or downloaded weights.

## Implementation Requirements
1. Add an explicit inference mode/config switch.
   - Remote-only must be the default behavior. If `FIM_BACKEND` is unset, the server must
     behave exactly as if `FIM_BACKEND=remote`.
   - Suggested env vars:
     - `FIM_BACKEND` with allowed values `remote`, `local`, `stub`; default `remote`.
     - `REMOTE_FIM_BASE_URL`
     - `REMOTE_FIM_API_KEY`
     - `REMOTE_FIM_MODEL`
     - `REMOTE_FIM_PROVIDER=openai_compatible`
   - Keep local `transformers` support only behind `FIM_BACKEND=local`, if practical.
   - In remote/stub mode, importing `server/fill_server.py` must not import `torch` or
     `transformers`.

2. Implement remote FIM generation.
   - Build the same FIM prompt from `prefix` and `suffix`:
     `<fim-prefix>{prefix}<fim-suffix>{suffix}<fim-middle>`
   - Reuse the existing sentinel-token override env vars:
     `FIM_PREFIX_TOKEN`, `FIM_SUFFIX_TOKEN`, `FIM_MIDDLE_TOKEN`.
   - Send the prompt to a remote text-generation endpoint and request `n` diverse samples.
   - Prefer an OpenAI-compatible API shape so the remote backend can be vLLM, TGI with an
     adapter, a hosted provider, or another gateway.
   - Preserve `FIM_TEMPERATURE`, `FIM_TOP_P`, and `max_tokens`.
   - Clean generated middles with the existing stop-token logic.
   - Return exactly `n` candidates using `_ensure_count(...)`.

3. Keep all existing research behavior intact.
   - `direction` is still derived only from empty `prefix` / `suffix`.
   - `fim` must still support forward, backward, and infill from one FIM prompt format.
   - `abduction` remains selectable and remote.
   - Verification still returns `verify_score` and `fwd` for every candidate.
   - Candidate metadata still includes `{model, operator}`; for remote FIM, report
     `REMOTE_FIM_MODEL` or the configured remote model name.

4. Make local heavyweight dependencies optional.
   - Split requirements into lightweight and local-model extras, or document both clearly.
   - A constrained install should only need FastAPI, Uvicorn, Pydantic, Anthropic, and the
     HTTP client used for remote FIM.
   - `pip install -r server/requirements.txt` should not force `torch` or `transformers`
     unless the file is intentionally renamed or split.

5. Update docs.
   - Update `README.md` with a "Remote-only backend" section.
   - Show the exact env vars needed to run without local weights.
   - Keep the existing smoke test, and add a remote-only smoke test using `FIM_BACKEND=stub`
     for CI/offline validation.
   - Document that real remote FIM requires a remote model endpoint that understands the
     configured FIM sentinel format.

6. Preserve fallback behavior.
   - If `ALLOW_MODEL_FALLBACK=1`, remote FIM failures can fall back to `_fallback_spans`.
   - If `ALLOW_MODEL_FALLBACK=0`, remote FIM failures should surface as `/fill` errors.
   - `FIM_BACKEND=stub` should never make network calls.

## Suggested Code Shape
- Add `FIM_BACKEND` and remote config constants near the existing model constants.
- Implement `FIM_BACKEND = os.getenv("FIM_BACKEND", "remote").lower()` or equivalent so
  ordinary startup selects remote inference.
- Change `op_fim(...)` to route:
  - `stub` -> `_fallback_spans(...)`
  - `remote` -> `_op_fim_remote(...)`
  - `local` -> existing `_op_fim_transformers(...)`
- Add `_op_fim_remote(...)` and a small remote completion helper.
- Keep `torch` and `transformers` imports inside `_load_fim_bundle(...)` only.
- Make `_model_name_for("fim")` return the active FIM model name based on backend.
- Add `/health` fields for `fim_backend`, `remote_fim_model`, and whether remote config is
  present, without exposing API keys.

## Acceptance Criteria
1. `python -m compileall server` passes in a lightweight environment without `torch` or
   `transformers` installed.
2. `FIM_BACKEND=stub VERIFY=0 uvicorn fill_server:app --port 8000` starts and `/fill`
   returns valid candidates.
3. With `FIM_BACKEND` unset and remote config set, the backend starts in remote mode without
   trying to load local model weights.
4. `POST /fill` with `operator:"fim"` uses the remote endpoint and returns candidates with
   `text`, `verify_score`, `fwd`, and `meta`.
5. `POST /fill` with `operator:"abduction"` still works as before.
6. The frontend continues to work with no changes to its request format.
7. `README.md` explains both remote-only and optional local-model modes.

## Out Of Scope
- Replacing the front end.
- Adding server-side persistence.
- Adding auth.
- Fine-tuning or hosting a model from this repo.
- Removing the existing local path if keeping it optional is simpler and does not affect
  constrained deployments.
