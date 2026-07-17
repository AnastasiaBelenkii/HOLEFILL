# /goal — HoleFill (paste this whole file to your coding agent)

/ goal: Build **HoleFill**, a local web app for behavioral LLM research. Read `SPEC.md`
in full first; it is the source of truth and its acceptance criteria must all pass. Then
finish the two provided starter files (`demo/index.html`, `server/fill_server.py`) into a
working app. Do not redesign the concept — implement the spec.

## The core idea in one sentence
A single editable text box contains a **draggable "hole" bar**; the hole's position splits
the text into a prefix (left) and suffix (right), and a model fills the hole — forward when
the hole is at the end, backward when it's at the start, infill when it's in the middle —
with each candidate scored by whether re-running it forward reconstructs the fixed side.

## Build order (do these in sequence, verify each before moving on)
1. **Front end, mock only.** Extend `demo/index.html` so it fully satisfies acceptance
   criterion #1 with NO backend: editable text, a draggable hole that snaps to token gaps,
   a live direction label derived from hole position, a Generate action that returns a fan
   of N mock candidates with verification badges (green/amber/red by score), and click-to-
   commit that writes the fill into the text and advances the hole. Confirm it works by
   opening the file directly in a browser.
2. **Backend skeleton.** Complete `server/fill_server.py`: FastAPI app, `POST /fill`,
   CORS open to localhost, `direction` derived server-side from which of prefix/suffix is
   empty, response shape exactly per SPEC. Stub the operators to return fixed strings first;
   confirm the front end switches from mock to real responses when the server is up.
3. **`fim` operator.** Wire a fill-in-the-middle code model via `transformers` (default
   checkpoint in the `FIM_MODEL` constant — pick a currently-available FIM code model such
   as a Qwen coder or StarCoder2 and use ITS sentinel-token format). Empty prefix = leading
   infill = the backward case. Sample n times at temperature ~1.0 for diversity.
4. **Verification.** For each candidate, run the target model (`TARGET_MODEL`) forward on the
   reconstructed text and grade reconstruction of the fixed side 0–100 (LLM-as-judge via
   `JUDGE_MODEL` is fine). Populate `verify_score` and `fwd`. This is the feature that makes
   the tool a research instrument — do not skip it.
5. **`abduction` operator + selector.** Add the chat-model abduction operator and the
   front-end dropdown that chooses between `fim` and `abduction`. Record the producing
   operator on each committed node.
6. **Branch list.** Commits build a tree in front-end memory; a side list lets you restore a
   prior text state.

## Hard requirements (from SPEC — restated so you don't miss them)
- Direction is NEVER a user setting; it is derived from hole position / empty side. The front
  end sends only `{prefix, suffix, n, operator}`.
- One model does all three directions via FIM; there is NO separate reverse model. Backward =
  empty-prefix infill.
- Every candidate ALWAYS carries a `verify_score` and a `fwd` string. Badges follow the
  thresholds: ≥60 green "reconstructs", 30–59 amber "partial", <30 red "invented", <0 neutral.
- The app must run offline via the mock fallback (criterion #1) before any model is wired.
- Keep provenance: each candidate/committed node records `{model, operator}`.

## Definition of done
All 8 acceptance criteria in SPEC.md pass, `README.md` explains how to run front end and
backend and where to set `FIM_MODEL` / `TARGET_MODEL` / `JUDGE_MODEL`, and the mock path works
with zero backend. Encode the three "known caveats" from SPEC as code comments, not TODOs to
fix — they are inherent properties, not bugs.

## Explicitly out of scope for v0
Polished graph UI, chat-role rendering, token streaming into the bar, auth, server-side
persistence, any model fine-tuning. Don't gold-plate; ship the gesture + verification loop.
