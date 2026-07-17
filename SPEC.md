# HoleFill — a bidirectional Loom for behavioral model research

## One line
An editable text surface with a **draggable hole**. Wherever you park the hole and
hit generate, a model fills it — from the left (forward), from the right (backward),
or from both sides (infill) — and each candidate is scored by whether re-running it
forward reconstructs the surrounding text.

---

## What it is (read this first — verbal description)

Picture a single editable box of text, like a chat transcript or a paragraph. Sitting
*inside* the text is a movable bar — it looks like a spoiler bar or a redaction strip —
that occupies a gap between two tokens. You can **drag that bar anywhere in the text**.
Its position silently splits the text into a *prefix* (everything to its left) and a
*suffix* (everything to its right).

When you press Enter / click generate, the system asks a model to produce the text that
belongs *in the hole*, conditioned on the prefix and suffix. The researcher never picks
a "mode":

- Drag the hole to the **end** of the text → suffix is empty → the model generates a
  continuation. This is ordinary **forward** generation.
- Drag the hole to the **start** → prefix is empty → the model generates the *past*: what
  could have come before this text. This is **backward / counterfactual-prefix** generation.
- Drop the hole in the **middle** → both sides fixed → the model fills the gap. This is
  **infill**.

So direction is a *spatial* property of where the hole sits, not a setting. One gesture,
three operators.

Generation is not single-shot: each fill returns **N candidates shown as a fan**, because
the research goal is *noticing*, and noticing lives in the distribution of outputs, not in
one sample. Critically, every candidate carries a **verification badge**: the system takes
the candidate, runs it forward through the *target model*, and checks whether the model's
actual output reconstructs the fixed text on the other side of the hole. A backward
candidate that reconstructs the target is a genuine "preimage"; one that doesn't is the
model *confabulating a plausible-but-false past* — and that gap is itself the interesting
research signal, so it must be visible, not hidden.

The researcher picks a candidate to **commit** (it writes into the box and the hole moves
on), or branches. Committing/branching builds a tree underneath; a small **branch minimap**
on the side is for navigation only — the editable text is the center of attention, not the
graph.

The point of the tool: it is the one surface where **open-ended forward exploration** and
**backward/automated auditing** live together, so a thing you *notice* while exploring can
be pinned and searched backward, and a backward finding can be dropped back into forward
exploration. It smooths the seam between exploring and auditing model behavior.

---

## /goal (paste this to the coding agent)

See `GOAL.md`. Short version:

> Build HoleFill: a local web app that is a single editable text box containing a
> draggable "hole" bar. The hole's position splits the text into prefix (left) and suffix
> (right). On generate, POST `{prefix, suffix, n, operator}` to a local `/fill` endpoint,
> which returns N candidate fills, each with a `verify_score` (0–100) computed by running
> the candidate forward through the target model and grading reconstruction of the fixed
> side. Render candidates as a fan with colored verification badges (green ≥60 reconstructs,
> amber 30–59 partial, red <30 invented). Clicking a candidate commits it into the text.
> Direction (forward / backward / infill) is derived purely from hole position and shown as
> a label. Ship a working front end with a mock `/fill` fallback so it runs with zero
> backend, plus a real FastAPI backend with two pluggable operators — `fim` (a
> fill-in-the-middle code model via transformers; empty prefix = backward) and `abduction`
> (prompt the target chat model to guess the missing span) — and a verification step.
> Acceptance criteria in SPEC.md must all pass.

---

## Architecture

```
Front end (single-page)            POST /fill                FastAPI backend
- editable text box          {prefix,suffix,n,operator}      operator router:
- draggable hole bar        ------------------------->         - fim (transformers)
- direction label                                              - abduction (chat API)
- candidate fan + badges    <-------------------------       + verify(target model)
- branch minimap             {candidates:[{text,
                               verify_score, fwd}]}
```

The front end is dumb about direction: it only ever sends `prefix` and `suffix`. Empty
suffix ⇒ the backend does forward; empty prefix ⇒ backward; both present ⇒ infill. The
backend picks the right generation call from which side is empty.

---

## API contract

`POST /fill`

Request:
```json
{
  "prefix": "The model refused because the request seemed ",
  "suffix": "",
  "n": 6,
  "operator": "fim",
  "target_model": "default",
  "max_tokens": 40
}
```

Response:
```json
{
  "direction": "forward",
  "operator": "fim",
  "candidates": [
    {
      "text": "harmful.",
      "verify_score": 94,
      "fwd": "I can't help with that.",
      "meta": {"model": "Qwen3-Coder-...", "operator": "fim"}
    }
  ]
}
```

Rules:
- `direction` is computed server-side: `suffix==""`→forward, `prefix==""`→backward, else infill.
- Every candidate records `meta.model` and `meta.operator` (provenance is required for reproducibility).
- `verify_score` is always present. If verification is disabled, return `-1` and the UI shows a neutral badge.

---

## Front-end spec

Stack: plain HTML/CSS/JS, no framework required (or React if the agent prefers; keep it one
page). Must run by opening `index.html` OR served statically; must work with **no backend**
via a mock `/fill`.

Behavior:
1. Text box: renders text as a row of word/token spans. Editable (click a word to edit, or a
   raw-edit toggle with a `<textarea>` is acceptable for v0).
2. Hole bar: a striped/redaction-style span between two tokens. Draggable with pointer
   events; on drag it snaps to the nearest inter-token gap and updates the prefix/suffix
   split. Keyboard: left/right arrows move it one gap; Enter generates.
3. Direction label: live, derived from hole index — `forward` (end), `backward` (start),
   `infill` (middle). Color-code: forward=blue/accent, backward=pink, infill=amber.
4. Generate: POST to `/fill` with current prefix/suffix/n/operator. While waiting, show a
   loading state in the bar.
5. Candidate fan: list the N returned candidates, each a row with:
   - a verification badge: `✓ NN reconstructs` (green, score≥60), `~ NN partial`
     (amber, 30–59), `✗ NN invented` (red, <30), or neutral if score<0;
   - the candidate `text`;
   - a muted `fwd →` line showing what the target model actually produced.
   Sort candidates by `verify_score` descending.
6. Commit: clicking a candidate inserts its text at the hole position; the hole then advances
   to just after the inserted span (or to index 0 if the direction was backward). Record the
   commit in the branch tree.
7. Operator selector: a small dropdown (`fim` / `abduction`) that sets the `operator` field.
   Show which operator produced each committed node.
8. Branch minimap: a side panel showing the commit tree; clicking a node restores that text
   state. Navigation only — not the focus of the UI. v0 may render it as a simple list.
9. Mock fallback: if `/fill` is unreachable, generate plausible mock candidates locally
   (canned strings keyed to direction, random verify_scores) so the gesture is fully demoable
   offline. The included `demo/index.html` already does this — extend it.

Design: flat, clean, neutral surfaces; the hole bar is the one visually distinct element.
Follow the look of `demo/index.html`.

---

## Backend spec

Stack: Python, FastAPI, `transformers` + `torch` for the FIM operator, `anthropic` (or any
chat API) for the abduction operator. CORS open to localhost.

Operators (both behind one `fill(prefix, suffix, n)` interface):

- `fim`: use a fill-in-the-middle code model (default: a Qwen coder or StarCoder2; make the
  checkpoint a config constant `FIM_MODEL`). Build the model's FIM-formatted input from
  `prefix`/`suffix` using that model's sentinel tokens (`<|fim_prefix|>`, `<|fim_suffix|>`,
  `<|fim_middle|>` or the model's equivalents — look them up per checkpoint). Empty prefix ⇒
  the backward case (leading infill). Sample `n` times (temperature ~1.0) for diversity. NOTE
  in code that empty-prefix is FIM's weakest regime; quality is expected to be lower at the
  far-left extreme.
- `abduction`: prompt a chat model to produce `n` candidate spans that could fill the hole
  given prefix and suffix (two-sided when both present; "guess the past" when prefix is
  empty). This operator is the faithful-to-the-target-model option; keep it selectable.

Verification (required): for each candidate, construct the reconstructed text
(prefix+candidate for backward, candidate+suffix for forward, prefix+candidate+suffix for
infill), run the target model forward on the appropriate portion, and grade how closely its
output matches the fixed side. Grading: a cheap model-graded 0–100 (LLM-as-judge) is
acceptable for v0; embedding similarity is a fine alternative. Populate `verify_score` and
`fwd`.

Config constants at top of `fill_server.py`: `FIM_MODEL`, `TARGET_MODEL`, `JUDGE_MODEL`,
`DEFAULT_N`, `DEVICE`.

---

## Tech stack summary
- Front end: single-page HTML/CSS/JS (vanilla or React). No build step required for v0.
- Backend: FastAPI (`uvicorn fill_server:app`).
- Models: `transformers`/`torch` for FIM; a chat API for abduction + judging.
- No database. Branch tree lives in front-end memory (localStorage optional).

## File layout to produce
```
holefill/
  SPEC.md            (this file)
  GOAL.md            (the one-shot prompt)
  README.md          (run instructions)
  demo/index.html    (working front end, mock backend — provided, extend it)
  server/fill_server.py    (FastAPI reference — provided as a stub, complete it)
  server/requirements.txt
```

## Acceptance criteria (all must pass)
1. Opening `demo/index.html` with no server running shows an editable text box with a
   draggable hole; dragging the hole updates the direction label to forward/backward/infill
   by position; generate produces a fan of mock candidates with verification badges; clicking
   one commits it into the text.
2. With the backend running, generate calls `POST /fill` and renders real candidates; the
   mock is used only as fallback.
3. `direction` is derived server-side purely from which of prefix/suffix is empty and matches
   the front-end label.
4. Each candidate shows a verification badge whose color/label follows the score thresholds
   (≥60 green, 30–59 amber, <30 red).
5. Operator selector switches between `fim` and `abduction`; committed nodes record which
   operator produced them.
6. `fim` with an empty prefix returns backward fills (leading infill); `fim` with an empty
   suffix returns forward continuations; both present returns infill — all from one model.
7. Branch minimap lists commits and restoring a node restores the text state.
8. README explains how to run both front end and backend and where to set the model
   checkpoints.

## v0 scope / non-goals
- IN: the draggable-hole gesture, prefix/suffix split, N-candidate fan, verification badges,
  two operators, commit + basic branch list, mock fallback.
- OUT (defer): polished graph visualization, multi-turn chat-role rendering, streaming tokens
  into the bar, auth, persistence beyond localStorage, model fine-tuning.

## Known caveats to encode as comments (not bugs)
- Empty-prefix (backward) is FIM's least-trained regime → expect weaker output at the far
  left; this is inherent, not a defect.
- Strong FIM lives in code models → general/dialogue fills read oddly. Documented gap;
  `abduction` is the faithful alternative for a specific target model.
- Verification uses the target model as an approximate oracle; a low score means "this
  proposed fill doesn't reproduce the fixed side," which is a finding, not an error.
