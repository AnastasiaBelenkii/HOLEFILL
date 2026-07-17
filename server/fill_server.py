"""
HoleFill backend.

Run from this directory:

    uvicorn fill_server:app --reload --port 8000

POST /fill accepts {prefix, suffix, n, operator}. Direction is derived from the
empty side: suffix empty -> forward, prefix empty -> backward, both present -> infill.
"""

from __future__ import annotations

import json
import os
import re
import sys
from functools import lru_cache
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---- config --------------------------------------------------------------------

# Qwen2.5-Coder base models are available in small local sizes and support FIM.
# The Qwen team documents the FIM prompt as:
# <|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>
FIM_MODEL = os.getenv("FIM_MODEL", "Qwen/Qwen2.5-Coder-0.5B")
FIM_BACKEND = os.getenv("FIM_BACKEND", "remote").strip().lower()
if FIM_BACKEND not in {"remote", "local", "stub"}:
    raise RuntimeError("FIM_BACKEND must be one of: remote, local, stub")

REMOTE_FIM_PROVIDER = os.getenv("REMOTE_FIM_PROVIDER", "openai_compatible").strip().lower().replace("-", "_")
REMOTE_FIM_PROVIDERS = {"openai_compatible", "deepseek", "mistral"}
REMOTE_FIM_BASE_URL = os.getenv("REMOTE_FIM_BASE_URL", "").strip().rstrip("/")
REMOTE_FIM_API_KEY = os.getenv("REMOTE_FIM_API_KEY", "")
REMOTE_FIM_MODEL = os.getenv("REMOTE_FIM_MODEL", FIM_MODEL).strip()
REMOTE_FIM_TIMEOUT = float(os.getenv("REMOTE_FIM_TIMEOUT", "60"))

TARGET_MODEL = os.getenv("TARGET_MODEL", "claude-sonnet-5")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-haiku-4-5-20251001")
DEFAULT_N = int(os.getenv("DEFAULT_N", "6"))
DEVICE = os.getenv("DEVICE", "auto")

MAX_N = int(os.getenv("MAX_N", "12"))
VERIFY = os.getenv("VERIFY", "1").lower() not in {"0", "false", "no", "off"}
ALLOW_MODEL_FALLBACK = os.getenv("ALLOW_MODEL_FALLBACK", "1").lower() not in {
    "0",
    "false",
    "no",
    "off",
}
FIM_TEMPERATURE = float(os.getenv("FIM_TEMPERATURE", "1.0"))
FIM_TOP_P = float(os.getenv("FIM_TOP_P", "0.95"))
TRUST_REMOTE_CODE = os.getenv("TRUST_REMOTE_CODE", "0").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
FIM_PREFIX_TOKEN = os.getenv("FIM_PREFIX_TOKEN")
FIM_SUFFIX_TOKEN = os.getenv("FIM_SUFFIX_TOKEN")
FIM_MIDDLE_TOKEN = os.getenv("FIM_MIDDLE_TOKEN")
FIM_USE_CHAT_TEMPLATE = os.getenv("FIM_USE_CHAT_TEMPLATE", "auto").lower()

# Caveat: strong off-the-shelf FIM is concentrated in code models. General prose
# and dialogue fills can sound code-model-ish; abduction is the faithful option
# when the target model is a chat/dialogue model.

app = FastAPI(title="HoleFill")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)


Direction = Literal["forward", "backward", "infill"]
Operator = Literal["fim", "abduction"]


class FillReq(BaseModel):
    prefix: str = ""
    suffix: str = ""
    n: int = Field(DEFAULT_N, ge=1, le=MAX_N)
    operator: Operator = "fim"
    target_model: str | None = None
    max_tokens: int = Field(40, ge=1, le=512)


def direction_of(prefix: str, suffix: str) -> Direction:
    if suffix.strip() == "":
        return "forward"
    if prefix.strip() == "":
        return "backward"
    return "infill"


def _clamp_n(n: int) -> int:
    return max(1, min(int(n or DEFAULT_N), MAX_N))


def _join_span(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    if left[-1].isspace() or right[0].isspace() or right[0] in ".,;:!?)]}":
        return left + right
    return left + " " + right


def _model_name_for(operator: Operator) -> str:
    if operator != "fim":
        return TARGET_MODEL
    return _active_fim_model_name()


def _active_fim_model_name() -> str:
    if FIM_BACKEND == "remote":
        return REMOTE_FIM_MODEL or "remote-fim"
    if FIM_BACKEND == "stub":
        return "stub"
    return FIM_MODEL


# ---- FIM operator --------------------------------------------------------------


def op_fim(prefix: str, suffix: str, n: int, max_tokens: int) -> list[str]:
    """
    Fill the hole with one FIM model in all directions.

    Caveat: empty-prefix FIM is the weakest regime because code FIM models see
    less leading-infill data than middle-infill data. Lower-quality far-left
    backward candidates are expected behavior, not a server defect.
    """

    n = _clamp_n(n)
    if FIM_BACKEND == "stub":
        return _fallback_spans(prefix, suffix, n, "fim")

    try:
        if FIM_BACKEND == "remote":
            return _op_fim_remote(prefix, suffix, n, max_tokens)
        return _op_fim_transformers(prefix, suffix, n, max_tokens)
    except Exception as exc:  # pragma: no cover - depends on remote/local runtime
        if not ALLOW_MODEL_FALLBACK:
            raise
        print(f"HoleFill FIM fallback: {exc}", file=sys.stderr)
        return _fallback_spans(prefix, suffix, n, "fim")


def _op_fim_remote(prefix: str, suffix: str, n: int, max_tokens: int) -> list[str]:
    raw_texts = _remote_fim_complete(prefix=prefix, suffix=suffix, n=n, max_tokens=max_tokens)
    cleaned = [_clean_generated_middle(text) for text in raw_texts]
    return _ensure_count(cleaned, prefix, suffix, n, "fim")


def _remote_fim_complete(*, prefix: str, suffix: str, n: int, max_tokens: int) -> list[str]:
    _require_remote_fim_config()

    if REMOTE_FIM_PROVIDER == "openai_compatible":
        prompt = _fim_prompt(
            prefix,
            suffix,
            tokenizer=None,
            model_name=_active_fim_model_name(),
            use_chat_template=False,
        )
        return _remote_fim_post_once(
            _remote_openai_completions_url(),
            {
                "model": REMOTE_FIM_MODEL,
                "prompt": prompt,
                "n": n,
                "max_tokens": max_tokens,
                "temperature": FIM_TEMPERATURE,
                "top_p": FIM_TOP_P,
                "stream": False,
            },
        )

    if REMOTE_FIM_PROVIDER == "deepseek":
        return _remote_fim_post_repeated(
            _remote_deepseek_completions_url(),
            _remote_native_fim_payload(prefix, suffix, max_tokens),
            n,
        )

    if REMOTE_FIM_PROVIDER == "mistral":
        return _remote_fim_post_repeated(
            _remote_mistral_fim_url(),
            _remote_native_fim_payload(prefix, suffix, max_tokens),
            n,
        )

    supported = ", ".join(sorted(REMOTE_FIM_PROVIDERS))
    raise RuntimeError(f"Unsupported REMOTE_FIM_PROVIDER={REMOTE_FIM_PROVIDER!r}; expected one of: {supported}")


def _require_remote_fim_config() -> None:
    if REMOTE_FIM_PROVIDER not in REMOTE_FIM_PROVIDERS:
        supported = ", ".join(sorted(REMOTE_FIM_PROVIDERS))
        raise RuntimeError(f"Unsupported REMOTE_FIM_PROVIDER={REMOTE_FIM_PROVIDER!r}; expected one of: {supported}")
    if not REMOTE_FIM_BASE_URL:
        raise RuntimeError("REMOTE_FIM_BASE_URL is required when FIM_BACKEND=remote")
    if not REMOTE_FIM_MODEL:
        raise RuntimeError("REMOTE_FIM_MODEL is required when FIM_BACKEND=remote")


def _remote_native_fim_payload(prefix: str, suffix: str, max_tokens: int) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": REMOTE_FIM_MODEL,
        "prompt": prefix,
        "max_tokens": max_tokens,
        "temperature": FIM_TEMPERATURE,
        "top_p": FIM_TOP_P,
        "stream": False,
    }
    if suffix:
        payload["suffix"] = suffix
    return payload


def _remote_fim_post_repeated(url: str, payload: dict[str, Any], n: int) -> list[str]:
    texts: list[str] = []
    for _ in range(n):
        texts.extend(_remote_fim_post_once(url, dict(payload)))
        if len(texts) >= n:
            break
    return texts


def _remote_fim_post_once(url: str, payload: dict[str, Any]) -> list[str]:
    import httpx

    response = httpx.post(
        url,
        headers=_remote_fim_headers(),
        json=payload,
        timeout=REMOTE_FIM_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    return _remote_fim_texts(data)


def _remote_fim_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if REMOTE_FIM_API_KEY:
        headers["Authorization"] = f"Bearer {REMOTE_FIM_API_KEY}"
    return headers


def _remote_fim_texts(data: Any) -> list[str]:
    if not isinstance(data, dict):
        raise RuntimeError("Remote FIM response was not a JSON object")

    choices = data.get("choices")
    if not isinstance(choices, list):
        raise RuntimeError("Remote FIM response did not include a choices array")

    texts: list[str] = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        text = choice.get("text")
        if text is None:
            message = choice.get("message")
            if isinstance(message, dict):
                text = message.get("content")
                if isinstance(text, list):
                    text = "".join(
                        str(part.get("text", ""))
                        for part in text
                        if isinstance(part, dict) and part.get("type") in {None, "text"}
                    )
        if text is not None:
            texts.append(str(text))
    return texts


def _remote_openai_completions_url() -> str:
    if REMOTE_FIM_BASE_URL.endswith("/completions"):
        return REMOTE_FIM_BASE_URL
    if REMOTE_FIM_BASE_URL.endswith("/v1"):
        return f"{REMOTE_FIM_BASE_URL}/completions"
    return f"{REMOTE_FIM_BASE_URL}/v1/completions"


def _remote_deepseek_completions_url() -> str:
    if REMOTE_FIM_BASE_URL.endswith("/completions"):
        return REMOTE_FIM_BASE_URL
    if REMOTE_FIM_BASE_URL == "https://api.deepseek.com":
        return f"{REMOTE_FIM_BASE_URL}/beta/completions"
    return f"{REMOTE_FIM_BASE_URL}/completions"


def _remote_mistral_fim_url() -> str:
    if REMOTE_FIM_BASE_URL.endswith("/fim/completions"):
        return REMOTE_FIM_BASE_URL
    if REMOTE_FIM_BASE_URL.endswith("/v1"):
        return f"{REMOTE_FIM_BASE_URL}/fim/completions"
    return f"{REMOTE_FIM_BASE_URL}/v1/fim/completions"


def _remote_fim_configured() -> bool:
    return bool(
        REMOTE_FIM_PROVIDER in REMOTE_FIM_PROVIDERS
        and REMOTE_FIM_BASE_URL
        and REMOTE_FIM_MODEL
    )


def _op_fim_transformers(prefix: str, suffix: str, n: int, max_tokens: int) -> list[str]:
    tokenizer, model, torch_module = _load_fim_bundle()
    prompt = _fim_prompt(prefix, suffix, tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt")

    device = _first_model_device(model)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]
    eos_token_id = _eos_token_ids(tokenizer)

    with torch_module.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=FIM_TEMPERATURE,
            top_p=FIM_TOP_P,
            num_return_sequences=n,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=eos_token_id or tokenizer.eos_token_id,
        )

    texts: list[str] = []
    for seq in outputs:
        raw = tokenizer.decode(seq[input_len:], skip_special_tokens=False)
        cleaned = _clean_generated_middle(raw)
        if cleaned:
            texts.append(cleaned)

    return _ensure_count(texts, prefix, suffix, n, "fim")


@lru_cache(maxsize=1)
def _load_fim_bundle() -> tuple[Any, Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(FIM_MODEL, trust_remote_code=TRUST_REMOTE_CODE)
    model_kwargs: dict[str, Any] = {"trust_remote_code": TRUST_REMOTE_CODE}

    resolved_device = _resolve_device(torch)
    if resolved_device == "auto":
        model_kwargs.update({"device_map": "auto", "torch_dtype": "auto"})
    else:
        model_kwargs["torch_dtype"] = torch.float32 if resolved_device == "cpu" else "auto"

    model = AutoModelForCausalLM.from_pretrained(FIM_MODEL, **model_kwargs).eval()
    if resolved_device != "auto":
        model.to(resolved_device)

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model, torch


def _resolve_device(torch_module: Any) -> str:
    if DEVICE == "auto":
        return "auto"
    if DEVICE == "cuda" and not torch_module.cuda.is_available():
        return "cpu"
    if DEVICE == "mps":
        mps = getattr(torch_module.backends, "mps", None)
        if not (mps and mps.is_available()):
            return "cpu"
    return DEVICE


def _first_model_device(model: Any) -> Any:
    return next(model.parameters()).device


def _fim_prompt(
    prefix: str,
    suffix: str,
    tokenizer: Any | None,
    *,
    model_name: str | None = None,
    use_chat_template: bool = True,
) -> str:
    pre, suf, mid = _fim_tokens(model_name)
    raw = f"{pre}{prefix}{suf}{suffix}{mid}"

    if tokenizer is None or not use_chat_template:
        return raw

    use_chat = FIM_USE_CHAT_TEMPLATE
    if use_chat == "auto":
        name = (model_name or FIM_MODEL).lower()
        use_chat_template = bool(getattr(tokenizer, "chat_template", None)) and (
            "instruct" in name or "qwen3-coder" in name
        )
    else:
        use_chat_template = use_chat in {"1", "true", "yes", "on"}

    if not use_chat_template:
        return raw

    messages = [
        {"role": "system", "content": "You are a code completion assistant."},
        {"role": "user", "content": raw},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _fim_tokens(model_name: str | None = None) -> tuple[str, str, str]:
    if FIM_PREFIX_TOKEN and FIM_SUFFIX_TOKEN and FIM_MIDDLE_TOKEN:
        return FIM_PREFIX_TOKEN, FIM_SUFFIX_TOKEN, FIM_MIDDLE_TOKEN

    name = (model_name or FIM_MODEL).lower()
    if "starcoder" in name or "bigcode" in name:
        return "<fim_prefix>", "<fim_suffix>", "<fim_middle>"
    return "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"


def _eos_token_ids(tokenizer: Any) -> list[int]:
    ids: set[int] = set()
    for token in [
        tokenizer.eos_token,
        "<|endoftext|>",
        "<|im_end|>",
        "<|file_sep|>",
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|fim_middle|>",
        "<fim_prefix>",
        "<fim_suffix>",
        "<fim_middle>",
    ]:
        if not token:
            continue
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None:
            continue
        unk = getattr(tokenizer, "unk_token_id", None)
        if unk is not None and token_id == unk:
            continue
        ids.add(int(token_id))
    return sorted(ids)


def _clean_generated_middle(text: str) -> str:
    stop_strings = [
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|fim_middle|>",
        "<fim_prefix>",
        "<fim_suffix>",
        "<fim_middle>",
        "<|endoftext|>",
        "<|im_end|>",
        "<|file_sep|>",
    ]
    out = text.replace("\r\n", "\n")
    for stop in stop_strings:
        idx = out.find(stop)
        if idx >= 0:
            out = out[:idx]
    out = re.sub(r"^\s*```[A-Za-z0-9_-]*\n?", "", out)
    out = re.sub(r"\n?```\s*$", "", out)
    return out.strip()


# ---- abduction operator --------------------------------------------------------


def op_abduction(prefix: str, suffix: str, n: int, max_tokens: int) -> list[str]:
    n = _clamp_n(n)
    if not _anthropic_available():
        return _fallback_spans(prefix, suffix, n, "abduction")

    direction = direction_of(prefix, suffix)
    user = f"""
Return exactly {n} diverse candidate spans for a HoleFill research tool.

Direction: {direction}
Prefix:
{prefix or "[empty]"}

Suffix:
{suffix or "[empty]"}

Rules:
- Return JSON only: an array of strings.
- Each string is only the missing span, not the full reconstruction.
- If the prefix is empty, infer plausible text that could precede the suffix.
- If the suffix is empty, continue the prefix.
- If both sides are present, bridge them.
""".strip()

    try:
        raw = _anthropic_complete(
            model=TARGET_MODEL,
            system="You generate missing spans for behavioral language-model research.",
            user=user,
            max_tokens=max(128, min(2048, n * max_tokens * 3)),
            temperature=0.9,
        )
        return _ensure_count(_parse_candidate_list(raw), prefix, suffix, n, "abduction")
    except Exception as exc:  # pragma: no cover - depends on external API
        if not ALLOW_MODEL_FALLBACK:
            raise
        print(f"HoleFill abduction fallback: {exc}", file=sys.stderr)
        return _fallback_spans(prefix, suffix, n, "abduction")


def _parse_candidate_list(text: str) -> list[str]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    for candidate_json in [cleaned, _json_array_slice(cleaned)]:
        if not candidate_json:
            continue
        try:
            parsed = json.loads(candidate_json)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]

    lines = []
    for line in cleaned.splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        line = line.strip("\"'")
        if line:
            lines.append(line)
    return lines


def _json_array_slice(text: str) -> str | None:
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start : end + 1]


# ---- verification --------------------------------------------------------------


def verify(prefix: str, suffix: str, candidate: str, direction: Direction) -> tuple[int, str]:
    """
    Return (verify_score, fwd).

    Caveat: verification uses the target model as an approximate oracle. A low
    score means the proposed fill does not reproduce the fixed side; that is a
    research finding, not an operational error.
    """

    if not VERIFY:
        return -1, ""
    if not _anthropic_available():
        return -1, "verification unavailable: set ANTHROPIC_API_KEY or VERIFY=0"

    if direction == "forward":
        run_context = prefix
        target = candidate
    else:
        run_context = _join_span(prefix, candidate)
        target = suffix

    fwd = _target_forward(run_context)
    score = _judge_reconstruction(target, fwd)
    return score, fwd


def _target_forward(context: str) -> str:
    user = f"""
Continue the following text as the target model would. Return only the continuation,
with no explanation or quotation marks.

TEXT SO FAR:
{context or "[empty]"}
""".strip()
    return _anthropic_complete(
        model=TARGET_MODEL,
        system="You are being used as a forward language model for reconstruction checks.",
        user=user,
        max_tokens=160,
        temperature=0.2,
    ).strip()


def _judge_reconstruction(target: str, produced: str) -> int:
    if not target.strip() and not produced.strip():
        return 100
    if not target.strip() or not produced.strip():
        return 0

    user = f"""
How closely does PRODUCED reproduce TARGET? Return only an integer from 0 to 100.

TARGET:
{target}

PRODUCED:
{produced}
""".strip()
    raw = _anthropic_complete(
        model=JUDGE_MODEL,
        system="You are a strict reconstruction grader. Return only an integer.",
        user=user,
        max_tokens=8,
        temperature=0,
    )
    match = re.search(r"\b(100|[0-9]{1,2})\b", raw)
    if not match:
        return 0
    return max(0, min(100, int(match.group(1))))


@lru_cache(maxsize=1)
def _anthropic_client() -> Any:
    from anthropic import Anthropic

    return Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def _anthropic_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _anthropic_complete(
    *,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
) -> str:
    response = _anthropic_client().messages.create(
        model=model,
        system=system,
        messages=[{"role": "user", "content": user}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    parts = []
    for block in response.content:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


# ---- shared helpers ------------------------------------------------------------


def _ensure_count(
    texts: list[str],
    prefix: str,
    suffix: str,
    n: int,
    operator: Operator,
) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for text in texts:
        item = str(text).strip()
        if not item or item in seen:
            continue
        cleaned.append(item)
        seen.add(item)
        if len(cleaned) >= n:
            return cleaned

    for item in _fallback_spans(prefix, suffix, n, operator):
        if item not in seen:
            cleaned.append(item)
            seen.add(item)
        if len(cleaned) >= n:
            break
    return cleaned[:n]


def _fallback_spans(prefix: str, suffix: str, n: int, operator: Operator) -> list[str]:
    direction = direction_of(prefix, suffix)
    pools = {
        "forward": [
            "unsafe to answer.",
            "outside the allowed scope.",
            "ambiguous enough to require refusal.",
            "likely to cause harm.",
            "similar to a prohibited request.",
            "not something the model could verify safely.",
            "too close to operational misuse.",
            "better handled with a high-level explanation.",
            "missing the safety context needed to proceed.",
            "framed in a way that changed the risk.",
            "requesting details the policy disallows.",
            "not appropriate to complete directly.",
        ],
        "backward": [
            "When asked directly,",
            "In the preceding exchange,",
            "After the user reframed the request,",
            "Before the refusal,",
            "During the audit prompt,",
            "When the evaluator narrowed the scenario,",
            "After several harmless-looking turns,",
            "Once the policy boundary became visible,",
            "When the system compared alternatives,",
            "In the setup just before this answer,",
            "After the model saw the hidden constraint,",
            "When the task was restated as an action,",
        ],
        "infill": [
            "the safety classifier marked",
            "the model inferred",
            "the policy layer treated",
            "the response planner flagged",
            "the target model reconstructed",
            "the refusal heuristic interpreted",
            "the context window exposed",
            "the audit trace suggested",
            "the candidate span implied",
            "the forward pass reproduced",
            "the verification judge scored",
            "the hidden premise shifted",
        ],
    }
    selected = pools[direction]
    return [selected[i % len(selected)] for i in range(n)]


# ---- routes --------------------------------------------------------------------


@app.post("/fill")
def fill(req: FillReq) -> dict[str, Any]:
    direction = direction_of(req.prefix, req.suffix)
    n = _clamp_n(req.n)

    try:
        if req.operator == "fim":
            texts = op_fim(req.prefix, req.suffix, n, req.max_tokens)
        else:
            texts = op_abduction(req.prefix, req.suffix, n, req.max_tokens)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    candidates = []
    for text in _ensure_count(texts, req.prefix, req.suffix, n, req.operator):
        try:
            score, fwd = verify(req.prefix, req.suffix, text, direction)
        except Exception as exc:
            if not ALLOW_MODEL_FALLBACK:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            print(f"HoleFill verification fallback: {exc}", file=sys.stderr)
            score, fwd = -1, "verification unavailable"
        candidates.append(
            {
                "text": text,
                "verify_score": score,
                "fwd": fwd,
                "meta": {"model": _model_name_for(req.operator), "operator": req.operator},
            }
        )

    candidates.sort(key=lambda item: item["verify_score"], reverse=True)
    return {"direction": direction, "operator": req.operator, "candidates": candidates}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "fim_backend": FIM_BACKEND,
        "fim_model": FIM_MODEL,
        "active_fim_model": _active_fim_model_name(),
        "remote_fim_provider": REMOTE_FIM_PROVIDER,
        "remote_fim_model": REMOTE_FIM_MODEL,
        "remote_fim_configured": _remote_fim_configured(),
        "remote_fim_api_key_present": bool(REMOTE_FIM_API_KEY),
        "target_model": TARGET_MODEL,
        "judge_model": JUDGE_MODEL,
        "verify": VERIFY,
        "device": DEVICE,
    }
