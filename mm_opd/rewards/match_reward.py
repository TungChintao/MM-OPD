"""Rule-based VQA reward with an optional OpenAI-compatible judge fallback."""

from __future__ import annotations

import json
import random
import os
import re
import time
from typing import Any
from urllib import request


SYSTEM_PROMPT = """
You are a meticulous and impartial AI evaluator. Your task is to judge whether a predicted answer is correct based on a given question and a ground truth answer.
Your response MUST be a single word: either 'CORRECT' or 'INCORRECT'. Do not provide explanations, reasoning, Markdown, or any other text.
""".strip()

_CHAT_CONTROL_TOKEN_PATTERN = re.compile(r"<\|[^<>]+?\|>")
_INVISIBLE_CONTROL_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff")


def _env_first(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def _judge_api_url(url: str) -> str:
    stripped = url.rstrip("/")
    if stripped.endswith("/chat/completions"):
        return stripped
    if stripped.endswith("/v1"):
        return stripped + "/chat/completions"
    return stripped + "/v1/chat/completions"


def clean_model_text(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"(?is)<think>.*?</think>", "", text).strip()
    text = re.sub(r"(?is)^.*?</think>", "", text).strip()
    text = re.sub(r"(?is)<reasoning>.*?</reasoning>", "", text).strip()
    text = re.sub(r"(?is)^.*?</reasoning>", "", text).strip()
    fence = re.fullmatch(r"(?s)```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```", text)
    text = fence.group(1).strip() if fence else text
    for char in _INVISIBLE_CONTROL_CHARS:
        text = text.replace(char, "")
    return _CHAT_CONTROL_TOKEN_PATTERN.sub("", text).strip()


def _clean_answer_text(text: str) -> str:
    text = clean_model_text(text)
    text = re.split(r"(?is)<\|im_end\|>|</s>|</answer>", text, maxsplit=1)[0]
    text = re.sub(r"(?is)^(?:is|:|=)\s*", "", text).strip()
    return text.strip(" .。,:：;；\n\t")


def _extract_last_boxed_answer(text: str) -> str | None:
    answers: list[str] = []
    for match in re.finditer(r"\\(?:boxed|box)\s*\{", text):
        cursor = match.end()
        depth = 1
        start = cursor
        while cursor < len(text):
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
                if depth == 0:
                    answers.append(text[start:cursor])
                    break
            cursor += 1
    return _clean_answer_text(answers[-1]) if answers else None


def _strip_markdown_bold(text: str) -> str:
    return re.sub(r"\*\*([^*]*)\*\*", r"\1", text)


def extract_answer(text: str) -> str:
    """Extract the final answer span before direct matching or LLM judging."""
    raw_text = text or ""
    if not raw_text.strip():
        return ""

    answer_matches = re.findall(r"<answer>(.*?)</answer>", raw_text, flags=re.S | re.I)
    if answer_matches:
        answer = _clean_answer_text(answer_matches[-1])
        if answer:
            return answer

    boxed_answer = _extract_last_boxed_answer(raw_text)
    if boxed_answer:
        return boxed_answer

    cleaned = clean_model_text(raw_text)
    # Strip markdown bold so that **Answer: X** and **Answer:** X are matched.
    cleaned_no_bold = _strip_markdown_bold(cleaned)
    for pattern in (
        r"(?im)^\s*(?:final\s+answer|answer)\s*(?:is|:|=)\s*(.+?)\s*$",
        r"(?is)\bfinal\s+answer\s*(?:is|:|=)\s*(.+)$",
        r"(?is)\banswer\s*(?:is|:|=)\s*(.+)$",
        r"(?is)\btherefore,?\s+(?:the\s+)?answer\s*(?:is|:|=)\s*(.+)$",
        r"(?is)\bso,?\s+(?:the\s+)?answer\s*(?:is|:|=)\s*(.+)$",
    ):
        matches = re.findall(pattern, cleaned_no_bold)
        if matches:
            answer = _clean_answer_text(matches[-1])
            if answer:
                return answer

    return _clean_answer_text(cleaned)


def normalize_answer(value: Any) -> str:
    # Preserve decimal points and signs when normalizing numeric answers.
    text = extract_answer(str(value)).strip().lower()
    return " ".join(text.split())


def _ground_truth_candidates(ground_truth: Any) -> list[str]:
    if isinstance(ground_truth, dict):
        for key in ("answer", "answers", "ground_truth", "target"):
            if key in ground_truth:
                return _ground_truth_candidates(ground_truth[key])
    if isinstance(ground_truth, (list, tuple, set)):
        return [normalize_answer(item) for item in ground_truth]
    return [normalize_answer(ground_truth)]


def _create_user_prompt(question: str | None, answer: Any, prediction: str) -> str:
    question_text = question or ""
    return f"""
Please evaluate the following 'Prediction' based on the 'Question' and the 'Ground Truth Answer'.

**Evaluation Criteria:**
- **CORRECT:** The Prediction accurately and completely answers the Question. It must be semantically equivalent to the Ground Truth Answer. Minor differences in wording, units, currency symbols, punctuation, or numeric formatting are acceptable as long as the core value/meaning is identical.
- **INCORRECT:** The Prediction is factually wrong, does not answer the question, provides a partial or incomplete answer, hallucinates information, refuses to answer, or is semantically different from the Ground Truth Answer.

**Data for Evaluation:**

[Question]:
{question_text}

[Ground Truth Answer]:
{answer}

[Prediction to Evaluate]:
{prediction}

**Your judgment (ONLY 'CORRECT' or 'INCORRECT'):**
/no_think
""".strip()


def _parse_judge_verdict(text: str) -> str:
    matches = re.findall(r"\b(CORRECT|INCORRECT)\b", clean_model_text(text).upper())
    return matches[-1] if matches else ""


def _extract_chat_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not choices:
        raise RuntimeError(f"MM-OPD LLM judge response has no choices: {data!r}")
    content = (choices[0].get("message") or {}).get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ).strip()
    raise RuntimeError(f"MM-OPD LLM judge response has no text content: {data!r}")


def _judge(
    *,
    prediction: str | None = None,
    solution_str: str | None = None,
    ground_truth: Any,
    question: str | None,
    judge_url: str,
    judge_model: str,
    judge_api_key: str | None,
    judge_timeout: float,
    judge_max_retries: int | None = None,
    judge_max_tokens: int | None = None,
) -> bool:
    prediction = prediction if prediction is not None else solution_str
    if prediction is None:
        prediction = ""

    max_retries = judge_max_retries
    if max_retries is None:
        max_retries = int(os.getenv("MMOPD_LLM_MAX_RETRIES", "3"))
    max_retries = max(1, max_retries)
    max_tokens = judge_max_tokens
    if max_tokens is None:
        max_tokens = int(os.getenv("MMOPD_LLM_JUDGE_MAX_TOKENS", "8192"))

    payload = {
        "model": judge_model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": _create_user_prompt(
                    question=question,
                    answer=ground_truth,
                    prediction=prediction,
                ),
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    if judge_api_key:
        headers["Authorization"] = f"Bearer {judge_api_key}"

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = request.Request(
                _judge_api_url(judge_url),
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with request.urlopen(req, timeout=judge_timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            verdict = _parse_judge_verdict(_extract_chat_content(body))
            if verdict in {"CORRECT", "INCORRECT"}:
                return verdict == "CORRECT"
            last_error = RuntimeError(f"Could not parse MM-OPD LLM judge response: {body!r}")
        except Exception as exc:
            last_error = exc

        if attempt + 1 < max_retries:
            delay = min(10.0, 2**attempt) + random.random()
            time.sleep(delay)

    raise RuntimeError(f"MM-OPD LLM judge failed after {max_retries} attempts: {last_error}") from last_error


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict | None = None,
    *,
    judge_url: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
    judge_timeout: float = 30.0,
    judge_max_retries: int | None = None,
    judge_max_tokens: int | None = None,
) -> dict[str, Any]:
    """Return direct-match reward and optionally ask a semantic judge."""
    del data_source
    extracted_solution = extract_answer(solution_str)
    normalized_solution = normalize_answer(extracted_solution)
    direct_match = normalized_solution in _ground_truth_candidates(ground_truth)
    judge_used = False
    judge_match = False
    judge_error = False

    question = extra_info.get("question") if isinstance(extra_info, dict) else None
    judge_url = judge_url or os.getenv("MMOPD_LLM_API_BASE")
    judge_model = judge_model or os.getenv("MMOPD_LLM_JUDGE_MODEL")
    judge_api_key = judge_api_key or _env_first("MMOPD_LLM_API_KEY", "OPENAI_API_KEY")
    if not direct_match and judge_url and judge_model:
        judge_used = True
        try:
            judge_match = _judge(
                prediction=extracted_solution,
                ground_truth=ground_truth,
                question=question,
                judge_url=judge_url,
                judge_model=judge_model,
                judge_api_key=judge_api_key,
                judge_timeout=judge_timeout,
                judge_max_retries=judge_max_retries,
                judge_max_tokens=judge_max_tokens,
            )
        except Exception:
            judge_error = True

    score = float(direct_match or judge_match)
    return {
        "score": score,
        "acc": score,
        "direct_match": float(direct_match),
        "judge_used": float(judge_used),
        "judge_match": float(judge_match),
        "judge_error": float(judge_error),
    }
