import base64
from io import BytesIO
import json
import re
import time

from PIL import Image
import requests

from sea1000 import HERE


TASKS = {
    "P1": ("P4", "medium", "num_generated", 5, "image_recognition", None),
    "P2": ("P5", "medium", "num_questions", 5, "cultural_knowledge", "recall"),
    "P3": ("P6", "high", "num_questions", 6, "cultural_knowledge", "reasoning"),
}
GENERATOR = "vgpt/gpt-6.2-sol"
VERIFIER = "chib/deepseek-v4.1-flash"
REASONING_TYPES = ("factual_reasoning", "cultural_interpretation")
LETTERS = "ABCD"
VARIABLE = re.compile(r"\{([a-z_]+)\}")
FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class InvalidResponse(ValueError):
    pass


class GatewayError(RuntimeError):
    pass


class GatewayRejected(GatewayError):
    pass


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render(template, **variables):
    needed = set(VARIABLE.findall(template))
    if needed != variables.keys():
        raise ValueError(f"Prompt variables differ: expected {sorted(needed)}, got {sorted(variables)}")
    return VARIABLE.sub(lambda match: str(variables[match[1]]), template)


def load_prompts():
    return {f"P{i}": (HERE / "prompts" / f"P{i}.txt").read_text(encoding="utf-8")
            for i in range(1, 7)}


def image_url(image):
    with Image.open(BytesIO(image)) as decoded:
        mime_type = decoded.get_format_mimetype()
    if mime_type not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
        raise ValueError(f"Unsupported image type {mime_type}")
    return f"data:{mime_type};base64," + base64.b64encode(image).decode("ascii")


def object_array(content):
    if not isinstance(content, str):
        raise InvalidResponse("Missing response text")
    content = content.strip()
    fenced = FENCED_JSON.fullmatch(content)
    try:
        items = json.loads(fenced[1] if fenced else content)
    except ValueError as exc:
        raise InvalidResponse("Invalid JSON") from exc
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise InvalidResponse("Expected a JSON array of objects")
    return items


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_generation(items, prompt, image_id):
    _, _, _, limit, task, level = TASKS[prompt]
    if len(items) > limit:
        raise InvalidResponse(f"{prompt} returned more than {limit} questions")
    for index, item in enumerate(items, start=1):
        options, claims = item.get("options"), item.get("supporting_claims")
        if (item.get("image_id") != image_id or item.get("task") != task
                or "knowledge_level" not in item or item["knowledge_level"] != level
                or not nonempty_text(item.get("question")) or not nonempty_text(item.get("target"))
                or not isinstance(options, dict) or set(options) != set(LETTERS)
                or not all(map(nonempty_text, options.values())) or item.get("answer") not in list(LETTERS)
                or not isinstance(claims, list) or not claims):
            raise InvalidResponse(f"Invalid {prompt} question at index {index}")
        for claim in claims:
            if (not isinstance(claim, dict) or not nonempty_text(claim.get("claim"))
                    or not isinstance(claim.get("passage_ids"), list) or not claim["passage_ids"]
                    or not all(map(nonempty_text, claim["passage_ids"]))):
                raise InvalidResponse(f"Invalid {prompt} claim in question {index}")
        if prompt == "P3":
            steps = item.get("reasoning_steps")
            if item.get("reasoning_type") not in REASONING_TYPES or not isinstance(steps, list):
                raise InvalidResponse(f"Missing P3 reasoning in question {index}")
        elif "reasoning_type" not in item or item["reasoning_type"] is not None:
            raise InvalidResponse(f"Invalid {prompt} reasoning_type in question {index}")
    return items


def validate_verification(items, questions, prompt, sources):
    indexed = {}
    for item in items:
        index = item.get("item_index")
        if type(index) is not int or not 1 <= index <= len(questions) or index in indexed:
            raise InvalidResponse(f"Invalid or duplicate verifier item_index {index!r}")
        indexed[index] = item
        verdict, checks = item.get("verdict"), item.get("failed_checks")
        scope, reasoning_type = item.get("evidence_scope"), item.get("reasoning_type")
        claim_sources = item.get("claim_sources")
        if (verdict not in ("PASS", "FAIL") or not isinstance(checks, list)
                or (verdict == "PASS") != (not checks) or not nonempty_text(item.get("reason"))
                or scope not in ("single_passage", "multi_passage", "invalid")
                or not isinstance(claim_sources, list)
                or "independent_answer" not in item or "reasoning_type" not in item):
            raise InvalidResponse(f"Invalid verifier verdict for item {index}")
        if prompt == "P6":
            types = REASONING_TYPES if verdict == "PASS" else (*REASONING_TYPES, "insufficient_reasoning")
            if reasoning_type not in types:
                raise InvalidResponse(f"Invalid verifier reasoning_type for item {index}")
        elif reasoning_type is not None:
            raise InvalidResponse(f"Invalid verifier reasoning_type for item {index}")

        source_sets = {}
        claim_count = len(questions[index - 1]["supporting_claims"])
        for claim in claim_sources:
            if not isinstance(claim, dict):
                raise InvalidResponse(f"Invalid claim_sources for item {index}")
            claim_index, ids = claim.get("claim_index"), claim.get("passage_ids")
            if (type(claim_index) is not int or not 1 <= claim_index <= claim_count
                    or claim_index in source_sets or not isinstance(ids, list)
                    or any(not nonempty_text(value) for value in ids)):
                raise InvalidResponse(f"Invalid claim_sources for item {index}")
            source_sets[claim_index] = set(ids)

        if verdict == "PASS":
            if (len(source_sets) != claim_count or any(not ids or ids - sources for ids in source_sets.values())
                    or not nonempty_text(item["independent_answer"])):
                raise InvalidResponse(f"Incomplete or unknown PASS evidence for item {index}")
            evidence_scope = "single_passage" if set.intersection(*source_sets.values()) else "multi_passage"
            if scope != evidence_scope:
                raise InvalidResponse(f"PASS evidence_scope disagrees with claim_sources for item {index}")

    if len(indexed) != len(questions):
        raise InvalidResponse(f"Verifier returned {len(indexed)} of {len(questions)} decisions")
    return [indexed[i] for i in range(1, len(questions) + 1)]


class Gateway:
    def __init__(self, base_url, api_key, timeout, attempts):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.attempts = attempts
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}"})

    def ask(self, model, effort, prompt, image, validate, label):
        body = {
            "model": model,
            "reasoning_effort": effort,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image}},
            ]}],
        }
        for attempt in range(1, self.attempts + 1):
            delay = min(2 ** (attempt - 1), 30)
            try:
                response = self.session.post(self.url, json=body, timeout=self.timeout)
                if response.status_code in (408, 429) or response.status_code >= 500:
                    suggested = response.headers.get("Retry-After", "")
                    if suggested.isdecimal():
                        delay = max(delay, min(int(suggested), 120))
                    raise InvalidResponse(f"HTTP {response.status_code}")
                if not response.ok:
                    raise GatewayRejected(f"{label}: gateway returned HTTP {response.status_code}")
                try:
                    content = response.json()["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    raise InvalidResponse("Missing chat completion") from exc
                return validate(object_array(content))
            except (requests.ConnectionError, requests.Timeout, InvalidResponse) as exc:
                if attempt == self.attempts:
                    detail = str(exc) if isinstance(exc, InvalidResponse) else type(exc).__name__
                    raise GatewayError(f"{label}: {detail} after {attempt} attempts") from exc
                time.sleep(delay)
