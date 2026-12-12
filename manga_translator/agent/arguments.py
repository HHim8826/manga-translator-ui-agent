"""Validation for the JSON Schema subset advertised by the agent tools."""
from __future__ import annotations

import json
import math


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate argument: {key}")
        obj[key] = value
    return obj


def parse(raw):
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise ValueError("arguments must be a JSON object")
    try:
        obj = json.loads(raw or "{}", object_pairs_hook=_unique)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"arguments are not valid JSON ({exc})") from None
    if not isinstance(obj, dict):
        raise ValueError("arguments must be a JSON object")
    return obj


def validate(value, schema, path="arguments"):
    """Fail before dispatch, including nested arrays and booleans passed as numbers."""
    kind = schema["type"]
    if kind == "object" and isinstance(value, dict):
        fields = schema["properties"]
        # An unreadable transcription may contain spaces only. The empty_source
        # check flags this for a human without discarding the proposed translation.
        missing = [k for k in schema.get("required", ()) if value.get(k) in (None, "")
                   or (k != "source_text" and isinstance(value[k], str) and not value[k].strip())]
        if missing:
            raise ValueError("missing required argument(s): " + ", ".join(missing))
        for key, item in value.items():
            if key not in fields:
                if schema.get("additionalProperties") is False:
                    raise ValueError(f"unknown argument: {key}")
            else:
                validate(item, fields[key], key)
        return
    if kind == "array" and isinstance(value, list):
        if path == "box" and len(value) != 4:
            raise ValueError("box must contain four coordinates")
        for index, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{index}]")
        return
    if kind == "number" and type(value) in (int, float):
        if abs(value) > 1e308 or not math.isfinite(value):
            raise ValueError(f"{path} must be finite")
        if path == "confidence" and not 0 <= value <= 1:
            raise ValueError("confidence must be a number from 0 to 1")
        return
    if (kind == "integer" and type(value) is int) or (kind == "boolean" and type(value) is bool):
        return
    if kind == "string" and isinstance(value, str):
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path} must be one of " + ", ".join(schema["enum"]))
        return
    raise ValueError(f"{path} must be a {kind}")
