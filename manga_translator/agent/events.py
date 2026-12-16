"""Event log of an agent run: one JSON object per line, also pushed to live listeners.

Event types: ``run_start`` (with ``chapter`` and ``batch``: the chapters
of one workflow run share the batch id), ``page_start``, ``tool_call``, ``tool_result``, ``flag``,
``usage``, ``compact``, ``recall``, ``error``, ``page_done``, ``run_end`` (``reason``: empty, or
``stopped``/``failed`` when the run ended early), ``inpaint_start``/``inpaint_done``,
``proofread_start``/``proofread_done``, ``fonts``, ``font_styles``, ``work_glossary`` (new terms
saved to the work's prompt file), ``visual_start``/``visual_page``/``visual_done``, ``render_start``/``render_done`` (the image paths and region boxes
the preview uses: "即時預覽") and ``stopped`` (the user stopped the run; ``stage`` is ``agent`` or
``render``).
Listeners (the Agents page) are called on the agent's thread and must not block.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import threading
from typing import Any, Callable, Dict, List, Optional

Listener = Callable[[Dict[str, Any]], None]

_listeners: List[Listener] = []
_lock = threading.Lock()


def add_listener(listener: Listener) -> None:
    with _lock:
        if listener not in _listeners:
            _listeners.append(listener)


def remove_listener(listener: Listener) -> None:
    with _lock:
        if listener in _listeners:
            _listeners.remove(listener)


def broadcast(type: str, **fields: Any) -> Dict[str, Any]:
    """An event for the listeners only (the AI Agent page), not written to a run log: the steps of a
    run before its chapters have logs (``workflow_stage``)."""
    event = {"ts": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "run": "", "agent": "workflow",
             "page": None, "type": type, **fields}
    with _lock:
        listeners = list(_listeners)
    for listener in listeners:
        try:
            listener(event)
        except Exception:
            pass
    return event


def new_run_id(now: Optional[_dt.datetime] = None) -> str:
    return (now or _dt.datetime.now()).strftime("r%Y%m%d-%H%M%S")


class EventLog:
    def __init__(self, path: str, run_id: str):
        self.path = path
        self.run_id = run_id
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    def emit(self, type: str, page: Optional[str] = None, agent: str = "translator", **fields: Any) -> Dict[str, Any]:
        event = {"ts": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                 "run": self.run_id, "agent": agent, "page": page, "type": type, **fields}
        if self._fh and not self._fh.closed:
            self._fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
        with _lock:
            listeners = list(_listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                pass
        return event

    def close(self) -> None:
        if self._fh and not self._fh.closed:
            self._fh.close()


def read_events(path: str, *, invalid=None) -> List[Dict[str, Any]]:
    """Ignore torn writes and JSON that cannot be a workflow event."""
    events = []
    with open(path, "rb") as fh:
        for line_number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except (ValueError, UnicodeError):
                item = None
            if (not isinstance(item, dict) or not isinstance(item.get("type"), str)
                    or not item["type"]):
                if invalid is not None:
                    invalid.append(line_number)
                continue
            events.append(item)
    return events


def _replayable(event: dict) -> bool:
    """Validate fields consumed by Qt. Preserve optional fields from older logs."""
    import math

    kind = event["type"]
    for key in ("ts", "run", "agent", "page", "tool", "reason", "status", "image", "inpainted", "output"):
        if event.get(key) is not None and not isinstance(event[key], str):
            return False

    def counts(obj, keys):
        return isinstance(obj, dict) and all(obj.get(k) is None or
            (type(obj[k]) is int and 0 <= obj[k] < 2**63) for k in keys)

    if not counts(event, ("flags", "flagged", "filled", "unfixed", "total", "done", "prompt_tokens", "limit")):
        return False
    confidence = event.get("confidence")
    if confidence is not None and (type(confidence) not in (int, float)
                                   or not 0 <= confidence <= 1 or not math.isfinite(confidence)):
        return False
    if event.get("memory") is not None and not isinstance(event["memory"], dict):
        return False
    if kind == "run_start":
        names = event.get("pages")
        if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
            return False
        stems = event.get("stems")
        if stems is not None and (not isinstance(stems, list) or len(stems) != len(names)
                                  or not all(isinstance(x, str) for x in stems)):
            return False
        redo = event.get("redo")
        if isinstance(redo, dict) and not counts(redo, ("inpaint_review", "proofread", "render")):
            return False
        info = event.get("synopses")
        if isinstance(info, dict):
            if not counts(info.get("usage") or {}, ("prompt_tokens", "completion_tokens", "requests")):
                return False
            if any(not isinstance(info.get(k) or [], list) for k in ("chapters", "written", "failed")):
                return False
        seeded = event.get("work_memory")
        if isinstance(seeded, dict):
            sources = seeded.get("from") or []
            if not isinstance(sources, list) or not all(isinstance(x, str) for x in sources):
                return False
    if kind == "page_start" and (event.get("index", 0) is None or not counts(event, ("index",))):
        return False
    if kind == "run_end" and not counts(event.get("totals") or {}, ("requests", "recall_requests")):
        return False
    if kind in ("visual_start", "visual_done") and not counts(event, ("pages", "checked")):
        return False
    if kind == "visual_page" and event.get("error") is not None and not isinstance(event["error"], str):
        return False
    if kind in ("render_start", "run_end") and not counts(event, ("pages",)):
        return False
    if kind == "pending_steps" or "pending" in event:
        pending = event.get("steps") if kind == "pending_steps" else event.get("pending")
        if not isinstance(pending, dict) or not all(
                isinstance(pages, list) and all(isinstance(p, str) for p in pages)
                for pages in pending.values()):
            return False
    if kind == "render_start" and not isinstance(event.get("skipped") or {}, dict):
        return False
    if kind == "font_styles" and not isinstance(event.get("styles") or {}, dict):
        return False
    if kind == "api_attempt" and not (isinstance(event.get("attempt_id"), str) and event["attempt_id"]):
        return False
    field = {"work_glossary": "added", "fonts": "changes", "render_check": "issues"}.get(kind)
    if field:
        items = event.get(field) or []
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            return False
        if kind == "render_check" and not all(counts(item, ("region",)) for item in items):
            return False
    return True


def read_replay(path, invalid):
    """A replay is one chapter. Reject ambiguous headers before replacing the current view."""
    rows = read_events(path, invalid=invalid)
    headers = [e for e in rows if e["type"] == "run_start"]
    if len(headers) != 1 or not _replayable(headers[0]):
        return []
    header = headers[0]
    if next((e for e in rows if e["type"] != "api_attempt"), None) is not header:
        return []
    clean = []
    attempts = set()
    for index, event in enumerate(rows, 1):
        if not _replayable(event) or event.get("run") != header.get("run"):
            invalid.append(index)
            continue
        if event["type"] == "api_attempt":
            if event["attempt_id"] in attempts:
                invalid.append(index)
                continue
            attempts.add(event["attempt_id"])
        clean.append(event)
    return clean
