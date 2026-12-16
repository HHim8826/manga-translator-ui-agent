"""Privacy-preserving, per-transport-attempt accounting shared by Qt and the audit CLI."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from math import ceil

page = ContextVar("agent_request_page", default=None)


async def for_page(client, stem, *args, **kwargs):
    token = page.set(stem)
    try:
        return await client.complete(*args, **kwargs)
    finally:
        page.reset(token)


def digest(obj):
    blob = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:20]


def estimate(messages, tools):
    """Advisory approximation, not a substitute for provider token counts."""
    text = 0
    images = 0
    for message in messages:
        parts = message.get("content")
        if isinstance(parts, list):
            for part in parts:
                if part.get("type") == "image_url":
                    images += 1
                else:
                    text += len(part.get("text", ""))
        else:
            text += len(json.dumps(message, ensure_ascii=False))
    return (text + len(json.dumps(tools, ensure_ascii=False))) // 3 + images * 1100


def fits(messages, tools, settings):
    reserve = min(4096, settings.max_context_tokens // 10)
    return estimate(messages, tools) + reserve <= settings.max_context_tokens


def number(obj, key):
    value = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    return value if type(value) is int and value >= 0 else None


class Ledger:
    """One event per actual request, including compatibility retries and cancellation."""

    def __init__(self):
        self.log = None
        self.early = []
        self.prefixes = {}

    def attach(self, events):
        self.log = events
        self.prefixes.clear()
        for data in self.early:
            events.emit("api_attempt", **data)
        self.early.clear()

    @contextmanager
    def attempt(self, endpoint, args, role, request_id, index, stream):
        role = role.split("-", 1)[0] or "preflight"
        prefix = [digest(args["tools"])]
        for message in args["messages"]:
            parts = message.get("content")
            if isinstance(parts, list):
                prefix.extend(digest([message.get("role"), p]) for p in parts)
            else:
                prefix.append(digest(message))
        previous = self.prefixes.get(role, ())
        first = next((i for i, (a, b) in enumerate(zip(previous, prefix)) if a != b),
                     min(len(prefix), len(previous)))
        self.prefixes[role] = prefix
        record = dict(attempt_id=uuid.uuid4().hex, request_id=request_id, attempt=index,
                      agent=role, page=page.get(), model=args["model"], stream=stream,
                      effort=args.get("reasoning_effort"), endpoint=digest(endpoint),
                      first_change=first, prefix_hashes=prefix[:6], segments=len(prefix),
                      keyed="extra_body" in args)
        started = time.monotonic()
        status = "ok"
        response = {}
        try:
            yield response
        except BaseException as exc:
            status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
            raise
        finally:
            usage = response.get("usage")
            details = getattr(usage, "prompt_tokens_details", None)
            if isinstance(usage, dict):
                details = usage.get("prompt_tokens_details")
            record.update(status=status, elapsed_ms=round((time.monotonic() - started) * 1000),
                          prompt_tokens=number(usage, "prompt_tokens"),
                          completion_tokens=number(usage, "completion_tokens"),
                          cached_tokens=number(details, "cached_tokens"))
            try:
                if self.log is None:
                    self.early.append(record)
                else:
                    self.log.emit("api_attempt", **record)
            except Exception:
                logging.getLogger(__name__).exception("Could not record API usage")


def summarize(events):
    """Do not mix legacy stage totals with attempts. Unknown cache reads are not zeroes."""
    seen = set()
    counts = Counter()
    for e in events:
        if (e.get("type") != "api_attempt" or not isinstance(e.get("attempt_id"), str)
                or not e["attempt_id"] or e["attempt_id"] in seen):
            continue
        seen.add(e["attempt_id"])
        counts["requests"] += 1
        counts["retries"] += int((number(e, "attempt") or 1) > 1)
        counts["failed"] += int(e.get("status") != "ok")
        p, c, o = (number(e, k) for k in ("prompt_tokens", "cached_tokens", "completion_tokens"))
        if o is not None:
            counts["completion_tokens"] += o
        if p is None or c is None or c > p:
            continue
        counts["known"] += 1
        counts["prompt_tokens"] += p
        counts["cached_tokens"] += c
        counts["uncached"] += p - c
    return counts


def verdict(counts):
    if not counts["prompt_tokens"] or counts["known"] != counts["requests"]:
        return None
    return counts["cached_tokens"] * 100 >= 96 * counts["prompt_tokens"]


def rate(counts, unknown="—"):
    p = counts["prompt_tokens"]
    if not p:
        return unknown
    display = f"{100 * counts['cached_tokens'] / p:.2f}%"
    if display == "96.00%" and counts["cached_tokens"] * 100 < 96 * p:
        return "<96.00%"
    return display


def profile(events):
    """Compare page identities, review signals and durations without recording page content."""
    names, starts, spans, durations, flags, saved = [], {}, {}, [], {}, set()
    for event in events:
        run = str(event.get("run") or "")
        key = run, str(event.get("page") or "")
        kind = event.get("type")
        if kind == "run_start":
            pages = event.get("pages")
            if isinstance(pages, list) and all(isinstance(p, str) for p in pages):
                names.extend((str(event.get("chapter") or ""), p) for p in pages)
        if kind == "flag":
            flags[key] = flags.get(key, 0) + 1
        if kind in ("page_done", "inpaint_done") and number(event, "flags") is not None:
            flags[key] = event["flags"]
        if kind == "render_done":
            if event.get("result", "saved") == "saved":
                saved.add(key)
            else:
                saved.discard(key)
        try:
            ts = datetime.fromisoformat(event.get("ts")).timestamp()
        except (TypeError, ValueError, OSError, OverflowError):
            continue
        if kind == "run_start":
            spans[run] = [ts, ts]
        if run in spans and kind in ("run_end", "render_done", "stopped", "proofread_done", "inpaint_done"):
            spans[run][1] = max(spans[run][1], ts)
        if kind == "page_start":
            starts[key] = ts
        elif kind == "page_done" and key in starts:
            delta = ts - starts.pop(key)
            if delta >= 0:
                durations.append(delta)
    durations.sort()

    def percentile(p):
        return round(durations[ceil(p * len(durations)) - 1], 1) if durations else None

    return dict(names=names, flags=sum(flags.values()), saved=len(saved), p50=percentile(.50),
                p95=percentile(.95), seconds=round(sum(end - start for start, end in spans.values()), 1)
                if any(end > start for start, end in spans.values()) else None)


def workflow_issues(events):
    """Eligibility for a *full* chapter cache comparison, independent of the hit rate.

    run_end closes translation. Proofreading and rendering may still be in progress.
    A redo, a partial log, or an intentional no-render run is useful for diagnostics only.
    """
    issues = Counter()
    headers = [e for e in events if e.get("type") == "run_start"]
    ends = [e for e in events if e.get("type") == "run_end"]
    if len(headers) != 1 or len(ends) != 1:
        return Counter(incomplete_run=1)
    start, end = headers[0], ends[0]
    if not start.get("run") or any(e.get("run") != start["run"] for e in events):
        issues["mismatched_run"] += 1
    if "redo" in start or end.get("redo") or start.get("revise"):
        issues["partial_mode"] += 1
    names = start.get("pages")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        return Counter(invalid_pages=1)
    stems = start.get("stems", [os.path.splitext(name)[0] for name in names])
    if (not isinstance(stems, list) or not all(isinstance(s, str) and s for s in stems)
            or len(set(stems)) != len(names) or len(stems) != len(names)):
        return Counter(invalid_pages=1)
    expected = set(stems)
    if (end.get("reason") or number(end, "done") != len(names)
            or number(end, "total") != len(names) or number(end, "pages") != len(names)):
        issues["incomplete_translation"] += 1
    translated, saved, inspected = set(), set(), set()
    visual_expected = bool(start.get("visual_proofread"))
    visual_finished = False
    started = ended = rendering = False
    active = Counter()
    for event in events:
        kind = event.get("type")
        stem = event.get("page")
        if kind == "run_start":
            started = True
        elif kind == "run_end":
            if not started:
                issues["out_of_order"] += 1
            ended = True
        elif kind in ("stopped", "error"):
            issues["interrupted"] += 1
        elif kind == "page_done":
            if (not started or ended or stem not in expected or stem in translated
                    or event.get("status") != "done" or event.get("missing")):
                issues["invalid_page_result"] += 1
            translated.add(stem)
        elif kind in ("proofread_start", "inpaint_start"):
            active[(kind.split("_")[0], stem)] += 1
        elif kind in ("proofread_done", "inpaint_done"):
            active[(kind.split("_")[0], stem)] -= 1
            if event.get("finished") is False or event.get("skipped"):
                issues["unfinished_review"] += 1
        elif kind == "visual_start":
            visual_expected = True
            active[("visual", None)] += 1
        elif kind == "visual_page":
            if (stem not in saved or stem in inspected or event.get("status") not in ("checked", "flagged")
                    or number(event, "images") != 2 or not event.get("output_sha256")):
                issues["unfinished_review"] += 1
            else:
                inspected.add(stem)
        elif kind == "visual_done":
            active[("visual", None)] -= 1
            visual_finished = inspected == expected and number(event, "checked") == len(expected)
        elif kind == "render_start":
            if not ended or rendering or number(event, "pages") != len(names) or event.get("skipped"):
                issues["invalid_render_plan"] += 1
            rendering = True
        elif kind == "render_done":
            if not rendering or stem not in expected or stem in saved or event.get("result") != "saved":
                issues["invalid_output"] += 1
            else:
                saved.add(stem)
        pending = event.get("pending") if kind != "pending_steps" else event.get("steps")
        if pending is not None:
            if not isinstance(pending, dict):
                issues["invalid_pending"] += 1
                continue
            for step, pages in pending.items():
                if not isinstance(pages, list) or not all(isinstance(p, str) for p in pages):
                    issues["invalid_pending"] += 1
                elif step != "render" and expected.intersection(pages):
                    issues["pending_review"] += 1
    if translated != expected:
        issues["missing_translation"] += 1
    if any(active.values()) or (visual_expected and not visual_finished):
        issues["unfinished_review"] += 1
    if not rendering or saved != expected:
        issues["missing_output"] += 1
    return issues
