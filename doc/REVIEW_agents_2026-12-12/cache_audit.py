"""Read-only audit for current per-attempt logs and legacy JSONL logs. Python 3.9+.

Pass one or more agent/runs folders or individual .jsonl files. Only direct
children of those folders are read. Outputs counters, not text, paths or keys.
Includes observed usage only. An endpoint that silently reports 0 cached tokens
cannot be distinguished from a real miss in this version of the event format.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

# The exact same aggregation code as the UI, loaded without CUDA/Qt dependencies.
spec = spec_from_file_location("usage", Path(__file__).resolve().parents[2] / "manga_translator/agent/usage.py")
usage = module_from_spec(spec)
spec.loader.exec_module(usage)

FIELDS = ("requests", "prompt_tokens", "cached_tokens", "completion_tokens")
ROLES = ("translator", "recall", "inpaint", "proofread", "synopses", "preflight")


def counts(d, single=False):
    if not isinstance(d, dict):
        raise ValueError("no usage")
    c = Counter({k: 1 if k == "requests" and single else int(d[k]) for k in FIELDS})
    if min(c.values()) < 0 or c["cached_tokens"] > c["prompt_tokens"]:
        raise ValueError("invalid counters")
    return c


def read_run(path, events=None):
    if events is None:
        with path.open(encoding="utf-8-sig") as f:
            events = [json.loads(line) for line in f if line.strip()]
    if not events or any(not isinstance(e, dict) for e in events):
        raise ValueError("invalid log")
    starts = [e for e in events if e.get("type") == "run_start"]
    ends = [e for e in events if e.get("type") == "run_end"]
    attempts = [e for e in events if e.get("type") == "api_attempt"]
    if attempts:
        parts = {k: Counter() for k in (*ROLES, "first", "later")}
        flags, seen, ids = Counter(), set(), set()
        for e in attempts:
            if not isinstance(e.get("attempt_id"), str) or not e["attempt_id"] or e["attempt_id"] in ids:
                flags["invalid_or_duplicate"] += 1
                continue
            ids.add(e["attempt_id"])
            role = e.get("agent")
            if role == "synopsis":
                role = "synopses"
            c = usage.summarize([e])
            if role in parts:
                parts[role].update(c)
            if role == "translator":
                parts["translator"]["any_hit"] += int(c["cached_tokens"] > 0)
                key = (e.get("run"), e.get("page"))
                parts["later" if key in seen else "first"].update(c)
                seen.add(key)
        parts["total"] = usage.summarize(attempts)
        flags["unknown"] += parts["total"]["requests"] - parts["total"]["known"]
        if len(starts) != 1 or len(ends) != 1 or starts[0].get("run") != ends[0].get("run"):
            flags["incomplete_run"] += 1
        if any(e.get("type") in ("error", "stopped") for e in events):
            flags["interrupted"] += 1
        if starts and any(e.get("run") != starts[0].get("run") for e in attempts):
            flags["mismatched_run"] += 1
        return parts, flags, sum(len(e.get("pages", [])) for e in starts)
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("missing or repeated boundaries")
    start, end = starts[0], ends[0]
    if start.get("run") != end.get("run"):
        raise ValueError("mismatched run")
    parts = {k: Counter() for k in (*ROLES, "first", "later")}
    flags = Counter(legacy=1)
    seen = set()
    for e in events:
        k = e.get("type")
        if k == "usage":
            if e.get("agent", "translator") != "translator":
                raise ValueError("new event schema")
            v = counts(e, True)
            if not v["prompt_tokens"]:
                flags["unknown_input"] += 1
            v["any_hit"] = int(v["cached_tokens"] > 0)
            parts["translator"].update(v)
            parts["later" if e["page"] in seen else "first"].update(v)
            seen.add(e["page"])
        elif k in ("inpaint_done", "proofread_done"):
            if "usage" in e:
                parts[k.split("_")[0]].update(counts(e["usage"]))
            else:
                flags["missing_stage_usage"] += 1
        elif k in ("error", "stopped"):
            flags[k] += 1
    synopsis = start.get("synopses") or {}
    if "usage" in synopsis:
        parts["synopses"].update(counts(synopsis["usage"]))
    if synopsis.get("failed"):
        flags["synopsis_failures"] += len(synopsis["failed"])
    if "redo" not in start and not end.get("redo"):
        total = counts(end["totals"])
        if total["requests"] != parts["translator"]["requests"]:
            raise ValueError("missing translator usage")
        recall = {k: total[k] - parts["translator"][k] for k in FIELDS}
        recall["requests"] = int(end["totals"]["recall_requests"])
        parts["recall"].update(counts(recall))
    for k in ROLES:
        if parts[k]["requests"] and not parts[k]["prompt_tokens"]:
            flags["zero_input_" + k] += 1
    parts["total"] = sum((parts[k] for k in ROLES), Counter())
    return parts, flags, len(start["pages"])


def summary(c):
    p, h = c["prompt_tokens"], c["cached_tokens"]
    rate = f"{100*h/p:.3f}%" if p else "n/a"
    return f"{c['requests']:6} {p:12,} {h:12,} {p-h:12,} {c['completion_tokens']:10,} {rate:>8}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    files = {p.resolve() for a in args.inputs for p in
             (a.glob("*.jsonl") if a.is_dir() else [a]) if p.suffix.lower() == ".jsonl"}
    if not files:
        parser.error("no .jsonl files")
    keys = (*ROLES, "total", "first", "later")
    sums = {k: Counter() for k in keys}
    flags = Counter()
    pages = skipped = 0
    visited = set()
    print("run or role        calls        input       cached     uncached     output     rate")
    for path in sorted(files, key=lambda p:p.name):
        try:
            # A log copied under a different name must not change the weighted result.
            with path.open(encoding="utf-8-sig") as f:
                events = [json.loads(line) for line in f if line.strip()]
            ids = {e.get("attempt_id") for e in events if e.get("type") == "api_attempt"}
            if ids & visited:
                raise ValueError("overlapping attempt IDs")
            parts, warnings, n = read_run(path, events)
            visited.update(ids)
            stats = usage.profile(events)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as err:
            print("skipped", path.stem, type(err).__name__)
            skipped += 1
            continue
        for k in keys:
            sums[k].update(parts[k])
        flags.update(warnings)
        pages += n
        print(f"{path.stem:17}", summary(parts["total"]),
              "saved={saved} flags={flags} page_p50_s={p50} page_p95_s={p95} logged_s={seconds}".format(**stats))
    print(f"runs={len(files)-skipped}, excluded={skipped}, pages_listed={pages}, warnings={dict(flags)}")
    for k in keys:
        print(f"{k:17}", summary(sums[k]))
    c = sums["total"]
    valid = usage.verdict(c) if not skipped and not any(flags.values()) else None
    print("coverage={}/{} retries={} failed_or_cancelled={} uncached/page={} target96={}".format(
        c["known"], c["requests"], c["retries"], c["failed"],
        round((c["prompt_tokens"]-c["cached_tokens"])/pages, 2) if pages and (c["known"] or flags.get("legacy")) else "n/a",
        "unverified" if valid is None else "pass" if valid else "fail"))
    print("translator calls with any cached tokens:", sums["translator"]["any_hit"])
    print("first and later partition translator only. Warnings can indicate unreported usage.")
    if skipped:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
