"""Offline checks for export recovery, usage accounting and desktop replay."""
import asyncio
import json
import os
from types import SimpleNamespace

import _bootstrap  # noqa: F401
import pytest

from manga_translator.agent import events, json_guard, redo, usage, work_memory, workflow
from manga_translator.agent.resume import previous_states
from test_agent_core import FakeTranslator, ScriptedClient, _finish_page
from test_agent_december_review import run
from test_agent_redo import Cfg, _chapter, _json, _store
from test_agents_page import _t, app  # noqa: F401


def test_output_after_failure_makes_no_translation_request(tmp_path, monkeypatch):
    folder, paths = _chapter(tmp_path, 1)

    class Broken(FakeTranslator):
        async def translate_batch(self, images_with_configs, save_info=None):
            if self.load_text:
                raise OSError("full disk")
            return await super().translate_batch(images_with_configs, save_info)

    with pytest.raises(OSError, match="full disk"):
        run(tmp_path, paths, ScriptedClient(_finish_page()), Broken(tmp_path))
    assert previous_states(paths)[0].pending == ("render",)
    redo.failed(_store(folder), redo.PROOFREAD, ["001"])
    from manga_translator.agent import client
    monkeypatch.setattr(client, "build_client", lambda *a: pytest.fail("unexpected billable preflight"))
    renderer = FakeTranslator(tmp_path)
    asyncio.run(workflow.run_agent_workflow(
        renderer, [(p, Cfg) for p in paths], {}, render_only=True,
        agent_settings=dict(choose_fonts=False, fix_missing_glyphs=False)))
    assert [c["load_text"] for c in renderer.calls] == [True]
    assert previous_states(paths)[0].pending == ("proofread",)
    _json(folder, "001").unlink()
    assert previous_states(paths)[0].status not in ("done", "incomplete")


def test_compare_and_replace_same_metadata(tmp_path):
    path = tmp_path / "page_translations.json"
    path.write_bytes(b'{"page":{"regions":[{"translation":"A"}]}}')
    json_guard.note(str(path))
    try:
        before = path.stat()
        assert work_memory._page_lines(str(path))[0][1] == "A"
        path.write_bytes(path.read_bytes().replace(b'"A"', b'"B"'))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert work_memory._page_lines(str(path))[0][1] == "B"
        with pytest.raises(PermissionError):
            json_guard.commit(str(path), {})
        assert b'"B"' in path.read_bytes()
    finally:
        json_guard.reset()


def test_accounting_preserves_unknown_usage_and_counts_retries_once(tmp_path):
    path = tmp_path / "events.jsonl"
    ledger = usage.Ledger()
    log = events.EventLog(str(path), "r1")
    args = dict(model="model", tools=[], messages=[dict(role="user", content="private text")])
    with pytest.raises(asyncio.CancelledError), ledger.attempt("private endpoint", args, "recall", "req", 1, True):
        raise asyncio.CancelledError()
    ledger.attach(log)
    with ledger.attempt("private endpoint", args, "recall", "req", 2, False) as record:
        record["usage"] = SimpleNamespace(prompt_tokens=100, completion_tokens=4,
                                          prompt_tokens_details=SimpleNamespace(cached_tokens=96))
    log.close()
    raw = path.read_text(encoding="utf8")
    assert "private" not in raw
    failed, ok = events.read_events(str(path))
    assert failed["cached_tokens"] is None and failed["status"] == "cancelled"
    counts = usage.summarize([failed, ok, ok])
    assert counts["requests"] == 2 and counts["known"] == 1 and counts["retries"] == 1
    assert usage.verdict(counts) is None
    assert usage.verdict(usage.summarize([ok])) is True
    almost = usage.summarize([dict(ok, prompt_tokens=1000000, cached_tokens=959999)])
    assert usage.rate(almost) == "<96.00%" and usage.verdict(almost) is False
    miss = dict(ok, attempt_id="third", cached_tokens=0, prompt_tokens=1)
    assert usage.verdict(usage.summarize([ok, miss])) is False


def test_log_switch_and_pending_output_filter(tmp_path, app):  # noqa: F811
    from ui.main_page.pages.agents_page import AgentsPage
    page = AgentsPage(_t)
    path = tmp_path / "valid.jsonl"
    rows = [dict(type="run_start", run="1", pages=["a.png", "b.png"]),
            dict(type="page_done", run="1", page="a", flags=2, status="done"),
            dict(type="proofread_done", run="1", outcomes={"a": "done", "b": "read_failed"}),
            dict(type="pending_steps", run="1", steps={"render": ["b"]}),
            dict(type="render_done", run="1", page="a", result="saved")]
    path.write_text("\n".join(json.dumps(e) for e in rows) + "\n{", encoding="utf8")
    page._fit_width(800)
    page.open_run_log(str(path))
    assert "Partial" in page.status_label.text() and "pending=1" in page.progress_label.text()
    assert "reviewed=1" in page.progress_label.text()
    assert page._items["a"].text().startswith("a · ! 2")
    page.missing_output.setChecked(True)
    assert page._items["a"].isHidden() and not page._items["b"].isHidden()
    old = page.subtitle_label.text()
    bad = tmp_path / "bad.jsonl"
    bad.write_text("[]\n{", encoding="utf8")
    page.open_run_log(str(bad))
    assert page.subtitle_label.text() == old and page._viewing_log == str(path)
    page.close()


def test_synopsis_edit_is_scoped_and_detects_stale_view(tmp_path):
    from manga_translator.agent.synopses import Synopses
    store = Synopses(str(tmp_path))
    store.put("one", str(tmp_path), "first", "a", "ENG")
    key, entry = next(iter(store.load().items()))
    store.correct(key, entry, "approved")
    with pytest.raises(ValueError):
        store.correct(key, entry, "stale")
    updated = store.load()[key]
    assert updated["synopsis"] == "approved"
    store.correct(key, updated, None)
    assert not store.current(store.load()[key], "a", "ENG")


def test_ledger_preflight_before_header_does_not_break_prompt_lookup(tmp_path):
    from manga_translator.agent.work_memory import _last_prompt
    folder = tmp_path / "agent" / "runs"
    folder.mkdir(parents=True)
    items = [{"type": "api_attempt"}, {"type": "run_start", "work_prompt": {"name": "sample.yaml"}}]
    (folder / "a.jsonl").write_text("\n".join(map(json.dumps, items)), encoding="utf8")
    assert _last_prompt(str(tmp_path))[0] == "sample.yaml"


def test_conversation_window_does_not_cross_chunk_boundary(tmp_path):
    _, paths = _chapter(tmp_path, 3)
    client = ScriptedClient(_finish_page() * 3)
    run(tmp_path, paths, client, conversation_pages=2, whole_chapter_conversation=False)
    assert len(client.requests[2]) > len(client.requests[0])
    assert len(client.requests[4]) == len(client.requests[0])


def test_profile_keeps_same_page_names_in_separate_chapters():
    rows = []
    for chapter, seconds in (("one", 8), ("two", 11)):
        for kind, time in (("run_start", 0), ("page_start", 1), ("page_done", seconds + 1),
                           ("inpaint_done", seconds + 2), ("run_end", 16), ("render_done", 19)):
            rows.append(dict(type=kind, ts=f"2026-12-12T00:00:{time:02d}+08:00", run=chapter,
                             chapter=chapter, pages=["a.png"], page="a", flags=2))
    result = usage.profile(rows)
    assert result == dict(names=[("one", "a.png"), ("two", "a.png")], flags=4, saved=2,
                          p50=8, p95=11, seconds=38)
    assert usage.profile([{"type": "run_start", "pages": None}])["p95"] is None


def test_missing_json_becoming_unreadable_is_not_writable(tmp_path):
    target = str(tmp_path / "page.json")
    try:
        json_guard.watch(target)
        os.mkdir(target)
        with pytest.raises(PermissionError):
            json_guard.commit(target, {}, writer=lambda *_: pytest.fail("unsafe write"))
    finally:
        json_guard.reset()
