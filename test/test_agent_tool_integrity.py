"""Regression tests for draft persistence, replay, cache acceptance and tool writes."""
import asyncio
import json
import runpy
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pytest
from PIL import Image
from PyQt6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFileDialog, QPlainTextEdit

from manga_translator.agent import inpaint_review, store
from manga_translator.agent.settings import AgentSettings
from manga_translator.agent.synopses import Synopses
from manga_translator.agent.tools import ToolRegistry
from test_agent_core import _session
from test_agent_inpaint import _built
from test_agents_page import _t, app  # noqa: F401


def _memory(tmp_path):
    memory = Synopses(str(tmp_path))
    for name in ("A", "B"):
        memory.put(name, str(tmp_path / name), name + " old", "key", "CHT")
    return memory


def test_save_all_edited_chapters(tmp_path, app, monkeypatch):  # noqa: F811
    from ui.main_page.pages.agents_page import AgentsPage
    memory = _memory(tmp_path)
    page = AgentsPage(_t)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (memory.path, ""))

    def edit(dialog):
        choice = dialog.findChild(QComboBox)
        text = next(w for w in dialog.findChildren(QPlainTextEdit) if not w.isReadOnly())
        buttons = dialog.findChild(QDialogButtonBox)
        rebuild = next(b for b in buttons.buttons() if buttons.buttonRole(b) == QDialogButtonBox.ButtonRole.ActionRole)
        assert rebuild.isEnabled()
        text.setPlainText("A edited")
        choice.setCurrentIndex(1)
        text.setPlainText("B edited")
        choice.setCurrentIndex(0)
        assert text.toPlainText() == "A edited" and not rebuild.isEnabled()
        choice.setCurrentIndex(1)
        buttons.button(QDialogButtonBox.StandardButton.Save).click()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", edit)
    page._review_memory()
    page.close()
    for item in memory.load().values():
        assert item["synopsis"] == item["name"] + " edited"
        assert item["previous"]["synopsis"] == item["name"] + " old"


def test_stale_draft_prevents_partial_save(tmp_path):
    memory = _memory(tmp_path)
    old = memory.load()
    a, b = old
    memory.correct(b, old[b], "outside edit")
    with pytest.raises(ValueError, match="changed"):
        memory.correct_many({a: (old[a], "A edited"), b: (old[b], "B edited")})
    assert memory.load()[a] == old[a]
    assert memory.load()[b]["synopsis"] == "outside edit"


def test_malformed_fields_do_not_interrupt_replay(app, tmp_path):  # noqa: F811
    from ui.main_page.pages.agents_page import AgentsPage
    page = AgentsPage(_t)
    path = tmp_path / "old.jsonl"
    log = [dict(type="run_start", pages=["a.png", "b.png"]),
           dict(type="page_done", page="a", flags="broken"),
           dict(type="page_done", page="b", confidence=float("nan")),
           dict(type="render_check", page="a", issues=[{"region": "?"}]),
           dict(type="tool_call", tool=["undo"]),
           dict(type="pending_steps", steps={"render": [{}]}),
           dict(type="page_done", page="b", flags=1, status="done"),
           dict(type="run_end", total=2, done=1)]
    path.write_text("\n".join(map(json.dumps, log)), encoding="utf8")
    page.open_run_log(str(path))
    assert "Partial" in page.status_label.text() and page._pages["b"]["flags"] == 1
    assert not page._pages["a"].get("translated")
    other = tmp_path / "invalid.jsonl"
    other.write_text(json.dumps(dict(type="run_start", pages=["x"], redo=dict(proofread="no"))), encoding="utf8")
    page.open_run_log(str(other))
    assert page._viewing_log == str(path) and "b" in page._pages
    page.close()


def _workflow():
    return [dict(run="r", **e) for e in [
        dict(type="run_start", pages=["001.png", "002.png"]),
        dict(type="api_attempt", attempt_id="1", status="ok", agent="translator",
             prompt_tokens=100, cached_tokens=97, completion_tokens=4),
        dict(type="page_done", page="001", status="done"),
        dict(type="page_done", page="002", status="done"),
        dict(type="run_end", pages=2, total=2, done=2),
        dict(type="proofread_start", pages=2),
        dict(type="proofread_done", finished=True),
        dict(type="render_start", pages=2, pending={"render": ["001", "002"]}),
        dict(type="render_done", page="001", result="saved"),
        dict(type="render_done", page="002", result="saved")]]


@pytest.mark.parametrize("state", ["ok", "failed", "skipped", "stopped", "unfinished", "partial",
                                   "same_page_twice", "pending", "mismatched_run", "unknown"])
def test_full_run_required_for_cache_acceptance(tmp_path, capsys, monkeypatch, state):
    events = _workflow()
    if state in ("failed", "skipped"):
        events[-1]["result"] = state
    elif state == "stopped":
        events[4]["reason"] = state
    elif state == "unfinished":
        events = events[:6]
    elif state == "partial":
        events.pop()
    elif state == "same_page_twice":
        events[-1]["page"] = "001"
    elif state == "pending":
        events[7]["pending"]["proofread"] = ["002"]
    elif state == "mismatched_run":
        events[-1]["run"] = "r2"
    elif state == "unknown":
        events[1]["cached_tokens"] = None
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(map(json.dumps, events)), encoding="utf8")
    script = Path(__file__).resolve().parents[1] / "doc/REVIEW_agents_2026-12-12/cache_audit.py"
    monkeypatch.setattr(sys, "argv", [str(script), str(path)])
    runpy.run_path(str(script), run_name="__main__")
    expected = "target96=pass" if state == "ok" else "target96=unverified"
    assert expected in capsys.readouterr().out


def test_check_page_is_read_only_and_text_only(tmp_path):
    session, tools = _session(tmp_path)
    assert not ToolRegistry(session, []).schemas()
    result = tools.execute("check_page", {})
    assert result.ok and not result.images and not result.page_done
    assert json.loads(result.text)["missing"] == [1, 2, 3]
    assert not session.review_shown and not session.doc._history and not session.doc.flags
    assert not tools.execute("mark_page_done", dict(confidence=.95)).ok


@pytest.mark.parametrize(("name", "args"), [
    ("undo", {"ignored": 123}), ("link_regions", {"ids": [1, True], "reason": "link"}),
    ("skip_region", {"id": 1, "category": "not_text", "reason": "  "}),
    ("skip_region", {"id": 1, "category": "invalid", "reason": "skip"}),
    ("mark_page_done", {"confidence": float("inf")}),
    ("mark_page_done", {"confidence": 1.1}), ("zoom", {"id": 1, "mask_others": "false"}),
    ("character_upsert", {"name": "Alice", "reason": "speaker", "notes": [123]}),
    ("glossary_upsert", {"source": "A", "target": "B", "reason": "term", "category": "typo"}),
    ("zoom", '{"id":1,"id":2}'), ("zoom", {"box": [0, 1, False, 4]}), ("undo", []),
])
def test_invalid_tool_arguments_never_mutate(tmp_path, name, args):
    session, tools = _session(tmp_path)
    result = tools.execute(name, args)
    assert not result.ok and "Error" in result.text
    assert session.doc.missing() == [1, 2, 3] and not session.doc._history
    assert not session.memory.glossary and not session.memory.characters


def test_failed_memory_writes_never_leak_into_prompt(tmp_path, monkeypatch):
    session, tools = _session(tmp_path)
    session.memory.story_update("saved")
    before = session.memory.snapshot_text()

    def fail(*args):
        raise OSError("disk busy")

    monkeypatch.setattr(store.os, "replace", fail)
    for name, args in (("story_summary_update", dict(summary="discarded")),
                       ("glossary_upsert", dict(source="A", target="B", category="Other")),
                       ("character_upsert", dict(name="Alice", notes="discarded"))):
        assert not tools.execute(name, dict(args, reason="test")).ok
    assert session.memory.snapshot_text() == before
    assert Path(session.memory._story_path).read_text(encoding="utf8").strip() == "saved"


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_inpaint_check_restores_selected_candidate(monkeypatch, cancel):
    page, backend, image, _ = _built()
    methods = ["lama_large"]
    session = inpaint_review.ReviewSession(AgentSettings(), page, Image.fromarray(image), methods)
    registry = inpaint_review.AsyncToolRegistry(session, inpaint_review.review_tools(methods))
    unit = page.by_id[1]
    chosen = unit.current
    initial = len(unit.attempts)
    args = dict(id=1, reason="retry")
    assert asyncio.run(registry.aexecute("adjust_mask", dict(args, op="dilate", px=2))).ok
    before = unit.work.copy()

    async def fail(*args):
        raise asyncio.CancelledError() if cancel else OSError("check failed")

    monkeypatch.setattr(backend, "text_map", fail)
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(registry.aexecute("inpaint_region", args))
    else:
        assert not asyncio.run(registry.aexecute("inpaint_region", args)).ok
    assert len(unit.attempts) == initial and unit.current is chosen
    assert (before == unit.work).all() and unit.history
    assert asyncio.run(registry.aexecute("undo", {"id": 1})).ok


def test_compare_marks_only_the_incomplete_batch(app, tmp_path, monkeypatch):  # noqa: F811
    from PyQt6.QtWidgets import QMessageBox
    from ui.main_page.pages.agents_page import AgentsPage
    page = AgentsPage(_t)
    current = _workflow()
    page.replay(current)
    path = tmp_path / "b.jsonl"
    path.write_text("\n".join(map(json.dumps, current[:-1])), encoding="utf8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda parent, title, text: messages.append(text))
    page._compare_runs()
    assert messages[0].count("Agents Unverified Run") == 1
    assert "B · b.jsonl · Agents Unverified Run" in messages[0]
    page.close()


def test_proofreading_rejects_unadvertised_fields_and_continues(tmp_path):
    from manga_translator.agent.events import read_events
    from manga_translator.agent.proofread import Proofreader
    from test_agent_core import ScriptedClient, _calls
    from test_agent_proofread import _translated_chapter

    pages, memory, log, runner = _translated_chapter(tmp_path)
    before = Path(pages[0][1]).read_bytes()
    change = dict(page="001", id=1, translation="rejected", reason="proofread")
    client = ScriptedClient([], proof=[_calls(("revise_text", dict(change, typo=True)),
                                              ("revise_text", dict(change, translation=["bad"])),
                                              ("finish_proofread", {}))])
    reviewer = Proofreader(AgentSettings(), client, memory, log, "CHT", runner.memory)
    result = asyncio.run(reviewer.run([p for p, _ in pages]))
    log.close()
    assert result["revised"] == 0 and result["status"] == "done"
    assert Path(pages[0][1]).read_bytes() == before
    assert [e["ok"] for e in read_events(log.path)
            if e["type"] == "tool_result" and e["agent"] == "proofread"] == [False, False, True]


def test_replacements_available_on_first_run_and_reloaded_after_edit(tmp_path, monkeypatch):
    from manga_translator.agent.fonts import as_rendered
    from manga_translator.rendering import text_replacements as rules
    path = tmp_path / "rules.yaml"
    monkeypatch.setattr(rules, "_DEFAULT_REPLACEMENTS_PATH", str(path))
    assert as_rendered("，…", {"direction": "v"}) == "︐︙" and path.is_file()
    path.write_text("vertical: []", encoding="utf8")
    rules.invalidate_replacements_cache(str(path))
    assert as_rendered("，…", {"direction": "v"}) == "，…"


def test_real_workflow_has_matching_boundaries(tmp_path):
    from manga_translator.agent import events, workflow
    from manga_translator.agent.store import AgentStore
    from manga_translator.agent.usage import workflow_issues
    from test_agent_visual_proof import Exports, Inspect
    from test_agent_redo import Cfg, _chapter
    from test_agent_inpaint import FakeBackend
    folder, paths = _chapter(tmp_path, 2)
    asyncio.run(workflow.run_agent_workflow(
        Exports(tmp_path), [(p, Cfg) for p in paths], {}, client=Inspect(folder),
        log=lambda m: None, inpaint_backend=FakeBackend(),
        agent_settings={"proofread": True, "choose_fonts": False, "fix_missing_glyphs": False}))
    store = AgentStore(str(folder / "manga_translator_work"))
    rows = events.read_events(store.latest_run_log())
    assert not workflow_issues(rows)
    assert [e["checked"] for e in rows if e["type"] == "visual_done"] == [2]
    assert workflow_issues([e for e in rows if not e["type"].startswith("visual_")])["unfinished_review"]
    invalid = []
    assert events.read_replay(store.latest_run_log(), invalid) == rows and not invalid


def test_cannot_finish_with_an_unapplied_mask():
    page, _, image, _ = _built()
    methods = ["lama_large"]
    session = inpaint_review.ReviewSession(AgentSettings(), page, Image.fromarray(image), methods)
    registry = inpaint_review.AsyncToolRegistry(session, inpaint_review.review_tools(methods))
    edit = dict(id=1, reason="mask", op="dilate", px=2)
    assert asyncio.run(registry.aexecute("adjust_mask", edit)).ok
    result = asyncio.run(registry.aexecute("finish_review", {}))
    assert not result.ok and not session.finished and "unapplied" in result.text
    assert asyncio.run(registry.aexecute("undo", {"id": 1})).ok
    assert asyncio.run(registry.aexecute("finish_review", {})).ok


def test_tool_schema_consistency_across_roles():
    from manga_translator.agent import proofread, tools
    from ui.main_page.pages.agents_page import TOOL_KEYS
    names = set()
    for group in (tools.TOOLS, inpaint_review.review_tools(["lama_large"])):
        assert len(group) == len({t.name for t in group})
        for tool in group:
            names.add(tool.name)
            assert set(tool.parameters["required"]) <= tool.parameters["properties"].keys()
            assert tool.parameters["additionalProperties"] is False
    names.update(t["function"]["name"] for t in proofread.TOOLS + [proofread.SEARCH_TOOL])
    assert names <= TOOL_KEYS.keys()
    for path in (Path(__file__).resolve().parents[1] / "desktop_qt_ui/locales").glob("*.json"):
        locale = json.loads(path.read_text(encoding="utf8"))
        if "Agents Cache" in locale:
            assert all(locale.get(TOOL_KEYS[name]) for name in names)
