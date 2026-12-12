"""Proposed regression tests for the 2026-12-12 audit. Expected to FAIL at d15ee0b.

Use pytest from the project root with test/ and desktop_qt_ui/ on PYTHONPATH.
Only synthetic pages under tmp_path are processed. The API and render are fakes.
"""
import _bootstrap  # noqa: F401
import asyncio
import os
import pytest

from manga_translator.agent import proofread, redo, revise, workflow
from manga_translator.agent.resume import previous_states
from test_agent_core import (FakeTranslator, ScriptedClient, _calls, _finish_page,
                             _runner, _session, make_page)
from test_agent_redo import (Cfg, _chapter, _edit, _json, _limited_run, _redo,
                             _regions, _store)
from test_agent_synopses import _work, SynopsisClient, update, AgentSettings
from test_agent_user_edits import EditingClient, _save_in_editor

CHANGE = ("revise_text", dict(page="001", id=1, translation="machine", reason="test"))
END = ("finish_proofread", {})


def run(root, paths, client, translator=None, **opts):
    config = dict(choose_fonts=False, fix_missing_glyphs=False, recall_pass=False,
                  inpaint_review=False, **opts)
    return asyncio.run(workflow.run_agent_workflow(
        translator or FakeTranslator(root), [(p, Cfg) for p in paths], {}, client=client,
        log=lambda _: None, agent_settings=config))


def test_preprocess_preserves_late_editor_save(tmp_path):
    folder, paths = _chapter(tmp_path, 2)

    class EditorDuringBatch(FakeTranslator):
        async def translate_batch(self, images_with_configs, save_info=None):
            out = await super().translate_batch(images_with_configs, save_info)
            if self.template:
                _save_in_editor(_json(folder, "001"), "manual")
            return out

    run(tmp_path, paths, ScriptedClient(_finish_page() * 2), EditorDuringBatch(tmp_path))
    assert _regions(folder, "001")[0] == "manual"


def test_lock_read_failure_does_not_unlock_manual_text(tmp_path, monkeypatch):
    folder, paths, _ = _limited_run(tmp_path, n=1)
    _edit(folder, "001", "manual")

    def busy(*args, **kwargs):
        raise PermissionError("busy")

    monkeypatch.setattr(revise, "load_page", busy)
    _redo(tmp_path, paths, ScriptedClient([], proof=[_calls(CHANGE, END)]), revise_lock_user_edits=True)
    assert _regions(folder, "001")[0] == "manual"


def test_only_opened_pages_can_complete_proofreading(tmp_path, monkeypatch):
    folder, paths, _ = _limited_run(tmp_path, n=2)
    real = proofread.ProofPage

    def read(path):
        if path == paths[1]:
            raise PermissionError("busy")
        return real(path)

    monkeypatch.setattr(proofread, "ProofPage", read)
    _redo(tmp_path, paths, ScriptedClient([]))
    assert set(redo.read(_store(folder)).get(redo.PROOFREAD, {})) == {"002"}


def test_finish_proofread_is_final(tmp_path):
    folder, paths = _chapter(tmp_path, 1)
    run(tmp_path, paths, ScriptedClient(_finish_page(), proof=[_calls(END, CHANGE)]), proofread=True)
    assert _regions(folder, "001")[0] != "machine"


def test_rejected_ruby_cannot_commit_text(tmp_path):
    session, tools = _session(tmp_path)
    result = tools.execute("set_text", dict(id=1, source_text="test", translation="changed",
                                            category="dialogue", confidence=0.9, ruby=["invalid"]))
    assert not result.ok
    assert 1 in session.doc.missing()


def test_failed_preprocess_does_not_prefetch_recall(tmp_path):
    pages = [make_page(tmp_path, n) for n in ("001", "002")]
    runner, client, _, events = _runner(tmp_path, pages, _finish_page())
    runner.preprocess_failed = {os.path.normcase(os.path.abspath(pages[1][0])): "failure"}
    try:
        asyncio.run(runner.run())
    finally:
        events.close()
    assert len(client.recall_requests) == 1


def test_cancelled_proofreading_is_resumable(tmp_path):
    _, paths = _chapter(tmp_path, 1)
    with pytest.raises(asyncio.CancelledError):
        run(tmp_path, paths, ScriptedClient(_finish_page(), proof=[asyncio.CancelledError()]), proofread=True)
    assert redo.PROOFREAD in previous_states(paths)[0].pending


def test_next_page_does_not_use_discarded_candidate(tmp_path):
    folder, paths = _chapter(tmp_path, 2)
    client = EditingClient(_finish_page() * 2, _json(folder, "001"), 1)
    run(tmp_path, paths, client)
    assert "譯1" not in str(client.requests[2])


def test_synopsis_note_change_invalidates_entry(tmp_path):
    folder, this, prev = _work(tmp_path)
    asyncio.run(update(SynopsisClient(), AgentSettings(), "CHT", folder, str(this), "work.yaml"))
    (prev / "agent/pages/002.agent.json").write_text('{"page_note":"changed"}', encoding="utf-8")
    client = SynopsisClient()
    asyncio.run(update(client, AgentSettings(), "CHT", folder, str(this), "work.yaml"))
    assert len(client.requests) == 1


def test_failed_rewrite_cannot_reuse_other_language(tmp_path):
    folder, this, _ = _work(tmp_path)
    asyncio.run(update(SynopsisClient(), AgentSettings(), "CHT", folder, str(this), "work.yaml"))
    client = SynopsisClient(["第４０話"])
    text, _ = asyncio.run(update(client, AgentSettings(), "ENG", folder, str(this), "work.yaml"))
    assert "第４０話的摘要" not in text
