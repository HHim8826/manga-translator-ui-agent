"""The audit of 2026-12-02 (four reviewers: UX, performance, the agent's core, the desktop side)."""
import asyncio
import json
import os
import types

import pytest

from manga_translator import api_key_rotation as rotation
from manga_translator.agent import json_guard, review
from manga_translator.agent import work_memory
from manga_translator.agent.client import quota_reset_seconds
from manga_translator.agent.resume import FINGERPRINTS, USERS_SAVE, previous_states
from manga_translator.agent.runner import AgentRunner
from manga_translator.agent.store import AgentStore
from manga_translator.agent.work_memory import EarlierTranslations, chapter_order, chapter_translations

from test_agents_page import _t, app  # noqa: F401  (one QApplication for the session)
from test_agent_core import FakeTranslator, ScriptedClient, _finish_page, _runner, make_page, run_agent_workflow


class Cfg:
    class translator:
        target_lang = "CHT"


class RenderWritesJson(FakeTranslator):
    """As the real render: load_text mode writes each page's JSON back (font sizes, the export folder)
    before the image is saved and on_result_saved is called; a JSON the user took is left."""

    async def translate_batch(self, images_with_configs, save_info=None):
        if self.load_text and self.save_text:
            from manga_translator.utils.path_manager import find_json_path

            for path, _ in images_with_configs:
                guard = getattr(self, "json_save_guard", None)
                if guard is not None and not guard(path):
                    continue
                json_path = find_json_path(path)
                with open(json_path, encoding="utf-8") as fh:
                    data = json.load(fh)
                for region in next(iter(data.values()))["regions"]:
                    region["font_size"] = region.get("font_size", 24)
                with open(json_path, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, ensure_ascii=False, indent=4)
        return await super().translate_batch(images_with_configs, save_info)


def test_the_renders_json_write_back_is_the_runs_not_the_users(tmp_path):
    """Every rendered page was fingerprinted as saved by the user in the editor: the next run said so of
    every page, and the redo of an inpaint review left them all as the user's (no request)."""
    folder = tmp_path / "chapter"
    folder.mkdir()
    paths = [str(folder / "001.png"), str(folder / "002.png")]
    json_guard.reset()
    asyncio.run(run_agent_workflow(RenderWritesJson(tmp_path), [(p, Cfg) for p in paths], {},
                                   client=ScriptedClient(_finish_page() * 2), log=lambda m: None,
                                   agent_settings={"inpaint_review": False, "recall_pass": False}))
    store = AgentStore(str(folder / "manga_translator_work"))
    with open(os.path.join(store.agent_dir, FINGERPRINTS), encoding="utf-8") as fh:
        prints = json.load(fh)
    assert set(prints) == {"001", "002"} and USERS_SAVE not in prints.values()
    assert [(s.status, s.edited, s.users) for s in previous_states(paths)] == [("done", False, False)] * 2


def test_a_confidence_that_is_not_a_number_changes_nothing():
    """set_text / note_region changed the region, then failed on float("high"): a note's region was
    left kept as drawn without its note, taken as finished."""
    from test_agent_notes import NOTE, _session

    import tempfile
    from pathlib import Path

    session, tools, json_path = _session(Path(tempfile.mkdtemp()))
    doc = session.doc
    result = tools.execute("set_text", {"id": 2, "source_text": "abc", "translation": "譯文", "category": "dialogue",
                                        "confidence": "high"})
    assert not result.ok and "confidence must be a number" in result.text
    assert doc.regions[2].translation in (None, "") and 2 in doc.missing()
    assert tools.execute("note_region", NOTE).ok
    notes = [n.id for n in doc.notes_of(doc.regions[1])]
    result = tools.execute("note_region", {**NOTE, "confidence": [0.9]})
    assert not result.ok and [n.id for n in doc.notes_of(doc.regions[1])] == notes
    assert tools.execute("set_text", {"id": 2, "source_text": "abc", "translation": "譯文",
                                     "category": "dialogue", "confidence": "0.7"}).ok
    assert doc.regions[2].confidence == 0.7


def test_one_proofread_call_that_fails_on_the_disk_does_not_end_the_proofreading(tmp_path, monkeypatch):
    from manga_translator.agent import proofread, redo
    from manga_translator.agent.proofread import Proofreader
    from manga_translator.agent.settings import AgentSettings
    from manga_translator.agent.workflow import _proofread
    from test_agent_core import _calls
    from test_agent_proofread import _translated_chapter

    pages, store, events, runner = _translated_chapter(tmp_path)
    real = proofread.write_json_atomic

    def held(path, data):
        if path.endswith("001_translations.json"):
            raise PermissionError(13, "being used by another process", path)
        return real(path, data)

    monkeypatch.setattr(proofread, "write_json_atomic", held)
    client = ScriptedClient([], proof=[
        _calls(("revise_text", {"page": "001", "id": 1, "translation": "改一", "reason": "r"}),
               ("revise_text", {"page": "002", "id": 2, "translation": "改二", "reason": "r"})),
        _calls(("finish_proofread", {"note": "ok"}))])
    proofreader = Proofreader(AgentSettings(), client, store, events, "CHT", runner.memory)
    result = asyncio.run(_proofread(proofreader, [p for p, _ in pages], events, lambda m: None))
    assert result["status"] == "done" and len(client.proof_requests) == 2
    assert not redo.read(store)
    data = json.load(open(pages[1][1], encoding="utf-8"))
    assert "改二" in [r.get("translation") for r in next(iter(data.values()))["regions"]]


class _Limit(Exception):
    status_code = 429

    def __init__(self):
        super().__init__("Error code: 429 - usage_limit_reached")
        self.body = {"error": {"type": "usage_limit_reached", "resets_in_seconds": 600}}


def test_a_kept_429_counts_its_reset_from_when_it_came(monkeypatch):
    """Raised again minutes later from the kept error, the reset was put that much later."""
    monkeypatch.setattr(rotation, "_now", lambda: 1000.0)
    kept = rotation.KeptAPIError(_Limit())
    assert quota_reset_seconds(kept, now=1300.0) == 300
    assert quota_reset_seconds(_Limit(), now=1300.0) == 600  # one that came now
    assert quota_reset_seconds(kept, now=2000.0) == 0


def test_an_extra_chapter_comes_after_the_chapter_before_it():
    assert chapter_order("第27話") < chapter_order("第27.5話") < chapter_order("第28話")
    assert chapter_order("第２７話_1") < chapter_order("第２７.５話_2") < chapter_order("第２８話_3")
    assert chapter_order("Ch 9") < chapter_order("Ch 10") and chapter_order("001") < chapter_order("010")
    assert chapter_order("第27.5話") < chapter_order("第27.6話") and chapter_order("27.json") < chapter_order("27a.json")


def test_a_save_in_the_editor_while_the_review_writes_its_image_stays_the_users(tmp_path):
    """The review read the user's JSON after writing its image, put its mask in it and noted it: the
    user's file was taken for the run's."""
    from test_agent_inpaint import _calls as review_calls
    from test_agent_inpaint import _reviewer

    reviewer, client, backend, store, events, path, json_path = _reviewer(
        tmp_path, [review_calls(("finish_review", {}))], fill_flat_areas=False)
    json_guard.reset()
    json_guard.note(json_path)  # the run wrote the page
    users = {"001": {"regions": [], "mask_raw": "", "user": True}}
    save = backend.save

    def save_while_the_user_saves(image, composite):
        out = save(image, composite)
        os.utime(json_path, ns=(1, 1))  # the editor's save: another time stamp
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(users, fh)
        return out

    reviewer.save_image = save_while_the_user_saves
    outcome = asyncio.run(reviewer.review_page(path))
    events.close()
    assert outcome["status"] == "skipped" and json.load(open(json_path, encoding="utf-8")) == users
    assert json_guard.taken(json_path)


def test_stopped_while_the_synopses_are_written_is_not_ended_before_translating(app):  # noqa: F811
    from ui.main_page.pages.agents_page import AgentsPage

    page = AgentsPage(_t)
    page.set_task_running(True)
    live = page._handle_live
    live({"type": "workflow_stage", "stage": "start", "pages": 2, "run": ""})
    live({"type": "run_start", "run": "r1", "batch": "b1", "chapter": "ch01", "pages": ["001.jpg"], "model": "m"})
    live({"type": "render_done", "run": "r1", "page": "001", "agent": "render", "result": "saved",
          "image": "C:/ch01/001.jpg", "output": "C:/out/ch01/001.png"})
    assert page._last_output
    live({"type": "workflow_stage", "stage": "synopses", "done": 1, "total": 5, "run": ""})
    live({"type": "stopped", "run": "r2", "agent": "workflow", "stage": "agent", "page": None})
    page.set_task_running(False)
    assert page.status_label.text() != "Agents Stage Ended"
    live({"type": "workflow_stage", "stage": "start", "pages": 1, "run": ""})  # the next run
    assert page._last_output == ""  # not the chapter before's output folder


def test_three_failed_pages_say_so_in_the_users_language_and_how_to_retry(app):  # noqa: F811
    from ui.main_page.pages.agents_page import AgentsPage

    page = AgentsPage(_t)
    page.replay([
        {"type": "run_start", "run": "r1", "batch": "b1", "chapter": "第37話", "pages": ["001.jpg"], "model": "m"},
        {"type": "error", "run": "r1", "agent": "translator", "page": None,
         "error": "three pages failed in a row; stopping the run"},  # a log from before its code
    ])
    row = page.timeline.topLevelItem(page.timeline.topLevelItemCount() - 1)
    assert row.text(3) == "Agents Error Three Failed" and row.text(4) == "Agents Error Retry Hint"


def test_a_flag_marked_dealt_with_is_kept_grey_and_not_counted(app, tmp_path):  # noqa: F811
    from test_agent_review import _agent_page, _panel

    image_path, _, store, regions = _agent_page(tmp_path)
    page = review.load(image_path)
    assert review.open_flags(page.flags) == 4
    review.set_resolved(page, page.flags[1], True)
    again = review.load(image_path)
    assert again.flags[1].resolved and review.open_flags(again.flags) == 3
    assert store.load_sidecar("001")["review_flags"][1]["resolved"] is True

    panel = _panel(image_path, regions)
    counts = []
    panel.count_changed.connect(counts.append)
    flags = panel.tree.topLevelItem(0)
    assert flags.text(0) == "Agent Review Flags count=3"
    panel.tree.setCurrentItem(flags.child(0))
    assert panel.resolve_button.isEnabled() and panel.resolve_button.text() == "Agent Review Resolve"
    panel._toggle_resolved()
    assert counts[-1] == 2 and panel.tree.topLevelItem(0).text(0) == "Agent Review Flags count=2"
    assert panel.resolve_button.text() == "Agent Review Unresolve"
    panel._toggle_resolved()
    assert counts[-1] == 3

    # the AI Agent wrote the page again meanwhile: nothing is marked, the panel says why
    side = store.load_sidecar("001")
    side["review_flags"][0]["reason"] = "another"
    store.save_sidecar("001", side)
    panel.tree.setCurrentItem(panel.tree.topLevelItem(0).child(0))
    panel._toggle_resolved()
    assert panel.summary_label.text().startswith("Agent Review Resolve Failed")


def test_a_sidecar_held_by_another_program_is_said_so(app, tmp_path, monkeypatch):  # noqa: F811
    from test_agent_review import _agent_page, _panel

    image_path, _, store, regions = _agent_page(tmp_path)

    def held(*_args, **_kwargs):
        raise PermissionError(13, "being used by another process")

    monkeypatch.setattr(review, "load", held)
    assert _panel(image_path, regions).summary_label.text().startswith("Agent Review Unreadable error=PermissionError")


def test_a_page_json_is_parsed_once_while_it_stays_as_it_is(tmp_path, monkeypatch):
    work = tmp_path / "ch01" / "manga_translator_work" / "json"
    work.mkdir(parents=True)
    page = work / "001_translations.json"
    page.write_text(json.dumps({"x": {"regions": [{"text": "あ", "translation": "甲"}], "mask_raw": "M" * 1000}}),
                    encoding="utf-8")
    loads = []
    real = work_memory.json.load
    monkeypatch.setattr(work_memory.json, "load", lambda fh: loads.append(1) or real(fh))
    first = chapter_translations(str(tmp_path / "ch01" / "manga_translator_work"), "ch01")
    again = chapter_translations(str(tmp_path / "ch01" / "manga_translator_work"), "ch01")
    assert first == again == [{"chapter": "ch01", "page": "001", "source": "あ", "translation": "甲"}]
    assert len(loads) == 1
    page.write_text(json.dumps({"x": {"regions": [{"text": "あ", "translation": "乙乙"}]}}), encoding="utf-8")
    assert chapter_translations(str(tmp_path / "ch01" / "manga_translator_work"), "ch01")[0]["translation"] == "乙乙"


def test_the_search_of_the_earlier_chapters_stops_at_its_hits():
    earlier = EarlierTranslations("", "")
    earlier._entries = [{"chapter": f"c{i}", "page": "001", "source": f"ショッピング {i}", "translation": "逛街"}
                        for i in range(50)] + [{"chapter": "x", "page": "001", "source": "別", "translation": "別"}]
    hits = earlier.search("ショッピング", 3)
    assert [h["chapter"] for h in hits] == ["c0", "c1", "c2"]
    assert earlier.search("逛街", 100) == earlier._entries[:50] and earlier.search("無", 5) == []


def test_pages_in_a_row_start_their_recap_the_same(tmp_path, monkeypatch):
    """A page's request starts with the recap; it began with the list of every earlier page, and its
    first page moved on each page: no request shared its start with the one before (none of it was
    cached)."""
    from manga_translator.agent import runner as runner_module

    pages = [make_page(tmp_path, "001")]
    runner, _client, _store, events = _runner(tmp_path, pages, _finish_page())
    asyncio.run(runner.run())
    events.close()
    runner.session.past += [{"page": f"{i:03d}", "id": 1, "source": "s" * 40, "translation": "t" * 40,
                             "category": None} for i in range(2, 31)]
    monkeypatch.setattr(runner_module, "RECAP_CHARS", 900)  # about eight pages
    moved = 0
    for page in range(14, 30):
        before, after = runner.recap(f"{page:03d}"), runner.recap(f"{page + 1:03d}")
        start = before.rsplit("Pages before this one", 1)[0]
        assert after.rsplit("Pages before this one", 1)[1].startswith(", already translated:")
        moved += not after.startswith(start)
    assert moved <= 16 // runner_module.RECAP_STEP + 1


def test_the_page_flags_the_program_writes_are_in_the_target_language():
    fake = types.SimpleNamespace(target_lang="CHT")
    assert AgentRunner._human(fake, "step_limit_missing", steps=40, missing="#3, #5") == \
        "做了 40 步後停止，#3, #5 還沒有譯文（保留原文，沒有塗掉）"
    assert AgentRunner._human(fake, "context_limit", tokens=120000).startswith("對話超過上限")
    fake.target_lang = "KOR"  # a language without its texts: English
    assert AgentRunner._human(fake, "done_missing", missing="#2").startswith("marked done with #2")
