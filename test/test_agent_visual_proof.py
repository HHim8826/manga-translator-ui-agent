"""Regression cases from the paired-page review. No credentials, network or manga required."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from manga_translator.agent import lettering, visual
from manga_translator.agent.events import read_events
from manga_translator.agent.page import PageDoc
from manga_translator.agent.workflow import run_agent_workflow
from test_agent_core import FakeTranslator, ScriptedClient, _calls, _decode, _finish_page, make_page
from test_agent_notes import NOTE, _session
from test_agent_render import Cfg
from test_agents_page import _t, app  # noqa: F401


@pytest.mark.parametrize("label", ["最新②巻", "発 売 中!!", "コミックス第２巻好評発売中", "■次話につづく！"])
def test_promotion_has_no_translation_or_erasure(tmp_path, label):
    s, tools, _ = _session(tmp_path)
    args = {**NOTE, "category": "other", "source_text": label}
    assert tools.execute("set_text", args).ok
    assert s.doc.get(1).skipped and not s.doc.get(1).translation
    assert tools.execute("note_region", args).ok and not s.doc.notes_of(s.doc.get(1))
    assert not _decode(s.doc.output_mask())[20:120, 20:60].any()


def test_story_references_and_mixed_labels_are_not_auto_skipped():
    for text in ["第2巻第21話", "第19話 由々しき問題です", "二人の冒険！第2巻発売中", "発売中止", "最新情報"]:
        assert not lettering.notice(text, "other")
    assert not lettering.notice("発売中!!", "dialogue")


def test_jewels_and_linked_handwriting_are_not_notes(tmp_path):
    s, tools, _ = _session(tmp_path)
    for category in ["dialogue", "narration"]:
        result = tools.execute("note_region", {**NOTE, "category": category})
        assert not result.ok and "set_text" in result.text
    s.doc.link([1, 2], "one call")
    assert not tools.execute("note_region", NOTE).ok
    assert tools.execute("set_text", NOTE).ok
    assert not s.doc.get(1).skipped
    # A None delta means the original erasure mask is retained.
    assert _decode(s.doc.json_data()[s.doc.key]["mask_raw"])[20:120, 20:60].any()


def test_gutter_must_not_be_crossed():
    gray = np.full((450, 400), 255, np.uint8)
    gray[240:243] = 0
    assert lettering.crosses_rule(gray, [50, 150, 70, 200], [80, 213, 100, 260])
    assert not lettering.crosses_rule(gray, [50, 150, 70, 200], [80, 140, 100, 200])
    assert lettering.crosses_rule(gray.T, [150, 50, 200, 70], [213, 80, 260, 100])


def test_continuing_sentence_and_protected_changes(tmp_path):
    s, tools, _ = _session(tmp_path)
    for i in (1, 2):
        s.doc.set_text(i, "text", "文字")
    s.doc.get(2).font = "STZhongsong"
    s.doc.link([1, 2], "continuation")
    assert list(lettering.mixed_faces(s.doc.active_regions()))
    s.doc.link([1, 2], "aside", "original switches from speech to thought")
    assert not list(lettering.mixed_faces(s.doc.active_regions()))
    assert s.doc.sidecar()["regions"][0]["lettering_change"]


def test_split_columns_share_size_only_if_close_and_unlocked(tmp_path):
    boxes = [(180, 12, 215, 192), (105, 14, 156, 193), (49, 16, 79, 206)]
    source, saved = make_page(tmp_path, boxes=boxes)
    doc = PageDoc.load(source, saved)
    for i, text in enumerate(["還有，艾凡", "不用向陛下", "確認一下嗎？"], 1):
        doc.set_text(i, "original", text)
    doc.link([1, 2, 3], "one bubble")
    out = doc.to_json_regions()
    assert len({r["agent_column_size"] for r in out}) == 1
    assert all(20 <= r["font_size"] <= 30 for r in out)
    doc.get(2).user_edited = True
    assert not lettering.column_sizes(doc.active_regions())
    doc.get(2).user_edited = False
    doc.get(2).font = "special"
    assert not lettering.column_sizes(doc.active_regions())


def test_preserve_question_and_pause_without_freezing_wording():
    assert lettering.lost_marks("……どうする？", "……怎麼辦？", "怎麼辦？")
    assert lettering.lost_marks("無傷だと……？", "毫髮無傷……？", "沒受傷")
    assert lettering.lost_marks("...?", "...?", "?")
    assert not lettering.lost_marks("無傷だと……？", "毫髮無傷……？", "沒受傷︙？")


class Exports(FakeTranslator):
    async def translate_batch(self, items, save_info=None):
        if self.template:
            return await super().translate_batch(items, save_info)
        for source, _ in items:
            output = Path(source).with_suffix(".out.png")
            Image.new("RGB", (320, 240), "white").save(output)
            self.on_result_saved(SimpleNamespace(image_name=source, output_path=str(output)))
        return ["saved"] * len(items)


class Inspect(ScriptedClient):
    def __init__(self, folder, change=False):
        super().__init__(_finish_page() + _finish_page())
        self.folder = folder
        self.seen = []
        self.change = change

    async def complete(self, messages, tools, tool_choice, **kwargs):
        if not tools or tools[0]["function"]["name"] != "inspect_output":
            return await super().complete(messages, tools, tool_choice, **kwargs)
        self.seen.append([p["image_url"]["url"] for p in messages[-1]["content"] if p["type"] == "image_url"])
        if self.change:
            (self.folder / "001.out.png").write_bytes(b"edited while checking")
        return _calls(("inspect_output", {"page": "001", "issues": [
            {"id": 1, "kind": "layout", "reason": "Lettering has lost weight"}]}),
                      ("inspect_output", {"page": "002", "issues": []}))


@pytest.mark.parametrize("proof,steps,changed,expected", [(True, 3, False, 2), (True, 3, True, 1),
                                                           (True, 1, False, 0), (False, 8, False, 0)])
def test_proof_uses_current_pairs_and_respects_budget(tmp_path, proof, steps, changed, expected):
    chapter = tmp_path / "chapter"
    chapter.mkdir()
    client = Inspect(chapter, changed)
    items = [(str(chapter / name), Cfg) for name in ["001.png", "002.png"]]
    result = asyncio.run(run_agent_workflow(Exports(tmp_path), items, {}, client=client,
                                            agent_settings={"inpaint_review": False, "proofread": proof,
                                                            "proofread_steps": steps}))
    assert result == ["saved", "saved"]
    work = chapter / "manga_translator_work" / "agent"
    events = list(read_events(str(next((work / "runs").glob("*.jsonl")))))
    if proof:
        assert next(e for e in events if e["type"] == "visual_done")["checked"] == expected
    if not expected:
        assert not client.seen
        return
    assert len(client.seen) == 1 and len(client.seen[0]) == 4
    assert client.seen[0][0] != client.seen[0][1]
    side = json.loads((work / "pages" / "001.agent.json").read_text("utf8"))
    if changed:
        assert "visual_proofread" not in side
    else:
        record = side["visual_proofread"]
        assert record["flagged"] == 1
        assert record["output_sha256"] == visual.fingerprint(items[0][0], chapter / "001.out.png")[1]
        assert any(f.get("stage") == "visual" for f in side["review_flags"])


def test_untrusted_inspection_result_cannot_mark_other_pages():
    with pytest.raises(ValueError):
        visual._reports(_calls(("inspect_output", {"page": "old", "issues": []})), {"001": None})


def test_partial_run_and_visual_states(app):  # noqa: F811
    from ui.main_page.pages.agents_page import AgentsPage
    page = AgentsPage(_t)
    page.replay([{"type": "run_start", "run": "r", "pages": ["001.jpg", "002.jpg"]},
                 {"type": "page_done", "run": "r", "page": "001", "status": "done"},
                 {"type": "run_end", "run": "r", "pages": 1, "total": 2, "done": 1,
                  "missing_pages": {"002": "not_reached"}},
                 {"type": "visual_start", "run": "r", "pages": 1},
                 {"type": "visual_page", "run": "r", "page": "001", "status": "checked"},
                 {"type": "visual_done", "run": "r", "pages": 1, "checked": 1}])
    assert "Agents Partial" in page.status_label.text() and "checked=1" in page.status_label.text()
    assert "Agents Compared" in page._page_text("001")
    page.close()


def test_dark_stroke_weight_warns_only_for_styled_dialogue(tmp_path):
    from manga_translator.agent.render_check import Drawn, size_issues, stroke_weight
    source, data = make_page(tmp_path)
    doc = PageDoc.load(source, data)
    r = doc.set_text(1, "百人", "百人")
    snap = SimpleNamespace(erase=np.ones((80, 80), np.uint8), erase_origin=(0, 0))

    def weight(width):
        img = np.full((80, 80), 255, dtype=np.uint8)
        img[5:75, 10:10 + width] = 0
        img[5:75, 38:38 + width] = 0
        img[5:75, 65:65 + width] = 0
        return stroke_weight(img, snap, 60)

    measurements = {1: Drawn(60, 60, source_weight=weight(10), drawn_weight=weight(4))}
    assert measurements[1].source_weight > measurements[1].drawn_weight > 0
    assert not size_issues(doc, measurements)
    r.style = "強調對白"
    assert [i.code for i in size_issues(doc, measurements)] == ["drawn_light"]
    r.user_font = True
    assert not size_issues(doc, measurements)


def test_try_another_face_without_writing_it(tmp_path):
    from test_agent_extra_tools import Renderer
    s, tools, _ = _session(tmp_path)
    s.font_choices = ["Alternative"]
    s.render_backend = Renderer()
    r = s.doc.set_text(1, "字", "字")
    r.font = "Original"
    assert tools.execute("preview_render", {"id": 1, "font": 1}).ok
    assert s.render_backend.pages[-1]["regions"][0]["font_family"] == "Alternative"
    assert r.font == "Original"
    assert not tools.execute("preview_render", {"id": 1, "font": 2}).ok
    assert r.font == "Original"


def test_partial_visual_inspection_excludes_run_from_cache_acceptance():
    from manga_translator.agent.usage import workflow_issues
    events = [
        dict(type="run_start", pages=["001.jpg"], visual_proofread=True),
        dict(type="page_done", page="001", status="done"),
        dict(type="run_end", total=1, done=1, pages=1),
        dict(type="render_start", pages=1),
        dict(type="render_done", page="001", result="saved"),
    ]

    def issues():
        return workflow_issues([dict(e, run="chapter") for e in events])

    assert issues()["unfinished_review"]
    events.extend([dict(type="visual_start", pages=1),
                   dict(type="visual_page", page="001", status="checked", images=2, output_sha256="a" * 64),
                   dict(type="visual_done", pages=1, checked=1)])
    assert not issues()
    events[-2]["status"] = "unchecked"
    assert issues()["unfinished_review"]
