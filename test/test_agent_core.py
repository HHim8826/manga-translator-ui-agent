"""Agent workflow core: page document, memory, events, tools, runner and workflow (no network)."""
import asyncio
import base64
import json
import os

import cv2
import numpy as np
import pytest

from manga_translator.agent import events as agent_events
from manga_translator.agent.events import EventLog, read_events
from manga_translator.agent.page import PageDoc, RegionError
from manga_translator.agent.runner import AgentRunner, ChatReply, ToolCall, strip_images
from manga_translator.agent.settings import AgentSettings
from manga_translator.agent.snap import snap_text
from manga_translator.agent.store import AgentMemory, AgentStore
from manga_translator.agent.tools import AgentSession, ToolRegistry
from manga_translator.agent.workflow import run_agent_workflow


def _quad(x1, y1, x2, y2):
    return [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]


def _mask_b64(mask):
    ok, png = cv2.imencode(".png", mask)
    return base64.b64encode(png.tobytes()).decode()


def _decode(b64):
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_UNCHANGED)


def _write_column(image, x, y, letters="ABCD", step=24):
    """Vertical 'text': letters stacked in one column (strokes the detector missed)."""
    for i, letter in enumerate(letters):
        cv2.putText(image, letter, (x, y + i * step), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)


def make_page(tmp_path, stem="001", boxes=((20, 20, 60, 120), (100, 20, 140, 120), (200, 150, 280, 180)),
              unboxed=False):
    """An image, its work dir JSON (like Export Original Text writes) and the mask.
    ``unboxed`` adds a column of text at x 165-185, y 22-115 that no region covers."""
    folder = tmp_path / "chapter"
    json_dir = folder / "manga_translator_work" / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    image = np.full((240, 320, 3), 255, np.uint8)
    mask = np.zeros((240, 320), np.uint8)
    regions = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(image, (x1 + 5, y1 + 5), (x2 - 5, y2 - 5), (0, 0, 0), 2)
        mask[y1 - 4:y2 + 4, x1 - 4:x2 + 4] = 255
        regions.append({"lines": _quad(x1, y1, x2, y2), "texts": [f"text{i + 1}"], "text": f"text{i + 1}",
                        "translation": "", "font_size": 24, "direction": "vertical", "prob": 0.9,
                        "render_box_rect_local": [0, 0, 1, 1]})
    if unboxed:
        _write_column(image, 165, 40)
    image_path = str(folder / f"{stem}.png")
    cv2.imwrite(image_path, image)
    data = {image_path: {"regions": regions, "mask_raw": _mask_b64(mask), "mask_is_refined": True,
                         "skip_font_scaling": False, "original_width": 320, "original_height": 240}}
    json_path = json_dir / f"{stem}_translations.json"
    json_path.write_text(json.dumps(data), encoding="utf-8")
    return image_path, str(json_path)


# --- page document ----------------------------------------------------------------
def test_page_doc_edits_and_save(tmp_path):
    # regions 1 and 2 are two columns of one paragraph (a paragraph gap would refuse the merge)
    image_path, json_path = make_page(tmp_path, boxes=((20, 20, 60, 120), (64, 20, 104, 120), (200, 150, 280, 180)))
    doc = PageDoc.load(image_path, json_path)
    assert [r.id for r in doc.active_regions()] == [1, 2, 3]
    assert doc.missing() == [1, 2, 3]

    doc.set_text(1, "うーん", "嗯……", "dialogue", 0.9, reason="read from the page")
    kept = doc.merge([2, 1], "one bubble")
    assert kept.id == 1 and doc.regions[2].merged_into == 1
    assert kept.translation is None  # merged text must be set again
    with pytest.raises(RegionError, match="merged into #1"):
        doc.get(2)
    doc.set_text(1, "うーんそうだね", "嗯……是啊", "dialogue", 0.8)
    doc.skip(3, "sign", "background sign stays")
    assert doc.missing() == []

    doc.save()
    saved = json.load(open(json_path, encoding="utf-8"))
    page = next(iter(saved.values()))
    assert len(page["regions"]) == 1
    region = page["regions"][0]
    assert region["translation"] == "嗯……是啊" and region["texts"] == ["うーんそうだね"]
    assert len(region["lines"]) == 2 and "render_box_rect_local" not in region
    mask = _decode(page["mask_raw"])
    assert mask[160, 240] == 0, "skipped sign must leave the mask"
    assert mask[60, 40] == 255 and mask[60, 84] == 255, "kept text stays in the mask"


def test_page_doc_keeps_unfinished_regions_and_undo(tmp_path):
    image_path, json_path = make_page(tmp_path)
    doc = PageDoc.load(image_path, json_path)
    doc.set_text(2, "a", "甲", "dialogue", 1.0)
    doc.set_text(2, "a", "乙", "dialogue", 1.0)
    assert doc.undo() == "set_text #2" and doc.regions[2].translation == "甲"
    with pytest.raises(RegionError):
        doc.set_text(1, "x", "  ", "dialogue", 1.0)
    with pytest.raises(RegionError):
        doc.set_line_breaks(2, "丙", "")
    doc.set_order([3, 1])
    assert doc.order == [3, 1, 2]
    doc.save()
    page = next(iter(json.load(open(json_path, encoding="utf-8")).values()))
    assert [r["translation"] for r in page["regions"]] == ["", "", "甲"]
    assert page["mask_raw"] == next(iter(json.load(open(json_path, encoding="utf-8")).values()))["mask_raw"]


def test_undo_leaves_the_flags(tmp_path):
    image_path, json_path = make_page(tmp_path)
    doc = PageDoc.load(image_path, json_path)
    doc.set_text(1, "a", "甲", "dialogue", 1.0)
    doc.flag(1, "uncertain_ocr", "handwritten")
    doc.set_text(2, "b", "乙", "dialogue", 1.0)
    doc.flags.append({"region": 99, "type": "layout", "reason": "a region undo takes away", "agent": "translator"})
    assert doc.undo() == "set_text #2"  # the flag is not an edit: undo takes back set_text #2, not the flag
    assert doc.regions[2].translation is None and doc.regions[1].translation == "甲"
    assert [f["region"] for f in doc.flags] == [1]
    doc.flag(None, "other", "whole page")
    assert doc.undo() == "set_text #1" and [f["region"] for f in doc.flags] == [1, None]


def test_sidecar_matches_regions_by_center_and_bbox(tmp_path):
    image_path, json_path = make_page(tmp_path)
    doc = PageDoc.load(image_path, json_path)
    doc.set_text(1, "x", "叉", "sfx", 0.5, ruby="", reason="r")
    doc.flag(1, "uncertain_ocr", "handwritten")
    side = doc.sidecar()
    first = side["regions"][0]
    assert first["match"] == {"center": [40.0, 70.0], "bbox": [20, 20, 60, 120], "frame": None}
    assert first["reasons"] == ["r"] and side["review_flags"][0]["type"] == "uncertain_ocr"



def test_new_text_on_a_typeset_page_gets_its_vertical_punctuation(tmp_path):
    """ch33 p9, checked again: a page the render (or the editor) saved says its translations have
    the text replacements already (``skip_text_replacements``), so the next render takes
    ``translation`` as it is. The agents wrote 「哇，[BR]好險…」 there as it was and the … came out
    as three dots across the vertical line. They now store it as the render and the editor do: the
    replacements of the region's direction in ``translation``, the plain text in ``translation_raw``."""
    from manga_translator.agent.fonts import as_rendered
    from manga_translator.agent.proofread import ProofPage

    vertical = as_rendered("哇，[BR]好險…", {"direction": "v"})
    assert vertical == "哇︐[BR]好險︙"  # the rules this install ships
    assert as_rendered("哇，好險…", {"direction": "h"}) == "哇，好險…"

    def saved():
        return [(r["translation"], r.get("translation_raw")) for r in
                next(iter(json.load(open(json_path, encoding="utf-8")).values()))["regions"]]

    for i, (flag, done) in enumerate(((True, True), ("true", True), (False, False), (None, False))):
        image_path, json_path = make_page(tmp_path / str(i))
        raw = json.load(open(json_path, encoding="utf-8"))
        page = next(iter(raw.values()))
        page["regions"][2]["direction"] = "horizontal"
        if flag is not None:
            page["skip_text_replacements"] = flag
        json.dump(raw, open(json_path, "w", encoding="utf-8"), ensure_ascii=False)
        doc = PageDoc.load(image_path, json_path)
        doc.set_text(1, "うわ、危な…", "哇，[BR]好險…", "dialogue", 0.9)
        doc.set_text(3, "うわ", "哇，好險…", "dialogue", 0.9)
        doc.save()
        first, third = saved()[0], saved()[2]
        assert first == ((vertical if done else "哇，[BR]好險…"), "哇，[BR]好險…"), flag
        assert third == ("哇，好險…", "哇，好險…"), flag  # horizontal: nothing to turn

        proof = ProofPage(image_path)  # the proofreading writes its revisions the same way
        proof.write(1, "唔，[BR]好險…")
        assert saved()[0] == ((as_rendered("唔，[BR]好險…", {"direction": "v"}) if done else "唔，[BR]好險…"),
                              "唔，[BR]好險…"), flag
        assert proof.translation(proof.regions[1]) == saved()[0][0]

# --- memory and events ------------------------------------------------------------
def test_memory_round_trip(tmp_path):
    memory = AgentMemory(str(tmp_path / "mem"))
    assert memory.glossary_upsert("即死パンチ", "即死拳", page="003") == "added"
    assert memory.glossary_upsert("即死ﾊﾟﾝﾁ", "必殺即死拳", page="004") == "updated"  # NFKC match
    assert memory.character_upsert("ユウ", {"target_name": "悠", "gender": "male"}, "003") == "added"
    memory.story_update("A summary.")
    again = AgentMemory(str(tmp_path / "mem"))
    assert again.glossary_search("即死")[0]["target"] == "必殺即死拳"
    assert again.character_get("悠")["ユウ"]["gender"] == "male"
    assert "A summary." in again.snapshot_text() and "即死パンチ → 必殺即死拳" in again.snapshot_text()


def test_event_log_writes_jsonl_and_notifies(tmp_path):
    seen = []
    agent_events.add_listener(seen.append)
    try:
        log = EventLog(str(tmp_path / "runs" / "r1.jsonl"), "r1")
        log.emit("tool_call", page="003", tool="zoom", args={"id": 7}, reason="字太小")
        log.close()
    finally:
        agent_events.remove_listener(seen.append)
    events = read_events(str(tmp_path / "runs" / "r1.jsonl"))
    assert events[0]["tool"] == "zoom" and events[0]["run"] == "r1" and seen[0]["reason"] == "字太小"


# --- tools --------------------------------------------------------------------------
def _session(tmp_path, **settings):
    image_path, json_path = make_page(tmp_path)
    session = AgentSession(AgentSettings(**settings), AgentMemory(str(tmp_path / "mem")), [image_path])
    session.start_page(0, PageDoc.load(image_path, json_path))
    return session, ToolRegistry(session)


def test_tools_validate_and_report_errors(tmp_path):
    session, tools = _session(tmp_path)
    assert "no tool named" in tools.execute("run_shell", "{}").text
    assert "not valid JSON" in tools.execute("zoom", "{oops").text
    assert "missing required" in tools.execute("set_text", json.dumps({"id": 1})).text
    assert "no region #9" in tools.execute("zoom", json.dumps({"id": 9})).text
    result = tools.execute("zoom", json.dumps({"id": 1, "scale": 2}))
    assert result.ok and result.images[0].startswith("data:image/jpeg;base64,")
    assert tools.execute("get_candidates", "{}").images
    assert "40x100px" in tools.execute("measure_bubble", json.dumps({"id": 1})).text


def test_mark_page_done_requires_every_region(tmp_path):
    session, tools = _session(tmp_path, low_confidence_threshold=0.7)
    first = tools.execute("mark_page_done", json.dumps({"confidence": 0.9}))
    assert not first.ok and "#1, #2, #3" in first.text
    for rid in (1, 2):
        assert tools.execute("set_text", json.dumps({"id": rid, "source_text": f"text{rid}", "translation": "t",
                                                     "category": "dialogue", "confidence": 0.9})).ok
    assert tools.execute("skip_region", json.dumps({"id": 3, "category": "not_text", "reason": "no text"})).ok
    done = tools.execute("mark_page_done", json.dumps({"confidence": 0.5, "note": "puns"}))
    assert done.page_done and session.doc.flags[-1]["type"] == "low_confidence"


def test_memory_tools_use_page_name(tmp_path):
    session, tools = _session(tmp_path)
    tools.execute("glossary_upsert", json.dumps({"source": "ギルド", "target": "公會", "category": "Org",
                                                 "reason": "term"}))
    assert session.memory.glossary[0]["page"] == "001"
    session.past.append({"page": "000", "id": 1, "source": "ギルドへ", "translation": "去公會", "category": "dialogue"})
    assert "去公會" in tools.execute("search_past_translations", json.dumps({"query": "公會"})).text


# --- runner -------------------------------------------------------------------------
class ScriptedClient:
    """Main-conversation replies come from ``script`` in order; recall checks
    (their own tool) take the next entry of ``recall`` (default: nothing found)."""
    model_label = "fake"

    def __init__(self, script, recall=None, proof=None, synopses=None):
        self.script = list(script)
        self.recall = list(recall or [])
        self.proof = list(proof or [])
        self.synopses = list(synopses or [])
        """Synopsis replies (text, or an exception to raise); default: ``synopsis <n>``."""
        self.synopsis_requests = []
        self.requests = []
        self.recall_requests = []
        self.review_requests = []
        self.proof_requests = []
        self.efforts = []
        self.cache_keys = []

    async def complete(self, messages, tools, tool_choice, effort="", cache_key=""):
        self.efforts.append((tools[0]["function"]["name"] if tools else "", effort))
        self.cache_keys.append((tools[0]["function"]["name"] if tools else "", cache_key))
        if tools and tools[0]["function"]["name"] == "view_region":  # inpaint review: accept as it is
            self.review_requests.append(messages)
            return _calls(("finish_review", {}))
        if tools and tools[0]["function"]["name"] == "view_page":  # proofreading: scripted or nothing to change
            self.proof_requests.append(messages)
            step = self.proof.pop(0) if self.proof else _calls(("finish_proofread", {}))
            if isinstance(step, BaseException):
                raise step
            return step
        if tools and tools[0]["function"]["name"] == "report_unboxed_text":
            self.recall_requests.append(messages)
            items = self.recall.pop(0) if self.recall else []
            return _calls(("report_unboxed_text", {"items": items}))
        if tools and tools[0]["function"]["name"] == "save_synopsis":  # an earlier chapter's synopsis
            self.synopsis_requests.append(messages)
            step = self.synopses.pop(0) if self.synopses else None
            if isinstance(step, BaseException):
                raise step
            return _calls(("save_synopsis", {"synopsis": step or f"synopsis {len(self.synopsis_requests)}"}))
        self.requests.append(messages)
        step = self.script.pop(0)
        if isinstance(step, BaseException):  # also asyncio.CancelledError: the stop button
            raise step
        return step


def _calls(*calls):
    return ChatReply(content=None, prompt_tokens=1000, completion_tokens=50,
                     tool_calls=[ToolCall(id=f"c{i}", name=n, arguments=json.dumps(a)) for i, (n, a) in enumerate(calls)])


def _finish_page(n_regions=3):
    calls = [("set_text", {"id": i, "source_text": f"text{i}", "translation": f"譯{i}", "category": "dialogue",
                           "confidence": 0.9, "reason": "讀圖"}) for i in range(1, n_regions + 1)]
    return [_calls(*calls), _calls(("mark_page_done", {"confidence": 0.9}))]


def _runner(tmp_path, pages, script, recall=None, **settings):
    store = AgentStore(os.path.join(os.path.dirname(pages[0][0]), "manga_translator_work"))
    events = EventLog(store.run_log_path("r1"), "r1")
    client = ScriptedClient(script, recall)
    runner = AgentRunner(AgentSettings(**settings), client, store, events, [p for p, _ in pages], "CHT")
    return runner, client, store, events


def test_runner_finishes_pages_and_strips_old_images(tmp_path):
    pages = [make_page(tmp_path, f"{i:03d}") for i in range(1, 6)]  # page 2 has 4 pages left: page 1's image goes
    runner, client, store, events = _runner(tmp_path, pages, _finish_page() * 5, keep_images_last_n_pages=1,
                                            whole_chapter_conversation=True)
    outcomes = asyncio.run(runner.run())
    events.close()
    assert [o["status"] for o in outcomes] == ["done"] * 5
    saved = next(iter(json.load(open(pages[1][1], encoding="utf-8")).values()))
    assert [r["translation"] for r in saved["regions"]] == ["譯1", "譯2", "譯3"]
    assert store.load_sidecar("001")["status"] == "done"
    # page 2's requests carry no image from page 1
    page2_request = client.requests[2]
    page1_parts = [m for m in page2_request if isinstance(m.get("content"), list)
                   and any("001.png" in p.get("text", "") for p in m["content"] if p.get("type") == "text")]
    assert page1_parts and not any(p.get("type") == "image_url" for p in page1_parts[0]["content"])
    # later pages have fewer than 4 pages left: page 2's image is still there at page 5
    page2_parts = [m for m in client.requests[-1] if isinstance(m.get("content"), list)
                   and any("002.png" in p.get("text", "") for p in m["content"] if p.get("type") == "text")]
    assert page2_parts and any(p.get("type") == "image_url" for p in page2_parts[0]["content"])
    types = [e["type"] for e in read_events(events.path)]
    assert types[0] == "run_start" and types[-1] == "run_end" and types.count("page_done") == 5
    # every assistant tool call is answered before the next request
    for request in client.requests:
        pending = set()
        for message in request:
            if message.get("tool_calls"):
                pending |= {c["id"] for c in message["tool_calls"]}
            if message.get("role") == "tool":
                pending.discard(message["tool_call_id"])
        assert not pending


def test_nothing_runs_after_mark_page_done_in_the_same_response(tmp_path):
    from manga_translator.agent.runner import NOT_RUN

    pages = [make_page(tmp_path, "001")]
    script = _finish_page()
    script[1] = _calls(("mark_page_done", {"confidence": 0.9}), ("undo", {}))
    runner, client, store, events = _runner(tmp_path, pages, script)
    outcomes = asyncio.run(runner.run())
    events.close()
    assert outcomes[0]["status"] == "done"
    saved = next(iter(json.load(open(pages[0][1], encoding="utf-8")).values()))
    assert [r["translation"] for r in saved["regions"]] == ["譯1", "譯2", "譯3"]
    last = [e for e in read_events(events.path) if e["type"] == "tool_result"][-1]
    assert (last["tool"], last["ok"], last["summary"]) == ("undo", False, NOT_RUN)


def test_a_done_page_with_an_empty_region_is_saved_as_incomplete(tmp_path):
    pages = [make_page(tmp_path, "001")]
    runner, client, store, events = _runner(tmp_path, pages, [])
    doc = PageDoc.load(*pages[0])
    runner.session.start_page(0, doc)
    doc.set_text(1, "s", "t", "dialogue", 0.9, reason="r")
    doc.skip(2, "sfx", "drawn")
    doc.status = "done"
    outcome = runner._finish_page(doc)
    events.close()
    assert outcome["status"] == "incomplete" and outcome["missing"] == [3]
    assert store.load_sidecar("001")["review_flags"][-1]["type"] == "other"
    saved = next(iter(json.load(open(pages[0][1], encoding="utf-8")).values()))
    mask = _decode(saved["mask_raw"])
    assert mask[165, 240] == 0  # the empty region keeps its original text: not erased
    assert mask[70, 40] == 255


def test_runner_flags_failed_page_and_continues(tmp_path):
    pages = [make_page(tmp_path, "001"), make_page(tmp_path, "002")]
    script = [_calls(("set_text", {"id": 1, "source_text": "s", "translation": "t", "category": "dialogue",
                                   "confidence": 1})), RuntimeError("content refused")] + _finish_page()
    runner, client, store, events = _runner(tmp_path, pages, script)
    outcomes = asyncio.run(runner.run())
    events.close()
    assert [o["status"] for o in outcomes] == ["error", "done"]
    assert store.load_sidecar("001")["review_flags"][0]["type"] == "error"
    # the failed page's half turn is not sent with page 2
    assert all(m.get("role") != "tool" for m in client.requests[-2][:3])



def test_each_page_starts_afresh_with_the_earlier_pages_translations(tmp_path):
    """Every request resends the conversation: a page carries no earlier page's messages or images, only
    the preamble (the same, so it stays cached) and what the earlier pages were translated as (all of
    them within RECAP_CHARS: with the last two only, a real work lost the thread, 2026-11-28)."""

    pages = [make_page(tmp_path, f"{i:03d}") for i in range(1, 5)]
    runner, client, store, events = _runner(tmp_path, pages, _finish_page() * 4)
    outcomes = asyncio.run(runner.run())
    events.close()
    assert [o["status"] for o in outcomes] == ["done"] * 4
    assert len(client.requests) == 8
    first, last = client.requests[0], client.requests[6]  # the first requests of pages 1 and 4
    assert last[:2] == first[:2], "the preamble is the same: cached"
    assert len(last) == 3 and len(first) == 3, "preamble + the page's own message, nothing from earlier pages"
    text = last[2]["content"][0]["text"]
    assert "Pages before this one, already translated: 001, 002, 003." in text
    assert "not repeated here" not in text
    assert text.index("Page 001 as translated:\n- #1 text1 → 譯1") < text.index("Page 002 as translated:") \
        < text.index("Page 003 as translated:") < text.index("Pages before this one")  # the list last
    assert sum(1 for part in last[2]["content"] if part.get("type") == "image_url") == 1  # page 4 only
    assert not any(e["type"] == "compact" for e in read_events(events.path))


def test_a_chapter_run_in_parts_sees_the_pages_an_earlier_run_translated(tmp_path):
    pages = [make_page(tmp_path, f"{i:03d}") for i in (1, 2, 10)]
    runner, client, store, events = _runner(tmp_path, pages[:2], _finish_page() * 2)
    asyncio.run(runner.run())
    events.close()
    later, client, _, events = _runner(tmp_path, pages[2:], _finish_page(), context_page_images=1)
    asyncio.run(later.run())
    events.close()
    text = client.requests[0][2]["content"][0]["text"]
    assert "Pages before this one, already translated: 001, 002." in text  # 002 before 010
    assert "Page 001 as translated:\n- #1 text1 → 譯1" in text and "Page 002 as translated:" in text
    # the image of 002, not in this run's pages, is found in the chapter's folder
    parts = client.requests[0][2]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url", "text", "image_url"]
    assert parts[2]["text"].startswith("Earlier page for context only, oldest first: 002.")


def test_a_later_run_is_told_the_translations_as_corrected_in_the_editor(tmp_path):
    """Review 2026-11-26 P2-1: a name corrected in the editor after a run (saved to the page's JSON) was
    still the old one in the next run's recap and search: those read the agent's own record."""
    from manga_translator.agent.runner import RECAP_NAMES

    pages = [make_page(tmp_path, f"{i:03d}") for i in (1, 2, 10)]
    runner, client, store, events = _runner(tmp_path, pages[:2], _finish_page() * 2)
    asyncio.run(runner.run())
    events.close()
    with open(pages[1][1], "r", encoding="utf-8") as fh:
        data = json.load(fh)
    regions = data[next(iter(data))]["regions"]
    [named] = [r for r in regions if r["translation"] == "譯1"]
    named["translation"] = "新名字"  # as the editor saves it
    with open(pages[1][1], "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    later, client, _, events = _runner(tmp_path, pages[2:], _finish_page())
    asyncio.run(later.run())
    events.close()
    text = client.requests[0][2]["content"][0]["text"]
    assert "Page 002 as translated:\n- #1 text1 → 新名字" in text and "→ 譯1\n- #2" not in text.split("Page 002")[1]
    past = [(p["page"], p["id"], p["translation"]) for p in later.session.past if p["page"] in ("001", "002")]
    assert ("002", 1, "新名字") in past and ("002", 1, "譯1") not in past and ("001", 1, "譯1") in past

    # a long chapter: the pages before are named by the first and the last, not one by one
    later.session.past += [{"page": f"{i:03d}", "id": 1, "source": "s", "translation": "t", "category": None}
                           for i in range(11, 11 + RECAP_NAMES)]
    recap = later.recap(f"{11 + RECAP_NAMES:03d}")
    assert f"Pages before this one, already translated: {RECAP_NAMES + 3} pages, 001 to " \
           f"{10 + RECAP_NAMES:03d}." in recap


def test_earlier_page_images_come_with_each_page_when_asked(tmp_path, monkeypatch):
    """context_page_images: the last translated pages' images, small, after the page's own image; the
    page's later requests start the same, so they are cached."""
    from manga_translator.agent import images
    from manga_translator.agent.runner import CONTEXT_IMAGE_SIDE

    shown, real = [], images.thumbnail
    monkeypatch.setattr(images, "thumbnail", lambda path, side=640: shown.append((os.path.basename(path), side))
                        or real(path, side))
    pages = [make_page(tmp_path, f"{i:03d}") for i in range(1, 4)]
    runner, client, store, events = _runner(tmp_path, pages, _finish_page() * 3, context_page_images=2)
    asyncio.run(runner.run())
    events.close()
    parts = lambda request: request[2]["content"]  # noqa: E731  the page's own message
    count = lambda request: sum(1 for p in parts(request) if p["type"] == "image_url")  # noqa: E731
    assert [count(client.requests[i]) for i in (0, 2, 4)] == [1, 2, 3]  # the first request of pages 1-3
    assert parts(client.requests[2])[2]["text"].startswith("Earlier page for context only, oldest first: 001.")
    assert parts(client.requests[4])[2]["text"].startswith("Earlier pages for context only, oldest first: 001, 002.")
    assert [s for s in shown if s[1] == CONTEXT_IMAGE_SIDE] == [("001.png", 1024), ("001.png", 1024), ("002.png", 1024)]
    assert client.requests[5][:3] == client.requests[4][:3]
    # one conversation per chapter: the earlier pages are in it already
    whole, client, _, events = _runner(tmp_path / "whole", [make_page(tmp_path / "whole", f"{i:03d}") for i in (1, 2)],
                                       _finish_page() * 2, context_page_images=2, whole_chapter_conversation=True)
    asyncio.run(whole.run())
    events.close()
    assert sum(1 for p in client.requests[2][-1]["content"] if p["type"] == "image_url") == 1


def test_runner_step_limit_and_compaction(tmp_path):
    pages = [make_page(tmp_path, "001"), make_page(tmp_path, "002")]
    big = ChatReply(content="thinking", prompt_tokens=5000)
    runner, client, store, events = _runner(tmp_path, pages, [big, big] + _finish_page(),
                                            max_steps_per_page=2, compact_threshold_tokens=4000,
                                            whole_chapter_conversation=True)
    outcomes = asyncio.run(runner.run())
    events.close()
    assert outcomes[0]["status"] == "incomplete" and outcomes[0]["missing"] == [1, 2, 3]
    assert outcomes[1]["status"] == "done"
    logged = read_events(events.path)
    assert any(e["type"] == "compact" for e in logged)
    assert "Pages already finished in this run: 001" in client.requests[2][1]["content"]


def test_single_saves_get_a_hint_to_save_the_rest_together(tmp_path):
    pages = [make_page(tmp_path, "001", boxes=((20, 20, 60, 120), (100, 20, 140, 120), (200, 150, 280, 180),
                                                (300, 20, 340, 120)))]
    say = [("set_text", {"id": i, "source_text": f"text{i}", "translation": f"譯{i}", "category": "dialogue",
                         "confidence": 0.9}) for i in range(1, 5)]
    script = [_calls(say[0]), _calls(say[1], say[2]), _calls(say[3]), _calls(("mark_page_done", {"confidence": 0.9}))]
    runner, client, store, events = _runner(tmp_path, pages, script)
    outcomes = asyncio.run(runner.run())
    events.close()
    assert outcomes[0]["status"] == "done"
    tool_text = lambda request: request[-1]["content"]  # noqa: E731
    assert "3 region(s) are left: save them all in your next response" in tool_text(client.requests[1])
    assert "left:" not in tool_text(client.requests[2])  # two saves in one response: no hint
    assert "left:" not in tool_text(client.requests[3])  # nothing left after the last one
    assert "Save the whole page in one response" in runner.system_prompt()


def test_a_single_structure_change_gets_a_hint_to_send_the_others_together(tmp_path):
    """Responses that held one split, merge, fit or add were a quarter to two fifths of a page's
    prompt tokens: after one, the agent is told to send the rest at once."""
    pairs = ((20, 100), (120, 200), (220, 300))  # three pairs of touching columns: each pair merges
    boxes = tuple(box for x1, x2 in pairs for box in ((x1, 20, (x1 + x2) // 2, 120), ((x1 + x2) // 2, 20, x2, 120)))
    pages = [make_page(tmp_path, "001", boxes=boxes)]
    merge = lambda a, b: ("merge_regions", {"ids": [a, b], "reason": "一段話被切開"})  # noqa: E731
    save = [("set_text", {"id": i, "source_text": f"text{i}", "translation": f"譯{i}", "category": "dialogue",
                          "confidence": 0.9}) for i in range(1, 7)]  # the merged-away ids fail, the kept ones save
    script = [_calls(merge(1, 2)), _calls(merge(3, 4), merge(5, 6)), _calls(*save, ("mark_page_done", {"confidence": 0.9}))]
    runner, client, store, events = _runner(tmp_path, pages, script)
    outcomes = asyncio.run(runner.run())
    events.close()
    assert outcomes[0]["status"] == "done"
    one, two = client.requests[1][-1]["content"], [m["content"] for m in client.requests[2][-2:]]
    assert one.startswith("Merged into #") and "send them all in your next response" in one
    assert all(t.startswith("Merged into #") and "next response" not in t for t in two)  # two at once: no hint
    prompt = runner.system_prompt()
    assert "all the structure changes at once" in prompt and "undo back to it and send the later ones again" in prompt
    assert "Saves never wait for each other" in prompt and "needs it: set_text" not in prompt  # read as one save a request


def test_starting_each_page_afresh_asks_for_every_speaker_in_the_character_list(tmp_path):
    """A later page sees the character list, not the earlier pages: without the speakers' genders
    in it, a page addressed a woman with 你 where the chapter used 妳."""
    pages = [make_page(tmp_path, "001")]
    fresh = _runner(tmp_path, pages, [])[0].system_prompt()
    whole = _runner(tmp_path, pages, [], whole_chapter_conversation=True)[0].system_prompt()
    assert "Nor do they see who is who" in fresh and "even when the glossary or the work's names" in fresh
    assert "who is who" not in whole and "single conversation" in whole


def test_on_page_done_gets_each_finished_page(tmp_path):
    pages = [make_page(tmp_path, "001"), make_page(tmp_path, "002")]
    script = [_calls(("set_text", {"id": 1, "source_text": "s", "translation": "t", "category": "dialogue",
                                   "confidence": 1})), RuntimeError("content refused")] + _finish_page()
    seen = []
    store = AgentStore(os.path.join(os.path.dirname(pages[0][0]), "manga_translator_work"))
    events = EventLog(store.run_log_path("r1"), "r1")
    runner = AgentRunner(AgentSettings(), ScriptedClient(script), store, events, [p for p, _ in pages], "CHT",
                         on_page_done=lambda outcome: seen.append((outcome["page"], outcome["status"],
                                                                   store.load_sidecar(outcome["page"])["status"])))
    asyncio.run(runner.run())
    events.close()
    assert seen == [("002", "done", "done")]  # the failed page is not handed on; the sidecar is already saved


def test_old_page_images_are_dropped_in_blocks():
    runner = AgentRunner.__new__(AgentRunner)
    runner.settings = AgentSettings(keep_images_last_n_pages=5)
    assert [runner.image_pages_from(i) for i in range(16)] == [0] * 9 + [5] * 5 + [10] * 2
    for current in range(40):  # always at least n pages, at most 2n - 1 pages with images
        assert 5 <= current - runner.image_pages_from(current) + 1 <= 9 or current < 5
    runner.settings = AgentSettings(keep_images_last_n_pages=1)
    assert [runner.image_pages_from(i) for i in range(4)] == [0, 1, 2, 3]


def _dropped(pages, n=5, tokens=0):
    from types import SimpleNamespace

    runner = AgentRunner.__new__(AgentRunner)
    runner.settings = AgentSettings(keep_images_last_n_pages=n)
    runner.pages = [f"{i:03d}.png" for i in range(pages)]
    runner.session = SimpleNamespace(last_prompt_tokens=tokens)
    runner.images_from, runner.history = 0, []
    seen = []
    for index in range(pages):
        runner.drop_images(index)
        seen.append(runner.images_from)
    return seen


def test_no_drop_of_old_images_near_the_end_of_a_chapter():
    # ch34 (10 pages): the drop came at page 10, and that request found 15k of its 73k tokens cached
    assert _dropped(10) == [0] * 10
    assert _dropped(13) == [0] * 9 + [5] * 4  # 4 pages left: the smaller requests make up for the miss
    assert _dropped(15) == [0] * 9 + [5] * 6  # page 15 has 1 page left: pages 6-10 keep their images
    assert _dropped(5, n=1) == [0, 1, 1, 1, 1]
    # a conversation past half the compaction threshold drops them anyway
    assert _dropped(10, tokens=150_000) == [0] * 9 + [5]


def test_client_sends_the_session_header(monkeypatch):
    from types import SimpleNamespace

    from manga_translator import api_key_rotation
    from manga_translator.agent.client import OpenAIChatClient

    seen = {}

    class Completions:
        async def create(self, **kwargs):
            seen.update(kwargs)
            call = SimpleNamespace(id="c0", function=SimpleNamespace(name="zoom", arguments="{}"))
            message = SimpleNamespace(content=None, tool_calls=[call], refusal=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    async def run(*, endpoints, operation, **_):
        return await operation(endpoints[0])

    monkeypatch.setattr(api_key_rotation, "run_with_api_candidates", run)
    endpoint = SimpleNamespace(model_name="m", base_url="u", status_key="k", api_key="x")
    client = OpenAIChatClient((endpoint,), "failover", AgentSettings(stream_requests=False))
    monkeypatch.setattr(client, "_client", lambda e: SimpleNamespace(chat=SimpleNamespace(completions=Completions())))
    reply = asyncio.run(client.complete([], [], "required"))
    assert reply.tool_calls[0].name == "zoom" and seen["extra_headers"] is None
    client.session_id = "manga-translator-r1"
    asyncio.run(client.complete([], [], "required"))
    assert seen["extra_headers"] == {"session_id": "manga-translator-r1"}


def test_client_sends_reasoning_effort_and_drops_it_where_refused(monkeypatch):
    from types import SimpleNamespace

    import httpx
    import openai

    from manga_translator import api_key_rotation
    from manga_translator.agent.client import OpenAIChatClient

    sent = []

    class Completions:
        def __init__(self, refuse):
            self.refuse = refuse

        async def create(self, **kwargs):
            sent.append(kwargs.get("reasoning_effort"))
            if self.refuse and "reasoning_effort" in kwargs:
                response = httpx.Response(400, request=httpx.Request("POST", "http://api/chat/completions"))
                raise openai.BadRequestError("Unsupported parameter: 'reasoning_effort'", response=response, body=None)
            call = SimpleNamespace(id="c0", function=SimpleNamespace(name="zoom", arguments="{}"))
            message = SimpleNamespace(content=None, tool_calls=[call], refusal=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    async def run(*, endpoints, operation, **_):
        return await operation(endpoints[0])

    monkeypatch.setattr(api_key_rotation, "run_with_api_candidates", run)
    endpoint = SimpleNamespace(model_name="m", base_url="u", status_key="k", api_key="x")
    for refuse, expected in ((False, ["high", None, "low"]), (True, ["high", None, None, None])):
        sent.clear()
        client = OpenAIChatClient((endpoint,), "failover", AgentSettings(stream_requests=False))
        api = SimpleNamespace(chat=SimpleNamespace(completions=Completions(refuse)))
        monkeypatch.setattr(client, "_client", lambda e, api=api: api)
        for effort in ("High ", "", "low"):
            assert asyncio.run(client.complete([], [], "required", effort=effort)).tool_calls[0].name == "zoom"
        # refused once: that request is sent again without the field, and so are the later ones
        assert sent == expected, refuse


def test_each_agent_sends_its_reasoning_effort(tmp_path):
    from test_agent_inpaint import FakeBackend

    folder = tmp_path / "chapter"
    folder.mkdir()
    paths = [str(folder / "001.png"), str(folder / "002.png")]

    class Cfg:
        class translator:
            target_lang = "CHT"

    client = ScriptedClient(_finish_page() + _finish_page())
    asyncio.run(run_agent_workflow(FakeTranslator(tmp_path), [(p, Cfg) for p in paths], {}, client=client,
                                   log=lambda m: None, inpaint_backend=FakeBackend(),
                                   agent_settings={"reasoning_effort": "high", "review_reasoning_effort": "low",
                                                   "proofread": True}))
    by_tool = {}
    for tool, effort in client.efforts:
        by_tool.setdefault(tool, set()).add(effort)
    helpers = ("report_unboxed_text", "view_region", "view_page")
    assert by_tool["report_unboxed_text"] == {"low"} and by_tool["view_region"] == {"low"}   # recall, inpaint review
    assert by_tool["view_page"] == {"high"}                                                   # proofreading
    assert {e for t, e in client.efforts if t not in helpers} == {"high"}                     # translation agent
    assert AgentSettings().reasoning_effort == "" and AgentSettings().review_reasoning_effort == ""


def test_strip_images_keeps_text():
    message = {"role": "user", "content": [{"type": "text", "text": "hi"},
                                           {"type": "image_url", "image_url": {"url": "x"}}]}
    stripped = strip_images(message, "page 1")
    assert stripped["content"][0]["text"] == "hi" and "omitted" in stripped["content"][1]["text"]


# --- workflow -----------------------------------------------------------------------
class FakeTranslator:
    """Records the mode flags of each translate_batch call; the first call
    plays the preprocess and writes the JSON files."""

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.calls = []
        self.deleted = []
        for name in ("template", "save_text", "load_text", "skip_txt_import", "ignore_existing_inpainted"):
            setattr(self, name, False)

    async def translate_batch(self, images_with_configs, save_info=None):
        self.calls.append({k: getattr(self, k) for k in ("template", "save_text", "load_text", "skip_txt_import",
                                                          "ignore_existing_inpainted")})
        if self.template:
            for path, _ in images_with_configs:
                make_page(self.tmp_path, os.path.splitext(os.path.basename(path))[0])
        elif getattr(self, "on_result_saved", None) is not None and getattr(self, "reports_saved", True):
            # the render saved each page
            from types import SimpleNamespace

            for path, _ in images_with_configs:
                self.on_result_saved(SimpleNamespace(image_name=path, output_path=None))
        return [f"ctx:{os.path.basename(p)}" for p, _ in images_with_configs]

    def _delete_original_txt_after_json_translation(self, path):
        self.deleted.append(path)


def test_workflow_runs_preprocess_agent_render(tmp_path):
    folder = tmp_path / "chapter"
    folder.mkdir()
    paths = [str(folder / "001.png"), str(folder / "002.png")]

    class Cfg:
        class translator:
            target_lang = "CHT"

    translator = FakeTranslator(tmp_path)
    client = ScriptedClient(_finish_page() + _finish_page())
    result = asyncio.run(run_agent_workflow(translator, [(p, Cfg) for p in paths], {}, client=client, log=lambda m: None,
                                            agent_settings={"inpaint_review": False}))
    assert result == ["ctx:001.png", "ctx:002.png"]
    assert translator.calls[0]["template"] and translator.calls[0]["save_text"]
    assert translator.calls[1] == {"template": False, "save_text": True, "load_text": True, "skip_txt_import": True,
                                   "ignore_existing_inpainted": True}
    assert translator.deleted == paths
    assert not translator.load_text and not translator.template  # flags restored
    runs = os.listdir(folder / "manga_translator_work" / "agent" / "runs")
    assert len(runs) == 1 and runs[0].endswith(".jsonl")


# --- recall: snapping, add_region, recall check ----------------------------------------
def _bubble_page():
    """A speech bubble with two columns of text, screentone outside the bubble."""
    image = np.full((300, 400, 3), 255, np.uint8)
    inside = np.zeros((300, 400), np.uint8)
    cv2.ellipse(inside, (200, 150), (80, 115), 0, 0, 360, 1, -1)
    for y in range(2, 300, 6):
        for x in range(2, 400, 6):
            if not inside[y, x]:
                cv2.circle(image, (x, y), 1, (60, 60, 60), -1)
    cv2.ellipse(image, (200, 150), (80, 115), 0, 0, 360, (0, 0, 0), 3)
    _write_column(image, 210, 90, "ABCDE")
    _write_column(image, 180, 90, "FGHIJ")
    return image


def test_snap_text_tightens_a_loose_box_and_ignores_outline_and_tone():
    image = _bubble_page()
    # text spans x 180-228, y 73-190; the box is loose and reaches past the bubble into the screentone
    snap = snap_text(image, (150, 20, 250, 215), "v")
    assert snap is not None
    x1, y1, x2, y2 = snap.bbox
    assert 176 <= x1 <= 182 and 224 <= x2 <= 232 and 70 <= y1 <= 76 and 186 <= y2 <= 194
    assert len(snap.lines) == 2 and 14 <= snap.font_size <= 24
    assert snap.fg[0] < 80 and snap.bg[0] > 200
    ox, oy = snap.erase_origin
    assert ox >= x1 - 8 and oy >= y1 - 8 and snap.erase.any()
    # a box that cuts the text off still gets the whole column
    cut = snap_text(image, (205, 85, 235, 160), "v")
    assert cut.bbox[1] <= 76 and cut.bbox[3] >= 186
    # strokes that belong to another region are left out
    taken = np.zeros(image.shape[:2], np.uint8)
    taken[60:200, 200:240] = 1
    other = snap_text(image, (170, 60, 240, 200), "v", exclude=taken)
    assert other.bbox[2] <= 202
    # a flat area holds no text
    assert snap_text(image, (150, 230, 190, 255), "v") is None


def test_add_region_tool_snaps_saves_and_undoes(tmp_path):
    # region 2 ends right before the unboxed column, so the two can be merged
    image_path, json_path = make_page(tmp_path, boxes=((20, 20, 60, 120), (128, 20, 158, 120), (200, 150, 280, 180)),
                                      unboxed=True)
    session = AgentSession(AgentSettings(), AgentMemory(str(tmp_path / "mem")), [image_path])
    session.start_page(0, PageDoc.load(image_path, json_path))
    registry = ToolRegistry(session)
    bad = registry.execute("add_region", {"direction": "v", "reason": "r"})
    assert not bad.ok and "box" in bad.text
    nothing = registry.execute("add_region", {"box": [150, 200, 190, 230], "direction": "v", "reason": "r"})
    assert not nothing.ok and "no text strokes" in nothing.text
    added = registry.execute("add_region", {"box": [158, 30, 196, 100], "direction": "v", "reason": "手寫字",
                                            "after": 2})
    assert added.ok and added.images and "Added #4" in added.text
    doc = session.doc
    region = doc.get(4)
    x1, y1, x2, y2 = region.bbox
    assert 160 <= x1 <= 168 and 178 <= x2 <= 192 and y1 <= 26 and y2 >= 108
    assert doc.order == [1, 2, 4, 3] and region.origin == "agent" and region.direction == "v"
    assert "added by you" in session.candidate_lines()
    registry.execute("set_text", {"id": 4, "source_text": "ABCD", "translation": "甲乙", "category": "handwritten",
                                  "confidence": 0.8})
    doc.save()
    saved = next(iter(json.load(open(json_path, encoding="utf-8")).values()))
    assert [r["translation"] for r in saved["regions"]] == ["", "", "甲乙", ""]
    assert saved["regions"][2]["direction"] == "v" and saved["regions"][2]["font_size"] > 0
    mask = _decode(saved["mask_raw"])
    assert mask[60, 172] == 255 and mask[200, 172] == 0  # the new text is erased, nothing else
    assert {r["id"]: r["origin"] for r in doc.sidecar()["regions"]}[4] == "agent"
    # merged into a detector region, the added strokes are still erased
    registry.execute("merge_regions", {"ids": [2, 4], "reason": "同一個框"})
    doc.save()
    merged = next(iter(json.load(open(json_path, encoding="utf-8")).values()))
    assert len(merged["regions"]) == 3 and _decode(merged["mask_raw"])[60, 172] == 255
    registry.execute("undo", {})
    # undo the text, then the region
    registry.execute("undo", {})
    registry.execute("undo", {})
    assert 4 not in doc.regions and doc.order == [1, 2, 3]
    # grid cells of a zoom on an area work as well
    zoomed = registry.execute("zoom", {"box": [150, 10, 200, 120]})
    assert zoomed.ok and "add_region accepts these cells" in zoomed.text
    by_cells = registry.execute("add_region", {"cells": "A1:H8", "direction": "v", "reason": "r"})
    assert by_cells.ok and doc.get(4).bbox[0] >= 158


def test_recall_check_adds_missed_text_before_the_page(tmp_path):
    pages = [make_page(tmp_path, "001", unboxed=True), make_page(tmp_path, "002")]
    recall = [[
        {"box": [160, 25, 195, 115], "text": "ABCD", "kind": "handwritten", "direction": "v"},
        {"box": [20, 20, 60, 120], "text": "text1", "kind": "dialogue", "direction": "v"},   # already boxed
        {"box": [290, 200, 300, 210], "text": "…", "kind": "punctuation", "direction": "v"},
        {"box": [150, 200, 190, 230], "text": "?", "kind": "other", "direction": "v"},      # nothing there
        {"box": "bad", "text": "", "kind": "other", "direction": "v"},
    ], []]
    # #4 came from the recall check and was never zoomed: the first mark_page_done lists it
    script = [_calls(*[("set_text", {"id": i, "source_text": f"text{i}", "translation": f"譯{i}",
                                     "category": "dialogue", "confidence": 0.9}) for i in range(1, 5)]),
              _calls(("mark_page_done", {"confidence": 0.9})),
              _calls(("mark_page_done", {"confidence": 0.9}))] + _finish_page()
    runner, client, store, events = _runner(tmp_path, pages, script, recall=recall)
    outcomes = asyncio.run(runner.run())
    events.close()
    assert [o["status"] for o in outcomes] == ["done", "done"]
    assert len(client.recall_requests) == 2
    first_page = client.requests[0][-1]["content"][0]["text"]
    assert "A recall check added #4" in first_page and "added by the recall check (handwritten)" in first_page
    assert "(320x240 px)" in first_page
    logged = [e for e in read_events(events.path) if e["type"] == "recall"]
    assert logged[0]["added"] == [4]
    assert logged[0]["ignored"] == {"punctuation": 1, "duplicate": 1, "no_strokes": 1, "invalid": 1}
    assert logged[1]["added"] == []
    saved = next(iter(json.load(open(pages[0][1], encoding="utf-8")).values()))
    assert [r["translation"] for r in saved["regions"]] == ["譯1", "譯2", "譯3", "譯4"]
    assert store.load_sidecar("001")["regions"][3]["origin"] == "recall"
    assert runner.totals["recall_requests"] == 2


def test_recall_failure_does_not_stop_the_page(tmp_path):
    pages = [make_page(tmp_path, "001")]

    class FailingRecall(ScriptedClient):
        async def complete(self, messages, tools, tool_choice, effort="", cache_key=""):
            if tools and tools[0]["function"]["name"] == "report_unboxed_text":
                raise RuntimeError("recall down")
            return await super().complete(messages, tools, tool_choice, effort)

    store = AgentStore(os.path.join(os.path.dirname(pages[0][0]), "manga_translator_work"))
    events = EventLog(store.run_log_path("r1"), "r1")
    client = FailingRecall(_finish_page())
    runner = AgentRunner(AgentSettings(), client, store, events, [pages[0][0]], "CHT")
    outcomes = asyncio.run(runner.run())
    events.close()
    assert outcomes[0]["status"] == "done"
    recall = [e for e in read_events(events.path) if e["type"] == "recall"]
    assert recall and "recall down" in recall[0]["error"]


def test_system_prompt_keeps_sound_effects_as_drawn(tmp_path):
    pages = [make_page(tmp_path, "001")]
    runner, client, store, events = _runner(tmp_path, pages, [])
    events.close()
    prompt = runner.system_prompt()
    assert "never translated: skip_region with category sfx" in prompt
    assert "Text inside a speech bubble is dialogue and gets translated" in prompt



# --- program checks and page confidence -----------------------------------------------
def _checked_session(tmp_path):
    image_path, json_path = make_page(tmp_path)
    memory = AgentMemory(str(tmp_path / "mem"))
    memory.glossary_upsert("即死パンチ", "即死拳")
    memory.character_upsert("ディメっち", {"target_name": "小迪梅（暱稱）"})
    session = AgentSession(AgentSettings(), memory, [image_path], target_lang="CHT")
    session.start_page(0, PageDoc.load(image_path, json_path))
    return session, ToolRegistry(session)


def _say(tools, rid, source, translation, confidence=0.95):
    result = tools.execute("set_text", {"id": rid, "source_text": source, "translation": translation,
                                        "category": "dialogue", "confidence": confidence})
    assert result.ok, result.text



def test_set_text_asks_for_the_second_read_before_mark_page_done(tmp_path):
    """A refused mark_page_done costs a request that resends the whole page: set_text says it first."""
    session, tools = _checked_session(tmp_path)
    args = {"id": 3, "source_text": "全然違う", "translation": "完全不同", "category": "dialogue", "confidence": 0.95}
    first = tools.execute("set_text", args)
    assert "#3: your reading differs from the local OCR" in first.text and "Do it before mark_page_done." in first.text
    assert tools.execute("zoom", {"id": 3}).ok
    again = tools.execute("set_text", args)
    assert again.ok and "second read" not in again.text and "mark_page_done" not in again.text

def test_program_checks_are_shown_once_then_set_the_confidence(tmp_path):
    session, tools = _checked_session(tmp_path)
    _say(tools, 1, "ディメっちが即死パンチ", "迪梅っち用了即死之拳")   # kana left, glossary + character not used
    _say(tools, 2, "text2", "好")
    _say(tools, 3, "全然違う", "這是一段非常非常非常長的翻譯文字")    # reading differs from local OCR, too long
    first = tools.execute("mark_page_done", {"confidence": 0.97})
    assert not first.ok and not first.page_done
    # the run log keeps the check codes; the AI Agent page says them in the language of the app
    assert first.summary.startswith("checks untranslated_kana:1, glossary_mismatch:1, character_mismatch:1")
    assert first.summary.endswith("needs_second_read:2, overflow:1")
    for expected in ("#1: the translation still contains Japanese kana 「っち」", "glossary translates it as 「即死拳」",
                     "the character list says 「小迪梅（暱稱）」", "#3: your reading differs from the local OCR 「text3」",
                     "#3: the translation has 16 characters"):
        assert expected in first.text
    # the agent fixes #1, zooms #1 and #3 but keeps the long translation
    _say(tools, 1, "ディメっちが即死パンチ", "小迪梅用了即死拳")
    assert tools.execute("zoom", {"id": 3}).ok and tools.execute("zoom", {"id": 1}).ok
    done = tools.execute("mark_page_done", {"confidence": 0.97})
    assert done.page_done and "program checks 0.85" in done.text
    doc = session.doc
    assert doc.check_score == 0.85 and doc.confidence == 0.85 and doc.agent_confidence == 0.97
    assert [c["code"] for c in doc.checks] == ["overflow"] and not doc.flags
    side = doc.sidecar()
    assert side["check_score"] == 0.85 and side["regions"][2]["checks"] == ["overflow"]


def test_unfixed_serious_checks_go_to_the_review_list(tmp_path):
    session, tools = _checked_session(tmp_path)
    _say(tools, 1, "text1", "はい")
    _say(tools, 2, "text2", "好")
    assert tools.execute("zoom", {"box": [0, 0, 320, 240]}).ok   # an area zoom counts for every region in it
    _say(tools, 3, " ", "嗯")   # whitespace only: nothing was transcribed
    assert not tools.execute("mark_page_done", {"confidence": 0.9}).ok
    done = tools.execute("mark_page_done", {"confidence": 0.9})
    assert done.page_done
    doc = session.doc
    assert {(f["region"], f["type"]) for f in doc.flags} == {(1, "uncertain_translation"), (3, "uncertain_ocr")}
    assert doc.flags[0]["reason"] == "譯文裡還有日文假名「はい」"
    assert doc.confidence == 0.5 and not any(f["type"] == "low_confidence" for f in doc.flags)


def test_low_score_without_other_flags_adds_a_page_flag(tmp_path):
    session, tools = _checked_session(tmp_path)
    for rid in (1, 2, 3):
        _say(tools, rid, f"text{rid}", "好", confidence=0.4)
    assert tools.execute("zoom", {"box": [0, 0, 320, 240]}).ok
    done = tools.execute("mark_page_done", {"confidence": 0.9})
    assert done.page_done and session.doc.check_score == 0.5
    flag = session.doc.flags[-1]
    assert flag["type"] == "low_confidence" and flag["reason"].startswith("程式檢查的信心分數 0.50")


def test_overflow_counts_letters_not_punctuation(tmp_path):
    from types import SimpleNamespace

    from manga_translator.agent import checks

    session = SimpleNamespace(target_lang="CHT", memory=AgentMemory(str(tmp_path / "mem")),
                              settings=AgentSettings(double_read="none"))

    def codes(translation):
        region = SimpleNamespace(id=6, translation=translation, source_text="無理", ocr_local="無理",
                                 category="dialogue", confidence=0.95, origin="detector",
                                 bbox=[0, 0, 57, 103], font_size=57, direction="v")   # room for one character
        return [i.code for i in checks.region_issues(session, region)]

    assert codes("不行。") == [] and codes("不行……！") == []
    assert codes("絕對不行") == ["overflow"]


def test_workflow_reviews_inpainting_and_render_reuses_it(tmp_path):
    from test_agent_inpaint import FakeBackend

    folder = tmp_path / "chapter"
    folder.mkdir()
    paths = [str(folder / "001.png"), str(folder / "002.png")]

    class Cfg:
        class translator:
            target_lang = "CHT"

    translator = FakeTranslator(tmp_path)
    # page 002 fails in the agent stage: it is not reviewed, and not rendered either (no translation)
    client = ScriptedClient(_finish_page() + [RuntimeError("refused")] * 3)
    backend = FakeBackend()
    result = asyncio.run(run_agent_workflow(translator, [(p, Cfg) for p in paths], {}, client=client,
                                            log=lambda m: None, inpaint_backend=backend,
                                            agent_settings={"retry_attempts": 1}))
    assert len(client.review_requests) == 1 and list(backend.saved) == [paths[0]]
    renders = translator.calls[1:]
    assert [c["ignore_existing_inpainted"] for c in renders] == [False]  # 001 reuses its reviewed image
    # a failed page is a failure with the agent's error, not a skip (review 06)
    assert result[0] == "ctx:001.png" and result[1].success is False
    assert result[1].translation_error == "AI Agent: RuntimeError: refused"
    store = AgentStore(str(folder / "manga_translator_work"))
    assert store.load_sidecar("001")["inpaint"]["finished"]
    assert "inpaint" not in store.load_sidecar("002")


def _review_workflow(tmp_path, **settings):
    from test_agent_inpaint import FakeBackend

    folder = tmp_path / "chapter"
    folder.mkdir()
    paths = [str(folder / "001.png"), str(folder / "002.png")]

    class Cfg:
        class translator:
            target_lang = "CHT"

    class NetworkClient(ScriptedClient):  # a real request waits on the network and lets other tasks run
        session_id = None

        async def complete(self, messages, tools, tool_choice, effort="", cache_key=""):
            self.sessions = getattr(self, "sessions", set()) | {self.session_id}
            await asyncio.sleep(0.01)
            return await super().complete(messages, tools, tool_choice, effort)

    translator = FakeTranslator(tmp_path)
    client = NetworkClient(_finish_page() + _finish_page())
    backend = FakeBackend()
    asyncio.run(run_agent_workflow(translator, [(p, Cfg) for p in paths], {}, client=client, log=lambda m: None,
                                   inpaint_backend=backend, agent_settings=settings))
    store = AgentStore(str(folder / "manga_translator_work"))
    log = sorted(os.listdir(store.runs_dir))[-1]
    events = read_events(os.path.join(store.runs_dir, log))
    order = [(e.get("agent"), e["type"], e.get("page")) for e in events
             if e["type"] in ("page_done", "inpaint_start", "inpaint_done", "run_end")]
    # translator, recall and review requests of the chapter share one session id
    assert len(client.sessions) == 1 and next(iter(client.sessions)).startswith("manga-translator-r")
    return order, backend, paths


def test_workflow_reviews_each_page_while_the_agent_works_on_the_next(tmp_path):
    order, backend, paths = _review_workflow(tmp_path)
    assert order.index(("inpaint", "inpaint_start", "001")) < order.index(("translator", "page_done", "002"))
    assert order[-1] == ("inpaint", "inpaint_done", "002")
    assert sorted(backend.saved) == sorted(paths)


def test_workflow_can_review_after_the_whole_chapter(tmp_path):
    order, backend, paths = _review_workflow(tmp_path, review_while_translating=False)
    assert order.index(("translator", "run_end", None)) < order.index(("inpaint", "inpaint_start", "001"))
    assert sorted(backend.saved) == sorted(paths)


def _image_size(url):
    from io import BytesIO

    from PIL import Image

    return Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))).size


def test_whole_page_images_are_sent_at_most_the_set_size(tmp_path):
    """Review 2026-11-24 P1: the page message, the recall check and get_candidates sent full-size scans."""
    pages = [make_page(tmp_path, "001")]
    runner, client, store, events = _runner(tmp_path, pages, _finish_page(), page_image_max_side=160)
    asyncio.run(runner.run())
    events.close()
    text, image = client.requests[0][-1]["content"]
    assert "(320x240 px, shown at 160x120; boxes are in page pixels)" in text["text"]
    assert _image_size(image["image_url"]["url"]) == (160, 120)
    text, image = client.recall_requests[0][-1]["content"]
    assert text["text"] == "This page is 320x240 pixels (shown at 160x120; boxes are in page pixels)."
    assert _image_size(image["image_url"]["url"]) == (160, 120)

    session, tools = _session(tmp_path / "small", page_image_max_side=160)
    result = tools.execute("get_candidates", "{}")
    assert "(320x240 px, shown at 160x120; boxes are in page pixels)" in result.text
    assert _image_size(result.images[0]) == (160, 120)
    # 0 and a page within the limit: full size, said as before
    for side in (0, 2048):
        session, tools = _session(tmp_path / f"full{side}", page_image_max_side=side)
        result = tools.execute("get_candidates", "{}")
        assert "(320x240 px)" in result.text and _image_size(result.images[0]) == (320, 240)
    assert AgentSettings().page_image_max_side == 2048


def test_skipped_text_leaves_a_mask_saved_at_another_size(tmp_path):
    """Review 2026-11-28 B10: the skipped regions were drawn in page pixels onto a mask saved at half
    the size, so the wrong part of it was cleared."""
    image_path, json_path = make_page(tmp_path)
    raw = json.load(open(json_path, encoding="utf-8"))
    page = next(iter(raw.values()))
    full = _decode(page["mask_raw"])
    full[135:205, 180:300] = 255  # the sign's mask reaches well past its lines (and the kept-text pad)
    page["mask_raw"] = _mask_b64(cv2.resize(full, (160, 120), interpolation=cv2.INTER_NEAREST))
    open(json_path, "w", encoding="utf-8").write(json.dumps(raw))
    doc = PageDoc.load(image_path, json_path)
    doc.skip(3, "sign", "background sign stays")  # 200-280 x 150-180 on the page
    out = _decode(doc.output_mask())
    assert out.shape == (120, 160)
    assert not out[67:103, 90:150].any(), "the sign's text is kept, with all of its mask"
    assert out[10:60, 10:30].all() and out[10:60, 50:70].all(), "the other texts are still erased"


def test_the_preprocess_does_not_upscale_for_the_agent(tmp_path):
    """Review 2026-11-28 B10: with upscaling on, the preprocess wrote boxes and the mask at twice the
    page's size; the agent, the inpaint review and the render work on the page as it is."""
    from types import SimpleNamespace

    folder = tmp_path / "chapter"
    folder.mkdir()
    paths = [str(folder / "001.png")]
    upscale = SimpleNamespace(upscale_ratio=2)

    class Cfg:
        class translator:
            target_lang = "CHT"

    Cfg.upscale = upscale
    seen = []

    class Recording(FakeTranslator):
        async def translate_batch(self, images_with_configs, save_info=None):
            seen.append((self.template, upscale.upscale_ratio))
            return await super().translate_batch(images_with_configs, save_info)

    logs = []
    asyncio.run(run_agent_workflow(Recording(tmp_path), [(p, Cfg) for p in paths], {}, client=ScriptedClient(_finish_page()),
                                   log=logs.append, agent_settings={"inpaint_review": False}))
    assert seen == [(True, None), (False, 2)] and upscale.upscale_ratio == 2  # put back after the preprocess
    assert any("Upscaling (x2) is off" in m for m in logs)
