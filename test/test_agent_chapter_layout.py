"""Regression cases for detection-free exports, ruby, bubble layout and paired inspection."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from manga_translator.agent import usage, visual
from manga_translator.agent.page import PageDoc, Region, RegionError
from manga_translator.agent.proofread import ProofError, ProofPage, ProofSession, _execute
from manga_translator.agent.render_check import _box
from manga_translator.agent.settings import AgentSettings
from manga_translator.manga_translator import _mask_from_regions
from manga_translator.rendering import _balance_agent_dialogue, _center_agent_boxes
from manga_translator.rendering.text_replacements import apply_replacements, load_replacements
from manga_translator.rendering.text_render._layout import _vertical_line_origin_y
from manga_translator.utils.textblock import TextBlock
from test_agent_core import _calls, make_page


def box(x, y, w, h):
    return [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]


def test_load_text_without_detector_mask():
    points = np.array([box(376, 1389, 89, 88)], dtype=np.float64)
    region = SimpleNamespace(lines=points)
    mask = _mask_from_regions((1600, 1125, 3), [region, region])
    assert mask.dtype == np.uint8 and np.count_nonzero(mask) == 8010
    assert points.dtype == np.float64
    assert not _mask_from_regions((24, 24), []).any()  # deliberate empty page
    for bad in ([], [box(1, 1, 0, 20)], [box(float("nan"), 1, 5, 20)]):
        with pytest.raises(ValueError):
            _mask_from_regions((24, 24), [SimpleNamespace(lines=bad)])


def test_ruby_keeps_erasure_but_does_not_force_two_columns(tmp_path):
    image, saved = make_page(tmp_path, boxes=[(100, 15, 120, 215)])
    doc = PageDoc.load(image, saved)
    doc.get(1).data["lines"].append(box(120, 20, 5, 32))
    r = doc.set_text(1, "体幹トレーニングなのです！", "這就是[BR]核心訓練！", ruby="体幹(たいかん)")
    assert r.line_count == 1 and len(r.polygons) == 2
    assert _box(r) == (100, 15, 120, 215)
    assert r.translation == "這就是核心訓練！"
    row = doc.to_json_regions()[0]
    assert row["agent_dialogue"] and len(row["lines"]) == 2
    with pytest.raises(RegionError):
        doc.set_line_breaks(1, "這就是[BR]核心訓練！")
    page = ProofPage(image)
    page.regions = {1: Region(id=1, data=row)}
    page.match_sidecar(doc.sidecar())
    assert page.regions[1].line_count == 1
    session = ProofSession({"001": page}, None, None, "CHT", line_breaks=True)
    with pytest.raises(ProofError, match="single vertical"):
        _execute(session, "revise_text", dict(page="001", id=1, translation="這就是[BR]核心訓練！", reason="停頓"))
    r.ruby = ""
    assert r.line_count == 2
    r.ruby = "reading"
    r.data["lines"][1] = box(124, 15, 20, 180)
    assert r.line_count == 2
    r.user_edited = True
    assert "agent_dialogue" not in doc.to_json_regions()[0]


def test_only_generated_ellipsis_rule_migrates(tmp_path):
    path = tmp_path / "rules.yaml"
    for comment, expected in [("六点变三点省略号", "︙︙"), ("custom", "︙")]:
        rules = "vertical:\n- pattern: ……\n  replace: ︙\n  comment: " + comment
        file = path.with_name(comment + ".yaml")
        file.write_text(rules, encoding="utf8")
        assert apply_replacements("……", 1, load_replacements(str(file))) == expected
        assert file.read_text(encoding="utf8") == rules


@pytest.mark.parametrize("rich", [False, True])
@pytest.mark.parametrize("bubble", [False, True])
def test_uneven_vertical_columns_share_one_start_even_without_a_mask(rich, bubble):
    cfg = SimpleNamespace(render=SimpleNamespace(center_text_in_bubble=True, alignment="auto"))
    mask = np.full((200, 200), 255, np.uint8) if bubble else None
    r = TextBlock(lines=[box(80, 20, 40, 160)], texts=["原文"], translation="古時候[BR]魔法戰士[BR]只憑自身力量",
                  direction="v", alignment="center", agent_dialogue=True, font_size=20)
    if rich:
        r.ensure_translation_rich_from_legacy_breaks()
    _balance_agent_dialogue([r], mask, cfg)
    assert [_vertical_line_origin_y(40, r.alignment, 120, h) for h in (60, 80, 120)] == [40, 40, 40]
    assert r.translation == "古時候[BR]魔法戰士[BR]只憑自身力量"


@pytest.mark.parametrize("overrides", [
    {"direction": "h"}, {"angle": -45}, {"agent_dialogue": False}, {"translation": "單欄"},
])
def test_auto_dialogue_alignment_leaves_other_layouts_alone(overrides):
    cfg = SimpleNamespace(render=SimpleNamespace(center_text_in_bubble=True, alignment="auto"))
    data = dict(lines=[box(80, 20, 40, 160)], texts=["原文"], translation="一[BR]二三",
                direction="v", alignment="center", agent_dialogue=True, font_size=20)
    r = TextBlock(**{**data, **overrides})
    _balance_agent_dialogue([r], np.ones((200, 200), np.uint8), cfg)
    assert r.alignment == "center"


def test_agent_bubble_anchor_and_group_size_guards():
    cfg = SimpleNamespace(render=SimpleNamespace(center_text_in_bubble=True, alignment="auto"))
    mask = np.zeros((201, 201), np.uint8)
    mask[10:191, 10:191] = 255
    def dialogue(x, size):
        return SimpleNamespace(agent_dialogue=True, direction="v", center=(x, 100), angle=0, font_size=size,
                               lines=[box(x-10, 50, 20, 100)], font_family="a", _alignment="center",
                               translation="這、這是[BR]什麼意思？")
    r = dialogue(120, 31)
    offsets = _balance_agent_dialogue([r], mask, cfg)
    points = [np.array([box(110, 50, 20, 100)], np.float32)]
    _center_agent_boxes(points, offsets)
    assert points[0].mean(axis=(0, 1)).tolist() == [100, 100] and r.center == (120, 100)
    assert r._alignment == "left"  # top-aligned columns in a centered box
    a, b = dialogue(70, 28), dialogue(130, 36)
    assert not _balance_agent_dialogue([a, b], mask, cfg)
    assert a.font_size == 28 and b.font_size == 30
    assert a._alignment == b._alignment == "left"
    a, b = dialogue(70, 28), dialogue(130, 36)
    a.agent_dialogue = False
    assert not _balance_agent_dialogue([a, b], mask, cfg)
    assert b.font_size == 36 and b._alignment == "left"
    assert a._alignment == "center"
    cfg.render.alignment = "center"
    _balance_agent_dialogue([r], mask, cfg)
    assert r._alignment == "center"
    cfg.render.alignment = "left"
    assert not _balance_agent_dialogue([r], mask, cfg)


@pytest.mark.parametrize("count,failed,steps,omit", [(17, 7, 8, False), (17, None, 8, False), (2, None, 2, True)])
def test_inspection_covers_ending_and_retries_only_missing(monkeypatch, count, failed, steps, omit):
    calls, events, saved = [], [], []
    def pair(source, *args):
        page = SimpleNamespace(stem=source[:3], listing=lambda: [])
        return page, [{"type": "text", "text": page.stem}]
    version = ("a", "b", "c")
    monkeypatch.setattr(visual, "_pair", pair)
    monkeypatch.setattr(visual, "fingerprint", lambda *args: version)
    async def complete(*args, **kwargs):
        stems = usage.page.get().split(",")
        calls.append(stems)
        if omit and len(calls) == 1:
            stems = stems[:1]
        return _calls(("inspect_output", {"reports": [{"page": p, "issues": []} for p in stems]}))
    store = SimpleNamespace(load_sidecar=lambda stem: {"version": 1}, save_sidecar=lambda p, s: saved.append(p))
    log = SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields)))
    pairs = [(f"{i:03}.jpg", "out", None if i == failed else version) for i in range(1, count+1)]
    n = asyncio.run(visual.inspect_chapter(SimpleNamespace(complete=complete), AgentSettings(), "CHT", store,
                                           log, pairs, steps, lambda: False))
    assert n == len(set(saved)) == count - bool(failed) and f"{count:03}" in saved
    assert len(calls) <= steps and max(map(len, calls)) <= 3
    assert len([e for e in events if e[0] == "visual_page"]) == count
    if omit:
        assert calls == [["001", "002"], ["002"]]
