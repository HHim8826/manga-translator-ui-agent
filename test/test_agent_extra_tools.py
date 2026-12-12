"""The translator's local diagnostics must leave the page and its undo stack alone."""
import _bootstrap  # noqa: F401

import asyncio
import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from manga_translator.agent.diagnostics import LocalOCR
from manga_translator.agent.events import read_events
from manga_translator.agent.runner import AgentRunner, AgentStopped
from manga_translator.agent.work_memory import EarlierTranslations
from manga_translator.agent.work_prompt import WorkTerm
from test_agent_core import _calls, _finish_page, _quad, _runner, _session, make_page
from test_agents_page import app  # noqa: F401


def _state(s):
    return (s.doc.json_data(), s.doc.sidecar(), len(s.doc._history), s.review_shown,
            s.page_array.tobytes(), Path(s.doc.json_path).read_bytes())


def test_ocr_retries_only_the_crop_in_reading_order(tmp_path, monkeypatch):
    from manga_translator import ocr
    from manga_translator.config import Config, Ocr
    s, tools = _session(tmp_path)
    config = Config()
    config.ocr.ocr = Ocr.gemini_ocr
    config.ocr.use_hybrid_ocr = True
    config.ocr.use_model_bubble_filter = True
    s.ocr_backend = LocalOCR(config, "cpu")
    region = s.doc.get(1)
    region.data["lines"] += _quad(70, 20, 90, 120)
    region.locked = True  # A user edit can be inspected without unlocking or overwriting it.
    initial = _state(s)

    class Model:
        def is_downloaded(self):
            return True

        async def load(self, device):
            assert device == "cpu"

        async def recognize(self, crop, lines, config):
            assert config.ocr == Ocr.ocr48px and not config.use_hybrid_ocr and not config.use_model_bubble_filter
            assert crop.shape == (100, 70, 3)
            assert lines[0].pts.min(axis=0).tolist() == [0, 0]
            crop[:] = 0
            lines[0].text, lines[0].prob = "左", float("nan")
            lines[1].text, lines[1].prob = "右", 0.8
            return lines

    monkeypatch.setattr(ocr, "get_ocr", lambda key: {Ocr.ocr48px: Model()}[key])
    result = asyncio.run(tools.aexecute("retry_ocr", {"id": 1, "contrast": False}))
    assert result.ok and not result.images
    assert json.loads(result.text) == {"id": 1, "engine": "48px", "stored": "text1", "contrast": False,
                                       "lines": [{"text": "右", "prob": 0.8}, {"text": "左", "prob": None}]}
    assert not s.was_zoomed(region) and _state(s) == initial
    assert config.ocr.use_hybrid_ocr and config.ocr.ocr == Ocr.gemini_ocr


@pytest.mark.parametrize("options,enhance", [({}, False), ({"contrast": False}, False), ({"contrast": True}, True)])
def test_retry_ocr_preserves_original_pixels_unless_requested(tmp_path, monkeypatch, options, enhance):
    import cv2
    from manga_translator import ocr

    session, tools = _session(tmp_path)
    session.ocr_backend = LocalOCR(None, "cpu")
    image = session.page_array.copy()
    image[21, 21] = [19, 153, 204]
    session.page_array = image
    original = image.copy()
    crops = []

    class Model:
        def is_downloaded(self):
            return True

        async def load(self, device):
            pass

        async def recognize(self, crop, lines, config):
            crops.append(crop.copy())
            lines[0].text = "ok"
            return lines

    monkeypatch.setattr(ocr, "get_ocr", lambda key: Model())
    result = asyncio.run(tools.aexecute("retry_ocr", {"id": 1, **options}))
    assert result.ok and json.loads(result.text)["contrast"] is enhance
    assert len(crops) == 1
    expected = original[20:120, 20:60]
    if enhance:
        expected = cv2.cvtColor(cv2.equalizeHist(cv2.cvtColor(expected, cv2.COLOR_RGB2GRAY)), cv2.COLOR_GRAY2RGB)
    assert np.array_equal(crops[0], expected)
    assert np.array_equal(session.page_array, original)
    schema = tools.tools["retry_ocr"].parameters
    assert "default false" in schema["properties"]["contrast"]["description"]


def test_ocr_missing_weights_or_blank_result_no_download(tmp_path, monkeypatch):
    from manga_translator import ocr
    s, tools = _session(tmp_path)
    s.ocr_backend = LocalOCR(SimpleNamespace(ocr=SimpleNamespace(ocr="48px_ctc")), "cpu")
    calls = []

    class Model:
        installed = False

        def is_downloaded(self):
            return self.installed

        async def load(self, device):
            calls.append(device)

        async def recognize(self, crop, lines, config):
            return []

    model = Model()
    monkeypatch.setattr(ocr, "get_ocr", lambda key: model)
    missing = tools.execute("retry_ocr", {"id": 1})
    assert not missing.ok and "48px_ctc" in missing.text and not calls
    model.installed = True
    blank = tools.execute("retry_ocr", {"id": 1})
    assert not blank.ok and "zoom" in blank.text and calls == ["cpu"]
    s.doc.get(1).data["lines"] = _quad(0, 0, 0, 10)
    assert not tools.execute("retry_ocr", {"id": 1}).ok and calls == ["cpu"]


@pytest.mark.parametrize("exc", [asyncio.CancelledError, AgentStopped])
def test_ocr_cancel_propagates(tmp_path, exc):
    s, tools = _session(tmp_path)

    async def stop(*args):
        raise exc()

    s.ocr_backend = stop
    with pytest.raises(exc):
        asyncio.run(tools.aexecute("retry_ocr", {"id": 1}))


class Renderer:
    def __init__(self):
        self.pages = []

    async def load_page(self, path, page):
        self.pages.append(page)
        return page["regions"], np.zeros((240, 320, 3), np.uint8)

    async def render_alone(self, path, block):
        image = np.full((240, 320, 3), 255, np.uint8)
        image[18:126, 25:67] = 0
        return image


def test_draft_preview_uses_current_text_and_reports_ink_outside_box(tmp_path):
    s, tools = _session(tmp_path)
    s.render_backend = Renderer()
    assert not tools.execute("preview_render", {"id": 1}).ok
    s.doc.skip(2, "other", "skip")
    s.doc.set_text(1, "A", "初稿")
    s.doc.set_text(1, "A", "修正")
    initial = _state(s)
    result = tools.execute("preview_render", {"id": 1})
    assert result.ok and "[0, 2, 7, 6]" in result.text
    assert [r["translation"] for r in s.render_backend.pages[0]["regions"]] == ["修正"]
    preview = Image.open(io.BytesIO(base64.b64decode(result.images[0].split(",")[1])))
    assert preview.width <= 908 and preview.height <= 478
    assert not tools.execute("preview_render", {"id": 2}).ok and _state(s) == initial


def test_preview_real_local_renderer_with_an_unfinished_page(tmp_path, monkeypatch, app):  # noqa: F811
    # Start QApplication before the renderer can create a GUI-only application in this process.
    from manga_translator.agent.fonts import PipelineFontBackend
    from manga_translator.config import Config, TranslatorConfig
    from manga_translator.manga_translator import MangaTranslator
    s, tools = _session(tmp_path)
    translator = MangaTranslator(params={"load_text": True, "translator": "none"})
    monkeypatch.setattr(translator, "_prime_bubble_detection_cache", lambda config, ctx: None)
    config = Config(translator=TranslatorConfig(translator="none"))
    s.render_backend = PipelineFontBackend(translator, config)
    s.doc.set_text(3, "test", "測試")
    initial = _state(s)
    result = tools.execute("preview_render", {"id": 3})
    assert result.ok and result.images[0].startswith("data:image/"), result.text
    assert _state(s) == initial and translator._preloaded_load_text_payloads == {}


@pytest.mark.parametrize("mode", ["missing", "wrong_count", "empty", "exception"])
def test_bad_preview_is_recoverable(tmp_path, mode):
    s, tools = _session(tmp_path)
    s.doc.set_text(1, "A", "B")

    class Bad(Renderer):
        async def load_page(self, path, page):
            if mode == "missing":
                return None
            if mode == "wrong_count":
                return [], None
            return await super().load_page(path, page)

        async def render_alone(self, path, block):
            if mode == "empty":
                return np.full_like(s.page_array, 255)
            raise RuntimeError("local rendering failed")

    s.render_backend = Bad()
    initial = _state(s)
    result = tools.execute("preview_render", {"id": 1})
    assert not result.ok and not result.images and _state(s) == initial
    assert "local rendering failed" not in result.text
    assert tools.execute("check_page", {}).ok


def test_compare_candidate_and_previous_with_memory_and_exact_context(tmp_path):
    s, tools = _session(tmp_path)
    s.work_terms = [WorkTerm("学校", ["學校"])]
    s.memory.glossary = [{"source": "学校", "target": "校園"}]
    s.memory.characters = {"小林": {"target_name": "小林同學", "speech_style": "慢條斯理"}}
    s.doc.set_text(1, "小林の学校", "他的校園")
    s.doc.set_text(2, "小林の学校", "小林同學的[BR]學校")
    s.past = [{"page": "000", "source": "小林の 学校", "translation": "小林的學校"}]
    s.earlier_chapters = EarlierTranslations("", "")
    s.earlier_chapters._entries = [{"page": "2", "source": "小林の学校前", "translation": "校門"}] * 10 + [
        {"chapter": "01", "page": "1", "source": "小林の学校", "translation": "學校"}]
    initial = _state(s)
    result = tools.execute("compare_translation", {"id": 1, "translation": "小林同學的學校", "speaker": "小林"})
    assert result.ok and not result.images
    data = json.loads(result.text)
    assert {i["code"] for i in data["before"]["issues"]} == {"glossary_mismatch", "character_mismatch"}
    assert not data["after"]["issues"] and data["characters"][0]["speech_style"] == "慢條斯理"
    assert [h["same"] for h in data["same_source"]] == [True, False, False]
    assert data["same_source"][-1]["chapter"] == "01" and _state(s) == initial
    s.doc.set_text(1, "小林の学校", "小林同學的學校")
    s.doc.set_text(3, "other", "other")
    diff = json.loads(tools.execute("compare_translation", {"id": 1}).text)
    assert diff["before"] == data["before"] and diff["after"] == data["after"]


def test_compare_before_first_save_and_limit_examples(tmp_path):
    s, tools = _session(tmp_path)
    s.past = [{"source": "TEST", "translation": "a" * 500, "page": i} for i in range(30)]
    result = tools.execute("compare_translation", {"id": 1, "source_text": "test", "translation": "A"})
    data = json.loads(result.text)
    assert data["before"] is None and len(data["same_source"]) == 5
    assert data["same_source"][0]["page"] == "29" and len(data["same_source"][0]["translation"]) == 200
    assert s.doc.missing() == [1, 2, 3]


def test_bad_diagnostic_arguments_never_mutate(tmp_path):
    s, tools = _session(tmp_path)
    initial = _state(s)
    for name, args in (("compare_translation", {"id": 1}), ("compare_translation", {"id": 1, "translation": "  "}),
                       ("retry_ocr", {"id": 1, "contrast": "yes"}), ("retry_ocr", {"id": 1, "url": "example"}),
                       ("preview_render", {"id": 42}), ("preview_render", {}), ("retry_ocr", {"id": 1})):
        assert not asyncio.run(tools.aexecute(name, args)).ok
    assert _state(s) == initial


def test_runner_offers_supported_diagnostics_and_logs_no_image_data(tmp_path):
    page = make_page(tmp_path)
    calls = _calls(("retry_ocr", {"id": 1}), ("preview_render", {"id": 1}), ("compare_translation", {"id": 1}))
    saves, finish = _finish_page()
    basic, client, store, events = _runner(tmp_path, [page], [saves, calls, finish], recall_pass=False)
    for tool in ("retry_ocr", "preview_render"):
        assert tool not in basic.registry.tools and tool not in basic.system_prompt()

    async def retry(image, region, contrast):
        return {"engine": "48px", "lines": [{"text": "hint"}]}

    runner = AgentRunner(basic.settings, client, store, events, [page[0]], "CHT", ocr_backend=retry,
                         render_backend=Renderer())
    for tool in ("retry_ocr", "preview_render", "compare_translation"):
        assert tool in runner.registry.tools and tool in runner.system_prompt()
    runner.render_check = None  # isolate mark_page_done from the synthetic preview image
    try:
        outcome = asyncio.run(runner.run())
    finally:
        events.close()
    assert outcome[0]["status"] == "done" and len(client.requests) == 3
    results = [e for e in read_events(events.path) if e["type"] == "tool_result" and
               e["tool"] in {"retry_ocr", "preview_render", "compare_translation"}]
    assert [e["images"] for e in results] == [0, 1, 0] and all(e["ok"] for e in results)
    assert all(e["elapsed_ms"] >= 0 for e in results)
    assert "data:image" not in Path(events.path).read_text("utf8")
    preview = next(m["content"] for m in client.requests[-1] if m["role"] == "tool" and
                   isinstance(m["content"], list) and "isolated local draft" in m["content"][0]["text"])
    assert preview[1]["image_url"]["url"].startswith("data:image/")


@pytest.mark.parametrize("name", ["openai_renderer", "gemini_renderer", "none"])
def test_disabled_or_unconverted_remote_renderer_is_never_dispatched(tmp_path, monkeypatch, name):
    from manga_translator.agent import fonts
    from manga_translator.config import Renderer as RenderMode
    config = SimpleNamespace(render=SimpleNamespace(renderer=RenderMode(name)))
    monkeypatch.setattr(fonts, "_local_renderer", lambda c: c)
    backend = fonts.PipelineFontBackend(None, config)
    assert not backend.supports_preview
    basic, client, store, events = _runner(tmp_path, [make_page(tmp_path)], [])
    try:
        runner = AgentRunner(basic.settings, client, store, events, basic.pages, "CHT", render_backend=backend)
        assert "preview_render" not in runner.registry.tools
        assert "preview_render" not in runner.system_prompt()
        backend._drafts["page"] = (None, True, False)
        assert asyncio.run(backend.render_alone("page", None)) is None
    finally:
        events.close()
