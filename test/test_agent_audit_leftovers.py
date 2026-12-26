"""The four items the audit of 2026-12-02 left: the Agents page kept counting flags marked as checked in
the editor, the bubble detector ran again on a page for each step that needs its mask, the inpaint
review's inference held up the translator's event loop, and a chapter in one conversation kept every
page's images in memory."""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

import _bootstrap  # noqa: F401,I001
import numpy as np
import pytest

from manga_translator.agent import review
from manga_translator.agent.runner import strip_images
from manga_translator.agent.workflow import PipelineInpaintBackend
from manga_translator.utils import BubbleMaskCache

from test_agent_core import _finish_page, _runner, make_page
from test_agents_page import _t, app  # noqa: F401  (one QApplication for the session)


# --- the Agents page's flag counts ----------------------------------------------------------------
def _run(image_path, flags, **fields):
    return [
        {"type": "run_start", "run": "r1", "pages": ["001.png"], "model": "m"},
        {"type": "page_start", "run": "r1", "page": "001", "index": 0, "total": 1, "image": image_path},
        {"type": "page_done", "run": "r1", "page": "001", "status": "done", "flags": flags, "image": image_path,
         **fields},
        {"type": "run_end", "run": "r1", "pages": 1, "total": 1, "done": 1, "flagged": flags, "totals": {}},
    ]


def _shown(page):
    return page.page_list.item(1).text(), page.status_label.text()


def _mark(image_path, *indexes, resolved=True):
    found = review.load(image_path)
    for index in indexes:
        review.set_resolved(found, found.flags[index], resolved)


def test_the_page_list_counts_out_the_flags_marked_as_checked(app, tmp_path):  # noqa: F811
    from ui.main_page.pages.agents_page import AgentsPage

    from test_agent_review import _agent_page

    image_path, _, _store, _regions = _agent_page(tmp_path)  # four flags
    page = AgentsPage(_t)
    page.resize(1600, 900)  # the wide layout: "3 to check", not "! 3"
    page.replay(_run(image_path, 4))
    item, status = _shown(page)
    assert item.endswith("Agents Flag Count count=4") and "flagged=4" in status

    _mark(image_path, 1)  # in the editor; then back to the Agents page
    page.show()
    item, status = _shown(page)
    assert item.endswith("Agents Flag Count count=3") and "flagged=3" in status
    page.hide()
    _mark(image_path, 1, resolved=False)
    _mark(image_path, 0, 2)
    page.show()
    assert _shown(page)[0].endswith("Agents Flag Count count=2")
    page.hide()
    _mark(image_path, 1, 3)
    page.show()
    item, status = _shown(page)
    assert "Agents Flag Count" not in item and "flagged=0" in status

    page.replay(_run(image_path, 4))  # the run's log opened again: its marks are still there
    assert "Agents Flag Count" not in _shown(page)[0]
    page.replay(_run(image_path, 2))  # an old log: the page has another run's flags by now
    assert _shown(page)[0].endswith("Agents Flag Count count=2")
    page.close()


def test_another_status_text_is_not_replaced_and_a_held_sidecar_changes_nothing(app, tmp_path, monkeypatch):  # noqa: F811
    from ui.main_page.pages.agents_page import AgentsPage

    from test_agent_review import _agent_page

    image_path, _, _store, _regions = _agent_page(tmp_path)
    page = AgentsPage(_t)
    page.replay(_run(image_path, 4))
    page.status_label.setText("rendering")
    _mark(image_path, 0)
    page._read_resolved()
    item, status = _shown(page)
    assert item.endswith("count=3") and status == "rendering"

    _mark(image_path, 1)

    def held(_path):
        raise PermissionError(13, "being used by another process")

    monkeypatch.setattr(review, "flag_counts", held)
    page._read_resolved()
    assert _shown(page)[0].endswith("count=3")
    page.close()


def test_events_say_how_many_flags_were_already_marked(app, tmp_path):  # noqa: F811
    """A redo, or an inpaint review that ends after the user worked through the page's list."""
    from ui.main_page.pages.agents_page import AgentsPage

    from test_agent_review import _agent_page

    assert review.flag_fields([{}, {}]) == {"flags": 2}
    assert review.flag_fields([{}, {"resolved": True}, {}]) == {"flags": 2, "resolved": 1}
    image_path, _, store, _regions = _agent_page(tmp_path)
    _mark(image_path, 0)
    assert review.flag_counts(store.sidecar_path("001")) == (4, 1)
    page = AgentsPage(_t)
    page.replay(_run(image_path, 3, resolved=1))
    assert _shown(page)[0].endswith("count=3")
    _mark(image_path, 1)
    page._read_resolved()
    assert _shown(page)[0].endswith("count=2")
    page.close()


# --- one bubble detection per page ----------------------------------------------------------------
def test_the_steps_of_a_page_share_one_bubble_detection(tmp_path, monkeypatch):
    from manga_translator import manga_translator as pipeline
    from manga_translator.agent.fonts import PipelineFontBackend
    from manga_translator.config import Config, TranslatorConfig
    from manga_translator.utils import Context, load_image, open_pil_image

    from test_agent_render_check import _doc

    doc = _doc(tmp_path, ["text1", "text2", "text3"])
    seen, threads = [], []

    def detect(image, **_kwargs):
        seen.append(image.shape)
        threads.append(threading.current_thread())
        return SimpleNamespace(detections=[1])

    def mask_of(_result, shape):
        mask = np.zeros(shape, np.uint8)
        mask[10:60, 20:90] = 255
        return mask

    monkeypatch.setattr(pipeline, "detect_bubbles_with_mangalens", detect)
    monkeypatch.setattr(pipeline, "build_bubble_mask_from_mangalens_result", mask_of)
    config = Config(translator=TranslatorConfig(translator="none"))
    config.render.center_text_in_bubble = True
    translator = pipeline.MangaTranslator(params={"load_text": True, "translator": "none"})

    def prime():  # as the detection step and the render read a page
        ctx = Context()
        ctx.img_rgb, _alpha = load_image(open_pil_image(doc.image_path, eager=False))
        ctx.bubble_mask = None
        translator._prime_bubble_detection_cache(config, ctx)
        return ctx.bubble_mask

    first = prime()
    expected = first.copy()
    first[:] = 7  # a step that changes its mask does not change the next one's
    for _ in range(2):  # the size check at mark_page_done, then the final layout check of a new backend
        backend = PipelineFontBackend(translator, config)
        assert asyncio.run(backend.load_page(doc.image_path, doc.json_data()[doc.key])) is not None
        assert np.array_equal(backend._drafts[doc.image_path][0], expected)
    assert np.array_equal(prime(), expected)
    assert seen == [(240, 320, 3)]

    translator._bubble_masks = BubbleMaskCache()
    assert asyncio.run(PipelineFontBackend(translator, config).load_page(
        doc.image_path, doc.json_data()[doc.key])) is not None
    assert len(seen) == 2 and threads[-1] is not threading.main_thread()  # not on the event loop


def test_bubble_masks_are_kept_by_picture_and_not_after_a_failure():
    cache = BubbleMaskCache(size=2)
    calls = []

    def detect(image):
        calls.append(int(image[0, 0, 0]))
        if image[0, 0, 0] == 9:
            raise RuntimeError("out of memory")
        return np.full(image.shape[:2], image[0, 0, 0], np.uint8)

    pages = [np.full((4, 6, 3), n, np.uint8) for n in range(3)]
    for n in (0, 1, 0, 1):
        assert (cache.get(pages[n], detect) == n).all()
    assert calls == [0, 1]
    cache.get(pages[2], detect)  # the oldest one makes room
    cache.get(pages[1], detect)
    cache.get(pages[0], detect)
    assert calls == [0, 1, 2, 0]
    for _ in range(2):
        with pytest.raises(RuntimeError):
            cache.get(np.full((4, 6, 3), 9, np.uint8), detect)
    assert calls[-2:] == [9, 9]
    assert cache.get(np.zeros((6, 4, 3), np.uint8), detect).shape == (6, 4)  # the same bytes, another shape


# --- the inpaint review's inference ---------------------------------------------------------------
def _backend(monkeypatch, infer, cancelled=lambda: False):
    async def dispatch(key, crop, mask, *_args):
        return infer(crop, mask)

    def check():
        if cancelled():
            raise asyncio.CancelledError("Task cancelled")

    import manga_translator.inpainting as inpainting

    monkeypatch.setattr(inpainting, "dispatch", dispatch)
    translator = SimpleNamespace(device="cpu", verbose=False, _model_usage_timestamps={}, _check_cancelled=check)
    config = SimpleNamespace(inpainter=SimpleNamespace(inpainting_size=64),
                             detector=SimpleNamespace(detector="default"))
    return PipelineInpaintBackend(translator, config)


def _areas(count):
    image = np.full((60, 60 * count, 3), 200, np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    for n in range(count):
        mask[25:35, 60 * n + 25:60 * n + 35] = 255
    return image, mask


def test_the_event_loop_goes_on_during_the_reviews_inference(monkeypatch):
    def infer(crop, mask):
        time.sleep(0.15)  # as a model: it never yields
        out = crop.copy()
        out[mask > 0] = 10
        return out

    backend = _backend(monkeypatch, infer)
    image, mask = _areas(2)

    async def main():
        gaps, last, task = [], time.perf_counter(), asyncio.ensure_future(backend.inpaint("lama_large", image, mask))
        while not task.done():
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now
        return await task, max(gaps)

    result, longest = asyncio.run(main())
    assert (result[mask > 0] == 10).all() and (result[mask == 0] == 200).all()
    assert (image == 200).all() and mask.any()  # the caller's own arrays stay
    assert longest < 0.12  # each inference held it up for its 0.15 s
    [(tool, _model)] = backend.translator._model_usage_timestamps  # not idle for models_ttl
    assert tool == "inpainting"


def test_a_stopped_review_waits_for_the_inference_and_starts_no_other(monkeypatch):
    started, ended = [], []

    def infer(crop, _mask):
        started.append(1)
        time.sleep(0.15)
        ended.append(1)
        return crop

    backend = _backend(monkeypatch, infer)

    async def main():
        task = asyncio.ensure_future(backend.inpaint("lama_large", *_areas(3)))
        while not started:
            await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return len(started), len(ended)

    assert asyncio.run(main()) == (1, 1)
    time.sleep(0.2)
    assert len(started) == 1


def test_the_stop_button_and_a_failure_reach_the_review(monkeypatch):
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_backend(monkeypatch, lambda crop, _mask: crop, lambda: True).inpaint("lama_large", *_areas(1)))

    def broken(_crop, _mask):
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        asyncio.run(_backend(monkeypatch, broken).inpaint("lama_large", *_areas(1)))


# --- the images of old pages ----------------------------------------------------------------------
def test_old_pages_images_leave_the_conversation_and_the_requests_stay_the_same(tmp_path):
    pages = [make_page(tmp_path, f"{i:03d}") for i in range(1, 7)]
    runner, client, _store, events = _runner(tmp_path, pages, _finish_page() * 6, keep_images_last_n_pages=1,
                                             whole_chapter_conversation=True)
    whole, checked = [], []  # every message as it was added
    request, drop = runner.request_messages, runner.drop_images

    def record():
        whole.extend(runner.history[len(whole):])

    def drop_after_recording(index):
        record()
        drop(index)

    def compare(current):
        """The request as it was built before: the whole history, the old pages' images left out of a copy."""
        record()
        sent = request(current)
        old = [strip_images(m, f"page {p + 1}") if p < runner.images_from else m for p, m in whole]
        checked.append(json.dumps(sent[len(runner.preamble):]) == json.dumps(old))
        return sent

    runner.request_messages, runner.drop_images = compare, drop_after_recording
    outcomes = asyncio.run(runner.run())
    events.close()
    assert [o["status"] for o in outcomes] == ["done"] * 6
    assert len(checked) >= len(client.requests) and all(checked)

    def images(page):
        return sum(part.get("type") == "image_url" for index, message in runner.history if index == page
                   and isinstance(message.get("content"), list) for part in message["content"])

    assert runner.images_from > 0
    assert not any(images(page) for page in range(runner.images_from)) and images(5)
