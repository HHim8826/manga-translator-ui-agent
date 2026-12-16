"""Optional read-only checks for a single region in the current translation draft."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import checks, images
from .page import BREAK, RegionError
from .store import normalize

if TYPE_CHECKING:
    from .page import Region
    from .tools import AgentSession


class LocalOCR:
    """Run an installed line recognizer only. Never use the hybrid or API pipeline."""

    def __init__(self, config, device):
        selected = getattr(getattr(config, "ocr", None), "ocr", None)
        name = getattr(selected, "value", selected)
        self.engine = name if name in ("32px", "48px", "48px_ctc") else "48px"
        self.device = device

    async def __call__(self, image: np.ndarray, region: Region, contrast: bool) -> dict:
        from ..config import Ocr, OcrConfig
        from ..ocr import get_ocr
        from ..utils import Quadrilateral

        h, w = image.shape[:2]
        left, top, right, bottom = region.bbox
        x, y = max(0, left), max(0, top)
        right, bottom = min(w, right), min(h, bottom)
        polygons = region.polygons
        if right <= x or bottom <= y or not 1 <= len(polygons) <= 16:
            raise RegionError("retry_ocr needs 1-16 text lines inside the page. Use zoom instead.")
        lines = []
        for polygon in polygons:
            pts = np.clip(polygon - (x, y), 0, (right - x, bottom - y)).astype(np.float32)
            if len(pts) != 4 or not cv2.isContourConvex(pts):
                raise RegionError("invalid OCR polygon. Use zoom or fit_region.")
            # The line rectifier scales the longer edge in proportion to the shorter one.
            _, (a, b), _ = cv2.minAreaRect(pts)
            if min(a, b) < 2 or max(a, b) > 64 * min(a, b):
                raise RegionError("OCR line is too thin or long. Use zoom instead.")
            lines.append(Quadrilateral(pts, "", 0.0))
        key = Ocr(self.engine)
        model = get_ocr(key)
        if not model.is_downloaded():
            raise RegionError(f"Local {self.engine} OCR weights are unavailable. Use zoom or local_ocr.")
        crop = image[y:bottom, x:right].copy()
        if contrast:
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            crop = cv2.cvtColor(cv2.equalizeHist(gray), cv2.COLOR_GRAY2RGB)
        await model.load(self.device)
        # These line models fill the input quads in place, sometimes returning them in width order.
        await model.recognize(crop, lines, OcrConfig(ocr=key, prob=0.0))
        vertical = region.direction.startswith("v")
        lines.sort(key=lambda q: -q.pts[:, 0].mean() if vertical else q.pts[:, 1].mean())
        readings = []
        for line in lines:
            prob = float(line.prob)
            readings.append({"text": str(line.text or "")[:160],
                             "prob": round(prob, 4) if line.text and math.isfinite(prob) else None})
        if not any(r["text"].strip() for r in readings):
            raise RegionError("No text recognized locally. Read the image with zoom.")
        return {"engine": self.engine, "contrast": contrast, "lines": readings}


async def render_preview(s: AgentSession, region: Region, font=None) -> tuple:
    """Use the layout check's renderer with only the selected, unsaved region."""
    if region.skipped or not region.translation:
        raise RegionError("preview_render needs a translated, unskipped region. Use set_text first.")
    doc = s.doc
    ids = [r.id for r in doc.active_regions() if not r.skipped]
    saved = doc.to_json_regions()
    if region.id not in ids or len(ids) != len(saved):
        raise RegionError("Cannot match the region to the draft layout.")
    page = {**doc.page_data, "regions": [saved[ids.index(region.id)]]}
    if font is not None:
        candidate = dict(page["regions"][0])
        candidate.pop("translation_rich", None)
        candidate.pop("font_family", None)
        if font:
            candidate["font_family"] = font
        page["regions"] = [candidate]
    loaded = await s.render_backend.load_page(doc.image_path, page)
    if loaded is None or len(loaded[0]) != 1:
        raise RegionError("Could not load the draft for preview. Use measure_bubble.")
    drawn = await s.render_backend.render_alone(doc.image_path, loaded[0][0])
    if drawn is None or drawn.shape != s.page_array.shape:
        raise RegionError("No local layout available. Use measure_bubble.")
    draft = Image.fromarray(drawn)
    ink = draft.convert("L").point(lambda v: 255 if v < 245 else 0).getbbox()
    if ink is None:
        raise RegionError("No visible text was rendered. Check text and font.")
    x1, y1, x2, y2 = region.bbox
    l, t, r, b = ink
    outside = [max(0, n) for n in (x1 - l, y1 - t, r - x2, b - y2)]
    w, h = draft.size
    crop = (max(0, min(l, x1) - 24), max(0, min(t, y1) - 24),
            min(w, max(r, x2) + 24), min(h, max(b, y2) + 24))
    # Draw a guide on a copy only. Include overflow in the crop so a long line stays visible.
    ImageDraw.Draw(draft).rectangle((x1, y1, x2, y2), outline="#3894e5")
    panels = [im.crop(crop) for im in (s.page_image, draft)]
    for im in panels:
        im.thumbnail((448, 448))
    url = images.data_url(images.side_by_side(panels, ["Source", "Draft"]))
    return url, outside


def _matches(s: AgentSession, region: Region, source: str, translation: str) -> list:
    """Bound the number of examples and require the entire normalized source to match."""
    query = normalize(source)
    if not query:
        return []
    same_page = ({"page": s.page_name, "id": r.id, "source": r.source_text or r.ocr_local,
                  "translation": r.translation} for r in s.doc.active_regions()
                 if r.id != region.id and not r.skipped and r.translation)
    hits = []
    for entries in (same_page, reversed(s.past)):
        for entry in entries:
            if normalize(entry.get("source")) == query:
                hits.append(entry)
                if len(hits) == 5:
                    break
        if len(hits) == 5:
            break
    if len(hits) < 5 and s.earlier_chapters is not None:
        hits += s.earlier_chapters.search(query, 5 - len(hits), exact_source=True)
    target = normalize(translation.replace(BREAK, ""))
    return [{**{k: str(e[k])[:80] for k in ("chapter", "page") if k in e},
             "id": e.get("id"), "translation": e["translation"][:200],
             "same": normalize(e["translation"].replace(BREAK, "")) == target} for e in hits]


def compare(s: AgentSession, region: Region, args: dict) -> dict:
    """Check both versions using the same glossary precedence as mark_page_done."""
    translation = args.get("translation", region.translation).strip()
    if not translation:
        raise RegionError("Give a candidate translation or use set_text first.")
    source = args.get("source_text", region.source_text or region.ocr_local).strip()
    if not source:
        raise RegionError("Give source_text to compare this translation.")
    before = ((region.source_text or region.ocr_local, region.translation) if "translation" in args
              else s.doc.previous_text(region.id))

    def version(src, text):
        issues = checks.term_issues(region.id, src, text, s.work_terms, s.memory)
        return {"source": src[:300], "translation": text[:300],
                "issues": [{"code": i.code, "source": i.detail["source"][:80],
                            "target": i.detail["target"][:100]} for i in issues[:6]],
                "issue_count": len(issues)}

    speaker = args.get("speaker", "").strip()
    characters = s.memory.character_get(speaker) if speaker else {
        name: info for name, info in s.memory.characters.items() if normalize(name) in normalize(source)}
    voices = [{"name": name[:80], "target_name": info.get("target_name", "")[:80],
               "speech_style": info.get("speech_style", "")[:160]}
              for name, info in list(characters.items())[:4]]
    return {"id": region.id, "before": version(*before) if before and before[1] else None,
            "after": version(source, translation), "characters": voices,
            "same_source": _matches(s, region, source, translation)}
