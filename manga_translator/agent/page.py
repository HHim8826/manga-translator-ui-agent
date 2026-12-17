"""One page's ``*_translations.json`` as the agent edits it.

Regions get stable ids (1, 2, ...) in the order the preprocess wrote them; the
ids stay valid for the whole run even after merges. Agent-only data (readings,
reasons, flags) goes to the sidecar, never into the region fields that the
existing loaders read.

On save:

* skipped regions (text that is kept as it is, such as a background sign) are
  left out of the JSON and their text is taken out of the saved mask, so the
  render step neither erases nor covers them;
* merged regions are written as one region whose lines are the union;
* regions added by the agent or the recall check (text the detector missed)
  are written like detector regions, and their strokes are added to the mask
  so the render step erases them;
* a note (``add_note``: text over detailed art kept as drawn, its translation set
  beside it in brackets) is written like a region with nothing to erase under
  it, and the text it belongs to is skipped (``noted``).
"""
from __future__ import annotations

import base64
import copy
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from ..utils.textblock import page_lines_to_saved, saved_lines_to_page
from .snap import SnapResult
from .store import write_json_atomic
from .store import page_stem

CATEGORIES = ("dialogue", "narration", "sfx", "sign", "handwritten", "note", "other")
FLAG_TYPES = ("uncertain_ocr", "uncertain_translation", "layout", "inpaint", "missing_text",
              "low_confidence", "step_limit", "error", "other")
BREAK = "[BR]"
"""The app's line break marker in translations (the editor writes it too); the renderer breaks there."""
_BREAK_MARKS = re.compile(r"\s*(?:\[BR\]|【BR】|<br\s*/?>|\r?\n)\s*", re.IGNORECASE)
MIN_BREAK_CHARS = 4
"""Translations shorter than this (letters and digits) need no line break even for a multi-line source."""
NOTED = "noted"
"""Skip category of text kept as drawn whose translation is set beside it (``PageDoc.add_note``)."""
KEEP_DRAWN = ("sign", "sfx", "credit", "other", NOTED)
"""Skip categories whose text stays drawn on purpose (signs, sound effects, credits, invented script
and its readings, logos, text over detailed art with a note beside it): no mask, inpaint attempt or
mask edit may erase it. ``duplicate`` (text that belongs to another region, erased with it) and
``not_text`` are not kept."""
KEEP_PAD = 3
"""Pixels around the lines of kept text that no erasing may touch either (antialiased edges)."""


def with_breaks(text: str) -> str:
    """``text`` with every line break written as ``[BR]``: newlines and the other spellings become
    ``[BR]``, doubled markers one, and none is left at the start or the end."""
    parts = _BREAK_MARKS.split(str(text or ""))
    return BREAK.join(part for part in parts if part.strip())


def break_count(text: str) -> int:
    return str(text or "").count(BREAK)


def text_length(text: str) -> int:
    """Letters and digits only: punctuation squeezes in (「不行。」 is 2)."""
    return sum(1 for ch in str(text or "").replace(BREAK, "") if ch.isalnum())


def needs_break(line_count: int, translation: str) -> bool:
    """A multi-line source whose translation would be typeset as one line (AI line breaks)."""
    return line_count >= 2 and text_length(translation) >= MIN_BREAK_CHARS and not break_count(translation)


PARAGRAPH_GAP = 0.5
"""A blank space between two regions at least this many line widths wide separates paragraphs.
Measured on chapter 34: lines of one paragraph are 2-9 px apart at 30-40 px wide; paragraphs side by
side are 32-51 px apart, and the two blocks of a stepped narration box 45-65 px."""


def paragraph_break(regions: List["Region"]) -> Optional[tuple]:
    """Two of the regions that a blank space between paragraphs separates, or None when the regions
    form one block. Regions join when their outlines are closer than a paragraph gap both across the
    lines (side by side columns of vertical text, rows of horizontal text) and along them (a block
    below another one, as in a stepped narration box); the regions must all join up."""
    vertical = sum(1 for r in regions if r.direction.startswith("v")) * 2 >= len(regions)
    across = (0, 2) if vertical else (1, 3)  # the axis the lines follow each other on
    along = (1, 3) if vertical else (0, 2)
    blocks, widths, inner = [], [], []
    for region in regions:
        boxes = [(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in region.polygons]
        if not boxes:
            continue
        widths += [b[across[1]] - b[across[0]] for b in boxes]
        boxes.sort(key=lambda b: b[across[0]])
        inner += [b[across[0]] - a[across[1]] for a, b in zip(boxes, boxes[1:]) if b[across[0]] > a[across[1]]]
        blocks.append((region, tuple(f(b[k] for b in boxes) for k, f in ((0, min), (1, min), (2, max), (3, max)))))
    if len(blocks) < 2:
        return None
    width = float(np.median(widths))
    limit_across = max(PARAGRAPH_GAP * width, 3 * float(np.median(inner)) if inner else 0.0)
    limit_along = PARAGRAPH_GAP * width

    def gap(a, b, axis) -> float:
        return max(a[axis[0]], b[axis[0]]) - min(a[axis[1]], b[axis[1]])

    def apart(a, b) -> bool:
        return gap(a, b, across) >= limit_across or gap(a, b, along) >= limit_along

    joined = {0}
    grown = True
    while grown:
        grown = False
        for j in range(len(blocks)):
            if j not in joined and any(not apart(blocks[i][1], blocks[j][1]) for i in joined):
                joined.add(j)
                grown = True
    if len(joined) == len(blocks):
        return None
    i, j = min(((i, j) for i in joined for j in range(len(blocks)) if j not in joined),
               key=lambda p: max(gap(blocks[p[0]][1], blocks[p[1]][1], across),
                                 gap(blocks[p[0]][1], blocks[p[1]][1], along)))
    return blocks[i][0], blocks[j][0]


def line_groups(region: "Region") -> List[List[int]]:
    """The region's lines (indexes into its polygons) in groups that a blank space between paragraphs
    separates, in line order: two bubbles, or the two parts of one joined bubble, that the detector
    boxed as one text. One group when the lines form one block. Ch36 p7: the two lines of a joined
    bubble stood 46 px apart at 32 px wide, where lines of one paragraph are 2-9 px apart."""
    polys = region.polygons
    if len(polys) < 2:
        return [list(range(len(polys)))]
    vertical = region.direction.startswith("v")
    across = (0, 2) if vertical else (1, 3)
    along = (1, 3) if vertical else (0, 2)
    boxes = [(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in polys]
    limit = PARAGRAPH_GAP * float(np.median([b[across[1]] - b[across[0]] for b in boxes]))

    def gap(a, b, axis) -> float:
        return max(a[axis[0]], b[axis[0]]) - min(a[axis[1]], b[axis[1]])

    group = list(range(len(boxes)))

    def root(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if gap(boxes[i], boxes[j], across) < limit and gap(boxes[i], boxes[j], along) < limit:
                group[root(j)] = root(i)
    groups: Dict[int, List[int]] = {}
    for i in range(len(boxes)):
        groups.setdefault(root(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


ALIGN_EDGE = 0.35
"""Line starts (ends) within this many font sizes of each other stand at one edge."""
ALIGN_RAGGED = 1.0
"""... and the other ends spread at least this many font sizes."""


def layout_alignment(region: "Region") -> str:
    """``left`` or ``right`` for horizontal text whose source lines start (end) at one edge and end
    (start) ragged: a list of questions with the answer under each, a note in a box. Ch43 p8 had
    such lists drawn centered, each answer in the middle under its question. Empty for centered
    text, vertical text, a slanted line and a single line."""
    polys = region.polygons
    if len(polys) < 2 or region.direction[:1] != "h" or float(region.data.get("angle") or 0):
        return ""
    if len(line_groups(region)) > 1:
        return ""
    font = region.font_size or float(np.median([p[:, 1].max() - p[:, 1].min() for p in polys]))
    lefts = [float(p[:, 0].min()) for p in polys]
    rights = [float(p[:, 0].max()) for p in polys]
    edge, ragged = max(4.0, ALIGN_EDGE * font), max(8.0, ALIGN_RAGGED * font)
    left_spread, right_spread = max(lefts) - min(lefts), max(rights) - min(rights)
    if left_spread <= edge and right_spread >= ragged:
        return "left"
    if right_spread <= edge and left_spread >= ragged:
        return "right"
    return ""


CENTER_SLACK = 2.0
"""px: how far a region's center may be from the sidecar's ``match`` center and still be that region."""


def _center_key(center: Any) -> Optional[Tuple[float, float]]:
    try:
        return float(center[0]), float(center[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None


class Centers:
    """Values by a region's ``match`` center, found within ``CENTER_SLACK``: a turned text's lines are
    saved upright and turned back onto the page when read, and the float error of the two turns moved
    the floor or ceil of its box by a pixel, its center by half of one: a locked box, a note or the
    user's font was then not found (half the turned boxes of a test page) (review 2026-11-28 B8). The
    same center: the last value, as a dict; otherwise the nearest."""

    def __init__(self, items: Iterable[Tuple[Any, Any]] = ()):
        self._exact: Dict[Tuple[float, float], Any] = {}
        for center, value in items:
            key = _center_key(center)
            if key is not None:
                self._exact[key] = value

    def get(self, center: Any, default: Any = None) -> Any:
        key = _center_key(center)
        if key is None:
            return default
        if key in self._exact:
            return self._exact[key]
        best, gap = default, CENTER_SLACK
        for (x, y), value in self._exact.items():
            off = max(abs(x - key[0]), abs(y - key[1]))
            if off <= gap:
                best, gap = value, off
        return best

    def __contains__(self, center: Any) -> bool:
        return self.get(center, _NONE) is not _NONE

    def __bool__(self) -> bool:
        return bool(self._exact)

    def __len__(self) -> int:
        return len(self._exact)


_NONE = object()


def drop_boxes(data: dict) -> None:
    """A structure edit (merge, split, cut, fit) gives a region other lines: the box the render
    measured and the white frame the user set in the editor belong to the old ones (after a split
    both parts kept the frame and were both pulled to it) (review 2026-11-28 B7)."""
    for key in ("render_box_rect_local", "has_custom_white_frame", "white_frame_rect_local"):
        data.pop(key, None)


def custom_frame(data: Optional[dict]) -> Optional[List[float]]:
    """The white frame the user set for a JSON region in the editor (``has_custom_white_frame``): the
    editor sets it when the frame is dragged or resized, and when the font, its size, the stroke,
    the spacing or the text change (it fits the frame to the new text). None for the box the render
    measured (``render_box_rect_local``); the agent never sets one."""
    frame = (data or {}).get("white_frame_rect_local")
    if not (data or {}).get("has_custom_white_frame") or not isinstance(frame, (list, tuple)) or len(frame) != 4:
        return None
    try:
        return [round(float(v), 1) for v in frame]
    except (TypeError, ValueError):
        return None


@dataclass
class Region:
    id: int
    data: dict
    ocr_local: str = ""
    source_text: Optional[str] = None
    translation: Optional[str] = None
    ruby: str = ""
    category: str = ""
    confidence: Optional[float] = None
    skipped: bool = False
    skip_category: str = ""
    merged_into: Optional[int] = None
    link_group: Optional[int] = None
    lettering_change: str = ""
    reasons: List[str] = field(default_factory=list)
    origin: str = "detector"
    """``detector``, ``agent`` (add_region), ``recall`` (the recall check), ``cut`` (split_region) or
    ``note`` (note_region)."""
    note_of: Optional[int] = None
    """A note (``PageDoc.add_note``): the translation of region ``note_of``, which stays as drawn, set
    beside it. Nothing is erased under a note."""
    origin_kind: str = ""
    """What the recall check thought the text was (dialogue, sfx, ...)."""
    erase: Optional[tuple] = None
    """Added regions: (x, y, 0/1 patch) of pixels to add to the mask."""
    font: str = ""
    """The font of the region's style; empty keeps the JSON's font (the user's)."""
    font_reset: bool = False
    """The agent took the region's style back to none after it had a font of one: the JSON's font is
    that font, so it is taken out and the render uses the user's (review 2026-11-28 B15)."""
    style: str = ""
    """The agent's font style for this region (``font_styles.py``); empty for normal dialogue."""
    # --- a page checked again (``revise.py``) ---------------------------------
    user_edited: bool = False
    """The user changed the region in the editor after the agent (its translation, its source text,
    its place, or its white frame: font size, stroke, a dragged frame ...), or drew it."""
    user_font: bool = False
    """The user gave the region its font in the editor: the thin-font replacement and the font check
    leave it."""
    locked: bool = False
    """The user's region, kept as it is: the write tools refuse it (setting ``revise_lock_user_edits``)."""
    loaded: Optional[dict] = None
    """The region's JSON as the check loaded it; written back unchanged while the agent leaves the
    region's text alone, so the editor's own fields stay."""
    loaded_state: Optional[tuple] = None
    """(source text, translation, lines, font, style) at load (``state``)."""
    was_skipped: bool = False
    """Skipped by the earlier run: its text is not in the saved mask."""
    drop_rich: bool = False
    """The region's ``translation_rich`` only drew glyphs from a fallback of its old font; the font
    check makes it again for the new font."""

    @property
    def polygons(self) -> List[np.ndarray]:
        return [np.asarray(quad, dtype=np.float64).reshape(-1, 2) for quad in self.data.get("lines", [])]

    @property
    def bbox(self) -> List[int]:
        pts = np.concatenate(self.polygons) if self.polygons else np.zeros((1, 2))
        return [int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min())),
                int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max()))]

    @property
    def center(self) -> List[float]:
        x1, y1, x2, y2 = self.bbox
        return [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)]

    @property
    def body_polygons(self) -> List[np.ndarray]:
        """Exclude confirmed narrow ruby beside a full line from layout, never from erasure."""
        polys = self.polygons
        if not self.ruby or len(polys) < 2 or abs(float(self.data.get("angle") or 0)) > 3:
            return polys
        vertical = self.direction.startswith("v")
        if not vertical and not self.direction.startswith("h"):
            return polys
        # In reading coordinates the annotation is right of a column or above a row.
        boxes = []
        for poly in polys:
            x, y = poly.min(axis=0)
            u, v = poly.max(axis=0)
            boxes.append((x, y, u, v) if vertical else (-v, x, -y, u))
        def is_ruby(a, b, c, d):
            return any(0 < c - a <= .48 * (u - x) and -.25 * (u - x) <= a - u <= .65 * (u - x)
                       and min(d, v) - max(b, y) >= .8 * (d - b) and v - y >= 1.25 * (u - x)
                       for x, y, u, v in boxes)
        return [p for p, box in zip(polys, boxes) if not is_ruby(*box)] or polys

    @property
    def line_count(self) -> int:
        return len(self.body_polygons) if self.ruby else len(self.data.get("lines") or [])

    def preserve_column(self, text: str) -> bool:
        """A short translation fits the original tall, single-column display type."""
        if not self.direction.startswith("v") or not break_count(text) or self.line_count != 1:
            return False
        left, top, right, bottom = self.bbox
        width = max(1, right - left)
        return bottom - top >= max(5, text_length(text)) * width

    @property
    def direction(self) -> str:
        return str(self.data.get("direction") or "auto")

    @property
    def font_size(self) -> int:
        try:
            return int(self.data.get("font_size") or 0)
        except (TypeError, ValueError):
            return 0

    @property
    def active(self) -> bool:
        return self.merged_into is None

    @property
    def done(self) -> bool:
        return self.skipped or bool(self.translation) or self.locked

    @property
    def unchanged(self) -> bool:
        """A loaded region the agent left as it was."""
        return self.loaded_state is not None and not self.skipped and \
            self.loaded_state == self.state()

    def state(self) -> tuple:
        """What ``unchanged`` compares: a new style is a change too (the old font's rich text and the box
        the render measured for it go) (review 2026-11-28 B15)."""
        return self.source_text, self.translation, self.data.get("lines"), self.font, self.style

    def status(self) -> str:
        if self.merged_into is not None:
            return f"merged into #{self.merged_into}"
        if self.skipped:
            return f"skipped ({self.skip_category})"
        return "translated" if self.translation else "pending"


STYLE_KEYS = ("target_lang", "source_lang", "line_spacing", "letter_spacing", "stroke_width", "font_family")
"""Copied from an existing region of the page into an added region."""


class RegionError(ValueError):
    """Bad tool arguments; the message is sent back to the model."""


def _confidence(value) -> Optional[float]:
    """The model's confidence as 0-1, checked before a tool changes anything: a bad one ("high", [0.9])
    failed after the region was changed, and left it half done (a note's region kept as drawn with no
    note: taken as finished) (audit 2026-12-02)."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise RegionError("confidence must be a number from 0 to 1")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise RegionError("confidence must be a number from 0 to 1") from None
    if number != number:  # NaN
        raise RegionError("confidence must be a number from 0 to 1")
    return max(0.0, min(1.0, number))


class PageDoc:
    def __init__(self, image_path: str, json_path: str, raw: dict):
        if not raw:
            raise ValueError(f"empty translation file: {json_path}")
        self.image_path = image_path
        self.json_path = json_path
        self.key = next(iter(raw))
        page_data = raw[self.key]
        if isinstance(page_data, list):  # old format: a bare region list
            page_data = {"regions": page_data}
        self.page_data: dict = page_data
        self.regions: Dict[int, Region] = {}
        for index, data in enumerate(page_data.get("regions", []), start=1):
            local = data.get("text") or "".join(data.get("texts") or [])
            # the agent works with the lines as they lie on the page; the JSON keeps a turned text
            # upright about its center
            self.regions[index] = Region(id=index, data=saved_lines_to_page(copy.deepcopy(data)),
                                         ocr_local=str(local or ""))
        self.order: List[int] = list(self.regions)
        self.flags: List[dict] = []
        self.status = "pending"
        self.confidence: Optional[float] = None
        """Page confidence: the lower of the agent's number and the program check score."""
        self.agent_confidence: Optional[float] = None
        self.check_score: Optional[float] = None
        self.checks: List[dict] = []
        """Program check issues left when the page was finished (see checks.py)."""
        self.note = ""
        self.page_note = ""
        """What happens on the page, in a sentence or two (mark_page_done page_note): the later pages
        start without this one, and the chapter's synopsis is written from it (``synopses.py``)."""
        self._history: List[tuple] = []
        self._next_link = 1
        self.revise = False
        """Loaded by ``revise.load_page``: a page an earlier run finished, checked again."""
        self.removed: List[dict] = []
        """``{"bbox", "text"}`` of boxes the user deleted in the editor (a page checked again): their
        text stays as the user left it, so neither the recall check nor add_region boxes it again."""
        self.sidecar_extra: Dict[str, object] = {}
        """Sidecar fields of the earlier run that the check keeps (the inpaint review's)."""

    @classmethod
    def load(cls, image_path: str, json_path: Optional[str] = None) -> "PageDoc":
        if json_path is None:
            from ..utils.path_manager import find_json_path
            json_path = find_json_path(image_path)
        if not json_path or not os.path.exists(json_path):
            raise FileNotFoundError(f"no translation JSON for {image_path}")
        import json
        with open(json_path, "r", encoding="utf-8") as fh:
            return cls(image_path, json_path, json.load(fh))

    @property
    def stem(self) -> str:
        return page_stem(self.image_path)

    # --- lookup -------------------------------------------------------------
    def get(self, rid) -> Region:
        try:
            rid = int(str(rid).lstrip("#"))
        except ValueError:
            raise RegionError(f"region id must be a number like 3, got {rid!r}")
        region = self.regions.get(rid)
        if region is None:
            raise RegionError(f"there is no region #{rid} on this page (ids: {', '.join(map(str, self.order))})")
        if region.merged_into is not None:
            raise RegionError(f"region #{rid} was merged into #{region.merged_into}; use #{region.merged_into}")
        return region

    def _final(self, region: Region) -> Region:
        """The active region that ``region`` ended up in after merges."""
        seen = set()
        while region.merged_into is not None and region.id not in seen:
            seen.add(region.id)
            region = self.regions.get(region.merged_into, region)
        return region

    def active_regions(self) -> List[Region]:
        return [self.regions[i] for i in self.order if self.regions[i].active]

    def missing(self) -> List[int]:
        return [r.id for r in self.active_regions() if not r.done]

    def boxes(self) -> List[list]:
        """``[id, x1, y1, x2, y2, state]`` of each active region, for the Agents page preview;
        state is ``pending``, ``done``, ``skipped`` or ``flagged``."""
        flagged = {f.get("region") for f in self.flags}
        out = []
        for r in self.active_regions():
            state = "skipped" if r.skipped else "flagged" if r.id in flagged else \
                "done" if r.translation else "pending"
            box = [r.id, *r.bbox, state]
            if r.skip_category == NOTED or r.note_of is not None:
                box.append("note")
            out.append(box)
        return out

    # --- history ------------------------------------------------------------
    def _checkpoint(self, label: str) -> None:
        # Flags are notes for the human, not edits: undo leaves them (one on a region that undo
        # removes goes with it). Only the translator's flags number regions; the inpaint review's,
        # which a check keeps, number its areas and stay.
        self._history.append((label, copy.deepcopy(self.regions), list(self.order)))

    def previous_text(self, rid: int) -> Optional[tuple]:
        """Last distinct translation before this draft, without popping any undo entries."""
        current = self.get(rid)
        for _, regions, _ in reversed(self._history):
            old = regions.get(rid)
            if old is None:
                break
            if old.translation and (old.source_text, old.translation) != (current.source_text, current.translation):
                return old.source_text or old.ocr_local, old.translation
        return None

    def clear_history(self) -> None:
        self._history.clear()

    def undo(self) -> str:
        if not self._history:
            raise RegionError("nothing to undo on this page")
        label, self.regions, self.order = self._history.pop()
        self.flags = [f for f in self.flags if f.get("agent") != "translator" or f.get("region") is None
                      or f.get("region") in self.regions]
        return label

    # --- edits --------------------------------------------------------------
    @staticmethod
    def _unlocked(region: Region) -> Region:
        if region.locked:
            raise RegionError(f"#{region.id} is the user's: they changed it in the editor after the earlier run, "
                              f"so it stays as it is. Leave it; if something in it looks wrong, flag_for_review "
                              f"#{region.id} with the reason.")
        return region

    @staticmethod
    def _agents(region: Region) -> None:
        """The agent changed the region (the lock is off): it is no longer the user's version."""
        region.user_edited = False

    def notes_of(self, region: Region) -> List[Region]:
        """The notes that set the translation of ``region`` beside it."""
        return [r for r in self.regions.values() if r.note_of == region.id and r.active]

    def _notes_free(self, region: Region) -> Region:
        """A region whose note the user changed in the editor stays as it is: translating or skipping
        it dropped the user's note (review 2026-11-28 B15)."""
        mine = [note.id for note in self.notes_of(region) if note.locked]
        if mine:
            raise RegionError(f"#{region.id} has the user's note #{mine[0]} beside it (they changed it in the "
                              f"editor), so #{region.id} stays as drawn with it. Leave both; if something looks "
                              f"wrong, flag_for_review #{region.id} with the reason.")
        return region

    def _drop_notes(self, region: Region) -> None:
        for note in self.notes_of(region):
            del self.regions[note.id]
            if note.id in self.order:
                self.order.remove(note.id)

    @staticmethod
    def _not_a_note(region: Region) -> Region:
        if region.note_of is not None:
            raise RegionError(f"#{region.id} is the translation set beside #{region.note_of}: to change or move "
                              f"it, note_region #{region.note_of} again; to translate #{region.note_of} in its "
                              f"place instead, set_text #{region.note_of}")
        return region

    def _plain(self, region: Region, action: str) -> Region:
        """A region that is neither a note nor kept as drawn with one: ``action`` would leave the note
        beside text that moved."""
        self._not_a_note(region)
        notes = self.notes_of(region)
        if notes:
            raise RegionError(f"#{region.id} stays as drawn with its translation beside it (#{notes[0].id}): undo "
                              f"the note_region before you {action} it, or set_text #{region.id} to translate it "
                              f"in its place")
        return region

    def set_text(self, rid, source_text: str, translation: str, category: str = "dialogue",
                 confidence: Optional[float] = None, ruby: str = "", reason: str = "") -> Region:
        if not all(isinstance(value, str) for value in (source_text, translation, ruby, reason, category)):
            raise RegionError("source_text, translation, ruby, reason and category must be strings")
        region = self._notes_free(self._not_a_note(self._unlocked(self.get(rid))))
        confidence = _confidence(confidence)
        translation = with_breaks(translation)
        if not translation.strip():
            raise RegionError(f"#{region.id}: translation is empty; use skip_region for text that stays as it is")
        if category and category not in CATEGORIES:
            raise RegionError(f"category must be one of {', '.join(CATEGORIES)}")
        self._checkpoint(f"set_text #{region.id}")
        self._drop_notes(region)  # translated in its place now
        self._agents(region)
        region.source_text = (source_text or "").strip()
        region.translation = translation
        region.ruby = (ruby or "").strip()
        joined = translation.replace(BREAK, "")
        if region.ruby and region.preserve_column(translation) and not re.search(r"[a-zA-Z]", joined):
            region.translation = joined
        region.category = category or region.category or "dialogue"
        region.confidence = confidence
        region.skipped = False
        region.skip_category = ""
        if reason:
            region.reasons.append(reason)
        return region

    def skip(self, rid, category: str, reason: str) -> Region:
        region = self._notes_free(self._unlocked(self.get(rid)))
        if region.note_of is not None:
            raise RegionError(f"#{region.id} is the translation set beside #{region.note_of}: to keep "
                              f"#{region.note_of} as drawn without it, skip_region #{region.note_of}")
        if not reason:
            raise RegionError("reason is required")
        self._checkpoint(f"skip #{region.id}")
        self._drop_notes(region)
        self._agents(region)
        region.skipped = True
        region.skip_category = category or "other"
        region.translation = None
        region.reasons.append(reason)
        return region

    def add_note(self, rid, place, source_text: str, category: str = "other", confidence: Optional[float] = None,
             reason: str = "") -> Region:
        """Keep region ``rid`` as drawn and set its translation beside it: ``place`` (``notes.NotePlace``)
        gives the note's lines, size and text. The region is skipped (``NOTED``: its strokes stay out of
        the mask) and a new region right after it in reading order holds the translation; an earlier
        note of it goes. Returns the note."""
        region = self._not_a_note(self._unlocked(self.get(rid)))
        if not reason:
            raise RegionError("reason is required")
        if category and category not in CATEGORIES:
            raise RegionError(f"category must be one of {', '.join(CATEGORIES)}")
        confidence = _confidence(confidence)
        self._checkpoint(f"note #{region.id}")
        self._drop_notes(region)
        self._agents(region)
        region.skipped = True
        region.skip_category = NOTED
        region.translation = None
        region.source_text = (source_text or "").strip() or region.source_text
        region.category = category or region.category or "other"
        region.reasons.append(reason)
        source = region.source_text or region.ocr_local
        data = {k: copy.deepcopy(region.data[k]) for k in STYLE_KEYS if k in region.data}
        data.update({"lines": place.lines, "texts": [source], "text": source, "translation": "",
                     "angle": place.angle, "font_size": place.font_size, "fg_colors": [0, 0, 0],
                     "bg_colors": [255, 255, 255], "direction": place.direction, "alignment": "center",
                     "stroke_width": place.stroke})
        note = Region(id=max(self.regions, default=0) + 1, data=data, source_text=source or None,
                      translation=place.text, category=region.category, origin="note", note_of=region.id,
                      confidence=confidence, reasons=[reason])
        data["center"] = note.center
        self.regions[note.id] = note
        self.order.insert(self.order.index(region.id) + 1, note.id)
        return note

    def merge(self, ids, reason: str) -> Region:
        regions = [self._plain(self._unlocked(self.get(i)), "merge") for i in ids]
        unique = {r.id: r for r in regions}
        if len(unique) < 2:
            raise RegionError("merge_regions needs at least two different ids")
        if not reason:
            raise RegionError("reason is required")
        ordered = [self.regions[i] for i in self.order if i in unique]
        split = paragraph_break(ordered)
        was_skipped = any(r.was_skipped for r in ordered)
        if split is not None:
            raise RegionError(
                f"#{split[0].id} and #{split[1].id} are separate blocks of text (a blank space lies between them, "
                "beside or below), so they stay two regions even in one bubble or narration box: translate each "
                "where it is, and use link_regions if one sentence runs across them. Merge only boxes that cut "
                "one paragraph apart.")
        self._checkpoint("merge " + "+".join(f"#{r.id}" for r in ordered))
        for region in ordered:
            self._agents(region)
        keep = ordered[0]
        lines, texts, local = [], [], []
        for region in ordered:
            lines.extend(region.data.get("lines", []))
            texts.extend(region.data.get("texts") or [region.ocr_local])
            local.append(region.ocr_local)
        keep.data["lines"] = lines
        keep.data["texts"] = [t for t in texts if t]
        keep.data["font_size"] = max((r.font_size for r in ordered), default=keep.font_size)
        drop_boxes(keep.data)
        keep.data["center"] = keep.center
        keep.ocr_local = "\n".join(t for t in local if t)
        keep.source_text = keep.translation = None
        keep.skipped = False
        # text the earlier run skipped is not in the saved mask: unskip_erase finds its strokes
        # (review 2026-11-28 B15)
        keep.was_skipped = was_skipped
        keep.reasons.append(reason)
        for region in ordered[1:]:
            region.merged_into = keep.id
        return keep

    def split(self, rid, box, reason: str) -> Region:
        """Move the lines of ``rid`` whose middle lies inside ``box`` (page pixels) to a new region, for
        one detected box that holds two separate texts (a small aside beside the main text, a subtitle
        printed in a logo above a chapter title). Both parts are then translated or skipped on their own;
        the new region comes right after the old one in reading order."""
        region = self._plain(self._unlocked(self.get(rid)), "split")
        if not reason:
            raise RegionError("reason is required")
        x1, y1, x2, y2 = box
        polys = region.polygons
        inside = [i for i, p in enumerate(polys)
                  if x1 <= p[:, 0].mean() <= x2 and y1 <= p[:, 1].mean() <= y2]
        if not inside or len(inside) == len(polys):
            listed = "; ".join(
                f"line {i + 1} [{int(p[:, 0].min())}, {int(p[:, 1].min())}, {int(p[:, 0].max())}, {int(p[:, 1].max())}]"
                for i, p in enumerate(polys))
            if len(polys) < 2:
                raise RegionError(f"#{region.id} is one detected line at {listed[len('line 1 '):]}, and the box takes "
                                  f"none of its strokes or all of them. To cut a part out of the line (a gloss, a "
                                  f"name), zoom on #{region.id} and give a box around only the strokes of that part; "
                                  f"a stroke goes with the box that holds its middle.")
            raise RegionError(f"the box holds {'none' if not inside else 'all'} of the lines of #{region.id}; "
                              f"whole lines move and both parts keep at least one. #{region.id} has {len(polys)} "
                              f"lines: {listed}. Give a box around the middle of the lines for the new region, or "
                              f"around only the strokes of a part inside a line to cut it out.")
        self._checkpoint(f"split #{region.id}")
        self._agents(region)
        vertical = region.direction.startswith("v")

        def thickness(quads) -> float:
            sizes = [np.ptp(np.asarray(q, dtype=np.float64).reshape(-1, 2)[:, 0 if vertical else 1]) for q in quads]
            return float(np.median(sizes)) if sizes else 0.0

        lines = region.data.get("lines", [])
        moved = [lines[i] for i in inside]
        rest = [line for i, line in enumerate(lines) if i not in set(inside)]
        whole = thickness(lines) or 1.0
        data = copy.deepcopy(region.data)
        for part, quads in ((data, moved), (region.data, rest)):
            part["lines"] = quads
            if region.font_size:  # a small aside gets a smaller size than the text beside it
                part["font_size"] = max(6, int(round(region.font_size * min(1.0, thickness(quads) / whole))))
            drop_boxes(part)
        data["texts"], data["text"] = [], ""
        new_id = max(self.regions) + 1
        new = Region(id=new_id, data=data, origin=region.origin, origin_kind=region.origin_kind,
                     erase=region.erase, reasons=[reason], was_skipped=region.was_skipped)
        data["center"] = new.center
        region.data["center"] = region.center
        region.source_text = region.translation = None
        region.skipped = False
        region.skip_category = ""
        region.reasons.append(reason)
        self.regions[new_id] = new
        self.order.insert(self.order.index(region.id) + 1, new_id)
        return new

    def set_order(self, ids) -> List[int]:
        wanted = [self.get(i).id for i in ids]
        if len(set(wanted)) != len(wanted):
            raise RegionError("set_reading_order: an id appears twice")
        self._checkpoint("set_reading_order")
        rest = [i for i in self.order if i not in wanted]
        self.order = wanted + rest
        return self.order

    def link(self, ids, reason: str, lettering_change: str = "") -> int:
        regions = [self._plain(self.get(i), "link") for i in ids]
        if len({r.id for r in regions}) < 2:
            raise RegionError("link_regions needs at least two different ids")
        self._checkpoint("link " + "+".join(f"#{r.id}" for r in regions))
        group = self._next_link
        self._next_link += 1
        for region in regions:
            region.link_group = group
            region.lettering_change = lettering_change.strip()
            if reason:
                region.reasons.append(reason)
        return group

    def set_line_breaks(self, rid, text: str, reason: str = "") -> Region:
        region = self._not_a_note(self._unlocked(self.get(rid)))
        if not region.translation:
            raise RegionError(f"#{region.id} has no translation yet; call set_text first")
        text = with_breaks(text)
        if "".join(text.replace(BREAK, "").split()) != "".join(region.translation.replace(BREAK, "").split()):
            raise RegionError(f"#{region.id}: the text must be the current translation with line breaks only")
        if region.ruby and region.preserve_column(text):
            raise RegionError("Keep one vertical column. The narrow reading annotation is not another line.")
        self._checkpoint(f"line_breaks #{region.id}")
        self._agents(region)
        region.translation = text
        if reason:
            region.reasons.append(reason)
        return region

    def flag(self, rid, type: str, reason: str) -> dict:
        region_id = self.get(rid).id if rid not in (None, "", 0, "0") else None
        if type not in FLAG_TYPES:
            type = "other"
        entry = {"region": region_id, "type": type, "reason": reason, "agent": "translator"}
        self.flags.append(entry)
        return entry

    def occupied(self, shape, dilate: int = 2, but=None) -> np.ndarray:
        """0/1 array of pixels covered by the active regions (kept or skipped) other than ``but`` (an id
        or several), so snapping a new region does not take their strokes."""
        left_out = set(but) if isinstance(but, (set, list, tuple)) else {but}
        canvas = np.zeros(shape[:2], np.uint8)
        polys = [np.round(p).astype(np.int32).reshape(-1, 1, 2) for r in self.active_regions()
                 if r.id not in left_out for p in r.polygons]
        if polys:
            cv2.fillPoly(canvas, polys, 1)
        if dilate > 0:
            canvas = cv2.dilate(canvas, np.ones((2 * dilate + 1,) * 2, np.uint8))
        return canvas

    def overlap(self, bbox, removed: bool = True) -> float:
        """Largest share of ``bbox`` that one active region's box covers (or a box the user deleted)."""
        x1, y1, x2, y2 = bbox
        area = max(1, (x2 - x1) * (y2 - y1))
        best = 0.0
        boxes = [r.bbox for r in self.active_regions()]
        if removed:
            boxes += [item["bbox"] for item in self.removed]
        for rx1, ry1, rx2, ry2 in boxes:
            inter = max(0, min(x2, rx2) - max(x1, rx1)) * max(0, min(y2, ry2) - max(y1, ry1))
            best = max(best, inter / area)
        return best

    def removed_at(self, bbox) -> Optional[dict]:
        """A box the user deleted that covers most of ``bbox``."""
        x1, y1, x2, y2 = bbox
        area = max(1, (x2 - x1) * (y2 - y1))
        for item in self.removed:
            rx1, ry1, rx2, ry2 = item["bbox"]
            inter = max(0, min(x2, rx2) - max(x1, rx1)) * max(0, min(y2, ry2) - max(y1, ry1))
            if inter / area > 0.5:
                return item
        return None

    def add_region(self, snap: SnapResult, direction: str, origin: str = "agent", reason: str = "",
                   hint: str = "", kind: str = "", after=None) -> Region:
        """New region from snapped strokes (text the detector missed)."""
        direction = (direction or "").lower()[:1]
        if direction not in ("v", "h"):
            raise RegionError("direction must be v (vertical) or h (horizontal)")
        gone = self.removed_at(snap.bbox)
        if gone is not None:
            raise RegionError(f"the user deleted the box here in the editor (it read 「{gone.get('text') or ''}」): "
                              "the text stays as they left it, so do not box it again")
        anchor = self.get(after).id if after not in (None, "", 0, "0") else None
        self._checkpoint(f"add_region ({origin})")
        template = next(iter(self.regions.values())).data if self.regions else {}
        region = self._snapped(snap, direction, origin, reason, template, hint=hint, kind=kind)
        if anchor is None:
            self.order.append(region.id)
        else:
            self.order.insert(self.order.index(anchor) + 1, region.id)
        return region

    def _snapped(self, snap: SnapResult, direction: str, origin: str, reason: str, template: dict,
                 hint: str = "", kind: str = "") -> Region:
        """A new region (not yet in the reading order) from snapped strokes, styled like ``template``."""
        rid = max(self.regions, default=0) + 1
        data = {k: copy.deepcopy(template[k]) for k in STYLE_KEYS if k in template}
        x1, y1, x2, y2 = snap.bbox
        data.update({"lines": snap.lines, "texts": [hint] if hint else [], "text": hint, "translation": "",
                     "angle": snap.angle, "font_size": snap.font_size, "fg_colors": snap.fg, "bg_colors": snap.bg,
                     "direction": direction, "alignment": "center",
                     "center": [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)]})
        region = Region(id=rid, data=data, ocr_local=hint, origin=origin, origin_kind=kind,
                        erase=(snap.erase_origin[0], snap.erase_origin[1], snap.erase))
        if reason:
            region.reasons.append(reason)
        self.regions[rid] = region
        return region

    def lines_in(self, rid, box) -> List[int]:
        """Indices of the lines of ``rid`` whose middle lies inside ``box`` (page pixels)."""
        x1, y1, x2, y2 = box
        return [i for i, p in enumerate(self.get(rid).polygons)
                if x1 <= p[:, 0].mean() <= x2 and y1 <= p[:, 1].mean() <= y2]

    def cut(self, rid, snap: SnapResult, direction: str, reason: str, gray: Optional[np.ndarray] = None) -> Region:
        """Move the strokes ``snap`` found inside one or more lines of ``rid`` to a new region, for two
        texts the detector read as one line (a meaning gloss under invented glyphs, a name written on
        the same line as them). The old lines give up the part the strokes take when the rest of their
        ink lies beside it; otherwise they stay as they are and each stroke goes with the smaller
        region (``keep_mask``). Both parts then need set_text or skip_region; the new region comes
        right after the old one in reading order."""
        region = self._plain(self._unlocked(self.get(rid)), "split")
        if not reason:
            raise RegionError("reason is required")
        direction = (direction or "").lower()[:1]
        if direction not in ("v", "h"):
            raise RegionError("direction must be v (vertical) or h (horizontal)")
        rx1, ry1, rx2, ry2 = region.bbox
        sx1, sy1, sx2, sy2 = snap.bbox
        if (sx2 - sx1) * (sy2 - sy1) >= 0.85 * max(1, (rx2 - rx1) * (ry2 - ry1)):
            raise RegionError(f"the strokes in the box are all of #{region.id}'s text: translate or skip "
                              f"#{region.id} as it is, or give a box around only the part that is a separate text")
        if gray is None:
            gray = self._page_gray()
        lines = self._lines_without(region, snap, gray)
        if not lines:
            raise RegionError(f"the strokes in the box are all of #{region.id}'s text: translate or skip "
                              f"#{region.id} as it is")
        self._checkpoint(f"split #{region.id}")
        self._agents(region)
        new = self._snapped(snap, direction, "cut", reason, region.data)
        self.order.insert(self.order.index(region.id) + 1, new.id)
        region.data["lines"] = lines
        drop_boxes(region.data)
        region.data["center"] = region.center
        region.source_text = region.translation = None
        region.skipped = False
        region.skip_category = ""
        region.reasons.append(reason)
        return new

    def _lines_without(self, region: Region, snap: SnapResult, gray: Optional[np.ndarray]) -> List[list]:
        """The lines of ``region`` with the strokes of ``snap`` taken out: a line all of whose ink the
        strokes take is dropped; a line whose other ink lies beside them (along the line, or across it)
        is trimmed to that ink and may become two lines; any other line stays as it is."""
        sx1, sy1, sx2, sy2 = snap.bbox
        ex, ey = snap.erase_origin
        patch = snap.erase > 0
        vertical = region.direction.startswith("v")
        out = []
        for quad in region.data.get("lines", []):
            pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
            qx1, qy1 = int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min()))
            qx2, qy2 = int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max()))
            if gray is not None:
                qx1, qy1 = max(0, qx1), max(0, qy1)
                qx2, qy2 = min(gray.shape[1], qx2), min(gray.shape[0], qy2)
            if qx2 <= sx1 or qx1 >= sx2 or qy2 <= sy1 or qy1 >= sy2 or qx2 - qx1 < 2 or qy2 - qy1 < 2:
                out.append(quad)  # the strokes are not in this line
                continue
            if gray is None:  # no page image: a line inside the strokes' box goes, the others stay
                if not (sx1 <= qx1 and sy1 <= qy1 and qx2 <= sx2 and qy2 <= sy2):
                    out.append(quad)
                continue
            ink = gray[qy1:qy2, qx1:qx2] < 140
            taken = np.zeros_like(ink)
            px1, py1 = max(qx1, ex), max(qy1, ey)
            px2, py2 = min(qx2, ex + patch.shape[1]), min(qy2, ey + patch.shape[0])
            if px2 > px1 and py2 > py1:
                taken[py1 - qy1:py2 - qy1, px1 - qx1:px2 - qx1] = patch[py1 - ey:py2 - ey, px1 - ex:px2 - ex]
            rest = ink & ~taken
            total = int(rest.sum())
            if not ink.any():
                out.append(quad)  # light text on a dark ground: no ink to go by
                continue
            if total < max(4, 0.02 * int(ink.sum())):
                continue  # the whole line moves
            h, w = rest.shape
            bx1, by1 = min(w, max(0, sx1 - qx1)), min(h, max(0, sy1 - qy1))
            bx2, by2 = min(w, max(0, sx2 - qx1)), min(h, max(0, sy2 - qy1))
            sides_x = [(0, 0, bx1, h), (bx2, 0, w, h)]
            sides_y = [(0, 0, w, by1), (0, by2, w, h)]
            best = None
            for rects, along_x in ((sides_y, False), (sides_x, True)) if vertical else \
                    ((sides_x, True), (sides_y, False)):
                parts, held = [], 0
                for a1, b1, a2, b2 in rects:
                    if a2 - a1 < 2 or b2 - b1 < 2:
                        continue
                    sub = rest[b1:b2, a1:a2]
                    n = int(sub.sum())
                    if n < max(4, 0.03 * total):
                        continue
                    if along_x:  # trimmed to its ink across the cut, full height
                        xs = np.flatnonzero(sub.any(axis=0))
                        parts.append((a1 + int(xs[0]), 0, a1 + int(xs[-1]) + 1, h))
                    else:
                        ys = np.flatnonzero(sub.any(axis=1))
                        parts.append((0, b1 + int(ys[0]), w, b1 + int(ys[-1]) + 1))
                    held += n
                if parts and (best is None or held > best[0]):
                    best = (held, parts)
            if best is None or best[0] < 0.85 * total:
                out.append(quad)  # the strokes sit inside the line: each stroke goes by its owner
                continue
            for a1, b1, a2, b2 in best[1]:
                x1, y1, x2, y2 = float(qx1 + a1), float(qy1 + b1), float(qx1 + a2), float(qy1 + b2)
                out.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        return out

    def fit(self, rid, snap: SnapResult, reason: str, direction: str = "") -> Region:
        """Put a region's lines and font size on the strokes ``snap`` found: for a detected box that
        took in some of the art (so the font size was read too large) or read two lines as one."""
        region = self._plain(self._unlocked(self.get(rid)), "fit")
        if not reason:
            raise RegionError("reason is required")
        self._checkpoint(f"fit #{region.id}")
        self._agents(region)
        if direction[:1] in ("v", "h"):
            region.data["direction"] = direction[:1]
        region.data["lines"] = snap.lines
        region.data["font_size"] = snap.font_size
        region.data["angle"] = snap.angle
        drop_boxes(region.data)
        region.data["center"] = region.center
        region.erase = (snap.erase_origin[0], snap.erase_origin[1], snap.erase)
        region.reasons.append(reason)
        return region

    # --- output -------------------------------------------------------------
    def to_json_regions(self) -> List[dict]:
        """Regions for the JSON. Unfinished regions stay with an empty translation
        so they show up in the editor instead of silently disappearing."""
        from .fonts import as_rendered, replacements_done

        from .lettering import column_sizes

        sizes = column_sizes(self.active_regions())
        done = replacements_done(self.page_data)  # the render takes ``translation`` as it is
        out = []
        for region in self.active_regions():
            if region.skipped:
                continue
            if region.unchanged:  # a page checked again: the region as it was, with the editor's fields
                data = copy.deepcopy(region.loaded)
                if region.drop_rich:
                    data.pop("translation_rich", None)
                if region.font and region.font != data.get("font_family"):
                    data["font_family"] = region.font
                elif not region.font and region.font_reset:
                    data.pop("font_family", None)
                shown = data.get("translation")
                if done and not region.user_edited and not data.get("translation_rich") and isinstance(shown, str) \
                        and shown and shown == data.get("translation_raw"):
                    # the agent's text an earlier check wrote without the replacements: drawn as it was
                    data["translation"] = as_rendered(shown, data)
                out.append(page_lines_to_saved(data))
                continue
            data = copy.deepcopy(region.data)
            data.pop("agent_column_size", None)
            data.pop("agent_dialogue", None)
            if (region.category == "dialogue" and not region.locked and not region.user_edited
                    and not region.user_font and not region.lettering_change and region.note_of is None
                    and not data.get("has_custom_white_frame") and region.direction.startswith("v")
                    and not data.get("angle") and data.get("alignment") in (None, "", "auto", "center", "left")):
                data["agent_dialogue"] = True
            if region.id in sizes:
                data["agent_column_size"] = data["font_size"] = sizes[region.id]
            source = region.source_text if region.source_text else region.ocr_local
            data["text"] = source
            data["texts"] = [source]
            data["translation_raw"] = region.translation or ""
            data["translation"] = as_rendered(data["translation_raw"], data) if done else data["translation_raw"]
            data.pop("translation_rich", None)
            if region.loaded_state is not None:  # new text: the box the last render measured is gone
                data.pop("render_box_rect_local", None)
            data["center"] = region.center
            if region.font:
                data["font_family"] = region.font
            elif region.font_reset:  # back to no style: the user's font, not the old style's
                data.pop("font_family", None)
            side = "" if region.user_edited or region.note_of is not None else layout_alignment(region)
            if side and data.get("alignment") in (None, "", "auto", "center"):
                data["alignment"] = side  # set as the source lines were
            # the JSON keeps a turned text upright about its center (the editor draws it so, the
            # render turns it back): written as it lies on the page, the editor turned it twice
            out.append(page_lines_to_saved(data))
        return out

    def _left(self, region: Region) -> bool:
        """Its text is taken out of the mask now. On a page checked again, text the earlier run
        skipped is out of the saved mask already, and the mask stays as the user left it there. On
        an incomplete page the regions the agent did not translate are left too."""
        if region.skipped:
            return not (self.revise and region.was_skipped)
        return self.status == "incomplete" and not region.translation and not region.unchanged

    def _erased(self, region: Region) -> bool:
        """Its text is erased: a note has none of its own under it."""
        return not region.skipped and not self._left(region) and region.note_of is None

    def kept_drawn(self) -> List[Region]:
        """Skipped regions whose text stays drawn on purpose (``KEEP_DRAWN``)."""
        return [r for r in self.active_regions()
                if r.skipped and r.skip_category in KEEP_DRAWN and self._left(r)]

    def keep_mask(self, shape=None, pad: int = KEEP_PAD, gray: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Pixels no erasing may touch (bool array of ``shape``, page size by default): the lines of
        the text kept as drawn (``kept_drawn``) with ``pad`` px around them, less the strokes that
        belong to a region that is erased.

        A stroke (a dark connected component of the page, ``gray`` or the page image) belongs to
        the smallest region whose lines hold its middle. So a meaning gloss split out of a line of
        invented glyphs is erased while the glyphs around it stay, a subtitle kept inside a
        translated logo stays while the logo around it is erased, and where two boxes overlap each
        keeps its own strokes. Without the page image the regions decide by their lines alone
        (smaller wins). None when the page keeps no text."""
        kept = self.kept_drawn()
        if not kept:
            return None
        page_w = int(self.page_data.get("original_width") or 0)
        page_h = int(self.page_data.get("original_height") or 0)
        if shape is None:
            if not (page_w and page_h):
                return None
            shape = (page_h, page_w)
        height, width = int(shape[0]), int(shape[1])
        if not (page_w and page_h):
            page_w, page_h = width, height

        def fill(regions: List[Region], grow: int = 0) -> np.ndarray:
            canvas = np.zeros((page_h, page_w), np.uint8)
            polys = [np.round(p).astype(np.int32).reshape(-1, 1, 2) for r in regions for p in r.polygons]
            if polys:
                cv2.fillPoly(canvas, polys, 1)
            if grow:
                canvas = cv2.dilate(canvas, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
            return canvas

        def area(region: Region) -> int:
            x1, y1, x2, y2 = region.bbox
            return max(1, (x2 - x1) * (y2 - y1))

        erased = [r for r in self.active_regions() if self._erased(r)]
        zone = fill(kept, pad) > 0
        if gray is None:
            gray = self._page_gray()
        if gray is not None and gray.shape[:2] != (page_h, page_w):
            gray = cv2.resize(gray, (page_w, page_h), interpolation=cv2.INTER_AREA)
        claim = np.zeros((page_h, page_w), bool)
        ys, xs = np.nonzero(zone)
        if gray is not None and len(ys):
            # strokes inside the kept zone that belong to an erased region
            x1, y1 = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2)
            x2, y2 = min(page_w, int(xs.max()) + 3), min(page_h, int(ys.max()) + 3)
            dark = (gray[y1:y2, x1:x2] < 140).astype(np.uint8)
            count, labels, _stats, centroids = cv2.connectedComponentsWithStats(dark, connectivity=8)
            if count > 1:
                cx = np.clip(np.round(centroids[:, 0]).astype(int), 0, x2 - x1 - 1)
                cy = np.clip(np.round(centroids[:, 1]).astype(int), 0, y2 - y1 - 1)
                smallest_kept = np.full(count, np.inf)
                smallest_erased = np.full(count, np.inf)
                grow = np.ones((5, 5), np.uint8)
                for regions, smallest in ((kept, smallest_kept), (erased, smallest_erased)):
                    for region in regions:
                        rx1, ry1, rx2, ry2 = region.bbox
                        if rx2 < x1 or rx1 > x2 or ry2 < y1 or ry1 > y2:
                            continue
                        local = np.zeros((y2 - y1, x2 - x1), np.uint8)
                        polys = [np.round(p - (x1, y1)).astype(np.int32).reshape(-1, 1, 2) for p in region.polygons]
                        cv2.fillPoly(local, polys, 1)
                        held = cv2.dilate(local, grow)[cy, cx] > 0
                        smallest[held] = np.minimum(smallest[held], area(region))
                theirs = np.flatnonzero(smallest_erased < smallest_kept)
                theirs = theirs[theirs > 0]
                if len(theirs):
                    sub = np.isin(labels, theirs).astype(np.uint8)
                    claim[y1:y2, x1:x2] = cv2.dilate(sub, np.ones((5, 5), np.uint8)) > 0
        else:
            for region in kept:  # no page image: a smaller erased region keeps its lines erasable
                inner = [r for r in erased if area(r) < area(region)]
                if inner:
                    claim |= (fill(inner, 2) > 0) & (fill([region], pad) > 0)
        out = zone & ~claim
        if out.shape != (height, width):
            out = cv2.resize(out.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        return out

    def _page_gray(self) -> Optional[np.ndarray]:
        try:
            from PIL import Image
            with Image.open(self.image_path) as image:
                return np.asarray(image.convert("L"))
        except Exception:
            return None

    def output_mask(self, keep_margin: int = 15, reach: int = 60) -> Optional[str]:
        """Saved mask (base64 PNG) with added regions' strokes put in and
        skipped regions' text taken out. Returns None when nothing changes.

        Mask components that only touch skipped text are cleared. Components
        shared with kept text are cleared only near the skipped text and away
        from the kept text. Text kept as drawn (``keep_mask``) is then cleared
        wherever it is, also inside an erased region. On an incomplete page the
        regions the agent did not translate are left the same way, so the
        typeset page keeps their original text (they stay in the JSON with an
        empty translation).
        """
        left, kept = self._left, self._erased
        skipped = [r for r in self.active_regions() if left(r)]
        # An added region merged into another one keeps its strokes in the
        # mask as long as the region it went into is kept.
        added = [r for r in self.regions.values() if r.erase is not None and kept(self._final(r))]
        encoded = self.page_data.get("mask_raw")
        if not (skipped or added) or not isinstance(encoded, str):
            return None
        mask = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_UNCHANGED)
        if mask is None:
            return None
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        shape = mask.shape[:2]
        out = mask.copy()
        page_w = int(self.page_data.get("original_width") or shape[1])
        page_h = int(self.page_data.get("original_height") or shape[0])
        if added:
            canvas = np.zeros((page_h, page_w), np.uint8)
            for region in added:
                x, y, patch = region.erase
                h, w = min(patch.shape[0], page_h - y), min(patch.shape[1], page_w - x)
                if h > 0 and w > 0:
                    canvas[y:y + h, x:x + w] |= patch[:h, :w].astype(np.uint8)
            if canvas.shape != shape:
                canvas = cv2.resize(canvas, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            out[canvas > 0] = 255

        if skipped:
            # the lines are page pixels; a mask of another size (saved at the detector's size) gets them
            # scaled, like the added strokes above, and the distances with them (review 2026-11-28 B10)
            scale = shape[1] / page_w if page_w else 1.0

            def fill(regions: List[Region]) -> np.ndarray:
                canvas = np.zeros((page_h, page_w), np.uint8)
                polys = [np.round(p).astype(np.int32).reshape(-1, 1, 2) for r in regions for p in r.polygons]
                if polys:
                    cv2.fillPoly(canvas, polys, 1)
                if canvas.shape != shape:
                    canvas = cv2.resize(canvas, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
                return canvas

            def px(value: int) -> int:
                return max(1, int(round(value * scale)))

            keep_zone = cv2.dilate(fill([r for r in self.active_regions() if kept(r)]),
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px(keep_margin) + 1,) * 2))
            skip_seed = fill(skipped)
            skip_touch = cv2.dilate(skip_seed, np.ones((2 * px(3) + 1,) * 2, np.uint8))
            skip_near = cv2.dilate(skip_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px(reach) + 1,) * 2))
            _count, labels = cv2.connectedComponents((out > 0).astype(np.uint8), connectivity=8)
            touching_skip = set(np.unique(labels[(skip_touch > 0) & (labels > 0)]).tolist())
            touching_keep = set(np.unique(labels[(keep_zone > 0) & (labels > 0)]).tolist())
            alone = list(touching_skip - touching_keep)
            shared = list(touching_skip & touching_keep)
            if alone:
                out[np.isin(labels, alone)] = 0
            if shared:
                out[np.isin(labels, shared) & (skip_near > 0) & (keep_zone == 0)] = 0
            keep = self.keep_mask(shape)
            if keep is not None:
                out[keep] = 0
        if np.array_equal(out, mask):
            return None
        ok, png = cv2.imencode(".png", out)
        return base64.b64encode(png.tobytes()).decode("ascii") if ok else None

    def json_data(self) -> dict:
        """The page's JSON as ``save`` writes it."""
        data = dict(self.page_data)
        data["regions"] = self.to_json_regions()
        new_mask = self.output_mask()
        if new_mask is not None:
            data["mask_raw"] = new_mask
        return {self.key: data}

    def save(self) -> None:
        write_json_atomic(self.json_path, self.json_data())

    def sidecar(self) -> dict:
        return {
            "page": os.path.basename(self.image_path),
            "status": self.status,
            "confidence": self.confidence,
            "agent_confidence": self.agent_confidence,
            "check_score": self.check_score,
            "note": self.note,
            "page_note": self.page_note,
            "order": self.order,
            "regions": [
                {
                    "id": r.id,
                    # frame: the user's white frame as the JSON has it now, so the next check can
                    # tell a frame the user moves later from one that was there already
                    "match": {"center": r.center, "bbox": r.bbox,
                              "frame": None if r.skipped else custom_frame(r.loaded if r.unchanged else r.data)},
                    "origin": r.origin,
                    "category": r.category,
                    "ocr_local": r.ocr_local,
                    "ocr_agent": r.source_text,
                    "ruby": r.ruby,
                    "translation": r.translation,
                    "confidence": r.confidence,
                    "skipped": r.skipped,
                    "skip_category": r.skip_category,
                    "merged_into": r.merged_into,
                    "link_group": r.link_group, "lettering_change": r.lettering_change,
                    "reasons": r.reasons,
                    "font": r.font,
                    "style": r.style,
                    "checks": [c["code"] for c in self.checks if c.get("region") == r.id],
                    # a skipped region is not in the JSON: the editor can put it back as it was
                    **({"json": r.data} if r.skipped else {}),
                    # the user's changes, for the next check of the page and the later stages
                    **({"note_of": r.note_of} if r.note_of is not None else {}),
                    **({"user_edited": True} if r.user_edited else {}),
                    **({"user_font": True} if r.user_font else {}),
                    **({"locked": True} if r.locked else {}),
                }
                for r in (self.regions[i] for i in self.order)
            ],
            "review_flags": self.flags,
            "checks": self.checks,
            **({"removed": self.removed} if self.removed else {}),
            **self.sidecar_extra,
        }
