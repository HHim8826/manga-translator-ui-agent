"""Decisions which must agree across text, erasure, notes and typesetting."""
from __future__ import annotations

import re
import unicodedata

import numpy as np


# A standalone sales/serialization notice is not a caption. Deliberately not a search:
# mixed editorial copy must first be split, and quoted story references must survive.
_NOTICE = re.compile(
    r"(?:(?:単行本|コミックス?|電子版|電子書籍)?(?:最新刊?|新刊)(?:第?[0-9一二三四五六七八九十]+巻)?"
    r"|(?:単行本|コミックス?|電子版|電子書籍)?第?[0-9一二三四五六七八九十]+巻)?"
    r"(?:(?:好評|大好評|絶賛|本日)?(?:発売中|発売|配信中|販売中|予約受付中))"
    r"|(?:単行本|コミックス?)?最新(?:刊|第?[0-9一二三四五六七八九十]+巻)"
    r"|(?:次話|次号|次回)(?:に|へ)?(?:続く|つづく)")


def notice(text: str, category: str) -> bool:
    if category not in ("other", "note", "sign", "credit"):
        return False
    label = unicodedata.normalize("NFKC", text or "")
    label = re.sub(r"[\s!■◆★☆●・。~〜]+", "", label)
    return bool(_NOTICE.fullmatch(label))


def crosses_rule(gray, source, target):
    """Reject a note separated from its source by a long straight panel rule.

    Look for a dark run on a light gutter, not local screentone or small strokes.
    Test horizontal and vertical strips from the source centre to the whole note.
    """
    x1, y1, x2, y2 = source
    a, b, c, d = target
    for plane, lo, hi, left, right, mid, end in (
        (gray, y1, y2, b, d, (x1 + x2) / 2, (a + c) / 2),
        (gray.T, x1, x2, a, c, (y1 + y2) / 2, (b + d) / 2),
    ):
        height, width = plane.shape
        start = max(6, int(min(lo, left)))
        stop = min(height - 6, int(max(hi, right)))
        pad = max(70, int(width * .13))
        x, y = max(0, int(min(mid, end)) - pad), min(width, int(max(mid, end)) + pad)
        if y - x < 120 or stop <= start:
            continue
        strip = plane[start:stop, x:y]
        for offset in np.flatnonzero((strip < 85).mean(axis=1) > .86):
            pos = start + offset
            if lo < pos < hi:  # the original text itself
                continue
            if any((plane[row, x:y] > 228).mean() > .88 for row in (pos - 5, pos + 5)):
                return True
    return False


def sentences(regions):
    groups = {}
    for r in regions:
        if r.link_group is not None and r.translation and not r.skipped and r.note_of is None:
            groups.setdefault(r.link_group, []).append(r)
    for group in groups.values():
        if len(group) > 1 and not any(r.locked or r.user_edited or r.user_font or r.lettering_change
                                      for r in group):
            yield group


def _family(r):
    if r.font_reset:
        return ""
    return r.font or r.data.get("font_family") or ""


def mixed_faces(regions):
    """Same utterance, different fonts: ask about intent before accepting the page."""
    for group in sentences(regions):
        if len({_family(r) for r in group}) > 1:
            yield group


def column_sizes(regions):
    """Share a conservative type size only across adjacent parallel single lines.

    A link can span panels. Require a common baseline, small gaps and similar lengths
    and exclude user settings, changes of speaker treatment, asides and rotations.
    """
    result = {}
    for group in sentences(regions):
        if len({(r.category, _family(r)) for r in group}) != 1:
            continue
        if any(r.category not in ("dialogue", "narration") or r.line_count != 1 or
               "[BR]" in r.translation or "\n" in r.translation or r.data.get("translation_rich") or
               r.data.get("has_custom_white_frame") or abs(float(r.data.get("angle") or 0)) > 3
               for r in group):
            continue
        boxes = [r.bbox for r in group]
        vertical = all(y2 - y1 > 2 * (x2 - x1) for x1, y1, x2, y2 in boxes)
        if any(r.direction.startswith("h" if vertical else "v") for r in group):
            continue
        if not vertical:
            if not all(x2 - x1 > 2 * (y2 - y1) for x1, y1, x2, y2 in boxes):
                continue
            boxes = [(y1, x1, y2, x2) for x1, y1, x2, y2 in boxes]
        span = [d - b for a, b, c, d in boxes]
        widths = [c - a for a, b, c, d in boxes]
        typical = float(np.median(widths))
        overlap = min(b[3] for b in boxes) - max(b[1] for b in boxes)
        ordered = sorted(boxes)
        if typical < 10 or overlap < .78 * max(span) or max(widths) > 1.85 * min(widths):
            continue
        if any(not -.15 * typical <= b[0] - a[2] <= 1.6 * typical for a, b in zip(ordered, ordered[1:])):
            continue
        size = int(min(min(widths), *(length / (1.1 * max(1, len(r.translation)))
                                      for length, r in zip(span, group))))
        if size >= max(10, .72 * typical):
            result.update((r.id, size) for r in group)
    return result


def lost_marks(source, old, new):
    """A source pause/question already translated once may be erased with the text."""
    for marks in (r"…|︙|\.{3}|⋯", r"[?？⁉⁈]"):
        if re.search(marks, source or "") and re.search(marks, old or "") and not re.search(marks, new or ""):
            return True
    return False
