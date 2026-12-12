"""What happened in each of the work's earlier chapters, a few sentences each (2026-11-28).

The story summary is one text the agent rewrites as it goes, about 500 characters: by chapter 47 of a
real work it told only of chapters 41-47, and a page that starts afresh knew nothing of the first 40
(a dragon met on a volcano, the ruins, a running joke about shopping). Each earlier chapter now has a
synopsis of its own, written from its translations with one text request (again when its translations
changed) and kept in the work's memory folder (``synopses.json``). The translator's system prompt and
the proofreader get them, the nearest chapters first, within ``SYNOPSES_CHARS``.

A synopsis is written when a later chapter starts, not at the end of its own run: the chapter's last
words (proofreading, the user's edits in the editor) are in it, and a chapter that is never followed
costs nothing.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import arguments
from .store import _read_json, write_json_atomic
from .work_memory import _where, chapter_order, chapter_translations, earlier_chapters

logger = logging.getLogger("manga_translator.agent")

SYNOPSES = "synopses.json"
"""In the work's memory folder: normcased chapter folder -> {name, synopsis, fingerprint, lang, written}."""
SYNOPSIS_CHARS = 250
"""About how long one chapter's synopsis is asked to be (characters of the target language)."""
SYNOPSES_CHARS = 6000
"""The synopses in a prompt, the nearest chapters first: about 24 chapters at 250 characters."""
CHAPTER_TEXT_CHARS = 24000
"""The chapter's text sent for its synopsis; a chapter of 16 pages is about 9,000 characters."""
PARALLEL = 4
"""Synopsis requests at a time (20 earlier chapters the first time)."""

SYNOPSIS_TOOL = {"type": "function", "function": {
    "name": "save_synopsis", "description": "Save the chapter's synopsis.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["synopsis"],
                   "properties": {"synopsis": {"type": "string"}}}}}

SYNOPSIS_PROMPT = """You write the synopsis of one chapter of a manga for the agent that translates its later chapters into {target}. You get the chapter's text page by page: each line's source and its translation, and on some pages a note on what happens there.

Write it in {target}, at most about {chars} characters: what happens in this chapter, who does what to whom and where, and how it ends; and what a later chapter may point back to: a running joke, a nickname, what something or someone was called, a promise, a place. Write the names as the translations do, and give a word that a later line may call back in its source form too, in brackets after its translation. No remarks on the translation itself. Answer only by calling save_synopsis."""


def _fingerprint(entries: Sequence[Dict[str, Any]]) -> str:
    digest = hashlib.sha1()
    for e in entries:
        digest.update(f"{e.get('page')}\t{e.get('source')}\t{e.get('translation')}\n".encode("utf-8"))
    return digest.hexdigest()[:16]


def page_notes(chapter_work_dir: str) -> Dict[str, str]:
    """The ``page_note`` of each page the agent finished (read only, like the translations)."""
    folder = os.path.join(chapter_work_dir, "agent", "pages")
    notes: Dict[str, str] = {}
    try:
        names = sorted(n for n in os.listdir(folder) if n.endswith(".agent.json"))
    except OSError:
        return notes
    for name in names:
        try:
            with open(os.path.join(folder, name), "r", encoding="utf-8") as fh:
                side = json.load(fh)
        except (OSError, ValueError):
            continue
        note = side.get("page_note") if isinstance(side, dict) else None
        if isinstance(note, str) and note.strip():
            notes[name[: -len(".agent.json")]] = note.strip()
    return notes


def chapter_text(entries: Sequence[Dict[str, Any]], notes: Optional[Dict[str, str]] = None) -> str:
    """The chapter page by page for its synopsis, within ``CHAPTER_TEXT_CHARS``: a long chapter keeps every
    page and its note, and fewer lines of each page; cut at the end, it lost how it ends, which the
    synopsis is to tell (review 2026-11-30 B4)."""
    notes = notes or {}
    by_page: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        by_page.setdefault(str(e.get("page")), []).append(e)
    # a page without text has only its note (review 2026-11-30 B2)
    pages = sorted(set(by_page) | set(notes), key=chapter_order)

    def text(per_page: Optional[int]) -> str:
        lines: List[str] = []
        for page in pages:
            lines.append(f"Page {page}" + (f" (what happens: {notes[page]})" if notes.get(page) else "") + ":")
            said = by_page.get(page, [])
            kept = said if per_page is None else said[:per_page]
            lines += [f"- {e.get('source') or ''} → {e.get('translation') or ''}" for e in kept]
            if len(kept) < len(said):
                lines.append(f"- ({len(said) - len(kept)} more line(s) left out)")
        return "\n".join(lines)

    whole = text(None)
    if len(whole) <= CHAPTER_TEXT_CHARS:
        return whole
    for per_page in range(max(len(v) for v in by_page.values()) - 1, -1, -1):
        cut = text(per_page)
        if len(cut) <= CHAPTER_TEXT_CHARS:
            return cut
    half = CHAPTER_TEXT_CHARS // 2  # the notes alone are too long: its start and its end
    return (cut[:half].rsplit("\n", 1)[0] + "\n(the middle of the chapter is left out)\n"
            + cut[-half:].split("\n", 1)[-1])


class Synopses:
    """``synopses.json`` in the work's memory folder."""

    def __init__(self, work_dir: str):
        self.path = os.path.join(work_dir, SYNOPSES)

    def load(self) -> Dict[str, dict]:
        data = _read_json(self.path, {})
        return data if isinstance(data, dict) else {}

    @staticmethod
    def find(known: Dict[str, dict], name: str, folder: str) -> Optional[dict]:
        """The entry of the chapter in ``folder``; one with its name when the folder moved."""
        entry = known.get(_where(folder))
        if isinstance(entry, dict):
            return entry
        named = [e for e in known.values() if isinstance(e, dict) and e.get("name") == name]
        return named[0] if len(named) == 1 else None

    def put(self, name: str, folder: str, synopsis: str, fingerprint: str, lang: str = "") -> None:
        """Under a lock (``synopses.json.lock``): two chapters of the work at once (two windows, the
        window and the CLI) wrote over each other's (review 2026-11-30 B4)."""
        from .work_glossary import locked

        with locked(self.path, lock_file=self.path + ".lock"):
            known = self.load()
            old = known.get(_where(folder))
            if isinstance(old, dict) and old.get("manual") and old.get("fingerprint") == fingerprint:
                return
            known[_where(folder)] = {"name": name, "synopsis": synopsis, "fingerprint": fingerprint,
                                     "lang": lang, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
            write_json_atomic(self.path, known)

    def correct(self, key: str, original: dict, text: Optional[str]) -> None:
        """Edit one reviewed entry or request its regeneration on the next run."""
        self.correct_many({key: (original, text)})

    def correct_many(self, changes) -> None:
        """Validate the whole selection under one lock and replace the file once."""
        from .work_glossary import locked
        if not changes:
            return
        with locked(self.path, lock_file=self.path + ".lock"):
            current = self.load()
            for key, (original, text) in changes.items():
                if not isinstance(original, dict) or not original.get("name"):
                    raise ValueError("Invalid synopsis")
                if current.get(key) != original:
                    raise ValueError(f"{original['name']}: the synopsis changed. Reopen it before editing.")
                if text is not None and not text.strip():
                    raise ValueError(f"{original['name']}: the synopsis cannot be empty")
                previous = {k: v for k, v in original.items() if k != "previous"}
                item = {**original, "previous": previous}
                if text is None:
                    item["fingerprint"] = ""
                else:
                    item.update(synopsis=text.strip(), manual=True)
                current[key] = item
            write_json_atomic(self.path, current)

    @staticmethod
    def current(entry: Optional[dict], fingerprint: str, lang: str) -> bool:
        """Whether ``entry`` is the synopsis of the chapter as it is now, in ``lang``: written in another
        target language, it stayed (review 2026-11-30 B4); one from before the language was kept is
        taken as in it."""
        return bool(entry and entry.get("synopsis") and entry.get("fingerprint") == fingerprint
                    and (entry.get("lang") or lang) == lang)


async def write_synopsis(client, settings, target_lang: str, name: str, text: str) -> Tuple[str, Any]:
    """One chapter's synopsis from its text: (synopsis or '', the reply for its token counts)."""
    from .runner import language_name

    target = language_name(target_lang)
    messages = [{"role": "system", "content": SYNOPSIS_PROMPT.format(target=target, chars=SYNOPSIS_CHARS)},
                {"role": "user", "content": f"Chapter {name}:\n\n{text}"}]
    reply = await client.complete(messages, [SYNOPSIS_TOOL], "required",
                                  effort=getattr(settings, "review_reasoning_effort", ""), cache_key="synopsis")
    for call in reply.tool_calls:
        if call.name == SYNOPSIS_TOOL["function"]["name"]:
            try:
                args = arguments.parse(call.arguments)
                arguments.validate(args, SYNOPSIS_TOOL["function"]["parameters"])
            except ValueError:
                continue
            synopsis = args["synopsis"].strip()
            if synopsis:
                return synopsis, reply
    return "", reply


def _line(name: str, synopsis: str) -> str:
    return f"- {name}: {synopsis}"


def shown_count(known: Dict[str, dict], chapters: Sequence[Tuple[str, str]]) -> int:
    """How many of ``chapters`` (nearest first) the prompt has room for, a chapter without a synopsis
    yet counted at ``SYNOPSIS_CHARS``: only theirs are written. The older ones are only named in the
    prompt; a 100-chapter work wrote 99 synopses to show 23 (review 2026-11-30 P1)."""
    used = 0
    for index, (name, folder) in enumerate(chapters):
        entry = Synopses.find(known, name, folder)
        synopsis = str(entry.get("synopsis") or "") if entry else ""
        size = len(_line(name, synopsis)) if synopsis else len(_line(name, "")) + SYNOPSIS_CHARS
        if index and used + size > SYNOPSES_CHARS:
            return index
        used += size + 1
    return len(chapters)


def prompt_text(known: Dict[str, dict], chapters: Sequence[Tuple[str, str]]) -> str:
    """The synopses of ``chapters`` (nearest first) for a prompt: the nearest within ``SYNOPSES_CHARS``,
    printed oldest first; the older ones, and the ones without a synopsis, are named."""
    shown: List[str] = []
    left: List[str] = []
    used = 0
    full = False
    for name, folder in chapters:
        entry = Synopses.find(known, name, folder)
        synopsis = str(entry.get("synopsis") or "") if entry else ""
        if not synopsis:
            left.append(name)
            continue
        line = _line(name, synopsis)
        if full or (shown and used + len(line) > SYNOPSES_CHARS):
            full = True
            left.append(name)
            continue
        shown.append(line)
        used += len(line) + 1
    if not shown:
        return ""
    text = ("What happened in the work's earlier chapters, oldest first. A line that points back to something "
            "earlier may mean one of these; search_past_translations shows how it was translated there:\n"
            + "\n".join(reversed(shown)))
    if left:
        text += "\nEarlier chapters not summarized here: " + ", ".join(sorted(left, key=chapter_order)) + "."
    return text


async def update(client, settings, target_lang: str, work_dir: str, chapter_work_dir: str, prompt_name: str,
                 log: Callable[[str], None] = lambda _m: None,
                 should_stop: Callable[[], bool] = lambda: False,
                 prompt_path: str = "",
                 on_progress: Callable[[int, int], None] = lambda _done, _total: None) -> Tuple[str, Dict[str, Any]]:
    """Write the synopses the work's earlier chapters lack (or whose translations changed since), then
    return (the text for the prompts, '' without earlier chapters; for the chapter's run_start: the
    earlier chapters found, oldest first, and what was written, if anything). A failed request is logged
    and that chapter goes without a synopsis this time; a stop leaves the rest unwritten.
    ``on_progress(done, total)`` while they are written: it can take minutes the first time, and the
    AI Agent page showed nothing meanwhile (review 2026-11-30 X1)."""
    if not work_dir:
        return "", {}
    chapters = earlier_chapters(work_dir, chapter_work_dir, prompt_name, prompt_path)
    if not chapters:
        log("[Agent] Earlier chapters of the work: none found (next to this chapter, or next to the work's "
            "chapters, with folders named like this one)")
        return "", {"chapters": []}
    log(f"[Agent] Earlier chapters of the work: {len(chapters)} ({chapters[-1][0]} to {chapters[0][0]})")
    store = Synopses(work_dir)
    known = store.load()
    work_name = os.path.basename(chapter_work_dir)
    info: Dict[str, Any] = {"chapters": [name for name, _ in reversed(chapters)]}

    expected = {}

    def outdated() -> list:  # reads every earlier chapter's pages: off the event loop (audit 2026-12-02)
        found = []
        for name, folder in chapters[:shown_count(known, chapters)]:
            entries = chapter_translations(os.path.join(folder, work_name), name)
            notes = page_notes(os.path.join(folder, work_name))
            if not entries and not notes:
                continue
            text = chapter_text(entries, notes)
            fingerprint = hashlib.sha256(f"synopsis-v2\0{target_lang}\0{name}\0{text}".encode()).hexdigest()
            expected[_where(folder)] = fingerprint
            if store.current(store.find(known, name, folder), fingerprint, target_lang):
                continue
            found.append((name, folder, fingerprint, text))
        return found

    todo = await asyncio.to_thread(outdated)
    if todo:
        todo.sort(key=lambda item: chapter_order(item[0]))
        log(f"[Agent] Chapter synopses: writing {len(todo)} for the earlier chapters "
            f"({', '.join(name for name, *_ in todo)})")
        gate = asyncio.Semaphore(PARALLEL)
        totals = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "requests": 0}
        written: List[str] = []
        failed: List[str] = []
        done = [0]

        def report() -> None:
            try:
                on_progress(done[0], len(todo))
            except Exception:
                logger.debug("agent: synopsis progress not shown", exc_info=True)

        async def one(name: str, folder: str, fingerprint: str, text: str) -> None:
            try:
                await write(name, folder, fingerprint, text)
            finally:
                done[0] += 1
                report()

        async def write(name: str, folder: str, fingerprint: str, text: str) -> None:
            async with gate:
                if should_stop():
                    failed.append(f"{name} (stopped)")
                    return
                try:
                    synopsis, reply = await write_synopsis(client, settings, target_lang, name, text)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("agent: the synopsis of %s was not written", name, exc_info=True)
                    failed.append(f"{name} ({type(exc).__name__}: {str(exc)[:120]})")
                    return
            for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                totals[key] += int(getattr(reply, key, 0) or 0)
            totals["requests"] += 1
            if synopsis:
                try:
                    store.put(name, folder, synopsis, fingerprint, target_lang)
                except Exception as exc:  # written again at the next chapter's start
                    logger.warning("agent: the synopsis of %s was not saved", name, exc_info=True)
                    failed.append(f"{name} (not saved: {type(exc).__name__}: {str(exc)[:120]})")
                    return
                written.append(name)
            else:
                failed.append(f"{name} (no synopsis in the reply)")

        report()
        await asyncio.gather(*(one(*item) for item in todo))
        written.sort(key=chapter_order)
        log(f"[Agent] Chapter synopses: {len(written)} written, {totals['prompt_tokens']} prompt tokens "
            f"({totals['cached_tokens']} cached), {totals['completion_tokens']} completion"
            + (f"; not written: {', '.join(failed)}" if failed else ""))
        info.update(written=written, failed=failed, usage=totals)
        known = store.load()
    valid = {key: entry for key, entry in known.items() if key in expected
             and store.current(entry, expected[key], target_lang)}
    return prompt_text(valid, chapters), info
