"""Read lyrics / subtitle files (plain text, LRC, SRT, WebVTT, ASS) and write arranged ones.
Same behaviour as web/formats.js of the duet-arranger release.

parse() returns {"texts", "times": [[start, end], ...] | None, "sections": [int] | None, "format"}.
"""
from __future__ import annotations

import json
import re

HEADING = re.compile(r"^\s*[\[【(（]?\s*(verse|chorus|pre-?chorus|bridge|hook|intro|outro|主歌|副歌|導歌|导歌|橋段|桥段|"
                     r"前奏|間奏|间奏|尾奏|サビ|Aメロ|Bメロ|Cメロ)\s*\d*\s*[\]】)）]?\s*[:：]?\s*$", re.I)


def clean(t: str) -> str:
    t = re.sub(r"<[^>]*>", "", t)
    t = re.sub(r"\{[^}]*\}", "", t)
    t = re.sub(r"\\[Nn]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def detect(text: str, name: str = "") -> str:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext in ("lrc", "srt", "vtt", "ass", "ssa"):
        return "ass" if ext == "ssa" else ext
    if re.match(r"^﻿?WEBVTT", text):
        return "vtt"
    if re.search(r"^\s*\[Events\]", text, re.M) and re.search(r"^Dialogue:", text, re.M):
        return "ass"
    if re.search(r"\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\s*-->\s*\d", text):
        return "srt"
    if re.search(r"^\s*\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]", text, re.M):
        return "lrc"
    return "txt"


_PUNCT = "，。！？、；,.!?;"


def split_long(t: str, max_len: int = 40, target: int = 20) -> list[str]:
    """Lyrics pasted without line breaks: cut lines over `max_len` characters at spaces /
    punctuation into pieces of about `target` characters, so that one line is not a whole verse."""
    if len(t) <= max_len:
        return [t]
    parts = [x.strip() for x in re.split(r"(?<=[，。！？、；,.!?;])|\s+", t)]
    parts = [x for x in parts if x]
    out, cur = [], ""
    for p in parts:
        glue = " " if cur and cur[-1] not in _PUNCT else ""
        if cur and len(cur + glue + p) > target:
            out.append(cur)
            cur = p
        else:
            cur += glue + p
    if cur:
        out.append(cur)
    hard = []
    for piece in out:
        if len(piece) <= max_len:
            hard.append(piece)
        else:
            hard += [piece[i:i + target] for i in range(0, len(piece), target)]
    return hard


def _plain(text):
    texts, sections, sec, pending = [], [], 0, False
    for raw in re.split(r"\r?\n", text):
        t = clean(raw)
        if not t or HEADING.match(t):
            pending = len(texts) > 0
            continue
        if pending:
            sec += 1
            pending = False
        for piece in split_long(t):
            texts.append(piece)
            sections.append(sec)
    return {"texts": texts, "times": None, "sections": sections if sec else None}


def _frac(f):
    return float("0." + f) if f else 0.0


def _lrc(text, est_dur):
    rows = []
    for raw in re.split(r"\r?\n", text):
        tags = list(re.finditer(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]", raw))
        if not tags:
            continue
        body = clean(re.sub(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>", "", re.sub(r"\[[^\]]*\]", "", raw)))
        for m in tags:
            rows.append((int(m[1]) * 60 + int(m[2]) + _frac(m[3]), body))
    rows.sort(key=lambda r: r[0])
    texts, times = [], []
    for i, (t, body) in enumerate(rows):
        if not body:  # an empty timed line marks a break
            continue
        nxt = rows[i + 1][0] if i + 1 < len(rows) else t + est_dur(body) + 1
        end = min(nxt, t + 1.5 * est_dur(body) + 0.5)
        texts.append(body)
        times.append([t, max(t + 0.3, end)])
    return {"texts": texts, "times": times, "sections": None}


def _hms(h, m, s, f):
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + _frac(f)


def _srt(text):
    texts, times = [], []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = block.split("\n")
        k = next((i for i, l in enumerate(lines) if "-->" in l), -1)
        if k < 0:
            continue
        m = re.search(r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})", lines[k])
        if not m:
            continue
        body = clean(" ".join(lines[k + 1:]))
        if not body:
            continue
        texts.append(body)
        times.append([_hms(*m.group(1, 2, 3, 4)), _hms(*m.group(5, 6, 7, 8))])
    return {"texts": texts, "times": times, "sections": None}


def _ass(text):
    rows, fmt = [], None
    for raw in re.split(r"\r?\n", text):
        if re.match(r"^Format:", raw, re.I) and fmt is None and re.search(r"Text\s*$", raw) and "Start" in raw:
            fmt = [x.strip().lower() for x in raw[7:].split(",")]
            continue
        if not re.match(r"^Dialogue:", raw, re.I):
            continue
        f = fmt or ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"]
        parts = raw[9:].split(",")
        head, body = parts[:len(f) - 1], ",".join(parts[len(f) - 1:])

        def t(v):
            m = re.search(r"(\d+):(\d{2}):(\d{2})[.](\d{1,3})", (v or "").strip())
            return _hms(*m.groups()) if m else None
        s = t(head[f.index("start")] if "start" in f and f.index("start") < len(head) else None)
        e = t(head[f.index("end")] if "end" in f and f.index("end") < len(head) else None)
        b = clean(body)
        if s is not None and e is not None and b:
            rows.append((s, e, b))
    rows.sort(key=lambda r: r[0])
    return {"texts": [r[2] for r in rows], "times": [[r[0], r[1]] for r in rows], "sections": None}


def parse(text: str, name: str = "", est_dur=lambda t: max(1, len(t) / 3)) -> dict:
    fmt = detect(text, name)
    if fmt == "lrc":
        out = _lrc(text, est_dur)
    elif fmt in ("srt", "vtt"):
        out = _srt(text)
    elif fmt == "ass":
        out = _ass(text)
    else:
        out = _plain(text)
    return {**out, "format": fmt}


# ------------------------------------------------------------------ writers
def _clock(t, sep, digits):
    h, m, s = int(t // 3600), int(t % 3600 // 60), int(t % 60)
    f = int((t - int(t)) * 10 ** digits + 1e-6)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{f:0{digits}d}"


def write(kind: str, song: dict, labels: list, names: dict) -> str | None:
    texts, times, sections = song["texts"], song.get("times"), song.get("sections")
    tag = names.get
    if kind == "txt":
        return "\n".join(("\n" if i and sections and sections[i] != sections[i - 1] else "") + f"{tag(labels[i])}：{t}"
                         for i, t in enumerate(texts)) + "\n"
    if kind == "json":
        return json.dumps([{"text": t, "part": labels[i], "start": times[i][0] if times else None,
                            "end": times[i][1] if times else None} for i, t in enumerate(texts)], ensure_ascii=False, indent=1)
    if not times:
        return None
    if kind == "lrc":
        return "\n".join(f"[{int(times[i][0] // 60):02d}:{int(times[i][0] % 60):02d}.{int(times[i][0] % 1 * 100):02d}]"
                         f"{tag(labels[i])}：{t}" for i, t in enumerate(texts)) + "\n"
    if kind == "srt":
        return "\n".join(f"{i + 1}\n{_clock(times[i][0], ',', 3)} --> {_clock(times[i][1], ',', 3)}\n{tag(labels[i])}：{t}\n"
                         for i, t in enumerate(texts))
    if kind == "ass":
        # KTV colours (ASS is &HBBGGRR): A blue, B orange, AB purple.
        def style(n, c):
            return f"Style: {n},Arial,54,{c},&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,60,1"

        def cs(t):
            return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}.{int(t % 1 * 100):02d}"
        return "\n".join([
            "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1920", "PlayResY: 1080", "", "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
            "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
            "MarginR, MarginV, Encoding",
            style("A", "&H00DB6F2F"), style("B", "&H001A73D9"), style("AB", "&H00D04F8A"), "",
            "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            *[f"Dialogue: 0,{cs(times[i][0])},{cs(times[i][1])},{labels[i]},{tag(labels[i])},0,0,0,,{tag(labels[i])}：{t}"
              for i, t in enumerate(texts)],
        ]) + "\n"
    return None


def read_text(path) -> str:
    """Read a lyrics file in UTF-8, or the usual Chinese / Japanese encodings."""
    data = open(path, "rb").read()
    for enc in ("utf-8-sig", "big5", "gb18030", "shift_jis"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")
