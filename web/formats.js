// Read lyrics / subtitle files (plain text, LRC, SRT, WebVTT, ASS) and write arranged ones.
// parse() returns {texts, times: [start, end][] | null, sections: int[] | null, format}.

const HEADING = /^\s*[\[【(（]?\s*(verse|chorus|pre-?chorus|bridge|hook|intro|outro|主歌|副歌|導歌|导歌|橋段|桥段|前奏|間奏|间奏|尾奏|サビ|Aメロ|Bメロ|Cメロ)\s*\d*\s*[\]】)）]?\s*[:：]?\s*$/i;

function clean(t) {
  return t.replace(/<[^>]*>/g, "").replace(/\{[^}]*\}/g, "").replace(/\\[Nn]/g, " ").replace(/\s+/g, " ").trim();
}

export function detect(text, name = "") {
  const ext = (name.split(".").pop() || "").toLowerCase();
  if (["lrc", "srt", "vtt", "ass", "ssa"].includes(ext)) return ext === "ssa" ? "ass" : ext;
  if (/^﻿?WEBVTT/.test(text)) return "vtt";
  if (/^\s*\[Events\]/m.test(text) && /^Dialogue:/m.test(text)) return "ass";
  if (/\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\s*-->\s*\d/.test(text)) return "srt";
  if (/^\s*\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]/m.test(text)) return "lrc";
  return "txt";
}

// Lyrics pasted without line breaks: cut lines over `max` characters at spaces / punctuation into
// pieces of about `target` characters, so that one line is not a whole verse.
export function splitLong(t, max = 40, target = 20) {
  if ([...t].length <= max) return [t];
  const parts = t.split(/(?<=[，。！？、；,.!?;])|\s+/).map((x) => x.trim()).filter(Boolean);
  const out = [];
  let cur = "";
  for (const p of parts) {
    const glue = cur && !/[，。！？、；,.!?;]$/.test(cur) ? " " : "";
    if (cur && [...(cur + glue + p)].length > target) { out.push(cur); cur = p; } else cur += glue + p;
  }
  if (cur) out.push(cur);
  const hard = [];
  for (const piece of out) {
    const ch = [...piece];
    if (ch.length <= max) hard.push(piece);
    else for (let i = 0; i < ch.length; i += target) hard.push(ch.slice(i, i + target).join(""));
  }
  return hard;
}

function plain(text) {
  const texts = [], sections = [];
  let sec = 0, pending = false;
  for (const raw of text.split(/\r?\n/)) {
    const t = clean(raw);
    if (!t || HEADING.test(t)) { pending = texts.length > 0; continue; }
    if (pending) { sec++; pending = false; }
    for (const piece of splitLong(t)) { texts.push(piece); sections.push(sec); }
  }
  return { texts, times: null, sections: sec ? sections : null };
}

const lrcTime = (m, s, f) => +m * 60 + +s + (f ? +("0." + f) : 0);

function lrc(text, estDur) {
  const rows = [];
  for (const raw of text.split(/\r?\n/)) {
    const tags = [...raw.matchAll(/\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]/g)];
    if (!tags.length) continue;
    const body = clean(raw.replace(/\[[^\]]*\]/g, "").replace(/<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>/g, ""));
    for (const m of tags) rows.push({ t: lrcTime(m[1], m[2], m[3]), text: body });
  }
  rows.sort((a, b) => a.t - b.t);
  const texts = [], times = [];
  rows.forEach((r, i) => {
    if (!r.text) return;  // an empty timed line marks a break
    const next = i + 1 < rows.length ? rows[i + 1].t : r.t + estDur(r.text) + 1;
    const end = Math.min(next, r.t + 1.5 * estDur(r.text) + 0.5);
    texts.push(r.text); times.push([r.t, Math.max(r.t + 0.3, end)]);
  });
  return { texts, times, sections: null };
}

const hms = (h, m, s, f) => +(h || 0) * 3600 + +m * 60 + +s + (f ? +("0." + f) : 0);

function srt(text) {
  const texts = [], times = [];
  for (const block of text.replace(/\r/g, "").split(/\n\s*\n/)) {
    const lines = block.split("\n");
    const k = lines.findIndex((l) => l.includes("-->"));
    if (k < 0) continue;
    const m = lines[k].match(/(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})/);
    if (!m) continue;
    const body = clean(lines.slice(k + 1).join(" "));
    if (!body) continue;
    texts.push(body);
    times.push([hms(m[1], m[2], m[3], m[4]), hms(m[5], m[6], m[7], m[8])]);
  }
  return { texts, times, sections: null };
}

function ass(text) {
  const rows = [];
  let fmt = null;
  for (const raw of text.split(/\r?\n/)) {
    if (/^Format:/i.test(raw) && fmt === null && /Text\s*$/.test(raw) && /Start/.test(raw)) {
      fmt = raw.slice(7).split(",").map((s) => s.trim().toLowerCase());
      continue;
    }
    if (!/^Dialogue:/i.test(raw)) continue;
    const f = fmt || ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"];
    const parts = raw.slice(9).split(",");
    const head = parts.slice(0, f.length - 1), body = parts.slice(f.length - 1).join(",");
    const get = (k) => head[f.indexOf(k)];
    const t = (v) => { const m = (v || "").trim().match(/(\d+):(\d{2}):(\d{2})[.](\d{1,3})/); return m ? hms(m[1], m[2], m[3], m[4]) : null; };
    const s = t(get("start")), e = t(get("end")), b = clean(body);
    if (s != null && e != null && b) rows.push({ s, e, b });
  }
  rows.sort((a, b) => a.s - b.s);
  return { texts: rows.map((r) => r.b), times: rows.map((r) => [r.s, r.e]), sections: null };
}

export function parse(text, name = "", estDur = (t) => Math.max(1, [...t].length / 3)) {
  const format = detect(text, name);
  const out = format === "lrc" ? lrc(text, estDur) : format === "srt" || format === "vtt" ? srt(text)
    : format === "ass" ? ass(text) : plain(text);
  return { ...out, format };
}

// ------------------------------------------------------------------ writers
const pad = (n, w = 2) => String(n).padStart(w, "0");
function clock(t, sep, fracDigits) {
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = Math.floor(t % 60);
  const f = Math.floor((t - Math.floor(t)) * 10 ** fracDigits + 1e-6);
  return `${pad(h)}:${pad(m)}:${pad(s)}${sep}${pad(f, fracDigits)}`;
}

export function write(kind, song, labels, names) {
  const tag = (l) => names[l];
  const { texts, times, sections } = song;
  if (kind === "txt") {
    return texts.map((t, i) => (i && sections && sections[i] !== sections[i - 1] ? "\n" : "") + `${tag(labels[i])}：${t}`).join("\n") + "\n";
  }
  if (kind === "json") {
    return JSON.stringify(texts.map((t, i) => ({ text: t, part: labels[i], start: times ? times[i][0] : null, end: times ? times[i][1] : null })), null, 1);
  }
  if (!times) return null;
  if (kind === "lrc") {
    return texts.map((t, i) => {
      const s = times[i][0];
      return `[${pad(Math.floor(s / 60))}:${pad(Math.floor(s % 60))}.${pad(Math.floor((s % 1) * 100))}]${tag(labels[i])}：${t}`;
    }).join("\n") + "\n";
  }
  if (kind === "srt") {
    return texts.map((t, i) => `${i + 1}\n${clock(times[i][0], ",", 3)} --> ${clock(times[i][1], ",", 3)}\n${tag(labels[i])}：${t}\n`).join("\n");
  }
  if (kind === "ass") {
    // KTV colours (ASS is &HBBGGRR): A blue, B orange, AB purple.
    const style = (n, c) => `Style: ${n},Arial,54,${c},&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,60,1`;
    const cs = (t) => `${Math.floor(t / 3600)}:${pad(Math.floor((t % 3600) / 60))}:${pad(Math.floor(t % 60))}.${pad(Math.floor((t % 1) * 100))}`;
    return ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1920", "PlayResY: 1080", "",
      "[V4+ Styles]",
      "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
      style("A", "&H00DB6F2F"), style("B", "&H001A73D9"), style("AB", "&H00D04F8A"), "",
      "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
      ...texts.map((t, i) => `Dialogue: 0,${cs(times[i][0])},${cs(times[i][1])},${labels[i]},${tag(labels[i])},0,0,0,,${tag(labels[i])}：${t}`),
    ].join("\n") + "\n";
  }
  return null;
}
