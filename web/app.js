import { prep, features, boundaryFeatures, arrange, describe, RULES, CHARS_PER_S, FEATS, SW_FEATS, langOf } from "./arranger.js";
import { parse, write } from "./formats.js";

const HF = "https://huggingface.co/aaatmy/duet-arranger/resolve/main/";
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let session = null, switchSession = null, cfg = null, fileName = "", cur = null;
const PROBLEM = { balance: "兩人份量", ab_share: "合唱比例", short_solo: "獨唱太短", half_balance: "前後半首份量", long_solo: "獨唱太長" };

// Original sample lyrics written for this demo (not from any real song).
const DEMO = `清晨的車站 人來人往
我拿著車票 卻忘了方向
你說過的話 還在耳邊響
像一首老歌 輕輕地唱

如果風會記得 我們走過的路
就讓它帶我 回到最初
如果你還記得 那天的溫度
我會在這裡 等你回顧

窗外的雨 下了一整夜
我把想念 寫成了一封信
信裡沒有你 只有我自己
在每個轉角 學著放晴

如果風會記得 我們走過的路
就讓它帶我 回到最初
如果你還記得 那天的溫度
我會在這裡 等你回顧

也許明天 不再相遇
也許我們 各自前進
但這首歌 會一直在
提醒我 曾經多勇敢

如果風會記得 我們走過的路
就讓它帶我 回到最初
如果你還記得 那天的溫度
我會在這裡 等你回顧`;

async function get(url, as) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return as === "json" ? r.json() : new Uint8Array(await r.arrayBuffer());
}

// Config and models always come from the same place: Hugging Face first, the bundled copy otherwise.
async function loadFrom(base) {
  const c = await get(base + "config.json", "json");
  if (c.features.join() !== FEATS.join()) throw new Error("模型特徵和程式不一致");
  const opts = { executionProviders: ["wasm"] };
  const chorus = await ort.InferenceSession.create(await get(base + "chorus.onnx"), opts);
  let sw = null;
  if (c.switch_features) {
    if (c.switch_features.join() !== SW_FEATS.join()) throw new Error("換人模型特徵和程式不一致");
    sw = await ort.InferenceSession.create(await get(base + "switch.onnx"), opts);
  }
  return [c, chorus, sw];
}

async function load() {
  ort.env.wasm.wasmPaths = ORT_DIST;
  ort.env.wasm.numThreads = 1;
  let err;
  for (const base of [HF, "./model/"]) {
    try {
      [cfg, session, switchSession] = await loadFrom(base);
      Object.assign(CHARS_PER_S, cfg.chars_per_s);
      status("模型已載入，可以開始。");
      $("#go").disabled = false;
      return;
    } catch (e) { err = e; }
  }
  status("模型載入失敗：" + err.message, true);
}

function status(msg, err = false) { $("#status").textContent = msg; $("#status").classList.toggle("err", err); }

function rules() {
  const num = (id, d) => { const v = parseFloat($(id).value); return Number.isFinite(v) ? v : d; };
  const lo = num("#abMin", 15) / 100, hi = Math.max(lo, num("#abMax", 40) / 100);
  return { ...RULES, min_solo_s: num("#minSolo", 6), max_solo_s: num("#maxSolo", 24), ab_range: [lo, hi] };
}
const names = () => ({ A: $("#nA").value || "A", B: $("#nB").value || "B", AB: $("#nAB").value || "合" });

async function run() {
  const text = $("#input").value;
  if (!text.trim()) return status("請先貼上歌詞或上傳檔案。", true);
  const rate = (t) => Math.max(1, [...t.replace(/\s/g, "")].length / (CHARS_PER_S[langOf([t])] || 3));
  const p = parse(text, fileName, rate);
  if (p.texts.length < 4) return status("至少需要 4 行歌詞。", true);
  $("#fmt").textContent = { txt: "純文字", lrc: "LRC", srt: "SRT", vtt: "WebVTT", ass: "ASS" }[p.format] + ` · ${p.texts.length} 行`;
  const song = prep(p.texts, p.times, p.sections);
  const X = features(song);
  const out = await session.run({ [cfg.input]: new ort.Tensor("float32", X, [p.texts.length, FEATS.length]) });
  const probs = out[cfg.output].data;
  const pAb = Array.from({ length: p.texts.length }, (_, i) => probs[i * 2 + 1]);
  const R = rules();
  if (switchSession) {
    const n = p.texts.length;
    const o = await switchSession.run({ [cfg.switch_input]: new ort.Tensor("float32", boundaryFeatures(song, X), [n - 1, SW_FEATS.length]) });
    const q = o[cfg.output].data;
    song.p_sw = [0, ...Array.from({ length: n - 1 }, (_, k) => q[k * 2 + 1])];
    R.switch_base_rate = cfg.switch_base_rate;
  }
  const res = arrange(song, pAb, R);
  // the checks use the relaxed turn lengths when the algorithm had to lower them
  cur = { song, labels: res.labels, R: res.relaxed ? { ...R, ...res.relaxed } : R, method: res.method,
    adjusted: res.adjusted, relaxed: res.relaxed, edited: false };
  render();
  status(song.has_time ? "已依字幕時間分配。" : "沒有時間軸：依字數估計每行秒數；段落之間空一行會讓換人位置更自然。");
}

function render() {
  const { song, labels, R } = cur;
  const st = describe(song, labels, R), n = names();
  const tot = st.a_s + st.b_s - st.ab_share * song.dur.reduce((x, y) => x + y, 0);
  const abS = st.ab_share * song.dur.reduce((x, y) => x + y, 0);
  const pct = (x) => (x / Math.max(1e-6, tot) * 100).toFixed(1);
  const fmtT = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
  let h = `<div class="stats"><span>${esc(n.A)} <b>${st.a_s.toFixed(0)}</b> 秒</span><span>${esc(n.B)} <b>${st.b_s.toFixed(0)}</b> 秒</span>
    <span>差距 <b>${(st.balance * 100).toFixed(1)}%</b></span><span>${esc(n.AB)}唱 <b>${(st.ab_share * 100).toFixed(0)}%</b></span>
    <span>換人 <b>${st.n_switch}</b> 次</span></div>${note(st)}
    <div class="meter"><i style="width:${pct(st.a_s - abS)}%;background:var(--a)"></i><i style="width:${pct(abS)}%;background:var(--ab)"></i><i style="width:${pct(st.b_s - abS)}%;background:var(--b)"></i></div><div class="lines">`;
  song.texts.forEach((t, i) => {
    const sec = i && (song.sections[i] !== song.sections[i - 1]) ? " sec" : "";
    h += `<div class="ln ${labels[i]}${sec}" data-i="${i}"><span class="t">${song.times ? fmtT(song.times[i][0]) : i + 1}</span><span class="w">${esc(n[labels[i]])}</span><span>${esc(t)}</span></div>`;
  });
  $("#result").innerHTML = h + "</div>";
  $("#dl").hidden = false;
  document.querySelectorAll("#dl [data-k]").forEach((b) => { b.disabled = !song.times && ["lrc", "srt", "ass"].includes(b.dataset.k); });
  $("#dlhint").textContent = song.times ? "" : "沒有時間軸，只能下載 TXT / JSON；上傳 LRC 或 SRT 可下載字幕檔。";
}

function note(st) {
  const out = [];
  if (cur.adjusted.length && !cur.edited)
    out.push(`已自動調整（${cur.adjusted.map((p) => PROBLEM[p]).join("、")}）`);
  if (cur.relaxed && !cur.edited)
    out.push(`這首歌較短，每次獨唱最短自動放寬為 ${cur.relaxed.min_solo_s.toFixed(1)} 秒`);
  if (st.problems.length) {
    const why = Math.max(...cur.song.dur) > 30 ? "：有一行歌詞非常長，請在換句的地方換行" : "";
    out.push(`<span style="color:var(--warn)">${cur.edited ? "手動修改後" : "仍"}未達標：${st.problems.map((p) => PROBLEM[p]).join("、")}${why}</span>`);
  }
  return out.length ? `<p class="hint" style="margin:4px 0 0">${out.join(" · ")}</p>` : "";
}

function download(kind) {
  const body = write(kind, cur.song, cur.labels, names());
  if (!body) return;
  const base = (fileName.replace(/\.[^.]+$/, "") || "duet") + ".duet";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([body], { type: kind === "json" ? "application/json" : "text/plain;charset=utf-8" }));
  a.download = `${base}.${kind}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function readFile(f) {
  fileName = f.name;
  const buf = new Uint8Array(await f.arrayBuffer());
  let text = new TextDecoder("utf-8").decode(buf);
  if (text.includes("�")) {  // not UTF-8: try the usual Chinese / Japanese encodings
    for (const enc of ["big5", "gb18030", "shift_jis"]) {
      try { const t = new TextDecoder(enc).decode(buf); if (!t.includes("�")) { text = t; break; } } catch (e) {}
    }
  }
  $("#input").value = text;
  if (session) run();
}

$("#go").onclick = () => run().catch((e) => status("分配失敗：" + e.message, true));
$("#demo").onclick = () => { $("#input").value = DEMO; fileName = ""; if (session) run(); };
$("#file").onchange = (e) => e.target.files[0] && readFile(e.target.files[0]);
const ta = $("#input");
ta.ondragover = (e) => { e.preventDefault(); ta.classList.add("drag"); };
ta.ondragleave = () => ta.classList.remove("drag");
ta.ondrop = (e) => { e.preventDefault(); ta.classList.remove("drag"); if (e.dataTransfer.files[0]) readFile(e.dataTransfer.files[0]); };
document.querySelectorAll("#dl [data-k]").forEach((b) => (b.onclick = () => download(b.dataset.k)));
$("#swap").onclick = () => { cur.labels = cur.labels.map((l) => ({ A: "B", B: "A", AB: "AB" }[l])); render(); };
$("#result").onclick = (e) => {
  const el = e.target.closest(".ln"); if (!el || !cur) return;
  const i = +el.dataset.i;
  cur.labels[i] = { A: "B", B: "AB", AB: "A" }[cur.labels[i]];
  cur.edited = true;
  render();
};
// Star count from the GitHub API (60 requests per hour without a token), cached for 10 minutes.
async function stars() {
  const KEY = "duet-arranger-stars", url = "https://api.github.com/repos/Hikari-Tsai/duet-arranger";
  const show = (n) => { $("#starN").textContent = n.toLocaleString(); $("#starN").hidden = false; };
  let cached = null;
  try { cached = JSON.parse(localStorage.getItem(KEY)); } catch (e) {}
  if (cached && Number.isFinite(cached.n)) show(cached.n);
  if (cached && Date.now() - cached.t < 10 * 60 * 1000) return;
  try {
    const r = await fetch(url, { headers: { Accept: "application/vnd.github+json" } });
    if (!r.ok) return;
    const n = (await r.json()).stargazers_count;
    if (!Number.isFinite(n)) return;
    show(n);
    try { localStorage.setItem(KEY, JSON.stringify({ n, t: Date.now() })); } catch (e) {}
  } catch (e) {}
}
stars();
["#nA", "#nB", "#nAB"].forEach((id) => ($(id).oninput = () => cur && render()));
load();
