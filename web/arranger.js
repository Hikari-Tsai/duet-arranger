// Duet arranger: turns a solo song into a duet part sheet (A / B / AB per line).
// A line-by-line port of duet/arrange.py; works in the browser and in Node (ES module).
// The chorus model itself is run by the caller (ONNX); see `features()` for its input.

export const RULES = {
  min_solo_s: 6.0, min_ab_s: 4.0, max_solo_s: 24.0, max_span_lines: 32,
  balance_tol: 0.05, ab_range: [0.15, 0.40], half_tol: 0.35,
  switch_cost: 1.0, section_bonus: 0.8, pause_bonus: 0.6, tight_cost: 0.8,
  same_solo_cost: 0.3, short_cost: 8.0, long_cost: 0.5,
};
export const CHARS_PER_S = { zh: 3.0, ja: 5.0 };
const KANA = /[぀-ヿ]/;
const LAB = ["A", "B", "AB"];

const ulen = (s) => [...s].length;
const sum = (a) => a.reduce((x, y) => x + y, 0);
const mean = (a) => (a.length ? sum(a) / a.length : NaN);
function median(a) {
  const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function cumsum0(a) {
  const out = [0];
  for (const x of a) out.push(out[out.length - 1] + x);
  return out;
}

// ------------------------------------------------------------------ song preparation
export function langOf(texts) {
  return texts.filter((t) => KANA.test(t)).length > 0.3 * Math.max(1, texts.length) ? "ja" : "zh";
}

export function pauseSections(times) {
  const gaps = [];
  for (let i = 1; i < times.length; i++) gaps.push(Math.max(0, times[i][0] - times[i - 1][1]));
  const pos = gaps.filter((g) => g > 0);
  const cut = pos.length ? Math.max(2.5, 2 * median(pos)) : 2.5;
  let sec = 0;
  const out = [0];
  for (const g of gaps) { sec += g >= cut ? 1 : 0; out.push(sec); }
  return out;
}

/** texts: string[]; times: [start, end][] or null; sections: int[] or null (e.g. blank-line blocks). */
export function prep(texts, times = null, sections = null, lang = null, charsPerS = CHARS_PER_S) {
  lang = lang || langOf(texts);
  const n = texts.length;
  const hasTime = !!times && times.length === n && times.every((t) => t != null);
  let dur, gap, sec;
  if (hasTime) {
    dur = times.map(([s, e]) => Math.max(0.3, e - s));
    gap = [0];
    for (let i = 1; i < n; i++) gap.push(times[i][0] - times[i - 1][1]);
    sec = sections || pauseSections(times);
  } else {
    const rate = charsPerS[lang] || 3.0;
    dur = texts.map((t) => Math.max(1.0, ulen(t.replace(/\s/g, "")) / rate));
    gap = new Array(n).fill(NaN);
    sec = sections || new Array(n).fill(0);
  }
  return { texts, times: hasTime ? times : null, dur, gap, sections: [...sec], lang, has_time: hasTime };
}

function bigrams(t) {
  t = [...t.toLowerCase().replace(/[\s,.!?，。！？、…~～'"「」]/g, "")];
  const s = new Set();
  for (let i = 0; i < t.length - 1; i++) s.add(t[i] + t[i + 1]);
  if (!s.size) s.add(t.join(""));
  return s;
}

export function simMatrix(texts) {
  const g = texts.map(bigrams), n = g.length;
  const s = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      let inter = 0;
      for (const x of g[i]) if (g[j].has(x)) inter++;
      const u = g[i].size + g[j].size - inter;
      s[i][j] = s[j][i] = u ? inter / u : 0;
    }
  return s;
}

function stripes(s, thr = 0.6) {
  const n = s.length, best = new Float64Array(n), count = new Float64Array(n);
  for (let off = 1; off < n; off++) {
    let run = [];
    for (let i = 0; i < n - off; i++) {
      const hit = s[i][i + off] > thr;
      if (hit) run.push(i);
      if (run.length && (!hit || i === n - off - 1)) {
        const L = run.length;
        for (const k of run)
          for (const a of [k, k + off]) {
            best[a] = Math.max(best[a], L);
            if (L >= 2) count[a] += 1;
          }
        run = [];
      }
    }
  }
  return [best, count];
}

export const FEATS = ["rel_pos", "rel_time", "sec_rel", "pos_in_sec", "sec_len", "sec_first", "sec_last", "char_len",
  "max_sim", "n_near", "n_exact", "stripe", "stripe_count", "sec_rep_frac", "nb_stripe",
  "occ_rank", "is_last_occ", "log_dur", "gap_prev", "gap_next", "same_start", "has_time", "ja"];

/** Float32Array of n * FEATS.length, row-major: the chorus model input. */
export function features(song) {
  const { texts, dur, gap } = song, secs = song.sections, n = texts.length, F = FEATS.length;
  const s = simMatrix(texts);
  const [st, sc] = stripes(s);
  const near = s.map((row) => row.filter((x) => x > 0.6).length);
  const exact = texts.map((t) => texts.filter((u) => u === t).length - 1);
  const rep = Array.from(st, (x) => x >= 2);
  const tCum = cumsum0(dur);
  const nsec = n ? Math.max(...secs) + 1 : 1;
  const X = new Float32Array(n * F);
  for (let i = 0; i < n; i++) {
    const idx = [];
    secs.forEach((v, k) => { if (v === secs[i]) idx.push(k); });
    const j = idx.indexOf(i);
    const occ = [];
    for (let k = 0; k < n; k++) if (s[i][k] > 0.6 || k === i) occ.push(k);
    const rank = occ.indexOf(i);
    const gp = i && !Number.isNaN(gap[i]) ? gap[i] : 3.0;
    const gn = i < n - 1 && !Number.isNaN(gap[i + 1]) ? gap[i + 1] : 3.0;
    const nbw = Array.from(st.slice(Math.max(0, i - 2), i + 3));
    const row = [
      i / Math.max(1, n - 1), tCum[i] / Math.max(1e-6, tCum[n]), secs[i] / Math.max(1, nsec - 1),
      j / Math.max(1, idx.length - 1), idx.length / 10, +(j === 0), +(j === idx.length - 1), ulen(texts[i]) / 20,
      n > 1 ? Math.max(...s[i]) : 0, near[i], exact[i], st[i], sc[i], mean(idx.map((k) => +rep[k])), mean(nbw),
      rank / Math.max(1, occ.length - 1), +(occ.length > 1 && rank === occ.length - 1),
      Math.log(dur[i]), Math.log1p(Math.min(Math.max(gp, 0), 30)), Math.log1p(Math.min(Math.max(gn, 0), 30)),
      +(song.has_time && i > 0 && Math.abs(song.times[i][0] - song.times[i - 1][0]) < 0.05),
      +song.has_time, +(song.lang === "ja"),
    ];
    X.set(row, i * F);
  }
  return X;
}

// ------------------------------------------------------------------ arrangement search
export function switchCosts(song, R) {
  const n = song.texts.length, c = new Array(n).fill(R.switch_cost), secs = song.sections;
  for (let i = 1; i < n; i++) {
    if (secs[i] !== secs[i - 1]) c[i] -= R.section_bonus;
    const g = song.gap[i];
    if (!Number.isNaN(g)) {
      if (g >= 1.0) c[i] -= R.pause_bonus;
      else if (g < 0.15) c[i] += R.tight_cost;
    }
  }
  return c;
}

const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

/** Exact DP over runs. State: (end line, label of the last run, last solo singer). */
export function solve(song, pAb, R, lam, mu) {
  const n = pAb.length, cd = cumsum0(song.dur), eps = 1e-3;
  const eAb = cumsum0(Array.from(pAb, (p) => -Math.log(clip(p, eps, 1))));
  const eSo = cumsum0(Array.from(pAb, (p) => -Math.log(clip(1 - p, eps, 1))));
  const sw = switchCosts(song, R);
  const best = Array.from({ length: n + 1 }, () => new Map());
  best[0].set("|", { c: 0, back: null, y: null, l: null });
  for (let j = 1; j <= n; j++) {
    for (let i = Math.max(0, j - R.max_span_lines); i < j; i++) {
      if (!best[i].size) continue;
      const secs = cd[j] - cd[i];
      for (const y of LAB) {
        let c;
        if (y === "AB") {
          c = eAb[j] - eAb[i] + mu * secs;
          if (secs < R.min_ab_s && !(i === 0 || j === n)) c += R.short_cost;
        } else {
          c = eSo[j] - eSo[i] + (y === "A" ? lam : -lam) * secs;
          if (secs < R.min_solo_s) c += R.short_cost + (R.min_solo_s - secs);
          if (secs > R.max_solo_s) c += R.long_cost * (secs - R.max_solo_s);
        }
        for (const prev of best[i].values()) {
          if (prev.y === y) continue;
          let cc = prev.c + c + (i ? sw[i] : 0);
          let nl = prev.l;
          if (y !== "AB") {
            if (prev.l === y && prev.y === "AB") cc += R.same_solo_cost;
            nl = y;
          }
          const key = y + "|" + nl;
          const cur = best[j].get(key);
          if (!cur || cc < cur.c) {
            if (cur) cur.c = cc, cur.back = [i, prev];
            else best[j].set(key, { c: cc, back: [i, prev], y, l: nl });
          }
        }
      }
    }
  }
  let node = null;
  for (const v of best[n].values()) if (!node || v.c < node.c) node = v;
  const labels = new Array(n);
  let j = n;
  while (j > 0) {
    const [i, prev] = node.back;
    for (let k = i; k < j; k++) labels[k] = node.y;
    j = i; node = prev;
  }
  return labels;
}

export function seconds(labels, dur) {
  let a = 0, b = 0, ab = 0;
  labels.forEach((l, i) => {
    if (l === "A" || l === "AB") a += dur[i];
    if (l === "B" || l === "AB") b += dur[i];
    if (l === "AB") ab += dur[i];
  });
  return [a, b, ab];
}

export function describe(song, labels, R) {
  const { dur, gap } = song, n = labels.length;
  const [a, b, ab] = seconds(labels, dur);
  const tot = sum(dur);
  const runs = [];
  let start = 0;
  for (let i = 1; i <= n; i++)
    if (i === n || labels[i] !== labels[start]) {
      runs.push([labels[start], sum(dur.slice(start, i)), start, i]);
      start = i;
    }
  const solo = runs.filter((r) => r[0] !== "AB").map((r) => r[1]);
  const inner = runs.filter((r) => r[0] !== "AB" && r[2] > 0 && r[3] < n).map((r) => r[1]);
  const swIdx = runs.slice(1).map((r) => r[2]);
  const cum = cumsum0(dur).slice(1);
  let mid = cum.findIndex((x) => x >= tot / 2);
  if (mid < 0) mid = n;
  const half = [[0, mid], [mid, n]].map(([s0, s1]) => {
    const [ha, hb] = seconds(labels.slice(s0, s1), dur.slice(s0, s1));
    return Math.abs(ha - hb) / Math.max(1e-6, ha + hb);
  });
  const st = {
    balance: Math.abs(a - b) / Math.max(1e-6, a + b), a_s: a, b_s: b,
    ab_share: ab / Math.max(1e-6, tot), n_switch: swIdx.length,
    switch_per_min: swIdx.length / Math.max(1e-6, tot / 60),
    min_solo_s: inner.length ? Math.min(...inner) : solo.length ? Math.min(...solo) : 0,
    short_solo: inner.filter((x) => x < R.min_solo_s).length,
    max_solo_s: solo.length ? Math.max(...solo) : 0, half_balance: Math.max(...half),
    switch_at_section: swIdx.length ? mean(swIdx.map((i) => +(song.sections[i] !== song.sections[i - 1]))) : 0,
  };
  if (song.has_time) {
    st.switch_tight = swIdx.length ? mean(swIdx.map((i) => +(gap[i] < 0.15))) : 0;
    st.switch_pause = swIdx.length ? mean(swIdx.map((i) => +(gap[i] >= 1.0))) : 0;
  }
  st.problems = problems(st, R);
  return st;
}

export function problems(st, R) {
  const out = [];
  if (st.balance > 2 * R.balance_tol) out.push("balance");
  if (!(R.ab_range[0] - 0.05 <= st.ab_share && st.ab_share <= R.ab_range[1] + 0.05)) out.push("ab_share");
  if (st.short_solo) out.push("short_solo");
  if (st.half_balance > R.half_tol) out.push("half_balance");
  if (st.max_solo_s > 2 * R.max_solo_s) out.push("long_solo");
  return out;
}

export function tune(song, pAb, R) {
  const balanced = (mu) => {
    let lo = -2.0, hi = 2.0, best = null;
    for (let it = 0; it < 14; it++) {
      const lam = (lo + hi) / 2;
      const lab = solve(song, pAb, R, lam, mu);
      const [a, b] = seconds(lab, song.dur);
      const bal = (a - b) / Math.max(1e-6, a + b);
      if (best === null || Math.abs(bal) < Math.abs(best[0])) best = [bal, lab];
      if (Math.abs(bal) <= R.balance_tol) break;
      if (bal > 0) lo = lam; else hi = lam;
    }
    return best[1];
  };
  const tot = sum(song.dur);
  let lab = balanced(0.0);
  let share = seconds(lab, song.dur)[2] / tot;
  if (share > R.ab_range[1] || share < R.ab_range[0]) {
    let [lo, hi] = share > R.ab_range[1] ? [0.0, 3.0] : [-3.0, 0.0];
    for (let it = 0; it < 7; it++) {
      const mu = (lo + hi) / 2;
      lab = balanced(mu);
      share = seconds(lab, song.dur)[2] / tot;
      if (R.ab_range[0] <= share && share <= R.ab_range[1]) break;
      if (share > R.ab_range[1]) lo = mu; else hi = mu;
    }
  }
  return lab;
}

export function template(song, pAb) {
  const out = [], secs = song.sections;
  let who = "A";
  for (let i = 0; i < pAb.length; i++) {
    if (i && secs[i] !== secs[i - 1]) who = who === "A" ? "B" : "A";
    out.push(pAb[i] > 0.5 ? "AB" : who);
  }
  return out;
}

const lt = (x, y) => x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]);

export function repair(song, labels, R, rounds = 30) {
  const sw = switchCosts(song, R);
  const score = (lab) => {
    const st = describe(song, lab, R);
    let c = 0;
    for (let i = 1; i < lab.length; i++) if (lab[i] !== lab[i - 1]) c += sw[i];
    return [st.problems.length, st.balance + 0.3 * st.half_balance + 0.02 * c];
  };
  let cur = [...labels], cs = score(cur);
  for (let r = 0; r < rounds; r++) {
    let best = null;
    for (let i = 1; i < cur.length; i++) {
      const a = cur[i - 1], b = cur[i];
      if (a === b || a === "AB" || b === "AB") continue;
      for (const which of [0, 1]) {
        const cand = [...cur];
        if (which === 0) cand[i - 1] = b; else cand[i] = a;
        const c = score(cand);
        if (lt(c, cs) && (best === null || lt(c, best[0]))) best = [c, cand];
      }
    }
    if (best === null) break;
    [cs, cur] = best;
  }
  return cur;
}

/** Returns {labels, stats, method}. pAb: P(both sing this line) per line, from the chorus model. */
export function arrange(song, pAb, R = RULES) {
  const lab = repair(song, tune(song, pAb, R), R);
  let res = { labels: lab, stats: describe(song, lab, R), method: "dp" };
  if (res.stats.problems.length) {
    const t = template(song, pAb);
    const ts = describe(song, t, R);
    if (ts.problems.length < res.stats.problems.length) res = { labels: t, stats: ts, method: "template" };
  }
  return res;
}
