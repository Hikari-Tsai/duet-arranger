// Duet arranger: turns a solo song into a duet part sheet (A / B / AB per line).
// A line-by-line port of duet/arrange.py; works in the browser and in Node (ES module).
// The chorus model itself is run by the caller (ONNX); see `features()` for its input.

export const RULES = {
  min_solo_s: 6.0, min_ab_s: 4.0, max_solo_s: 24.0, max_span_lines: 32,
  balance_tol: 0.05, ab_range: [0.15, 0.40], half_tol: 0.35,
  switch_cost: 1.0, section_bonus: 0.8, pause_bonus: 1.5, tight_cost: 2.5,
  same_solo_cost: 0.3, short_cost: 8.0, long_cost: 0.5,
  // search settings; arrange() raises them when a check fails (see ESCALATE)
  lam_range: 2.0, lam_iters: 14, mu_range: 3.0, mu_iters: 7, half_weight: 0.3, max_attempts: 4,
  split_halves: false,  // balance each half of the song with its own weight
  // learned switch places: rule costs moved by switch_weight x (logit P(switch) - logit base rate);
  // used when the song has p_sw (switch model output)
  switch_weight: 1.0, switch_base_rate: 0.25,
  // repeated lyrics should get the same parts (or A/B swapped); weight in the fine-tuning score
  consistency_weight: 0.5,
};

// What to strengthen when a check fails. Only costs and search ranges change, never the checks.
// In a short song one solo turn can cover half the song, and the A/B weight then just hands the
// whole song to one singer; shorter turns (about a sixth of the song) force them to alternate.
const shortTurns = (R, tot) => ({ max_solo_s: Math.min(R.max_solo_s, Math.max(1.5 * R.min_solo_s, tot / 6)) });
const ESCALATE = {
  balance: (R, tot) => ({ lam_range: R.lam_range * 4, lam_iters: R.lam_iters + 6, split_halves: true, ...shortTurns(R, tot) }),
  ab_share: (R) => ({ mu_range: R.mu_range * 3, mu_iters: R.mu_iters + 4 }),
  short_solo: (R) => ({ short_cost: R.short_cost * 3 }),
  long_solo: (R) => ({ long_cost: R.long_cost * 3 }),
  half_balance: (R, tot) => ({ half_weight: R.half_weight * 3, split_halves: true, ...shortTurns(R, tot) }),
};
// When stronger costs are not enough (mostly short songs, where 6-second turns leave room for only
// one or two switches): shorten the minimum turn, at most twice. This does change the checks.
const RELAX = (R) => ({ min_solo_s: Math.max(3, R.min_solo_s * 0.67), min_ab_s: Math.max(2, R.min_ab_s * 0.67) });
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

// ------------------------------------------------------------------ switch places (boundaries)
const END_ZH = /[了吧呢嗎吗啊呀喔哦啦嘛耶唷哟呐嗯]$/;
const END_JA = /[よねのかわさぞぜなや]$/;
const START_CONJ = /^(但|可是|而|因為|因为|所以|就|卻|却|還|还|也|如果|只是|然後|然后|不過|不过|于是|於是|でも|だけど|だから|そして)/;
const FIRST = /我|僕|俺|私|あたし|うち/;
const SECOND = /你|妳|君|あなた|お前/;
export const BFEATS = ["sim_prev", "rep_change", "gap", "gap_rel", "gap_rank", "overlap", "sec_change", "t_in_sec",
  "pos_in_sec", "pos_mod2", "pos_mod4", "len_ratio", "dur_prev", "dur_next", "end_particle", "end_question",
  "start_conj", "first_prev", "first_next", "second_prev", "second_next", "rhyme_prev2", "same_end_char", "lines_left_sec"];
export const SW_FEATS = [...FEATS.map((f) => "prev_" + f), ...FEATS.map((f) => "next_" + f), ...BFEATS];
const lastChar = (t) => { const c = [...t]; return c.length ? c[c.length - 1] : ""; };

/** Float32Array of (n - 1) * SW_FEATS.length: the switch model input; row k = boundary k | k+1.
 *  Missing timing gives NaN, as in training. X: features(song), if already computed. */
export function boundaryFeatures(song, X = null) {
  const { texts, dur, gap } = song, secs = song.sections, n = texts.length, F = FEATS.length, W = SW_FEATS.length;
  X = X || features(song);
  const s = simMatrix(texts);
  const [st] = stripes(s);
  const posGaps = [], valid = [];
  for (let i = 1; i < n; i++) {
    if (!Number.isNaN(gap[i])) { valid.push(gap[i]); if (gap[i] > 0) posGaps.push(gap[i]); }
  }
  const med = posGaps.length ? median(posGaps) : NaN;
  const out = new Float32Array(Math.max(0, n - 1) * W);
  let secStart = 0, t = 0;
  for (let i = 1; i < n; i++) {
    const a = texts[i - 1], b = texts[i];
    t += dur[i - 1];
    if (secs[i] !== secs[i - 1]) secStart = t;
    const idx = [];
    secs.forEach((v, k) => { if (v === secs[i]) idx.push(k); });
    const j = idx.indexOf(i);
    const g = gap[i], has = !Number.isNaN(g);
    const ea = lastChar(a), eb = lastChar(b), e2 = i >= 2 ? lastChar(texts[i - 2]) : "";
    const row = [
      s[i - 1][i], (st[i] >= 2 ? 1 : 0) - (st[i - 1] >= 2 ? 1 : 0),
      has ? Math.min(Math.max(g, -2), 10) : NaN, has && med > 0 ? g / med : NaN,
      has && valid.length ? valid.filter((v) => v <= g).length / valid.length : NaN, +(has && g < 0),
      +(secs[i] !== secs[i - 1]), t - secStart, j, j % 2, j % 4,
      ulen(b) / Math.max(1, ulen(a)), Math.log(dur[i - 1]), Math.log(dur[i]),
      +(END_ZH.test(a) || END_JA.test(a)), +/[?？]$/.test(a), +START_CONJ.test(b),
      +FIRST.test(a), +FIRST.test(b), +SECOND.test(a), +SECOND.test(b),
      +(!!ea && ea === e2), +(!!ea && ea === eb), idx.length - j,
    ];
    out.set(X.subarray((i - 1) * F, i * F), (i - 1) * W);
    out.set(X.subarray(i * F, (i + 1) * F), (i - 1) * W + F);
    out.set(row, (i - 1) * W + 2 * F);
  }
  return out;
}

// ------------------------------------------------------------------ repeated lyrics
/** [i, j, L]: lines i..i+L-1 come back as lines j..j+L-1 (L >= 2); the longest blocks first. */
export function repeatPairs(song, thr = 0.6, maxPairs = 40) {
  if (song._pairs) return song._pairs;
  const s = simMatrix(song.texts), n = s.length, out = [];
  for (let off = 1; off < n; off++) {
    let run = [];
    for (let i = 0; i < n - off; i++) {
      const hit = s[i][i + off] > thr;
      if (hit) run.push(i);
      if (run.length && (!hit || i === n - off - 1)) {
        if (run.length >= 2) out.push([run[0], run[0] + off, run.length]);
        run = [];
      }
    }
  }
  out.sort((x, y) => y[2] - x[2] || x[0] - y[0] || x[1] - y[1]);
  song._pairs = out.slice(0, maxPairs);
  return song._pairs;
}

const SWAP = { A: "B", B: "A", AB: "AB" };

/** Share of repeated lines whose parts differ from the other occurrence (A/B swap allowed). */
export function inconsistency(song, labels) {
  let tot = 0, bad = 0;
  for (const [i, j, L] of repeatPairs(song)) {
    let same = 0, swap = 0;
    for (let k = 0; k < L; k++) {
      if (labels[i + k] !== labels[j + k]) same++;
      if (labels[i + k] !== SWAP[labels[j + k]]) swap++;
    }
    bad += Math.min(same, swap); tot += L;
  }
  return tot ? bad / tot : 0;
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
  if (song.p_sw && R.switch_weight) {
    const base = Math.log(R.switch_base_rate / (1 - R.switch_base_rate));
    for (let i = 1; i < n; i++) {
      const q = Math.min(Math.max(song.p_sw[i], 1e-3), 1 - 1e-3);
      c[i] -= R.switch_weight * (Math.log(q / (1 - q)) - base);
    }
  }
  return c;
}

const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

/** Exact DP over runs. State: (end line, label of the last run, last solo singer).
 *  lam: one A/B weight, or [first-half weight, second-half weight, first line of the second half]. */
export function solve(song, pAb, R, lam, mu) {
  const n = pAb.length, cd = cumsum0(song.dur), eps = 1e-3;
  const lc = Array.isArray(lam) ? cumsum0(song.dur.map((d, k) => (k < lam[2] ? lam[0] : lam[1]) * d)) : null;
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
          const w = lc ? lc[j] - lc[i] : lam * secs;
          c = eSo[j] - eSo[i] + (y === "A" ? w : -w);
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

/** First line of the second half (by sung seconds). */
export function halfMid(dur) {
  const tot = sum(dur), cum = cumsum0(dur).slice(1);
  const mid = cum.findIndex((x) => x >= tot / 2);
  return mid < 0 ? dur.length : mid;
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
  const mid = halfMid(dur);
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
    repeat_consistency: 1 - inconsistency(song, labels),
    dur_s: tot,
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
  // halves are only checked when each half has room for two turns
  if (st.half_balance > R.half_tol && !(st.dur_s < 8 * R.min_solo_s)) out.push("half_balance");
  if (st.max_solo_s > 2 * R.max_solo_s) out.push("long_solo");
  return out;
}

export function tune(song, pAb, R) {
  const balanced = (mu) => {
    let lo = -R.lam_range, hi = R.lam_range, best = null;
    for (let it = 0; it < R.lam_iters; it++) {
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
  const n = pAb.length, mid = halfMid(song.dur);
  const halfBal = (lab, s0, s1) => {
    const [a, b] = seconds(lab.slice(s0, s1), song.dur.slice(s0, s1));
    return (a - b) / Math.max(1e-6, a + b);
  };
  // Each half gets its own weight; the halves are tuned in turn (3 rounds).
  const balancedHalves = (mu) => {
    let l = [0, 0], best = null;
    for (let round = 0; round < 3; round++) {
      for (const h of [0, 1]) {
        let lo = -R.lam_range, hi = R.lam_range;
        for (let it = 0; it < R.lam_iters; it++) {
          const v = (lo + hi) / 2, lv = h ? [l[0], v] : [v, l[1]];
          const lab = solve(song, pAb, R, [lv[0], lv[1], mid], mu);
          const b0 = halfBal(lab, 0, mid), b1 = halfBal(lab, mid, n);
          const sc = Math.max(Math.abs(b0), Math.abs(b1));
          if (best === null || sc < best[0]) best = [sc, lab, lv];
          const bh = h ? b1 : b0;
          if (Math.abs(bh) <= R.balance_tol) break;
          if (bh > 0) lo = v; else hi = v;
        }
        l = best[2];
      }
      if (best[0] <= R.balance_tol) break;
    }
    return best[1];
  };
  const pick = (mu) => (R.split_halves ? balancedHalves(mu) : balanced(mu));
  const tot = sum(song.dur);
  let lab = pick(0.0);
  let share = seconds(lab, song.dur)[2] / tot;
  if (share > R.ab_range[1] || share < R.ab_range[0]) {
    let [lo, hi] = share > R.ab_range[1] ? [0.0, R.mu_range] : [-R.mu_range, 0.0];
    for (let it = 0; it < R.mu_iters; it++) {
      const mu = (lo + hi) / 2;
      lab = pick(mu);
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

/** Greedy fine-tuning after the search. Always: move a switch between two solo turns by one line.
 *  With consistency_weight: copy the parts of a repeated block onto its other occurrence (as they
 *  are, or A/B swapped), never failing a check that passed before. Only while a check fails: give a whole turn another part (A, B or AB),
 *  accepted only when it removes a failed check without failing a new one. */
export function repair(song, labels, R, rounds = 30) {
  const sw = switchCosts(song, R);
  const score = (lab) => {
    const st = describe(song, lab, R);
    let c = 0;
    for (let i = 1; i < lab.length; i++) if (lab[i] !== lab[i - 1]) c += sw[i];
    let v = st.balance + R.half_weight * st.half_balance + 0.02 * c;
    if (R.consistency_weight) v += R.consistency_weight * (1 - st.repeat_consistency);
    return [st.problems.length, v, st.problems];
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
    if (R.consistency_weight) {
      for (const [i, j, L] of repeatPairs(song)) {
        for (const [src, dst] of [[i, j], [j, i]]) {
          for (const swap of [false, true]) {
            const cand = [...cur];
            for (let k = 0; k < L; k++) cand[dst + k] = swap ? SWAP[cur[src + k]] : cur[src + k];
            if (cand.every((x, k) => x === cur[k])) continue;
            const c = score(cand);
            const noNew = c[2].every((x) => cs[2].includes(x));
            if (lt(c, cs) && noNew && (best === null || lt(c, best[0]))) best = [c, cand];
          }
        }
      }
    }
    if (cs[0] > 0) {
      let start = 0;
      for (let i = 1; i <= cur.length; i++) {
        if (i < cur.length && cur[i] === cur[start]) continue;
        for (const y of LAB) {
          if (y === cur[start]) continue;
          const cand = [...cur];
          for (let k = start; k < i; k++) cand[k] = y;
          const c = score(cand);
          const fixes = c[0] < cs[0] && c[2].every((x) => cs[2].includes(x));
          if (fixes && (best === null || lt(c, best[0]))) best = [c, cand];
        }
        start = i;
      }
    }
    if (best === null) break;
    [cs, cur] = best;
  }
  return cur;
}

const lexLt = (x, y) => {
  for (let k = 0; k < x.length; k++) if (x[k] !== y[k]) return x[k] < y[k];
  return false;
};

/** Last resort when the two singers are still uneven (mostly very short songs, where the turn
 *  lengths and chorus share leave no balanced option): even singing time comes first. Give any
 *  stretch of up to maxLen lines another part (A, B or AB), keeping the change that most improves
 *  (balance check passes, chorus share stays in range so it never turns into one long chorus,
 *  fewer failed checks, balance within the target, smoothness). */
export function rebalance(song, labels, R, rounds = 30, maxLen = 12) {
  const sw = switchCosts(song, R);
  const key = (lab) => {
    const st = describe(song, lab, R);
    let c = 0;
    for (let i = 1; i < lab.length; i++) if (lab[i] !== lab[i - 1]) c += sw[i];
    let v = st.balance + R.half_weight * st.half_balance + 0.02 * c;
    if (R.consistency_weight) v += R.consistency_weight * (1 - st.repeat_consistency);
    const P = st.problems;
    return [+P.includes("balance"), +P.includes("ab_share"), P.length, +(st.balance > R.balance_tol), v];
  };
  let cur = [...labels], cs = key(cur);
  const n = cur.length;
  for (let r = 0; r < rounds; r++) {
    let best = null;
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j <= Math.min(n, i + maxLen); j++)
        for (const y of LAB) {
          if (cur.slice(i, j).every((x) => x === y)) continue;
          const cand = [...cur.slice(0, i), ...Array(j - i).fill(y), ...cur.slice(j)];
          const c = key(cand);
          if (lexLt(c, cs) && (best === null || lexLt(c, best[0]))) best = [c, cand];
        }
    if (best === null) break;
    [cs, cur] = best;
  }
  return cur;
}

const key = (st) => [st.problems.length, st.balance + 0.3 * st.half_balance];

function search(song, pAb, R, adjusted) {
  let res = null, cur = R;
  for (let k = 0; k < R.max_attempts; k++) {
    const lab = repair(song, tune(song, pAb, cur), cur);
    const st = describe(song, lab, R);
    if (res === null || lt(key(st), key(res.stats))) res = { labels: lab, stats: st, method: k ? "dp+adjust" : "dp" };
    if (!st.problems.length) break;
    let next = { ...cur };
    for (const p of st.problems) {
      next = { ...next, ...ESCALATE[p](next, sum(song.dur)) };
      if (!adjusted.includes(p)) adjusted.push(p);
    }
    cur = next;
  }
  return res;
}

/** Returns {labels, stats, method, adjusted, relaxed}. pAb: P(both sing this line) per line, from
 *  the chorus model. When a check fails, the costs behind it are raised and the search runs again
 *  (`adjusted` lists those checks); if that is not enough, the minimum turn length is lowered and
 *  `relaxed` gives the values actually used. */
export function arrange(song, pAb, R = RULES) {
  R = { ...RULES, ...R };
  const adjusted = [];
  let res = search(song, pAb, R, adjusted), used = R, Rr = R;
  for (let k = 0; k < 2 && res.stats.problems.length; k++) {
    Rr = { ...Rr, ...RELAX(Rr) };
    const r2 = search(song, pAb, Rr, adjusted);
    if (r2.stats.problems.length < res.stats.problems.length) { res = { ...r2, method: "dp+relax" }; used = Rr; }
  }
  res.relaxed = used === R ? null : { min_solo_s: used.min_solo_s, min_ab_s: used.min_ab_s };
  if (res.stats.problems.length) {
    const t = template(song, pAb);
    const ts = describe(song, t, R);
    if (ts.problems.length < res.stats.problems.length) res = { labels: t, stats: ts, method: "template", relaxed: null };
  }
  if (res.stats.problems.includes("balance")) {
    const Rb = res.method === "template" ? R : used;
    const lab = rebalance(song, res.labels, Rb);
    const st = describe(song, lab, Rb);
    if (!st.problems.includes("balance") || st.balance < res.stats.balance) {
      res = { labels: lab, stats: st, method: res.method + "+rebalance",
        relaxed: Rb === R ? null : { min_solo_s: Rb.min_solo_s, min_ab_s: Rb.min_ab_s } };
      if (!adjusted.includes("balance")) adjusted.push("balance");
    }
  }
  res.adjusted = adjusted;
  return res;
}
