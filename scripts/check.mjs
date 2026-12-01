// Parity check: the JS port must give the same features and arrangements as duet/arrange.py.
//   node scripts/check.mjs <reference.json from scripts/dump_reference.py>
import { readFileSync } from "node:fs";
import { prep, features, boundaryFeatures, arrange, RULES } from "../web/arranger.js";

const ref = JSON.parse(readFileSync(process.argv[2], "utf8"));
const R = { ...RULES, switch_base_rate: ref.switch_base_rate ?? RULES.switch_base_rate };
// Math.log and numpy's log can differ in the last bit, so a near-tie in the search may go the
// other way; such a song still has to pass every rule.
let worstX = 0, worstXs = 0, nanMismatch = 0, same = 0, valid = 0, n = 0;
for (const s of ref.songs) {
  const song = prep(s.texts, s.times, s.sections, s.lang, ref.chars_per_s);
  const X = features(song), F = X.length / s.texts.length;
  s.X.forEach((row, i) => row.forEach((v, k) => { worstX = Math.max(worstX, Math.abs(v - X[i * F + k])); }));
  if (s.Xs) {
    const Xs = boundaryFeatures(song, X), W = s.Xs.length ? Xs.length / s.Xs.length : 0;
    s.Xs.forEach((row, i) => row.forEach((v, k) => {
      const w = Xs[i * W + k];
      if ((v === null) !== Number.isNaN(w)) nanMismatch++;
      else if (v !== null) worstXs = Math.max(worstXs, Math.abs(v - w));
    }));
    song.p_sw = s.p_sw;
  }
  const res = arrange(song, s.p, R);
  const ok = res.labels.every((l, i) => l === s.labels[i]) && res.method === s.method;
  same += ok; n++;
  valid += ok || (!res.stats.problems.length && res.stats.balance <= R.balance_tol);
  if (!ok) console.log("differs:", n - 1, res.method, s.method, res.stats.balance.toFixed(4), s.balance.toFixed(4),
    res.labels.filter((l, i) => l !== s.labels[i]).length, "lines");
}
console.log(`max |feature diff| ${worstX.toExponential(2)}; max |switch feature diff| ${worstXs.toExponential(2)}` +
  ` (missing-value mismatches ${nanMismatch}); identical arrangements ${same}/${n}; valid ${valid}/${n}`);
process.exit(worstX < 1e-5 && worstXs < 1e-4 && !nanMismatch && valid === n && same >= 0.9 * n ? 0 : 1);
