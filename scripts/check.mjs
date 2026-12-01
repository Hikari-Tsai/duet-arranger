// Parity check: the JS port must give the same features and arrangements as duet/arrange.py.
//   node scripts/check.mjs <reference.json from scripts/dump_reference.py>
import { readFileSync } from "node:fs";
import { prep, features, arrange, RULES } from "../web/arranger.js";

const ref = JSON.parse(readFileSync(process.argv[2], "utf8"));
// Math.log and numpy's log can differ in the last bit, so a near-tie in the search may go the
// other way; such a song still has to pass every rule.
let worstX = 0, same = 0, valid = 0, n = 0;
for (const s of ref.songs) {
  const song = prep(s.texts, s.times, s.sections, s.lang, ref.chars_per_s);
  const X = features(song), F = X.length / s.texts.length;
  s.X.forEach((row, i) => row.forEach((v, k) => { worstX = Math.max(worstX, Math.abs(v - X[i * F + k])); }));
  const res = arrange(song, s.p, RULES);
  const ok = res.labels.every((l, i) => l === s.labels[i]) && res.method === s.method;
  same += ok; n++;
  valid += ok || (!res.stats.problems.length && res.stats.balance <= RULES.balance_tol);
  if (!ok) console.log("differs:", n - 1, res.method, s.method, res.stats.balance.toFixed(4), s.balance.toFixed(4),
    res.labels.filter((l, i) => l !== s.labels[i]).length, "lines");
}
console.log(`max |feature diff| ${worstX.toExponential(2)}; identical arrangements ${same}/${n}; valid ${valid}/${n}`);
process.exit(worstX < 1e-5 && valid === n && same >= 0.9 * n ? 0 : 1);
