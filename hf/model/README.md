---
license: mit
language:
- zh
- ja
library_name: onnx
tags:
- lyrics
- duet
- karaoke
- tabular-classification
- onnx
---

# Duet Arranger: chorus model

Scores each lyric line for "both singers sing here" (AB). The model is part of
[Duet Arranger](https://github.com/Hikari-Tsai/duet-arranger), which splits a solo song into a
two-singer duet for KTV subtitles. A dynamic-programming search then balances the singers.

- **Web app:** https://hikari-tsai.github.io/duet-arranger/ · https://huggingface.co/spaces/aaatmy/duet-arranger
- **Files:**
  - `chorus.onnx`: scikit-learn `HistGradientBoostingClassifier` converted with skl2onnx (opset 15, `ai.onnx.ml` TreeEnsembleClassifier).
  - `config.json`: feature order, characters per second used for lyrics without timing, and cross-validation results.

## Input / output
- **Input:** `X`, float32 `[n_lines, 23]`. Features are computed from the lyrics and the line timing; no audio is needed. Use `features()` in [`web/arranger.js`](https://github.com/Hikari-Tsai/duet-arranger/blob/main/web/arranger.js) or the [Python reference](https://github.com/Hikari-Tsai/duet-arranger/blob/main/python/arrange.py) to compute them.
- **Output:** `probabilities`, `[n_lines, 2]`. Column 1 is P(line is sung by both).

## Training data and evaluation
- **Training data:** 350 real duet songs, mostly Mandarin with some Japanese. Line labels (A / B / AB) come from an automatic audio pipeline: vocal separation, speaker clustering, chorus detection and LLM revision. About 84% of these labels are correct on hand-checked songs. 30% of the songs are also included with their timing removed.
- **Evaluation:** 5-fold cross-validation on 22 duets whose lines were checked by hand. Test songs are never in the training data.

| Input | AUC (chorus) |
|---|---|
| lyrics + timing | 0.799 |
| lyrics only | 0.786 |

No lyrics, audio or training data are distributed with this model.

All experiments, in Traditional Chinese: audio labelling pipeline, lyrics-only models (human vs automatic labels), active learning, arranger evaluation and stress test. See [EXPERIMENTS.md](EXPERIMENTS.md); the numbers are in `results/`.

## Usage (Python)
`python/` in this repo (and in GitHub) is the full arranger: features, the balanced
dynamic-programming search with automatic adjustment, and subtitle readers and writers.

```bash
pip install numpy onnxruntime huggingface_hub
python python/arrange.py run song.lrc -o song.duet.ass    # .lrc .srt .ass .txt .json
```

## Usage (onnxruntime-web)
```js
const s = await ort.InferenceSession.create("https://huggingface.co/aaatmy/duet-arranger/resolve/main/chorus.onnx");
const out = await s.run({ X: new ort.Tensor("float32", X, [n, 23]) });
const pAB = i => out.probabilities.data[i * 2 + 1];
```
