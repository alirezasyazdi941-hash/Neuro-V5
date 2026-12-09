// Character-level neural language model (Bengio-style MLP), trained from scratch with analytic gradients + Adam.
//   ctx(32 chars) -> embeddings(24) -> concat(768) -> tanh(H=160) -> softmax(vocab). Generation = temperature/top-k sampling.
import { Adam, mulberry32, shuffleInPlace, yieldToUI } from './optim.js';
import { encodeFloat32, decodeFloat32 } from './learned-projection.js';
export const GEN = { C: 32, E: 24, H: 160 };
export class CharLM {
  constructor(s = {}) {
    Object.assign(this, GEN); const { C, E, H } = this;
    this.chars = s.chars || []; this.V = this.chars.length + 1; this.idx = new Map(this.chars.map((c, i) => [c, i + 1]));
    this.oW1 = this.V * E; this.ob1 = this.oW1 + C * E * H; this.oW2 = this.ob1 + H; this.ob2 = this.oW2 + H * this.V;
    this.P = s.P ? decodeFloat32(s.P) : this._init(); this.trained = !!s.trained; this.steps = s.steps || 0; this.report = s.report || null;
  }
  _init() {
    const { C, E, H, V } = this, P = new Float32Array(this.ob2 + V), r = mulberry32(5);
    for (let i = 0; i < P.length; i++) P[i] = (r() - .5) * 2 * (i < this.oW1 ? .3 : i < this.ob1 ? Math.sqrt(3 / (C * E)) : i < this.oW2 ? 0 : i < this.ob2 ? Math.sqrt(3 / H) : 0);
    return P;
  }
  get params() { return this.P.length; }
  ids(text) { return [...text].map(c => this.idx.get(c) || 0); }
  fwd(ctx) {
    const { C, E, H, V, P } = this, x = new Float32Array(C * E), h = new Float32Array(H), z = new Float32Array(V);
    for (let c = 0; c < C; c++) for (let e = 0; e < E; e++) x[c * E + e] = P[ctx[c] * E + e];
    for (let j = 0; j < H; j++) h[j] = P[this.ob1 + j];
    for (let i = 0; i < C * E; i++) { const xi = x[i], o = this.oW1 + i * H; for (let j = 0; j < H; j++) h[j] += xi * P[o + j]; }
    for (let j = 0; j < H; j++) h[j] = Math.tanh(h[j]);
    for (let v = 0; v < V; v++) z[v] = P[this.ob2 + v];
    for (let j = 0; j < H; j++) { const hj = h[j], o = this.oW2 + j * V; for (let v = 0; v < V; v++) z[v] += hj * P[o + v]; }
    return { x, h, z };
  }
  // S = [{c: ctx ids, t: target id}] -> mean cross-entropy and its analytic gradient over every parameter.
  lossGrad(S) {
    const { C, E, H, V, P } = this, g = new Float32Array(P.length); let loss = 0;
    for (const { c, t } of S) {
      const { x, h, z } = this.fwd(c); let m = -Infinity; for (const v of z) if (v > m) m = v;
      const p = new Float32Array(V); let s = 0; for (let v = 0; v < V; v++) { p[v] = Math.exp(z[v] - m); s += p[v]; }
      for (let v = 0; v < V; v++) p[v] /= s; loss -= Math.log(Math.max(p[t], 1e-12)); p[t] -= 1;
      for (let v = 0; v < V; v++) g[this.ob2 + v] += p[v];
      const dh = new Float32Array(H);
      for (let j = 0; j < H; j++) { const o = this.oW2 + j * V; let a = 0; for (let v = 0; v < V; v++) { g[o + v] += h[j] * p[v]; a += P[o + v] * p[v]; } dh[j] = a * (1 - h[j] * h[j]); g[this.ob1 + j] += dh[j]; }
      for (let i = 0; i < C * E; i++) { const o = this.oW1 + i * H; let a = 0; for (let j = 0; j < H; j++) { g[o + j] += x[i] * dh[j]; a += P[o + j] * dh[j]; } g[c[(i / E) | 0] * E + (i % E)] += a; }
    }
    for (let i = 0; i < g.length; i++) g[i] /= S.length; return { loss: loss / S.length, g };
  }
  samples(text) { const ids = this.ids(text); return ids.map((t, i) => ({ c: Array.from({ length: this.C }, (_, k) => ids[i - this.C + k] ?? 0), t })); }
  evalLoss(text, cap = 1500) { const S = this.samples(text), step = Math.max(1, Math.floor(S.length / cap)), sub = S.filter((_, i) => i % step === 0); return sub.length ? this.lossGrad(sub).loss : NaN; }
  // Train a NEW model on `text` (vocabulary = characters of the corpus). Last ~10% of lines are held out for perplexity.
  static async train(text, { epochs = 12, lr = 0.004, batchSize = 32, maxSteps = 120, seed = 3, onEpoch } = {}) {
    const lines = text.split('\n'), nVal = lines.length >= 40 ? Math.round(lines.length * .1) : 0, valText = lines.slice(lines.length - nVal).join('\n'), trText = lines.slice(0, lines.length - nVal).join('\n') + '\n';
    const lm = new CharLM({ chars: [...new Set(text)].filter(c => c !== '\0').sort() }), rand = mulberry32(seed), opt = new Adam(lm.P.length, { lr }), S = lm.samples(trText), hist = []; let steps = 0;
    for (let ep = 1; ep <= epochs; ep++) {
      const order = shuffleInPlace(S.map((_, i) => i), rand); let tl = 0, nb = 0;
      for (let s = 0; s + batchSize <= order.length && nb < maxSteps; s += batchSize, nb++) { const { loss, g } = lm.lossGrad(order.slice(s, s + batchSize).map(i => S[i])); opt.step(lm.P, g); tl += loss; steps++; if (nb % 20 === 19) await yieldToUI(); }
      const val = nVal ? lm.evalLoss(valText) : NaN; hist.push({ epoch: ep, train: tl / Math.max(1, nb), val });
      if (onEpoch) onEpoch({ phase: 'generator', epoch: ep, epochs, train: tl / Math.max(1, nb), val }); await yieldToUI();
    }
    lm.trained = true; lm.steps = steps; const last = hist.at(-1);
    lm.report = { params: lm.P.length, vocab: lm.V, chars: text.length, steps, epochs, history: hist, trainPpl: Math.exp(last.train), valPpl: Number.isFinite(last.val) ? Math.exp(last.val) : null, uniformPpl: lm.V - 1 };
    return lm;
  }
  gen(prompt, { max = 160, temp = .6, topK = 6, seed = Date.now() } = {}) {
    const r = mulberry32(seed), ids = this.ids(prompt), ctx = Array.from({ length: this.C }, (_, k) => ids[ids.length - this.C + k] ?? 0), out = [];
    for (let n = 0; n < max; n++) {
      const { z } = this.fwd(ctx), ord = [...z.keys()].filter(v => v > 0).sort((a, b) => z[b] - z[a]).slice(0, topK); if (!ord.length) break;
      const w = ord.map(v => Math.exp((z[v] - z[ord[0]]) / temp)); let u = r() * w.reduce((a, b) => a + b), pick = ord[0];
      for (let q = 0; q < ord.length; q++) { u -= w[q]; if (u <= 0) { pick = ord[q]; break; } }
      const ch = this.chars[pick - 1]; if (ch === '\n') break; out.push(ch); ctx.shift(); ctx.push(pick);
    }
    return out.join('');
  }
  // v5 RAG decoding ("neural cache"): the mixture p = (1-λ)·p_LM + λ·onehot(next char of the retrieved document) keeps the output faithful
  // to the evidence; the LM supplies termination/format. temp<=0 => greedy.
  genCopy(prompt, doc, { lambda = .85, max = 240, temp = 0, seed = 1 } = {}) {
    const r = mulberry32(seed), ids = this.ids(prompt), ctx = Array.from({ length: this.C }, (_, k) => ids[ids.length - this.C + k] ?? 0), D = [...doc], out = []; let pos = 0;
    for (let n = 0; n < max; n++) {
      const { z } = this.fwd(ctx), t = temp > 0 ? temp : 1, p = new Float64Array(this.V); let m = -Infinity, s = 0;
      for (let v = 1; v < this.V; v++) if (z[v] > m) m = z[v];
      for (let v = 1; v < this.V; v++) { p[v] = Math.exp((z[v] - m) / t); s += p[v]; }
      for (let v = 1; v < this.V; v++) p[v] = (p[v] / s) * (1 - lambda);
      const cand = pos < D.length ? D[pos] : '\n', ci = this.idx.get(cand); if (ci) p[ci] += lambda;
      let pick = 1; if (temp > 0) { let u = r(); for (let v = 1; v < this.V; v++) { u -= p[v]; if (u <= 0) { pick = v; break; } } } else for (let v = 2; v < this.V; v++) if (p[v] > p[pick]) pick = v;
      const ch = this.chars[pick - 1]; if (ch === '\n') break; out.push(ch); ctx.shift(); ctx.push(pick);
      if (ch === cand) pos++; else { const tail = out.slice(-3).join(''), at = tail.length === 3 ? D.join('').indexOf(tail) : -1; if (at >= 0) pos = at + 3; }
    }
    return out.join('');
  }
  toJSON() { return { chars: this.chars, P: this.trained ? encodeFloat32(this.P) : null, trained: this.trained, steps: this.steps, report: this.report ? { ...this.report, history: this.report.history.slice(-60) } : null }; }
}
