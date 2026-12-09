// Trainable linear projection on top of the 256-d hashed lexical vector.
//   z = normalize(W · x),  W starts as the identity => an untrained model behaves exactly like the hash embedding.
// Trained with a contrastive InfoNCE loss (query vs. its document, other documents in the batch are negatives),
// Adam, mini-batches, epochs, early stopping on a held-out set, and an L2 pull toward the identity matrix.
import { DIMENSIONS } from './embedding.js';
import { Adam, mulberry32, shuffleInPlace, yieldToUI } from './optim.js';

const identity = n => { const W = new Float32Array(n * n); for (let i = 0; i < n; i++) W[i * n + i] = 1; return W; };
const nonzero = x => { const idx = []; for (let k = 0; k < x.length; k++) if (x[k] !== 0) idx.push(k); return idx; };

export function encodeFloat32(array) {
  const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength); let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
export function decodeFloat32(text) {
  const s = atob(text), bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export class LearnedProjection {
  constructor({ dim = DIMENSIONS, W = null, version = 0, steps = 0 } = {}) {
    this.dim = dim; this.W = W ? Float32Array.from(W) : identity(dim); this.version = version; this.steps = steps;
  }
  get active() { return this.version > 0; }
  forward(x, W = this.W) {
    const n = this.dim, nz = nonzero(x), u = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = 0; const row = i * n; for (const k of nz) s += W[row + k] * x[k]; u[i] = s; }
    return { u, nz };
  }
  project(x) {
    const { u } = this.forward(x); let norm = 0; for (const v of u) norm += v * v; norm = Math.sqrt(norm) || 1;
    const z = new Float32Array(this.dim); for (let i = 0; i < this.dim; i++) z[i] = u[i] / norm; return z;
  }
  // InfoNCE over a batch. Q[i] and D[i] are a positive pair; docIds mark identical documents so they are never used as negatives.
  lossAndGrad(Q, D, docIds, { tau = 0.1, lambda = 0 } = {}) {
    const n = this.dim, B = Q.length, W = this.W;
    const fq = Q.map(x => this.forward(x)), fd = D.map(x => this.forward(x));
    const unit = f => { let norm = 0; for (const v of f.u) norm += v * v; norm = Math.sqrt(norm) || 1; return { z: f.u.map(v => v / norm), norm }; };
    const uq = fq.map(unit), ud = fd.map(unit);
    const dQ = uq.map(() => new Float64Array(n)), dD = ud.map(() => new Float64Array(n));
    let loss = 0;
    for (let i = 0; i < B; i++) {
      const logits = new Float64Array(B).fill(-Infinity); let max = -Infinity;
      for (let j = 0; j < B; j++) {
        if (j !== i && docIds[i] === docIds[j]) continue;
        let s = 0; for (let k = 0; k < n; k++) s += uq[i].z[k] * ud[j].z[k];
        logits[j] = s / tau; if (logits[j] > max) max = logits[j];
      }
      let sum = 0; const p = new Float64Array(B);
      for (let j = 0; j < B; j++) if (logits[j] > -Infinity) { p[j] = Math.exp(logits[j] - max); sum += p[j]; }
      for (let j = 0; j < B; j++) p[j] /= sum;
      loss += -Math.log(Math.max(p[i], 1e-12)) / B;
      for (let j = 0; j < B; j++) {
        if (logits[j] === -Infinity) continue;
        const ds = (p[j] - (j === i ? 1 : 0)) / B / tau;
        for (let k = 0; k < n; k++) { dQ[i][k] += ds * ud[j].z[k]; dD[j][k] += ds * uq[i].z[k]; }
      }
    }
    // Back through the normalisation:  du = (g - (g·z) z) / ||u||,  then dW += du ⊗ x (sparse in x).
    const grad = new Float32Array(n * n);
    const back = (g, u, f, x) => {
      let dot = 0; for (let k = 0; k < n; k++) dot += g[k] * u.z[k];
      for (let i = 0; i < n; i++) {
        const du = (g[i] - dot * u.z[i]) / u.norm; if (du === 0) continue;
        const row = i * n; for (const k of f.nz) grad[row + k] += du * x[k];
      }
    };
    for (let i = 0; i < B; i++) { back(dQ[i], uq[i], fq[i], Q[i]); back(dD[i], ud[i], fd[i], D[i]); }
    if (lambda) for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) {
      const idx = i * n + k, diff = W[idx] - (i === k ? 1 : 0); loss += 0.5 * lambda * diff * diff; grad[idx] += lambda * diff;
    }
    return { loss, grad };
  }
  // Retrieval quality of queries against a candidate document pool, with the CURRENT weights.
  evaluate(val, tau = 0.1) {
    if (!val || !val.queries.length) return null;
    const docs = val.docs.map(d => this.project(d.vec)), ids = val.docs.map(d => d.id);
    let rr = 0, hit1 = 0;
    for (const q of val.queries) {
      const z = this.project(q.vec); const scores = docs.map(d => { let s = 0; for (let k = 0; k < this.dim; k++) s += z[k] * d[k]; return s; });
      const target = ids.indexOf(q.doc), ts = scores[target]; let rank = 1;
      for (let j = 0; j < scores.length; j++) if (j !== target && scores[j] > ts) rank++;
      rr += 1 / rank; if (rank === 1) hit1++;
    }
    const batch = val.queries, loss = this.lossAndGrad(batch.map(q => q.vec), batch.map(q => val.docs[ids.indexOf(q.doc)].vec), batch.map(q => q.doc), { tau }).loss;
    return { mrr: rr / val.queries.length, recall1: hit1 / val.queries.length, loss, n: val.queries.length, pool: val.docs.length };
  }
  // train: array of {q,d,doc} OR a function (epoch, rand) => such an array (fresh augmentations each epoch).
  async fit(train, val, { epochs = 40, lr = 0.003, batchSize = 16, tau = 0.1, lambda = 0.001, patience = 8, seed = 11, onEpoch } = {}) {
    const rand = mulberry32(seed), W0 = this.W.slice(), baseline = this.evaluate(val, tau), opt = new Adam(this.dim * this.dim, { lr });
    let best = { score: Infinity, W: this.W.slice(), epoch: 0 }, bad = 0; const history = []; let ran = 0, steps = 0;
    for (let epoch = 1; epoch <= epochs; epoch++) {
      const pairs = shuffleInPlace([...(typeof train === 'function' ? train(epoch, rand) : train)], rand); let trainLoss = 0, batches = 0;
      for (let s = 0; s + 1 < pairs.length || s === 0; s += batchSize) {
        const b = pairs.slice(s, s + batchSize); if (b.length < 2) break;
        const { loss, grad } = this.lossAndGrad(b.map(p => p.q), b.map(p => p.d), b.map(p => p.doc), { tau, lambda });
        opt.step(this.W, grad); trainLoss += loss; batches++; steps++;
      }
      trainLoss /= Math.max(1, batches); const ev = this.evaluate(val, tau);
      history.push({ epoch, train: trainLoss, val: ev ? ev.loss : NaN }); ran = epoch;
      const track = ev ? ev.loss : trainLoss;
      if (track < best.score - 1e-5) { best = { score: track, W: this.W.slice(), epoch }; bad = 0; } else if (++bad >= patience) break;
      if (onEpoch) onEpoch({ phase: 'embedder', epoch, epochs, train: trainLoss, val: ev ? ev.loss : NaN });
      if (epoch % 2 === 0) await yieldToUI();
    }
    this.W.set(best.W);
    const after = this.evaluate(val, tau);
    let drift = 0; for (let i = 0; i < this.W.length; i++) drift += (this.W[i] - W0[i]) ** 2;
    const report = { epochsRun: ran, bestEpoch: best.epoch, steps, history, baseline, after, drift: Math.sqrt(drift), validated: !!val };
    // Adopt only with held-out evidence of improvement; otherwise roll back to the weights we started with.
    const improved = after && baseline && (after.mrr > baseline.mrr + 0.005 || (after.mrr >= baseline.mrr && after.loss < baseline.loss * 0.95));
    report.adopted = !!improved;
    report.verdict = !val ? 'پذیرفته نشد: برای اعتبارسنجی حداقل ۱۲ سند/واقعیت لازم است.' : improved ? 'پذیرفته شد: بازیابی روی اسناد کنار گذاشته‌شده بهتر شد.' : 'پذیرفته نشد: بهبود معتبری روی اسناد کنار گذاشته‌شده دیده نشد؛ وزن‌ها برگشت داده شدند.';
    if (report.adopted) { this.version++; this.steps += steps; } else this.W.set(W0);
    return report;
  }
  toJSON() { return { dim: this.dim, version: this.version, steps: this.steps, W: this.version > 0 ? encodeFloat32(this.W) : null }; }
  static fromJSON(state) { if (!state || (state.dim || 256) !== DIMENSIONS) return new LearnedProjection(); /* old 256-d weights cannot be reused */ return new LearnedProjection({ dim: state.dim, version: state.version || 0, steps: state.steps || 0, W: state.W ? decodeFloat32(state.W) : null }); }
  reset() { this.W = identity(this.dim); this.version = 0; this.steps = 0; }
}
