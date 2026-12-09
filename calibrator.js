// Learned confidence calibrator: logistic regression trained with mini-batch Adam.
// It replaces the hand-written confidence formula ONLY when it beats that formula on held-out data.
import { Adam, mulberry32, shuffleInPlace, yieldToUI } from './optim.js';
import { binaryMetrics } from './metrics.js';

export const FEATURE_NAMES = ['raw_confidence', 'strategy_success', 'is_retrieval', 'is_recall', 'is_ast', 'is_math_domain'];
export const featureVector = (candidate, domain) => [
  candidate.confidence, candidate.estimatedSuccess,
  candidate.kind === 'retrieval' ? 1 : 0, candidate.kind === 'recall' ? 1 : 0, candidate.kind === 'ast' ? 1 : 0,
  domain === 'math' ? 1 : 0
];
const sigmoid = z => 1 / (1 + Math.exp(-z));
const MIN_SAMPLES = 20, MIN_PER_CLASS = 4, MIN_FOR_VALIDATION = 30;

// Binary cross-entropy + L2 on weights. Returns loss and analytic gradients (used by the gradient-check test).
export function bceLossAndGrad(X, y, w, b, l2 = 0) {
  const n = X.length, gw = new Float64Array(w.length);
  let gb = 0, loss = 0;
  for (let i = 0; i < n; i++) {
    let z = b; for (let j = 0; j < w.length; j++) z += w[j] * X[i][j];
    const p = sigmoid(z), err = p - y[i];
    loss += -(y[i] * Math.log(Math.max(p, 1e-12)) + (1 - y[i]) * Math.log(Math.max(1 - p, 1e-12)));
    for (let j = 0; j < w.length; j++) gw[j] += err * X[i][j] / n;
    gb += err / n;
  }
  loss /= n;
  for (let j = 0; j < w.length; j++) { loss += 0.5 * l2 * w[j] * w[j]; gw[j] += l2 * w[j]; }
  return { loss, gw, gb };
}

export class LogisticCalibrator {
  constructor(state = {}) {
    const d = FEATURE_NAMES.length;
    this.w = Array.from(state.w || new Array(d).fill(0));
    this.b = state.b ?? 0;
    this.mean = state.mean || new Array(d).fill(0);
    this.std = state.std || new Array(d).fill(1);
    this.adopted = !!state.adopted;
    this.samples = state.samples || 0;
    this.epochs = state.epochs || 0;
  }
  standardize(x) { return x.map((v, j) => (v - this.mean[j]) / this.std[j]); }
  predict(x) { const s = this.standardize(x); let z = this.b; for (let j = 0; j < s.length; j++) z += this.w[j] * s[j]; return sigmoid(z); }
  toJSON() { return { w: this.w, b: this.b, mean: this.mean, std: this.std, adopted: this.adopted, samples: this.samples, epochs: this.epochs }; }
  reset() { Object.assign(this, new LogisticCalibrator()); }

  // examples: [{x:number[], y:0|1, h:number}] where h is the heuristic confidence shown at the time.
  async fit(examples, { epochs = 150, lr = 0.05, batchSize = 16, l2 = 0.01, patience = 25, seed = 7, onEpoch } = {}) {
    const n = examples.length, pos = examples.filter(e => e.y === 1).length, neg = n - pos;
    if (n < MIN_SAMPLES || pos < MIN_PER_CLASS || neg < MIN_PER_CLASS)
      return { skipped: true, reason: `داده بازخورد کافی نیست (حداقل ${MIN_SAMPLES} نمونه و ${MIN_PER_CLASS} نمونه از هر کلاس لازم است؛ اکنون ${n} نمونه: ${pos} درست، ${neg} غلط).` };
    const rand = mulberry32(seed), data = shuffleInPlace([...examples], rand);
    const nVal = n >= MIN_FOR_VALIDATION ? Math.max(6, Math.round(n * 0.2)) : 0;
    const val = data.slice(0, nVal), train = data.slice(nVal);
    const d = FEATURE_NAMES.length, mean = new Array(d).fill(0), std = new Array(d).fill(0);
    for (const e of train) e.x.forEach((v, j) => (mean[j] += v / train.length));
    for (const e of train) e.x.forEach((v, j) => (std[j] += (v - mean[j]) ** 2 / train.length));
    for (let j = 0; j < d; j++) std[j] = Math.sqrt(std[j]) < 1e-6 ? 1 : Math.sqrt(std[j]);
    const prep = list => ({ X: list.map(e => e.x.map((v, j) => (v - mean[j]) / std[j])), y: list.map(e => e.y) });
    const T = prep(train), V = prep(val);
    const params = new Float64Array(d + 1), opt = new Adam(d + 1, { lr });
    const evalLoss = (S, off = 0) => (S.X.length ? bceLossAndGrad(S.X, S.y, params.subarray(0, d), params[d], 0).loss : NaN);
    const history = []; let best = { loss: Infinity, params: params.slice(), epoch: 0 }, bad = 0, ran = 0;
    for (let epoch = 1; epoch <= epochs; epoch++) {
      const order = shuffleInPlace(train.map((_, i) => i), rand);
      for (let s = 0; s < order.length; s += batchSize) {
        const idx = order.slice(s, s + batchSize);
        const { gw, gb } = bceLossAndGrad(idx.map(i => T.X[i]), idx.map(i => T.y[i]), params.subarray(0, d), params[d], l2);
        const grads = new Float64Array(d + 1); grads.set(gw); grads[d] = gb;
        opt.step(params, grads);
      }
      const trainLoss = evalLoss(T), valLoss = nVal ? evalLoss(V) : NaN, track = nVal ? valLoss : trainLoss;
      history.push({ epoch, train: trainLoss, val: valLoss }); ran = epoch;
      if (track < best.loss - 1e-5) { best = { loss: track, params: params.slice(), epoch }; bad = 0; } else if (++bad >= patience) break;
      if (onEpoch) onEpoch({ phase: 'calibrator', epoch, epochs, train: trainLoss, val: valLoss });
      if (epoch % 10 === 0) await yieldToUI();
    }
    params.set(best.params);
    const heurProbs = list => list.map(e => e.h ?? e.x[0]);
    let report = { skipped: false, n, nTrain: train.length, nVal, epochsRun: ran, bestEpoch: best.epoch, history, validated: nVal > 0 };
    const candidate = new LogisticCalibrator({ w: Array.from(params.subarray(0, d)), b: params[d], mean, std, samples: n, epochs: ran });
    const evalOn = list => ({
      heuristic: binaryMetrics(heurProbs(list), list.map(e => e.y)),
      learned: binaryMetrics(list.map(e => candidate.predict(e.x)), list.map(e => e.y))
    });
    if (nVal) {
      report.heldOut = evalOn(val);
      candidate.adopted = report.heldOut.learned.logLoss < report.heldOut.heuristic.logLoss;
      report.verdict = candidate.adopted ? 'پذیرفته شد: روی داده کنار گذاشته‌شده بهتر از فرمول دست‌ساز است.' : 'پذیرفته نشد: روی داده کنار گذاشته‌شده از فرمول دست‌ساز بهتر نبود.';
    } else {
      report.trainSet = evalOn(train); candidate.adopted = false;
      report.verdict = 'پذیرفته نشد: برای اعتبارسنجی معتبر حداقل ۳۰ نمونه بازخورد لازم است.';
    }
    report.weights = FEATURE_NAMES.map((name, j) => ({ name, w: candidate.w[j] }));
    return { skipped: false, calibrator: candidate, report };
  }
}
