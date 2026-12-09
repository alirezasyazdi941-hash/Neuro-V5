// Evaluation metrics for probabilistic predictions.
const EPS = 1e-12;
export function binaryMetrics(probs, labels, bins = 10) {
  const n = probs.length;
  if (!n) return { n: 0, logLoss: NaN, brier: NaN, accuracy: NaN, ece: NaN };
  let logLoss = 0, brier = 0, correct = 0;
  const bucket = Array.from({ length: bins }, () => ({ count: 0, conf: 0, hit: 0 }));
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - EPS, Math.max(EPS, probs[i])), y = labels[i];
    logLoss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    brier += (p - y) ** 2;
    if ((p >= 0.5 ? 1 : 0) === y) correct++;
    const b = bucket[Math.min(bins - 1, Math.floor(p * bins))];
    b.count++; b.conf += p; b.hit += y;
  }
  // Expected Calibration Error: weighted gap between stated confidence and observed accuracy.
  let ece = 0;
  for (const b of bucket) if (b.count) ece += (b.count / n) * Math.abs(b.conf / b.count - b.hit / b.count);
  return { n, logLoss: logLoss / n, brier: brier / n, accuracy: correct / n, ece };
}
