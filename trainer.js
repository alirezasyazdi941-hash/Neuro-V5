// Orchestrates gradient training of the two learned components from the agent's own data.
//   1. Calibrator  : (features of an answer) -> P(answer is correct), labels = user feedback.
//   2. Projection  : contrastive (query, fact) pairs = supervised user pairs + self-supervised word-dropout queries.
import { embed } from './embedding.js';
import { tokenize, normalize } from './text.js';
import { mulberry32, shuffleInPlace } from './optim.js';
import { CharLM } from './generator.js';

const MIN_DOCS_FOR_VALIDATION = 12;
export function collectDocuments(agent) {
  const seen = new Map(), add = text => { const t = String(text || '').trim(), k = normalize(t); if (t && tokenize(t).length >= 2 && !seen.has(k)) seen.set(k, t); };
  agent.knowledge.forEach(add);
  agent.memory.episodic.filter(m => m.source !== 'noise').forEach(m => add(m.text));
  agent.memory.semantic.forEach(m => (m.members || [m.text]).forEach(add));
  agent.learning.pairLog.forEach(p => add(p.d));
  return [...seen.entries()].map(([id, text]) => ({ id, text }));
}
// Word-dropout query: keep ~60% of the tokens (at least one, at most all-but-one when possible).
export function augment(text, rand) {
  const tokens = tokenize(text); if (tokens.length < 2) return text;
  const keep = Math.max(1, Math.min(tokens.length - 1, Math.round(tokens.length * 0.6)));
  const picked = new Set(shuffleInPlace(tokens.map((_, i) => i), rand).slice(0, keep));
  return tokens.filter((_, i) => picked.has(i)).join(' ');
}

export async function trainAgent(agent, { epochs = 40, lr = 0.003, batchSize = 16, lambda = 0.001, calibEpochs = 150, calibLr = 0.05, seed = 7, onProgress } = {}) {
  const L = agent.learning, report = { startedAt: new Date().toISOString(), params: { epochs, lr, batchSize, lambda, calibEpochs, calibLr, seed }, calibrator: null, embedder: null };

  // ---- 1) calibrator ----
  const cal = await L.calibrator.fit(L.calibLog, { epochs: calibEpochs, lr: calibLr, seed, onEpoch: onProgress });
  if (cal.skipped) report.calibrator = { skipped: true, reason: cal.reason };
  else { report.calibrator = cal.report; Object.assign(L.calibrator, cal.calibrator.toJSON()); }

  // ---- 2) projection ----
  const docs = collectDocuments(agent), rand = mulberry32(seed + 1);
  if (docs.length < 4) { report.embedder = { skipped: true, reason: `اسناد کافی نیست (${docs.length} سند؛ حداقل ۴ سند برای آموزش و ۱۲ سند برای اعتبارسنجی).` }; }
  else {
    const order = shuffleInPlace([...docs], mulberry32(seed + 2)), nVal = docs.length >= MIN_DOCS_FOR_VALIDATION ? Math.max(3, Math.round(docs.length * 0.2)) : 0;
    const valDocs = order.slice(0, nVal), trainDocs = order.slice(nVal), valIds = new Set(valDocs.map(d => d.id));
    const vec = new Map(docs.map(d => [d.id, embed(d.text)]));
    const supervised = L.pairLog.map(p => ({ q: embed(p.q), d: embed(p.d), doc: normalize(String(p.d).trim()) })).filter(p => vec.has(p.doc));
    const trainSupervised = supervised.filter(p => !valIds.has(p.doc));
    const makeEpoch = (epoch, r) => {
      const out = [...trainSupervised, ...trainSupervised]; // supervised pairs are rarer, so they are seen twice
      for (const d of trainDocs) for (let k = 0; k < 2; k++) out.push({ q: embed(augment(d.text, r)), d: vec.get(d.id), doc: d.id });
      return out;
    };
    const vr = mulberry32(seed + 3);
    const val = nVal ? {
      docs: docs.map(d => ({ id: d.id, vec: vec.get(d.id) })),
      queries: [...valDocs.flatMap(d => [0, 1].map(() => ({ vec: embed(augment(d.text, vr)), doc: d.id }))), ...supervised.filter(p => valIds.has(p.doc)).map(p => ({ vec: p.q, doc: p.doc }))]
    } : null;
    report.embedder = await L.projection.fit(makeEpoch, val, { epochs, lr, batchSize, lambda, seed, onEpoch: onProgress });
    report.embedder.counts = { docs: docs.length, trainDocs: trainDocs.length, valDocs: nVal, supervisedPairs: supervised.length };
    agent.memory.setProjection(L.projection); // invalidate cached projected vectors
  }
  report.finishedAt = new Date().toISOString();
  // keep the stored report small: drop per-epoch history beyond 200 points
  L.lastReport = JSON.parse(JSON.stringify(report));
  return report;
}

// Corpus for the generator: "س: <query>\nج: <fact>" lines (word-dropout queries + the user's supervised pairs).
export function buildGenCorpus(agent, seed = 9) {
  const r = mulberry32(seed); let t = '';
  for (const d of collectDocuments(agent)) for (let k = 0; k < 3; k++) t += `س: ${augment(d.text, r)}\nج: ${d.text}\n`;
  for (const p of agent.learning.pairLog) for (let k = 0; k < 2; k++) t += `س: ${p.q}\nج: ${p.d}\n`;
  return t;
}
export async function trainGenerator(agent, { epochs = 12, lr = 0.004, onProgress } = {}) {
  const text = buildGenCorpus(agent); if (text.length < 300) return { skipped: true, reason: 'متن آموزشی کافی نیست (چند واقعیت به دانش صریح اضافه کنید).' };
  agent.learning.lm = await CharLM.train(text, { epochs, lr, onEpoch: onProgress }); return { skipped: false, report: agent.learning.lm.report };
}
