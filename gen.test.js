import test from 'node:test';
import assert from 'node:assert/strict';
import { CharLM } from './generator.js';
test('generator analytic gradient matches numeric gradient', () => {
  const lm = new CharLM({ chars: [...'abcdef\n'] }), S = lm.samples('abcabcfedabc\n'), { g } = lm.lossGrad(S), eps = 1e-2;
  for (const i of [3, lm.oW1 + 17, lm.ob1 + 5, lm.oW2 + 9, lm.ob2 + 2]) {
    const p0 = lm.P[i]; lm.P[i] = p0 + eps; const a = lm.lossGrad(S).loss; lm.P[i] = p0 - eps; const b = lm.lossGrad(S).loss; lm.P[i] = p0;
    assert.ok(Math.abs((a - b) / (2 * eps) - g[i]) < 5e-3, `param ${i}`);
  }
});
test('generator learns a tiny corpus and reproduces it', async () => {
  const lm = await CharLM.train('س: الف\nج: ب\n'.repeat(60), { epochs: 8, maxSteps: 30, batchSize: 16 });
  assert.ok(lm.report.trainPpl < 2); assert.equal(lm.gen('س: الف\nج:', { temp: .1, topK: 2, seed: 1 }).trim(), 'ب');
  assert.equal(new CharLM(JSON.parse(JSON.stringify(lm.toJSON()))).gen('س: الف\nج:', { temp: .1, topK: 2, seed: 1 }).trim(), 'ب');
});

import { CognitiveAgent } from './cognitive-agent.js';
import { MemoryStore } from './memory-store.js';
test('v4 editing: bulkAdd, removeKnowledge drops its pairs, undoFeedback restores counts', () => {
  const a = new CognitiveAgent({ memory: new MemoryStore(), knowledge: [], threshold: .1 });
  assert.deepEqual(a.bulkAdd('پایتخت ایران کجاست => پایتخت ایران تهران است\nدماوند بلندترین قله ایران است'), { facts: 2, pairs: 1 });
  assert.equal(a.learning.pairLog.length, 1); a.removeKnowledge(0);
  assert.equal(a.knowledge.length, 1); assert.equal(a.learning.pairLog.length, 0);
  const r = a.answer('بلندترین قله ایران کدام است');
  a.recordFeedback(r, true); assert.equal(a.learning.calibLog.length, 1); a.undoFeedback();
  assert.equal(a.learning.calibLog.length, 0); assert.deepEqual(a.history['fact:retrieval'], { wins: 3, losses: 2 }); // back to the prior pseudo-counts
});

import { hybridRetrieve } from './retrieve.js';
test('v5: hybrid retrieval finds the fact; genCopy is faithful to the retrieved document', async () => {
  const docs = ['پایتخت ایران تهران است', 'پایتخت فرانسه پاریس است', 'نویسنده شاهنامه فردوسی است'];
  assert.equal(hybridRetrieve('پایتخت فرانسه کجاست', docs, { limit: 1 })[0].text, docs[1]);
  const lm = await CharLM.train(docs.map(d => `س: x\nج: ${d}\n`).join('').repeat(10), { epochs: 3, maxSteps: 10, batchSize: 16 });
  assert.equal(lm.genCopy('س: پایتخت فرانسه کجاست\nج:', docs[1]).trim(), docs[1]);
});
