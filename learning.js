// Container for everything that is learned with gradients plus the logs it is learned from.
import { LearnedProjection } from './learned-projection.js';
import { LogisticCalibrator } from './calibrator.js';
import { CharLM } from './generator.js';

const MAX_CALIB = 2000, MAX_PAIRS = 1000;
export class LearningState {
  constructor(state = {}) {
    this.projection = LearnedProjection.fromJSON(state.projection);
    this.calibrator = new LogisticCalibrator(state.calibrator || {});
    this.lm = new CharLM(state.lm || {});
    this.calibLog = Array.isArray(state.calibLog) ? state.calibLog : [];
    this.pairLog = Array.isArray(state.pairLog) ? state.pairLog : [];
    this.lastReport = state.lastReport || null;
  }
  addCalibration(x, y, h) { if (!Array.isArray(x)) return; this.calibLog.push({ x, y: y ? 1 : 0, h }); if (this.calibLog.length > MAX_CALIB) this.calibLog.shift(); }
  addPair(q, d) {
    q = String(q || '').trim(); d = String(d || '').trim(); if (!q || !d || q === d) return;
    if (this.pairLog.some(p => p.q === q && p.d === d)) return;
    this.pairLog.push({ q, d }); if (this.pairLog.length > MAX_PAIRS) this.pairLog.shift();
  }
  resetWeights() { this.projection.reset(); this.calibrator.reset(); this.lm = new CharLM(); this.lastReport = null; }
  toJSON() { return { projection: this.projection.toJSON(), calibrator: this.calibrator.toJSON(), lm: this.lm.toJSON(), calibLog: this.calibLog, pairLog: this.pairLog, lastReport: this.lastReport }; }
}
