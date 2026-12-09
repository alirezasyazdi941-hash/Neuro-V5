// Small in-house optimisation toolkit (no dependencies).
// Adam optimiser + seeded RNG so every training run is reproducible.

export function mulberry32(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffleInPlace(items, rand) {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

export const yieldToUI = () => new Promise(resolve => (typeof setTimeout === 'function' ? setTimeout(resolve, 0) : resolve()));

// Adam (Kingma & Ba, 2015) with bias correction. Updates `params` in place.
export class Adam {
  constructor(size, { lr = 0.01, beta1 = 0.9, beta2 = 0.999, eps = 1e-8 } = {}) {
    this.lr = lr; this.beta1 = beta1; this.beta2 = beta2; this.eps = eps; this.t = 0;
    this.m = new Float32Array(size); this.v = new Float32Array(size);
  }
  step(params, grads) {
    this.t++;
    const { beta1, beta2, eps, lr } = this;
    const c1 = 1 - Math.pow(beta1, this.t), c2 = 1 - Math.pow(beta2, this.t);
    for (let i = 0; i < params.length; i++) {
      const g = grads[i];
      this.m[i] = beta1 * this.m[i] + (1 - beta1) * g;
      this.v[i] = beta2 * this.v[i] + (1 - beta2) * g * g;
      params[i] -= lr * (this.m[i] / c1) / (Math.sqrt(this.v[i] / c2) + eps);
    }
  }
}
