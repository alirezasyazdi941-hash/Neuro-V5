// v5 hybrid retrieval: BM25 + dense (hash cosine, blended with the trained projection when active), fused with Reciprocal Rank Fusion.
import { embed, cosine } from './embedding.js';
import { searchBM25 } from './bm25.js';
export function fuse(bmIdx, dense, k = 60) {
  const order = dense.map((_, i) => i).sort((a, b) => dense[b] - dense[a]), rank = new Array(dense.length);
  order.forEach((j, r) => (rank[j] = r)); const f = dense.map((_, j) => 1 / (k + rank[j] + 1));
  bmIdx.forEach((j, r) => { if (j >= 0) f[j] += 1 / (k + r + 1); }); return f;
}
export function hybridRetrieve(query, docs, { proj = null, vecs = null, zs = null, limit = 3 } = {}) {
  if (!docs.length) return [];
  const V = vecs || docs.map(embed), qv = embed(query), on = proj && proj.active, Z = on ? (zs || V.map(v => proj.project(v))) : null, qz = on ? proj.project(qv) : null;
  const dense = V.map((v, j) => (on ? .5 * cosine(qv, v) + .5 * cosine(qz, Z[j]) : cosine(qv, v)));
  const fused = fuse(searchBM25(query, docs, { limit: 20 }).map(h => docs.indexOf(h.text)), dense);
  return fused.map((s, j) => j).sort((a, b) => fused[b] - fused[a]).slice(0, limit).map(j => ({ text: docs[j], score: fused[j], dense: dense[j] }));
}
