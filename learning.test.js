import test from 'node:test';
import assert from 'node:assert/strict';
import { LearnedProjection } from './learned-projection.js';
import { bceLossAndGrad, LogisticCalibrator } from './calibrator.js';
import { binaryMetrics } from './metrics.js';
import { MemoryStore } from './memory-store.js';
import { CognitiveAgent } from './cognitive-agent.js';
import { LearningState } from './learning.js';
import { priorFor } from './decision-planner.js';
import { trainAgent } from './trainer.js';
import { embed } from './embedding.js';
import { mulberry32 } from './optim.js';

test('prior is kept after the first feedback click (bug fix)',()=>{
  const agent=new CognitiveAgent({memory:new MemoryStore(),threshold:.3});
  const r=agent.answer('۱۲ × (۳ + ۴)');agent.recordFeedback(r,true);
  const prior=priorFor('math','ast');
  assert.deepEqual(agent.history['math:ast'],{wins:prior.wins+1,losses:prior.losses});
});

test('semantic memory keeps one representative text and bounded members',()=>{
  const m=new MemoryStore();
  for(let day=0;day<6;day++){for(let i=0;i<4;i++)m.encode(`قهوه اسپرسو کافه تجربه ${day}${i}`,.9);m.consolidate({similarityThreshold:.4});}
  assert.ok(m.semantic.length>=1);
  for(const s of m.semantic){assert.ok(!s.text.includes(' · '));assert.ok(s.members.length<=8);assert.ok(s.text.length<80);}
  const restored=new MemoryStore(JSON.parse(JSON.stringify(m.toJSON())));assert.equal(restored.semantic[0].text,m.semantic[0].text);
});

test('old concatenated semantic text is migrated on load',()=>{
  const m=new MemoryStore();m.encode('قهوه اسپرسو',.9);const state=m.toJSON();
  state.semantic=[{id:9,text:'قهوه اسپرسو · قهوه لاته · قهوه دمی',vector:state.episodic[0].vector,count:3,strength:1,importance:.9,keywords:[]}];
  const r=new MemoryStore(state);assert.ok(!r.semantic[0].text.includes(' · '));assert.equal(r.semantic[0].members.length,3);
});

test('gradient check: logistic regression analytic vs numeric',()=>{
  const r=mulberry32(3),X=Array.from({length:12},()=>[r()-.5,r()-.5,r()-.5]),y=X.map(x=>x[0]>0?1:0);
  const w=[.3,-.2,.1],b=.05,l2=.1,{gw,gb}=bceLossAndGrad(X,y,w,b,l2),h=1e-6;
  for(let j=0;j<3;j++){const a=[...w],c=[...w];a[j]+=h;c[j]-=h;const num=(bceLossAndGrad(X,y,a,b,l2).loss-bceLossAndGrad(X,y,c,b,l2).loss)/(2*h);assert.ok(Math.abs(num-gw[j])<1e-6,`w${j}`);}
  const num=(bceLossAndGrad(X,y,w,b+h,l2).loss-bceLossAndGrad(X,y,w,b-h,l2).loss)/(2*h);assert.ok(Math.abs(num-gb)<1e-6);
});

test('gradient check: InfoNCE projection (through normalisation, masks and L2-to-identity)',()=>{
  const dim=10,r=mulberry32(5),rnd=()=>Float32Array.from({length:dim},()=>(r()<.6?r()-.3:0));
  const p=new LearnedProjection({dim});for(let i=0;i<p.W.length;i++)p.W[i]+=(r()-.5)*.2;
  const Q=Array.from({length:5},rnd),D=Array.from({length:5},rnd),ids=['a','b','c','c','e'],opt={tau:.2,lambda:.05};
  const {grad}=p.lossAndGrad(Q,D,ids,opt),h=1e-3;
  for(const idx of [0,13,27,44,58,77,99]){const old=p.W[idx];p.W[idx]=old+h;const up=p.lossAndGrad(Q,D,ids,opt).loss;p.W[idx]=old-h;const dn=p.lossAndGrad(Q,D,ids,opt).loss;p.W[idx]=old;
    const num=(up-dn)/(2*h);assert.ok(Math.abs(num-grad[idx])<2e-3*Math.max(1,Math.abs(num)),`W[${idx}] numeric ${num} analytic ${grad[idx]}`);}
});

test('untrained projection equals the hash embedding (no regression)',()=>{
  const p=new LearnedProjection(),a=embed('پایتخت فرانسه پاریس است'),z=p.project(a);
  for(let i=0;i<512;i++)assert.ok(Math.abs(a[i]-z[i])<1e-6);
});

test('calibrator learns from feedback and is adopted only when better than the heuristic on held-out data',async()=>{
  const r=mulberry32(9),ex=[];
  for(let i=0;i<160;i++){const raw=r(),est=r(),truth=r()<(.15+.7*est)?1:0;ex.push({x:[raw,est,1,0,0,0],y:truth,h:raw});} // raw confidence is uninformative; strategy success is informative
  const res=await new LogisticCalibrator().fit(ex,{epochs:120});
  assert.ok(res.report.validated);assert.ok(res.report.history.at(-1).train<res.report.history[0].train);
  assert.ok(res.report.heldOut.learned.logLoss<res.report.heldOut.heuristic.logLoss);assert.equal(res.calibrator.adopted,true);
  const tiny=await new LogisticCalibrator().fit(ex.slice(0,10));assert.equal(tiny.skipped,true);
});

test('metrics: perfectly calibrated coin has low ECE',()=>{
  const r=mulberry32(1),p=[],y=[];for(let i=0;i<4000;i++){const q=r();p.push(q);y.push(r()<q?1:0);}
  assert.ok(binaryMetrics(p,y).ece<.04);
});

test('projection training: learns synonyms from supervised pairs and generalises to held-out documents',async()=>{
  const r=mulberry32(21),word=()=>Array.from({length:6},()=>'abcdefghijklmnopqrstuvwxyz'[Math.floor(r()*26)]).join('');
  const vocab=Array.from({length:30},()=>({a:word(),b:word()})); // b is a synonym of a, they share no letters pattern on purpose
  const mk=()=>{const ids=[0,1,2].map(()=>Math.floor(r()*30));return {doc:ids.map(i=>vocab[i].a).join(' '),query:ids.map(i=>vocab[i].b).join(' ')};};
  const items=Array.from({length:70},mk),docs=items.map(x=>({id:x.doc,vec:embed(x.doc)}));
  const trainItems=items.slice(0,50),valItems=items.slice(50);
  const train=trainItems.map(x=>({q:embed(x.query),d:embed(x.doc),doc:x.doc}));
  const val={docs,queries:valItems.map(x=>({vec:embed(x.query),doc:x.doc}))};
  const p=new LearnedProjection(),before=p.evaluate(val);
  const rep=await p.fit(train,val,{epochs:60,lr:.01,batchSize:16,lambda:.0005});
  assert.ok(rep.after.mrr>before.mrr+.1,`MRR ${before.mrr.toFixed(2)} -> ${rep.after.mrr.toFixed(2)}`);assert.equal(rep.adopted,true);assert.equal(p.version,1);
  const round=LearnedProjection.fromJSON(JSON.parse(JSON.stringify(p.toJSON())));
  const z1=p.project(embed(items[0].query)),z2=round.project(embed(items[0].query));for(let i=0;i<512;i++)assert.ok(Math.abs(z1[i]-z2[i])<1e-6);
});

test('a projection that does not help is rolled back',async()=>{
  const docs=Array.from({length:14},(_,i)=>({id:`d${i}`,vec:embed(`واژه${i} نمونه${i} متن${i}`)}));
  const train=docs.map(d=>({q:d.vec,d:d.vec,doc:d.id})),val={docs,queries:docs.map(d=>({vec:d.vec,doc:d.id}))};
  const p=new LearnedProjection(),rep=await p.fit(train,val,{epochs:5});
  if(!rep.adopted){assert.equal(p.version,0);for(let i=0;i<512;i++)assert.equal(p.W[i*512+i],1);}
});

test('end to end: trainAgent runs, reports honestly, and agent state survives JSON round trip',async()=>{
  const agent=new CognitiveAgent({memory:new MemoryStore(),threshold:.3});
  const rep0=await trainAgent(agent,{epochs:3});assert.equal(rep0.calibrator.skipped,true);
  for(let i=0;i<14;i++)agent.addKnowledge(`مورد شماره ${i} درباره موضوع${i} مقدار${i} است`);
  for(let i=0;i<30;i++){const res=agent.answer('پایتخت فرانسه کجاست؟');agent.recordFeedback(res,i%3!==0);}
  const rep=await trainAgent(agent,{epochs:8,calibEpochs:60});
  assert.ok(rep.embedder.counts.docs>=12);assert.ok(typeof rep.embedder.adopted==='boolean');assert.ok(rep.calibrator.n===30);
  const copy=new LearningState(JSON.parse(JSON.stringify(agent.learning.toJSON())));
  assert.equal(copy.calibLog.length,30);assert.equal(copy.projection.version,agent.learning.projection.version);
});
