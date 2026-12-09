// v3 benchmark: larger pool, held-out PARAPHRASE queries, method comparison, scale/latency, generator evaluation.
// Honest scope: facts are real (countries/capitals, classic books/authors) but templated; queries use wordings never seen in training.
import { embed, cosine } from './embedding.js';
import { searchBM25 } from './bm25.js';
import { LearnedProjection } from './learned-projection.js';
import { CharLM } from './generator.js';
import { augment } from './trainer.js';
import { hybridRetrieve, fuse } from './retrieve.js';
import { mulberry32, shuffleInPlace } from './optim.js';
import { tokenize } from './text.js';
import { calculate } from './safe-calculator.js';

const CAP='ایران تهران|فرانسه پاریس|ژاپن توکیو|آلمان برلین|ایتالیا رم|اسپانیا مادرید|روسیه مسکو|چین پکن|هند دهلی|مصر قاهره|ترکیه آنکارا|عراق بغداد|عربستان ریاض|پاکستان اسلام‌آباد|افغانستان کابل|برزیل برازیلیا|کانادا اتاوا|استرالیا کانبرا|آرژانتین بوینس‌آیرس|یونان آتن|پرتغال لیسبون|لهستان ورشو|سوئد استکهلم|نروژ اسلو|فنلاند هلسینکی|اتریش وین|سوئیس برن|ایرلند دوبلین|مجارستان بوداپست|کوبا هاوانا'.split('|').map(x=>x.split(' '));
const BOOK='شاهنامه فردوسی|گلستان سعدی|بوستان سعدی|مثنوی مولوی|دیوان حافظ|خمسه نظامی|رباعیات خیام|منطق‌الطیر عطار|جنگ‌وصلح تولستوی|دون‌کیشوت سروانتس|هملت شکسپیر|کمدی‌الهی دانته|ایلیاد هومر|بینوایان هوگو|قانون ابن‌سینا|کیمیاگر کوئیلو'.split('|').map(x=>x.split(' '));
export function builtinDataset(){
  return [...CAP.map(([c,a])=>({d:`پایتخت ${c} ${a} است`,ans:a,qs:[`پایتخت ${c} کجاست`,`${c} پایتختش کدام شهر است`,`مرکز سیاسی کشور ${c}`]})),
    ...BOOK.map(([b,a])=>({d:`${b} اثر ${a} است`,ans:a,qs:[`نویسنده ${b} کیست`,`${b} را چه کسی نوشته`,`خالق ${b} چه کسی است`]}))];
}
const rankMetrics=ranks=>({r1:ranks.filter(r=>r===1).length/ranks.length,r5:ranks.filter(r=>r<=5).length/ranks.length,mrr:ranks.reduce((s,r)=>s+1/r,0)/ranks.length});
const rankOf=(scores,t)=>{let r=1;for(let j=0;j<scores.length;j++)if(j!==t&&scores[j]>scores[t])r++;return r;};

// data: optional custom dataset [{q,d}] (your own real pairs); otherwise the built-in facts.
export async function runBenchmark({onProgress=()=>{},custom=null,sizes=[0,1000,5000],genEpochs=20}={}){
  const rand=mulberry32(2026),facts=custom?.length?custom.map(x=>({d:x.d,ans:x.a||'',qs:[x.q]})):builtinDataset();
  const isBuiltin=!custom?.length,nF=facts.length,valIdx=new Set(facts.map((_,i)=>i).filter(i=>i%4===0));
  // train queries: wording #1 of non-validation facts. test queries: wordings #2,#3 (built-in) or the held-out 40% (custom).
  const testIdx=isBuiltin?facts.map((_,i)=>i):facts.map((_,i)=>i).filter(i=>i%5>=3);
  const trainFacts=facts.map((_,i)=>i).filter(i=>!valIdx.has(i)&&(isBuiltin||!testIdx.includes(i)));
  const tests=testIdx.flatMap(i=>(isBuiltin?facts[i].qs.slice(1):facts[i].qs).map(q=>({q,t:i})));
  const vocab=[...new Set(facts.flatMap(f=>tokenize(f.d)))];
  const noise=Array.from({length:Math.max(...sizes)},()=>Array.from({length:5},()=>vocab[Math.floor(rand()*vocab.length)]).join(' '));
  // ---- 1) train the projection (512x512) on non-test pairs; adoption gate uses held-out validation facts ----
  onProgress({stage:'projection'});
  const docVec=facts.map(f=>embed(f.d)),proj=new LearnedProjection();
  const sup=trainFacts.map(i=>({q:embed(facts[i].qs[0]),d:docVec[i],doc:String(i)}));
  const val={docs:facts.map((f,i)=>({id:String(i),vec:docVec[i]})),queries:[...valIdx].filter(i=>!testIdx.includes(i)||isBuiltin).map(i=>({vec:embed(facts[i].qs[0]),doc:String(i)}))};
  const pr=await proj.fit((ep,r)=>[...sup,...sup,...trainFacts.flatMap(i=>[0,1].map(()=>({q:embed(augment(facts[i].d,r)),d:docVec[i],doc:String(i)})))],val.queries.length?val:null,{epochs:25,lr:.003,batchSize:16,patience:6,onEpoch:e=>onProgress({stage:'projection',...e})});
  // ---- 2) retrieval over growing pools ----
  const rows=[];
  for(const extra of sizes){
    onProgress({stage:'retrieval',pool:nF+extra});
    const pool=[...facts.map(f=>f.d),...noise.slice(0,extra)],vecs=pool.map(embed),zs=proj.active?vecs.map(v=>proj.project(v)):null,R={bm25:[],hash:[],proj:[],rrf:[]},T={bm25:0,hash:0,proj:0,rrf:0};
    for(const {q,t} of tests){
      let t0=performance.now();const hits=searchBM25(q,pool,{limit:10}),bi=hits.findIndex(h=>h.text===pool[t]);R.bm25.push(bi<0?11:bi+1);T.bm25+=performance.now()-t0;
      const qv=embed(q);t0=performance.now();const hs=vecs.map(v=>cosine(qv,v));R.hash.push(rankOf(hs,t));T.hash+=performance.now()-t0;
      let ps=hs;if(zs){const qz=proj.project(qv);t0=performance.now();ps=zs.map(z=>cosine(qz,z));R.proj.push(rankOf(ps,t));T.proj+=performance.now()-t0;}
      t0=performance.now();R.rrf.push(rankOf(fuse(hits.map(h=>pool.indexOf(h.text)),ps),t));T.rrf+=performance.now()-t0;
    }
    for(const m of ['bm25','hash','proj','rrf'])if(R[m].length)rows.push({pool:pool.length,method:m,...rankMetrics(R[m]),ms:T[m]/tests.length});
  }
  // ---- 3) generator: trained on non-test facts; test = does the generated answer contain the right entity? ----
  onProgress({stage:'generator'});let gen=null;
  if(isBuiltin){
    const r=mulberry32(5);let text='';
    for(const i of trainFacts)for(let k=0;k<4;k++)text+=`س: ${k<2?facts[i].qs[0]:augment(facts[i].d,r)}\nج: ${facts[i].d}\n`;
    for(const i of valIdx)text+=`س: ${facts[i].qs[0]}\nج: ${facts[i].d}\n`; // validation lines are the last ones -> held-out perplexity
    const lm=await CharLM.train(text,{epochs:genEpochs,onEpoch:e=>onProgress({stage:'generator',...e})});
    const ok=(q,i)=>lm.gen(`س: ${q}\nج:`,{temp:.2,topK:3,seed:1}).includes(facts[i].ans);
    const seenIdx=trainFacts,para=trainFacts.flatMap(i=>facts[i].qs.slice(1).map(q=>[q,i]));
    const fd=facts.map(f=>f.d),fz=proj.active?docVec.map(v=>proj.project(v)):null,rag=q=>lm.genCopy(`س: ${q}\nج:`,hybridRetrieve(q,fd,{proj,vecs:docVec,zs:fz,limit:1})[0].text);
    const unseenPara=[...valIdx].flatMap(i=>facts[i].qs.slice(1).map(q=>[q,i]));
    gen={ragPara:para.filter(([q,i])=>rag(q).includes(facts[i].ans)).length/para.length,ragUnseen:unseenPara.filter(([q,i])=>rag(q).includes(facts[i].ans)).length/unseenPara.length,params:lm.params,vocab:lm.V,valPpl:lm.report.valPpl,uniformPpl:lm.report.uniformPpl,trainPpl:lm.report.trainPpl,
      seenQ:seenIdx.filter(i=>ok(facts[i].qs[0],i)).length/seenIdx.length,paraQ:para.filter(([q,i])=>ok(q,i)).length/para.length,
      unseenFacts:[...valIdx].filter(i=>ok(facts[i].qs[0],i)).length/valIdx.size};
  }
  const checks=[['۱۲ × (۳ + ۴)','84'],['2^10','1024'],['100 / 8','12.5'],['۷۲ - ۲۵','47']];
  return {isBuiltin,nFacts:nF,nTests:tests.length,nTrain:trainFacts.length,rows,proj:{adopted:pr.adopted,verdict:pr.verdict,params:proj.dim*proj.dim,baseline:pr.baseline,after:pr.after},gen,
    calculatorPassed:checks.filter(([q,a])=>calculate(q)===a).length,calculatorTotal:checks.length};
}
