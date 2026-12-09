import { tokenize } from './text.js';
import { searchBM25 } from './bm25.js';
import { calculate, looksLikeMath } from './safe-calculator.js';
import { planCandidates, priorFor } from './decision-planner.js';
import { LearningState } from './learning.js';
import { hybridRetrieve } from './retrieve.js';
import { featureVector } from './calibrator.js';

export const DEFAULT_KNOWLEDGE=[
 'پایتخت ایران تهران است','پایتخت فرانسه پاریس است','پایتخت ژاپن توکیو است','بلندترین قله ایران دماوند است',
 'حافظه رویدادی تجربه‌های مشخص را همراه با زمینه و زمان نگه می‌دارد','تثبیت حافظه می‌تواند تجربه‌های تکرارشونده را به دانش فشرده‌تر تبدیل کند',
 'فراشناخت شامل پایش و ارزیابی میزان اطمینان در تصمیم‌گیری است','آب در فشار استاندارد در حدود صد درجه سانتی‌گراد می‌جوشد',
 'نویسنده شاهنامه فردوسی است','بزرگ‌ترین سیاره منظومه شمسی مشتری است','ابن‌سینا نویسنده کتاب قانون در طب است'
];
const fmt=x=>Number(x).toFixed(2);
export class CognitiveAgent {
  constructor({memory,knowledge=DEFAULT_KNOWLEDGE,history={},threshold=.55,learning=new LearningState()}){this.memory=memory;this.knowledge=[...knowledge];this.history=history;this.threshold=threshold;this.learning=learning;this.memory.setProjection(this.learning.projection);}
  addKnowledge(text){const clean=String(text).trim();if(clean&&!this.knowledge.includes(clean))this.knowledge.push(clean);return this.knowledge.length;}
  answer(query){
    const start=performance.now(),trace=[],tokens=tokenize(query),math=looksLikeMath(query),domain=math?'math':'fact';
    trace.push(['M1 · ادراک',`دامنه ${math?'ریاضی':'دانش/حافظه'}؛ ${tokens.length} واژه کلیدی استخراج شد.`]);
    trace.push(['M2–M3 · توجه و حافظه کاری',`${this.memory.working.length}/7 مورد در حافظه کاری نگهداری می‌شود.`]);
    const candidates=[];
    const recalled=this.memory.recall(query,3);
    const bestRecall=recalled[0];
    if(bestRecall&&bestRecall.score>=.42)candidates.push({kind:'recall',answer:bestRecall.item.text,confidence:Math.min(.94,bestRecall.score),source:'memory',detail:bestRecall});
    trace.push(['M4 · حافظه رویدادی/معنایی',bestRecall?`نزدیک‌ترین مورد: «${bestRecall.item.text.slice(0,100)}»؛ امتیاز ${fmt(bestRecall.score)}.`:'مورد مرتبطی در حافظه شخصی پیدا نشد.']);
    if(math){try{candidates.push({kind:'ast',answer:calculate(query),confidence:.98,source:'calculator'});}catch(error){trace.push(['M7 · محاسبه امن',error.message]);}}
    const hits=searchBM25(query,this.knowledge,{limit:3});
    if(hits[0]){const top=hits[0],margin=hits[1]?(top.score-hits[1].score)/Math.max(top.score,1e-9):1;const confidence=Math.min(.91,top.coverage*(.55+.35*Math.min(1,margin)));if(confidence>=.12)candidates.push({kind:'retrieval',answer:top.text,confidence,source:'knowledge',detail:top});}
    trace.push(['M5 · حافظه معنایی و BM25',hits[0]?`بهترین سند: «${hits[0].text}»؛ پوشش واژگانی ${(hits[0].coverage*100).toFixed(0)}٪.`:'سند قابل‌بازیابی پیدا نشد.']);
    trace.push(['M6 · مسیریابی رویه‌ای',math?'مسیر محاسبه امن AST در اولویت است؛ بازیابی به‌عنوان شاهد مکمل بررسی می‌شود.':'مسیر حافظه و بازیابی دانش برای پرسش انتخاب شد.']);
    if(!candidates.length){trace.push(['M8–M10 · پیش‌بینی و برنامه‌ریزی','هیچ نامزد پاسخ معتبری وجود ندارد؛ عامل از پاسخ‌سازی خودداری می‌کند.']);return {answer:null,confidence:0,kind:'abstain',domain,trace,elapsed:performance.now()-start};}
    const ranked=planCandidates(domain,candidates,this.history);
    const chosen=ranked[0];
    trace.push(['M8–M10 · مدل جهان و برنامه‌ریزی',ranked.map(x=>`${x.kind}: برآورد موفقیت ${fmt(x.estimatedSuccess)}؛ سودمندی ${fmt(x.utility)}`).join(' · ')]);
    const features=featureVector(chosen,domain),heuristic=Math.min(chosen.confidence,Math.max(.05,chosen.estimatedSuccess*.65+chosen.confidence*.35));
    const calibrated=this.learning.calibrator.adopted;
    const confidence=calibrated?this.learning.calibrator.predict(features):heuristic;
    const abstain=confidence<this.threshold;
    trace.push(['M11 · کنترل اجرایی',abstain?`اطمینان ${fmt(confidence)} کمتر از آستانه ${fmt(this.threshold)} است؛ پاسخ متوقف شد.`:`پاسخ با اطمینان ${fmt(confidence)} از آستانه عبور کرد.`]);
    trace.push(['M7 · راهبرد پاسخ',`راهبرد منتخب: ${chosen.kind}${abstain?'؛ عدم پاسخ':''}.`]);
    trace.push(['M12 · فراشناخت',calibrated?`اطمینان ${(confidence*100).toFixed(0)}٪ از کالیبراتور یادگرفته‌شده (فرمول دست‌ساز: ${(heuristic*100).toFixed(0)}٪).`:`اطمینان تخمینی ${(confidence*100).toFixed(0)}٪؛ این امتیاز کالیبراسیون علمی تضمین‌شده نیست.`]);
    return {answer:abstain?null:chosen.answer,confidence,kind:chosen.kind,domain,query,features,heuristic,trace,elapsed:performance.now()-start,candidates:ranked};
  }
  // v5 RAG generation: hybrid retrieval (BM25 + dense, RRF) picks the evidence, the char-LM decodes with a copy cache over it.
  // Without a trained LM the evidence itself is returned (extractive). Output is always tied to a stored fact.
  generate(query,opts={}){
    const top=hybridRetrieve(String(query).trim(),this.knowledge,{proj:this.learning.projection,limit:1})[0];
    if(!top||top.dense<.2)return {text:null,reason:'مدرک مرتبطی در دانش پیدا نشد؛ مدل از تولید خودداری کرد.'};
    const lm=this.learning.lm;
    if(!lm.trained)return {text:top.text,doc:top.text,grounded:true,note:'استخراجی: مدل مولد آموزش ندیده است؛ متن سند بازیابی‌شده'};
    return {text:lm.genCopy(`س: ${String(query).trim()}\nج:`,top.text,opts).trim(),doc:top.text,grounded:true,note:'RAG: بازیابی ترکیبی + رمزگشایی با کپی از سند'};
  }
  recordFeedback(result,correct){
    if(!result||!result.kind||result.kind==='abstain')return;
    const key=`${result.domain}:${result.kind}`;
    this.history[key]??=priorFor(result.domain,result.kind); // start from the prior pseudo-counts, do not discard them
    this.history[key][correct?'wins':'losses']++;
    this.learning.addCalibration(result.features,correct,result.heuristic);
    const before=this.learning.pairLog.length;
    if(correct&&result.kind!=='ast'&&result.answer&&result.query)this.learning.addPair(result.query,result.answer);
    this.lastFb={key,correct,calibLen:this.learning.calibLog.length,pair:this.learning.pairLog.length>before?this.learning.pairLog.at(-1):null};
  }
  // v4 editing tools: remove a fact (+ its training pairs and identical memories), undo the last feedback, bulk-add.
  removeKnowledge(i){
    const fact=this.knowledge[i];if(fact===undefined)return false;this.knowledge.splice(i,1);
    this.learning.pairLog=this.learning.pairLog.filter(p=>p.d!==fact);
    this.memory.episodic=this.memory.episodic.filter(m=>m.text!==fact);this.memory.working=this.memory.working.filter(m=>m.text!==fact);return true;
  }
  removePair(i){return this.learning.pairLog.splice(i,1).length>0;}
  undoFeedback(memId=null){
    const f=this.lastFb;if(!f)return false;const rec=this.history[f.key];
    if(rec&&rec[f.correct?'wins':'losses']>0)rec[f.correct?'wins':'losses']--;
    if(this.learning.calibLog.length===f.calibLen)this.learning.calibLog.pop();
    if(f.pair){const k=this.learning.pairLog.findIndex(p=>p.q===f.pair.q&&p.d===f.pair.d);if(k>=0)this.learning.pairLog.splice(k,1);}
    if(memId!=null){this.memory.episodic=this.memory.episodic.filter(m=>m.id!==memId);this.memory.working=this.memory.working.filter(m=>m.id!==memId);}
    this.lastFb=null;return true;
  }
  // Each line: "fact"  or  "question => fact" (the second form also adds a supervised training pair).
  bulkAdd(text){let facts=0,pairs=0;for(const raw of String(text).split('\n')){const line=raw.trim();if(!line)continue;const [a,b]=line.split('=>').map(x=>x.trim());
    if(b){this.addKnowledge(b);this.learning.addPair(a,b);pairs++;}else this.addKnowledge(a);facts++;}return {facts,pairs};}
  // User correction: becomes knowledge, an episodic memory (importance 1) and a supervised (query -> fact) training pair.
  teach(query,correction){
    const q=String(query||'').trim(),c=String(correction||'').trim();if(!q||!c)return false;
    const fact=`${q} ${c}`;this.addKnowledge(fact);this.memory.encode(fact,1,'user-correction');this.learning.addPair(q,fact);return true;
  }
}
