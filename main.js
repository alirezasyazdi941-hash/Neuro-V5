import { CognitiveAgent } from './cognitive-agent.js';
import { loadAgent, saveAgent, exportAgent, importAgent } from './persistence.js';
import { runBenchmark } from './benchmark.js';
import { escapeHTML } from './text.js';
import { trainAgent, collectDocuments, trainGenerator } from './trainer.js';

const $=selector=>document.querySelector(selector);
let agent=await loadAgent(),lastResult=null,lastQuery='';
const persist=async()=>{const ok=await saveAgent(agent);$('#runtimeStatus').textContent=ok==='idb'?'موتور محلی · ذخیره شد (IndexedDB)':ok?'موتور محلی · ذخیره شد (localStorage)':'خطای ذخیره‌سازی محلی';};
const fmt=value=>Number(value).toFixed(2);
function renderStats(){
  $('#statMem').textContent=agent.memory.episodic.length+agent.memory.semantic.length;
  $('#statSem').textContent=agent.memory.semantic.length;
  $('#statDay').textContent=agent.memory.day;
  $('#wmCount').textContent=`${agent.memory.working.length}/7`;
  $('#epCount').textContent=agent.memory.episodic.length;
  $('#semCount').textContent=agent.memory.semantic.length;
  const list=(items,format)=>items.length?items.map(format).join(''):'<p class="muted">هنوز موردی ثبت نشده است.</p>';
  $('#workingList').innerHTML=list(agent.memory.working,item=>`<div class="memory-item">${escapeHTML(item.text)}<small>اهمیت ${(item.importance*10).toFixed(0)}/10</small></div>`);
  $('#episodicList').innerHTML=list([...agent.memory.episodic].reverse().slice(0,30),item=>`<div class="memory-item">${escapeHTML(item.text)}<small>قدرت ${fmt(item.strength)} · اهمیت ${(item.importance*10).toFixed(0)}/10</small></div>`);
  $('#semanticList').innerHTML=list([...agent.memory.semantic].reverse().slice(0,30),item=>`<div class="memory-item"><strong>${escapeHTML((item.keywords||[]).join('، ')||'مفهوم تثبیت‌شده')}</strong><br>${escapeHTML(item.text)}<small>ترکیب ${item.count||1} تجربه · قدرت ${fmt(item.strength)}${(item.members||[]).length>1?` · ${(item.members||[]).length} نمونه`:''}</small></div>`);
  $('#knowledgeList').innerHTML=list(agent.knowledge, (fact,i)=>`<div class="knowledge-item">${escapeHTML(fact)} <button class="soft" data-del-fact="${i}" title="حذف">✕</button></div>`);
  renderTrainData();renderPairs();
}
function renderPairs(){const el=$('#pairList');if(!el)return;el.innerHTML=agent.learning.pairLog.length?agent.learning.pairLog.map((p,i)=>`<div class="knowledge-item">${escapeHTML(p.q)} ← ${escapeHTML(p.d)} <button class="soft" data-del-pair="${i}">✕</button></div>`).join(''):'<p class="muted">جفتی ثبت نشده است.</p>';}
function renderTrace(trace){$('#trace').innerHTML=trace.map(([title,detail])=>`<div class="trace-item"><b>${escapeHTML(title)}</b><p>${escapeHTML(detail)}</p></div>`).join('');}
function ask(){
  const query=$('#question').value.trim();if(!query)return;
  agent.threshold=Math.max(.1,Math.min(.95,Number($('#threshold').value)||.55));lastQuery=query;
  lastResult=agent.answer(query);
  const answer=$('#answer');answer.classList.remove('empty');
  if(lastResult.answer===null)answer.innerHTML=`<strong class="abstain">اطلاعات کافی نیست — نمی‌دانم.</strong><span class="confidence">اطمینان ${Math.round(lastResult.confidence*100)}٪</span>`;
  else answer.innerHTML=`<strong>${escapeHTML(lastResult.answer)}</strong><span class="confidence">${escapeHTML(lastResult.kind)} · ${Math.round(lastResult.confidence*100)}٪ · ${lastResult.elapsed.toFixed(1)}ms</span>`;
  renderTrace(lastResult.trace);$('#feedback').classList.toggle('hidden',lastResult.answer===null);persist();
}
let lastFbMem=null;
function feedback(correct){if(!lastResult)return;lastFbMem=null;agent.recordFeedback(lastResult,correct);if(correct&&lastResult.answer)lastFbMem=agent.memory.encode(`${lastQuery} ${lastResult.answer}`,Math.max(.55,lastResult.confidence),'confirmed-answer').id;persist();renderStats();$('#runtimeStatus').textContent=correct?'بازخورد مثبت ثبت شد':'بازخورد منفی ثبت شد';}
$('#askBtn').addEventListener('click',ask);
$('#question').addEventListener('keydown',event=>{if(event.key==='Enter'&&(event.metaKey||event.ctrlKey))ask();});
$('#correctBtn').addEventListener('click',()=>feedback(true));
$('#wrongBtn').addEventListener('click',()=>feedback(false));
$('#teachBtn').addEventListener('click',()=>{const correction=$('#correctionText').value.trim();if(!correction||!lastQuery)return;agent.teach(lastQuery,correction);$('#correctionText').value='';persist();renderStats();$('#runtimeStatus').textContent='اصلاح به دانش و حافظه افزوده شد';});
$('#saveMemory').addEventListener('click',()=>{const text=$('#memoryText').value.trim();if(!text)return;agent.memory.encode(text,Math.max(0,Math.min(10,Number($('#importance').value)||0))/10);$('#memoryText').value='';persist();renderStats();});
$('#memoryText').addEventListener('keydown',event=>{if(event.key==='Enter')$('#saveMemory').click();});
$('#recallBtn').addEventListener('click',()=>{const query=$('#recallQuery').value.trim();if(!query)return;const results=agent.memory.recall(query,5);$('#recallResults').innerHTML=results.length?results.map(({item,type,score})=>`<div class="result-item"><span class="result-type">${type==='semantic'?'معنایی':'رویدادی'} · ${fmt(score)}</span>${escapeHTML(item.text)}</div>`).join(''):'<p class="muted">مورد مرتبطی پیدا نشد.</p>';persist();});
$('#recallQuery').addEventListener('keydown',event=>{if(event.key==='Enter')$('#recallBtn').click();});
$('#sleepBtn').addEventListener('click',()=>{const result=agent.memory.consolidate();persist();renderStats();$('#recallResults').innerHTML=`<p class="muted">چرخه ${result.day} انجام شد؛ ${result.consolidated} تجربه در فرایند تثبیت ادغام شد.</p>`;});
$('#addKnowledge').addEventListener('click',()=>{const text=$('#knowledgeText').value.trim();if(!text)return;agent.addKnowledge(text);$('#knowledgeText').value='';persist();renderStats();});
$('#knowledgeText').addEventListener('keydown',event=>{if(event.key==='Enter')$('#addKnowledge').click();});
$('#exportBtn').addEventListener('click',()=>{const blob=exportAgent(agent),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='ycca-neuromem-backup.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
$('#importBtn').addEventListener('click',()=>$('#importFile').click());
$('#importFile').addEventListener('change',async event=>{const file=event.target.files?.[0];if(!file)return;try{const data=JSON.parse(await file.text());agent=importAgent(agent,data);persist();renderStats();$('#runtimeStatus').textContent='پشتیبان با موفقیت بازیابی شد';}catch(error){$('#runtimeStatus').textContent=`ورود ناموفق: ${error.message}`;}finally{event.target.value='';}});

// ---------- gradient learning UI ----------
const num=(value,digits=3)=>Number.isFinite(value)?Number(value).toFixed(digits):'—';
function renderTrainData(){
  const L=agent.learning,el=$('#trainData');if(!el)return;
  el.innerHTML=`نمونه‌های بازخورد: <b>${L.calibLog.length}</b> · جفت‌های آموزشی (پرسش←واقعیت): <b>${L.pairLog.length}</b> · اسناد: <b>${collectDocuments(agent).length}</b> · کالیبراتور: <b>${L.calibrator.adopted?'فعال':'غیرفعال'}</b> · نسخه وزن‌های بازیابی: <b>${L.projection.version}</b>`;
}
function sparkline(history){
  const W=220,H=56,pad=4,series=[['train','#62d6b1'],['val','#e9bd75']];
  const all=history.flatMap(h=>[h.train,h.val]).filter(Number.isFinite);if(!all.length)return '';
  const lo=Math.min(...all),hi=Math.max(...all),span=(hi-lo)||1,n=Math.max(1,history.length-1);
  const lines=series.map(([key,color])=>{const pts=history.map((h,i)=>Number.isFinite(h[key])?`${(pad+i/n*(W-2*pad)).toFixed(1)},${(H-pad-(h[key]-lo)/span*(H-2*pad)).toFixed(1)}`:null).filter(Boolean);return pts.length>1?`<polyline fill="none" stroke="${color}" stroke-width="1.8" points="${pts.join(' ')}"/>`:'';}).join('');
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="نمودار loss">${lines}</svg><div class="sub" style="direction:ltr;text-align:left">loss: <span style="color:#62d6b1">train</span> / <span style="color:#e9bd75">held-out</span> · ${num(hi)} → ${num(history.at(-1).val??history.at(-1).train)}</div>`;
}
function renderReport(r){
  let html='';
  const c=r.calibrator;
  html+=`<h3 class="sub">کالیبراتور اطمینان (رگرسیون لجستیک)</h3>`;
  if(c.skipped)html+=`<p class="muted">${escapeHTML(c.reason)}</p>`;
  else{
    html+=sparkline(c.history);
    const ho=c.heldOut||c.trainSet,tag=c.heldOut?'داده کنار گذاشته‌شده':'داده آموزش (غیرمعتبر)';
    html+=`<table><thead><tr><th>${tag} (n=${ho.heuristic.n})</th><th>فرمول دست‌ساز</th><th>یادگرفته‌شده</th></tr></thead><tbody><tr><td>Log-loss</td><td>${num(ho.heuristic.logLoss)}</td><td>${num(ho.learned.logLoss)}</td></tr><tr><td>Brier</td><td>${num(ho.heuristic.brier)}</td><td>${num(ho.learned.brier)}</td></tr><tr><td>ECE</td><td>${num(ho.heuristic.ece)}</td><td>${num(ho.learned.ece)}</td></tr><tr><td>دقت</td><td>${num(ho.heuristic.accuracy,2)}</td><td>${num(ho.learned.accuracy,2)}</td></tr></tbody></table><p class="sub">${escapeHTML(c.verdict)} · ${c.epochsRun} اپوک (بهترین: ${c.bestEpoch})</p>`;
  }
  const e=r.embedder;
  html+=`<h3 class="sub">وزن‌های بازیابی (پروجکشن ${agent.learning.projection.dim}×${agent.learning.projection.dim}، InfoNCE)</h3>`;
  if(e.skipped)html+=`<p class="muted">${escapeHTML(e.reason)}</p>`;
  else{
    html+=sparkline(e.history);
    if(e.baseline&&e.after)html+=`<table><thead><tr><th>اسناد کنار گذاشته‌شده (پرسش‌ها: ${e.after.n}، استخر: ${e.after.pool})</th><th>قبل</th><th>بعد</th></tr></thead><tbody><tr><td>MRR</td><td>${num(e.baseline.mrr)}</td><td>${num(e.after.mrr)}</td></tr><tr><td>Recall@1</td><td>${num(e.baseline.recall1,2)}</td><td>${num(e.after.recall1,2)}</td></tr><tr><td>Loss</td><td>${num(e.baseline.loss)}</td><td>${num(e.after.loss)}</td></tr></tbody></table>`;
    html+=`<p class="sub">${escapeHTML(e.verdict)} · ${e.epochsRun} اپوک (بهترین: ${e.bestEpoch}) · ${e.steps} گام Adam · فاصله وزن‌ها از هویت: ${num(e.drift,2)} · اسناد آموزش/اعتبارسنجی: ${e.counts.trainDocs}/${e.counts.valDocs}</p>`;
  }
  html+=`<p class="sub">نتیجه روی داده کوچک و شخصی شماست؛ معیار علمی یا تضمین عملکرد کلی نیست.</p>`;
  $('#trainReport').innerHTML=html;
}
$('#trainBtn').addEventListener('click',async()=>{
  const button=$('#trainBtn');button.disabled=true;
  const read=(id,fallback,min,max)=>Math.max(min,Math.min(max,Number($(id).value)||fallback));
  try{
    const report=await trainAgent(agent,{epochs:Math.round(read('#trEpochs',40,1,300)),lr:read('#trLr',.003,.0001,.1),batchSize:Math.round(read('#trBatch',16,2,64)),
      onProgress:p=>{$('#trainStatus').innerHTML=`<p class="muted">${p.phase==='embedder'?'وزن‌های بازیابی':'کالیبراتور'} · اپوک ${p.epoch}/${p.epochs} · loss آموزش ${num(p.train)}${Number.isFinite(p.val)?` · loss اعتبارسنجی ${num(p.val)}`:''}</p>`;}});
    renderReport(report);$('#trainStatus').innerHTML='<p class="muted">آموزش پایان یافت.</p>';persist();renderStats();
  }catch(error){$('#trainStatus').textContent=`آموزش ناموفق: ${error.message}`;}
  finally{button.disabled=false;}
});
$('#resetWeightsBtn').addEventListener('click',()=>{agent.learning.resetWeights();agent.memory.setProjection(agent.learning.projection);persist();renderStats();$('#trainReport').innerHTML='';$('#trainStatus').innerHTML='<p class="muted">وزن‌ها به حالت اولیه بازگشتند (لاگ بازخوردها حفظ شد).</p>';});
if(agent.learning.lastReport)renderReport(agent.learning.lastReport);

// ---------- generation, generator training, big benchmark ----------
$('#genBtn').addEventListener('click',()=>{
  const q=$('#question').value.trim();if(!q)return;const r=agent.generate(q),el=$('#genOut');el.classList.remove('empty');
  el.innerHTML=r.text===null?`<span class="muted">${escapeHTML(r.reason)}</span>`:`<strong>${escapeHTML(r.text||'(خروجی خالی)')}</strong><span class="confidence">${escapeHTML(r.note)}</span>`;
});
$('#trainGenBtn').addEventListener('click',async()=>{
  const b=$('#trainGenBtn');b.disabled=true;
  try{const r=await trainGenerator(agent,{epochs:Math.round(Math.max(1,Math.min(100,Number($('#genEpochs').value)||12))),onProgress:p=>{$('#trainStatus').innerHTML=`<p class="muted">مدل مولد · اپوک ${p.epoch}/${p.epochs} · loss ${num(p.train)}${Number.isFinite(p.val)?` · اعتبارسنجی ${num(p.val)}`:''}</p>`;}});
    if(r.skipped)$('#trainStatus').innerHTML=`<p class="muted">${escapeHTML(r.reason)}</p>`;
    else{const x=r.report;$('#trainStatus').innerHTML=`<p class="sub">مدل مولد آموزش دید: ${x.params.toLocaleString()} پارامتر · واژگان ${x.vocab} نویسه · ${x.steps} گام Adam · perplexity آموزش ${num(x.trainPpl,1)}${x.valPpl?` · perplexity اعتبارسنجی ${num(x.valPpl,1)} (حدس تصادفی: ${x.uniformPpl})`:''}</p>${sparkline(x.history)}`;}
    persist();
  }catch(e){$('#trainStatus').textContent=`آموزش مولد ناموفق: ${e.message}`;}finally{b.disabled=false;}
});
const pct=x=>`${(x*100).toFixed(0)}٪`,MN={bm25:'BM25',hash:'هش n-gram',proj:'هش + پروجکشن آموزش‌دیده',rrf:'ترکیبی BM25+چگال (RRF)'};
function renderBench(r){
  const t=r.rows.map(x=>`<tr><td>${x.pool}</td><td>${MN[x.method]}</td><td>${pct(x.r1)}</td><td>${pct(x.r5)}</td><td>${num(x.mrr,2)}</td><td>${num(x.ms,2)}</td></tr>`).join('');
  let h=`<p class="sub">${r.nFacts} واقعیت · ${r.nTests} پرسش آزمون با بازنویسی‌هایی که در آموزش دیده نشده · ${r.nTrain} واقعیت آموزشی · پروجکشن ${r.proj.params.toLocaleString()} وزن (${r.proj.adopted?'پذیرفته شد':'پذیرفته نشد'})</p><table><thead><tr><th>اندازه استخر</th><th>روش</th><th>R@1</th><th>R@5</th><th>MRR</th><th>ms/پرسش</th></tr></thead><tbody>${t}</tbody></table>`;
  if(r.gen){const g=r.gen;h+=`<h3 class="sub">مدل مولد (${g.params.toLocaleString()} پارامتر)</h3><table><tbody><tr><td>پاسخ درست روی پرسش دیده‌شده</td><td>${pct(g.seenQ)}</td></tr><tr><td>پاسخ درست روی بازنویسی دیده‌نشده</td><td>${pct(g.paraQ)}</td></tr><tr><td><b>RAG</b> (بازیابی ترکیبی + کپی): بازنویسی دیده‌نشده</td><td>${pct(g.ragPara)}</td></tr><tr><td><b>RAG</b>: واقعیت‌های کنار گذاشته‌شده</td><td>${pct(g.ragUnseen)}</td></tr><tr><td>مولد ساده: واقعیت‌های کنار گذاشته‌شده (دیده‌نشده)</td><td>${pct(g.unseenFacts)}</td></tr><tr><td>perplexity اعتبارسنجی / حدس تصادفی</td><td>${num(g.valPpl,1)} / ${g.uniformPpl}</td></tr></tbody></table>`;}
  h+=`<p class="sub">آزمون محاسبه امن: ${r.calculatorPassed}/${r.calculatorTotal}. واقعیت‌ها واقعی‌اند ولی قالب‌بندی‌شده؛ این معیار مهندسی است نه ادعای علمی. برای داده واقعی خودتان فایل JSON با قالب [{"q":"پرسش","d":"سند","a":"پاسخ"}] بدهید.</p>`;
  $('#benchmarkResults').innerHTML=h;
}
async function bench(custom){
  const b=$('#benchmarkBtn');b.disabled=true;
  try{renderBench(await runBenchmark({custom,onProgress:p=>{$('#benchmarkResults').innerHTML=`<p class="muted">در حال اجرا · ${p.stage}${p.epoch?` · اپوک ${p.epoch}/${p.epochs}`:''}${p.pool?` · استخر ${p.pool}`:''}</p>`;}}));}
  catch(e){$('#benchmarkResults').textContent=`آزمون ناموفق: ${e.message}`;}finally{b.disabled=false;}
}
$('#benchmarkBtn').addEventListener('click',()=>bench(null));
$('#benchFileBtn').addEventListener('click',()=>$('#benchFile').click());
$('#benchFile').addEventListener('change',async e=>{const f=e.target.files?.[0];if(!f)return;try{const d=JSON.parse(await f.text());if(!Array.isArray(d)||!d.every(x=>x.q&&x.d))throw new Error('قالب باید [{q,d,a?}] باشد');await bench(d);}catch(err){$('#benchmarkResults').textContent=`ورود ناموفق: ${err.message}`;}finally{e.target.value='';}});

// ---------- v4: editing tools ----------
$('#knowledgeList').addEventListener('click',e=>{const i=e.target.dataset?.delFact;if(i===undefined)return;if(confirm('این واقعیت و جفت‌های آموزشی مرتبط حذف شود؟')){agent.removeKnowledge(Number(i));persist();renderStats();}});
$('#pairList').addEventListener('click',e=>{const i=e.target.dataset?.delPair;if(i===undefined)return;agent.removePair(Number(i));persist();renderStats();});
$('#undoBtn').addEventListener('click',()=>{const ok=agent.undoFeedback(lastFbMem);lastFbMem=null;persist();renderStats();$('#runtimeStatus').textContent=ok?'آخرین بازخورد لغو شد':'بازخوردی برای لغو نیست';});
$('#bulkBtn').addEventListener('click',()=>{const r=agent.bulkAdd($('#bulkText').value);$('#bulkText').value='';persist();renderStats();$('#runtimeStatus').textContent=`${r.facts} واقعیت و ${r.pairs} جفت آموزشی افزوده شد`;});
renderStats();persist();
