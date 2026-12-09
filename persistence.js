import { MemoryStore } from './memory-store.js';
import { CognitiveAgent, DEFAULT_KNOWLEDGE } from './cognitive-agent.js';
import { LearningState } from './learning.js';
import { idbAvailable, idbGet, idbSet } from './idb.js';
const KEY='ycca-neuromem-unified-v1';
function parse(key){try{return JSON.parse(localStorage.getItem(key)||'null')}catch{return null}}
function migrateLegacy(){
  const ycca=parse('ycca0'),neuro=parse('neuromem_hash');
  const memory=new MemoryStore(),knowledge=[...DEFAULT_KNOWLEDGE],history={};
  if(ycca){for(const fact of ycca.kb||[])if(typeof fact==='string'&&!knowledge.includes(fact))knowledge.push(fact);
    for(const item of ycca.ep||[])if(item.q&&item.ans)memory.encode(`${item.q} ${item.ans}`,item.s??.5,'migrated-ycca');
    for(const [legacyKey,value] of Object.entries(ycca.arms||{})){
      const key=legacyKey.endsWith(':rag')?legacyKey.replace(/:rag$/,':retrieval'):legacyKey;
      history[key]={wins:Number(value.w??value.wins??1),losses:Number(value.l??value.losses??1)};
    }
  }
  if(neuro){
    for(const item of neuro.ep||[])if(item.text)memory.encode(item.text,item.imp??.5,'migrated-neuromem');
    for(const item of neuro.sem||[])if(item.text)memory.encode(item.text,item.imp??.5,'migrated-neuromem-semantic');
    memory.day=Math.max(memory.day,neuro.day||0);
  }
  return new CognitiveAgent({memory,knowledge,history});
}
const fromState=saved=>new CognitiveAgent({memory:new MemoryStore(saved.memory),knowledge:saved.knowledge||DEFAULT_KNOWLEDGE,history:saved.history||{},threshold:saved.threshold,learning:new LearningState(saved.learning||{})});
const snapshot=agent=>({version:1,memory:agent.memory.toJSON(),knowledge:agent.knowledge,history:agent.history,threshold:agent.threshold,learning:agent.learning.toJSON(),savedAt:new Date().toISOString()});
// Primary store = IndexedDB (large weights/vectors, no 5MB quota). Fallbacks: localStorage v1 key, then legacy migration.
export async function loadAgent(){
  try{if(idbAvailable()){const s=await idbGet(KEY);if(s?.version===1)return fromState(s);}}catch(error){console.warn('IndexedDB read failed:',error);}
  const saved=parse(KEY);if(saved?.version===1)return fromState(saved);
  return migrateLegacy();
}
// Returns 'idb' | 'local' | false
export async function saveAgent(agent){
  const state=snapshot(agent);
  try{if(idbAvailable()){await idbSet(KEY,state);return 'idb';}}catch(error){console.warn('IndexedDB write failed:',error);}
  try{localStorage.setItem(KEY,JSON.stringify(state));return 'local';}catch(error){console.warn('Persistence failed:',error);return false;}
}
export function exportAgent(agent){return new Blob([JSON.stringify({schema:'ycca-neuromem-agent',version:1,exportedAt:new Date().toISOString(),memory:agent.memory.toJSON(),knowledge:agent.knowledge,history:agent.history,learning:agent.learning.toJSON()},null,2)],{type:'application/json'});}
export function importAgent(agent,data){if(data?.schema!=='ycca-neuromem-agent'||data.version!==1)throw new Error('فرمت فایل پشتیبان معتبر نیست.');agent.memory=new MemoryStore(data.memory);agent.knowledge=Array.isArray(data.knowledge)?data.knowledge:DEFAULT_KNOWLEDGE;agent.history=data.history||{};agent.learning=new LearningState(data.learning||{});agent.memory.setProjection(agent.learning.projection);return agent;}
