// Minimal IndexedDB key-value store (no dependencies). Holds large state (weights, vectors) beyond localStorage's ~5MB quota.
const DB='ycca-neuromem',ST='kv';
export const idbAvailable=()=>typeof indexedDB!=='undefined';
const open=()=>new Promise((res,rej)=>{const r=indexedDB.open(DB,1);r.onupgradeneeded=()=>r.result.createObjectStore(ST);r.onsuccess=()=>res(r.result);r.onerror=()=>rej(r.error);});
async function tx(mode,fn){const db=await open();return new Promise((res,rej)=>{const t=db.transaction(ST,mode),q=fn(t.objectStore(ST));t.oncomplete=()=>{db.close();res(q.result);};t.onerror=t.onabort=()=>{db.close();rej(t.error);};});}
export const idbGet=key=>tx('readonly',s=>s.get(key));
export const idbSet=(key,value)=>tx('readwrite',s=>s.put(value,key));
export const idbDelete=key=>tx('readwrite',s=>s.delete(key));
