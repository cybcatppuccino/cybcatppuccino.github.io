/* Independent local transport. Each script registers a compressed chunk or index.
   No GP evaluation, no external network, no service worker or server required. */
(function(){
'use strict';
const maps=new Map(), indices=new Map(), parts=new Map(), pending=new Map(), cache=new Map(), chunkPending=new Map(), cacheSizes=new Map();let cachedBytes=0;
window.V39map=(name,obj)=>maps.set(name,obj);
window.V39index=(name,obj)=>indices.set(name,obj);
window.V39register=(name,b64)=>parts.set(name,b64);
function script(path){
 if(pending.has(path))return pending.get(path);
 const p=new Promise((resolve,reject)=>{const el=document.createElement('script');el.src=path;el.async=true;el.onload=()=>{el.remove();resolve()};el.onerror=()=>{el.remove();reject(new Error('Could not load '+path))};document.head.append(el)});
 pending.set(path,p);p.catch(()=>pending.delete(path));return p;
}
async function map(n){if(!maps.has(n))await script('data/'+n+'.js');if(!maps.has(n))throw Error('Missing map '+n);return maps.get(n)}
async function index(){return inflate('search-index')}
async function inflate(k){
 if(cache.has(k)){const x=cache.get(k);cache.delete(k);cache.set(k,x);return x}
 if(chunkPending.has(k))return chunkPending.get(k);
 const p=(async()=>{const manifest=await map('chunks'), info=manifest[k];if(!info)throw Error('Missing chunk '+k);if(!('DecompressionStream'in window))throw Error('This browser lacks gzip DecompressionStream. Use a current Chrome, Firefox, Edge or Safari.');
 // Reload evicted parts; release the base64 strings after decompression.
 await Promise.all(info.parts.map(f=>{if(parts.has(f))return Promise.resolve();pending.delete('data/'+f);return script('data/'+f)}));
 const b64=info.parts.map(f=>parts.get(f)).join('');const bytes=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
 const decoded=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
 if(decoded.byteLength!==info.rawBytes)throw Error('Unexpected data length in '+k);
 if(window.crypto?.subtle){const h=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',decoded)),x=>x.toString(16).padStart(2,'0')).join('');if(h!==info.sha256)throw Error('Integrity check failed for '+k)}
 const x=JSON.parse(new TextDecoder().decode(decoded));for(const f of info.parts)parts.delete(f);cache.set(k,x);cacheSizes.set(k,info.rawBytes);cachedBytes+=info.rawBytes;while(cache.size>8||(cachedBytes>24000000&&cache.size>1)){const a=cache.keys().next().value;cachedBytes-=cacheSizes.get(a)||0;cacheSizes.delete(a);cache.delete(a)}return x;
 })();chunkPending.set(k,p);try{return await p}finally{chunkPending.delete(k)}
}
async function get(mapName,id){if(!id)return null;const m=await map(mapName);if(!Object.prototype.hasOwnProperty.call(m,id))return null;const b=await inflate(m[id]);return b[id]??null}
/* Individual model metadata owns a record reference; an optional record override is copy-on-write. */
async function pair(id){const m=await get('model-map',id);if(!m)throw Error('Missing model '+id);const r=m.record||await get('record-map',m.record_id);if(!r)throw Error('Missing exact record '+id);return r}
window.V39Data={map,index,get,script,pair};
})();
