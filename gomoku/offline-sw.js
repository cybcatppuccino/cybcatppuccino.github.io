'use strict';
// V67ver6: online navigation revalidates; offline uses the last good shell.
// Data requests are deliberately not intercepted: the page's content-addressed
// cache and the browser HTTP cache work even if this worker cannot install.
const RELEASE='V67ver6';
const scope=new URL(self.registration.scope);
const prefix='gomoku.v67.shell:'+scope.href+':';
const name=prefix+RELEASE;
const shell=new URL('index.html',scope).href;
async function isShell(r){
 if(!r?.ok)return false;
 try{return (await r.clone().text()).includes("const OFFLINE_RELEASE67='"+RELEASE+"'")}catch(_){return false}
}
self.addEventListener('install',event=>{
 event.waitUntil((async()=>{
  // Failure to persist a shell must never prevent the online application.
  try{
   const ctl=new AbortController(),timer=setTimeout(()=>ctl.abort(),8000);
   let response;try{response=await fetch(shell,{cache:'no-cache',signal:ctl.signal})}finally{clearTimeout(timer)}
   if(await isShell(response)){const c=await caches.open(name);await c.put(shell,response)}
  }catch(_){}
  await self.skipWaiting();
 })());
});
self.addEventListener('activate',event=>{
 event.waitUntil((async()=>{
  // Do not remove a working old offline shell until a new one exists.
  try{const c=await caches.open(name);if(await c.match(shell))for(const k of await caches.keys())if(k.startsWith(prefix)&&k!==name)await caches.delete(k)}catch(_){}
  await self.clients.claim();
 })());
});
async function cachedShell(){
 try{
  const c=await caches.open(name),r=await c.match(shell);if(r)return r;
  // No old-version fallback: a new page must not silently run old loader code.
 }catch(_){}
 return null;
}
self.addEventListener('fetch',event=>{
 const r=event.request,u=new URL(r.url);
 if(r.method!=='GET'||r.mode!=='navigate'||u.origin!==scope.origin||
    (u.pathname!==scope.pathname&&u.pathname!==new URL(shell).pathname))return;
 event.respondWith((async()=>{
  const cached=Promise.race([cachedShell(),new Promise(resolve=>setTimeout(()=>resolve(null),1000))]);
  // Never make an online navigation wait for Cache Storage. A slow or
  // unavailable network may use a previously verified shell.
  const net=fetch(r,{cache:'no-cache'}).then(async response=>{
   if(!response.ok)throw Error('HTTP '+response.status);
   // Return the network response immediately, cache a clone asynchronously.
   return response;
  });
  const save=net.then(async response=>{
   try{const copy=response.clone();if(await isShell(copy)){const c=await caches.open(name);await c.put(shell,copy)}}catch(_){}
  }).catch(()=>{});
  event.waitUntil(save);
  const fallback=new Promise(resolve=>setTimeout(()=>resolve(null),3500)).then(()=>cached);
  try{
   const first=await Promise.race([net,fallback]);
   if(first)return first;
   return await net;
  }catch(e){
   const hit=await cached;if(hit)return hit;
   return new Response('离线且页面尚未缓存，请联网打开一次。',{status:503,headers:{'Content-Type':'text/plain; charset=utf-8'}});
  }
 })());
});
