'use strict';
// Offline navigation shell only. Immutable data are stored by the page on demand.
const RELEASE='V67ver5';
const scope=new URL(self.registration.scope);
const prefix='gomoku.v67.shell:'+scope.href+':';
const name=prefix+RELEASE;
const shell=new URL('index.html',scope).href;
self.addEventListener('install',event=>{
 event.waitUntil((async()=>{
  const response=await fetch(shell,{cache:'reload'});
  if(!response.ok||!(await response.clone().text()).includes("const OFFLINE_RELEASE67='"+RELEASE+"'"))throw Error('Offline shell version mismatch');
  const c=await caches.open(name);await c.put(shell,response);
  await self.skipWaiting();
 })());
});
self.addEventListener('activate',event=>{
 event.waitUntil((async()=>{
  for(const k of await caches.keys())if(k.startsWith(prefix)&&k!==name)await caches.delete(k);
  await self.clients.claim();
 })());
});
self.addEventListener('fetch',event=>{
 const r=event.request,u=new URL(r.url);
 if(r.method!=='GET'||r.mode!=='navigate'||u.origin!==scope.origin||
    (u.pathname!==scope.pathname&&u.pathname!==new URL(shell).pathname))return;
 event.respondWith((async()=>{
  const c=await caches.open(name),hit=await c.match(shell);
  if(hit)return hit;
  const response=await fetch(r);
  if(response.ok){
   try{if((await response.clone().text()).includes("const OFFLINE_RELEASE67='"+RELEASE+"'"))await c.put(shell,response.clone())}catch(_){}
  }
  return response;
 })());
});
