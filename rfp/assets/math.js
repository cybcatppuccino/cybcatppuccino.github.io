/* Load the bundled SVG typesetter only when an introduction or a record opens. */
(function(){let init=null,chain=Promise.resolve();window.MathJax={startup:{typeset:false},tex:{maxBuffer:100000,inlineMath:[['\\(','\\)']],displayMath:[['\\[','\\]']],packages:{'[+]':['ams']}},options:{skipHtmlTags:['script','noscript','style','textarea','pre','code']},svg:{fontCache:'local'}};
function start(){if(!init)init=new Promise((resolve,reject)=>{const s=document.createElement('script');s.src='assets/mathjax/tex-svg.js';s.onload=()=>MathJax.startup.promise.then(resolve,reject);s.onerror=reject;document.head.append(s)});return init}
window.typesetV39=function(el){if(!el||el.dataset.mathDone==='1')return Promise.resolve();chain=chain.catch(()=>{}).then(async()=>{await start();if(!el.isConnected)return;await MathJax.typesetPromise([el]);el.dataset.mathDone='1'}).catch(e=>console.warn('Math rendering unavailable; exact TeX remains visible.',e));return chain};
document.addEventListener('toggle',e=>{if(e.target.matches('details.chapter')&&e.target.open)typesetV39(e.target.querySelector('.chapter-content'))},true);
})();
