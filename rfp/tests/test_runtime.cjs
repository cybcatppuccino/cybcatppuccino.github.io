const fs=require('fs'),vm=require('vm'),path=require('path'),assert=require('assert'),crypto=require('crypto');
const root=path.resolve(__dirname,'..');
class N { constructor(tag='',txt=''){this.tagName=tag.toUpperCase();this.children=[];this._text=txt;this.dataset={};this.attrs={};this.listeners={};this.value='';this.open=false;this.isConnected=true;this.disabled=false;this.className='';this.checked=false;this.parentElement=null;} set textContent(t){this._text=String(t);this.children=[];}get textContent(){return this._text+this.children.map(x=>x.textContent).join('');}append(...xs){for(const x of xs){if(typeof x==='string')this.children.push(new N('#text',x));else{this.children.push(x);x.parentElement=this}}}appendChild(x){this.append(x);return x}replaceChildren(...xs){this.children=[];this._text='';this.append(...xs)}setAttribute(k,v){this.attrs[k]=v}removeAttribute(k){delete this.attrs[k]}addEventListener(t,fn){(this.listeners[t]??=[]).push(fn)}remove(){if(this.parentElement)this.parentElement.children=this.parentElement.children.filter(x=>x!==this)}get lastChild(){return this.children.at(-1)}click(){this.onclick?.()}scrollIntoView(){}reset(){} }
const nodes=new Map();const get=s=>{if(!nodes.has(s))nodes.set(s,new N());return nodes.get(s)};
const head=new N('head');const append=head.append.bind(head);head.append=(...xs)=>{append(...xs);for(const x of xs)if(x.src)queueMicrotask(()=>{try{vm.runInThisContext(fs.readFileSync(path.join(root,x.src),'utf8'),{filename:x.src});x.onload?.()}catch(e){console.error(e);x.onerror?.()}})};
global.window=global;global.Node=N;global.document={createElement:(tag)=>new N(tag),querySelector:s=>s==='#browse-link'?null:get(s),head,addEventListener(){}};global.location={search:''};global.typesetV39=async el=>{el.dataset.mathDone='1'};global.crypto=crypto.webcrypto;
for(const n of ['data-loader.js','exact-polynomials.js','details.js','catalogue.js'])vm.runInThisContext(fs.readFileSync(path.join(root,'assets',n),'utf8'),{filename:n});
(async()=>{
 get('#page-size').value='20';get('#sort').value='degree';get('#allow-swap').checked=true;await V39Catalogue.init();
 assert.equal(V39Catalogue.rows.length,18179);assert.equal(V39Catalogue.results.length,18179);assert.equal(V39Catalogue.results.filter(r=>r[6]===1).length,2283);console.log('index + runtime filters OK');
 for(const [d,n] of [[2,2198],[3,1806],[4,1786]]){get('#degree').value=String(d);V39Catalogue.search();assert.equal(V39Catalogue.results.length,n);get('#reset').listeners.click[0]();assert.equal(V39Catalogue.results.length,18179);assert.equal(get('#degree').value,'');}
 for(const [v,n] of [['0',1],['1',18017],['2',161]]){get('#resolution').value=v;assert.equal(V39Catalogue.filterRows().length,n);get('#reset').listeners.click[0]();assert.equal(V39Catalogue.results.length,18179);}
 for(const [id,bit] of [['semistable',1],['reduced',2],['semisimple',4]]){get('#'+id).value='yes';assert.equal(V39Catalogue.filterRows().length,V39Catalogue.rows.filter(r=>r[14][3]&bit).length);get('#reset').listeners.click[0]();assert.equal(V39Catalogue.results.length,18179);}
 get('#h11').value='36';get('#h21').value='0';assert(V39Catalogue.filterRows().some(r=>r[0]==='G00129'));get('#reset').listeners.click[0]();assert.equal(V39Catalogue.results.length,18179);console.log('degree, reset, resolution, Hodge and monodromy filters OK');
 for(const id of ['G00129','G00119','G00997']){const r=V39Catalogue.rows.find(x=>x[0]===id),target=new N('div');await V39Details.show(r,target);assert(target.textContent.includes('Crepant resolution over C'));assert(!target.textContent.includes('Hodge diamond'));assert.equal(target.textContent.includes('Topological data'),r[14][0]!==0);if(r[14][0]!==0){assert(target.textContent.includes('h^{1,1}='+r[14][1]));assert(target.textContent.includes('h^{2,1}='+r[14][2]));assert(target.textContent.includes('\\chi='+2*(r[14][1]-r[14][2])));}if(id==='G00997')assert.equal(r[14][0],2);}console.log('Hodge and crepant resolution details OK');
 for(const label of new Set(V39Catalogue.rows.filter(r=>r[15]).map(r=>r[15]))){get('#rational').value=label;const matches=V39Catalogue.filterRows();assert(matches.length&&matches.every(r=>(r[6]===1||r[6]===2)&&r[15]===label));assert.equal(matches.length,V39Catalogue.rows.filter(r=>r[15]===label).length);}get('#degree').value='2';for(const label of new Set(V39Catalogue.rows.filter(r=>r[15]).map(r=>r[15]))){get('#rational').value=label;assert.equal(V39Catalogue.filterRows().length,V39Catalogue.rows.filter(r=>r[6]===2&&r[15]===label).length);}get('#degree').value='';get('#rational').value='';get('#category').value='5+5';get('#case').value='E';get('#profile').value='000';assert.equal(V39Catalogue.filterRows().length,4466);get('#category').value='';get('#case').value='';get('#profile').value='';get('#query').value='G22';assert.equal(V39Catalogue.filterRows().length,1);const sample=V39Catalogue.filterRows()[0];assert.equal(sample[0],'G00022');
 get('#query').value='';get('#fiber-0-0').value='I0';get('#fiber-0-1').value='I1';get('#fiber-1-0').value='I0';get('#fiber-1-1').value='I1';let matched=V39Catalogue.filterRows();assert(matched.some(r=>r[0]==='G00022'));assert(matched.every(r=>V39Catalogue.matchesPairs(r[7],[['I0','I1'],['I0','I1']],false)||V39Catalogue.matchesPairs(r[7],[['I0','I1'],['I0','I1']],true)));console.log('injective fiber matching OK');
 for(const id of ['G00022','G00001','G02284','B1120-08-P01','B0763-09-LAZY','B0976-01-L1-FAST','B0981-07-L1-RECIPE','B0842-05-LAZY']){
  const r=V39Catalogue.rows.find(x=>x[0]===id||x[8]===id);assert(r,'missing sample '+id);const target=new N('div');await V39Details.show(r,target);
  assert(target.textContent.includes('0. Model information'));
  assert(target.textContent.includes('1. Common number field'));
  assert(target.textContent.includes('2. The two elliptic surfaces'));
  assert(target.textContent.includes('3. Singular-fiber positions and Kodaira types'));
  assert(!target.textContent.includes('Normalized singular-fiber positions'));
  assert(!target.textContent.includes('Source slots'));
  assert(!target.textContent.includes('root rank'));
  assert(target.dataset.mathDone==='1');
  assert(target.textContent.includes('Copy GP'));assert(!target.textContent.includes('V43E'));assert(!target.textContent.includes('Computing exact'));assert(!target.textContent.includes('j-invariants'));  
  console.log('detail resolved',id,'chars',target.textContent.length);
 }
 const walk=(n,p)=>[...(p(n)?[n]:[]),...n.children.flatMap(x=>walk(x,p))];
 const changed=V39Catalogue.rows.find(r=>r[8]==='B0037-S');const ct=new N('div');await V39Details.show(changed,ct);const switches=walk(ct,n=>n.type==='checkbox');assert.equal(switches.length,1);assert(!switches[0].checked);assert(ct.textContent.includes('Galois conjugates identifier'));const oldtext=ct.textContent;const oldSurfaces=walk(ct,n=>n.className==='surface').map(n=>n.textContent);switches[0].checked=true;await switches[0].onchange();assert(ct.textContent.includes('\\beta='));assert.notEqual(ct.textContent,oldtext);const compactSurfaces=walk(ct,n=>n.className==='surface').map(n=>n.textContent);assert(compactSurfaces.some((x,i)=>x!==oldSurfaces[i]));switches[0].checked=false;await switches[0].onchange();assert.equal(ct.textContent,oldtext);const removed=new N('div');await V39Details.show(V39Catalogue.rows.find(r=>r[0]==='G00006'),removed);assert.equal(walk(removed,n=>n.type==='checkbox').length,0);assert.equal(await V39Data.get('compact-map','G00006'),null);console.log('shared compact switch, parameter restoration and removed variants OK');
 const q=V39Catalogue.rows.find(x=>x[0]==='G00001');const qtarget=new N('div');await V39Details.show(q,qtarget);assert(qtarget.textContent.includes('4. Parabolic Frobenius traces (p < 99)'));
 const qrec=await V39Data.get('record-map',q[8]);assert(qrec.parabolic_frobenius);assert.equal(qrec.parabolic_frobenius.traces.length,25);assert.equal(qrec.surfaces.length,2);assert(qrec.field.H_gp);assert.equal(qrec.parabolic_frobenius.lmfdb_label,'108.4.a.b');assert(Number.isInteger(qrec.parabolic_frobenius.twist_D));
 const nonrat=V39Catalogue.rows.find(x=>x[0]==='G02284');const nrec=await V39Data.get('record-map',nonrat[8]);assert(!nrec.field.generator_alias_gp);const ntarget=new N('div');await V39Details.show(nonrat,ntarget);assert(!ntarget.textContent.includes('\\beta='));
 const quadratic=V39Catalogue.rows.find(x=>x[8]==='B0016-S');assert(quadratic);const qr=await V39Data.get('record-map',quadratic[8]);assert(qr.parabolic_frobenius.prime_ideal_traces.some(x=>x[3]==='inert'&&x[1]===25&&x[4]===-78));assert(qr.parabolic_frobenius.prime_ideal_traces.some(x=>x[0]===7&&x[2]===3&&x[4]===30));const qt=new N('div');await V39Details.show(quadratic,qt);assert(qt.textContent.includes('4. Parabolic Frobenius traces (p < 99)'));assert(qt.textContent.includes('(7, α − 3)'));assert(qt.textContent.includes('Norm N𝔭'));assert(qr.parabolic_frobenius.prime_ideal_traces.some(x=>x[0]===89&&x[1]===7921&&x[3]==='inert'&&Number.isInteger(x[4])));assert(qt.textContent.includes('7921'));assert(qt.textContent.includes('(89)'));console.log('quadratic split and inert trace tables OK');
 for(const kind of [1,2]){const candidates=V39Catalogue.rows.filter(r=>r[6]===2&&r[15]);let matched=false;for(const r of candidates){const f=(await V39Data.get('record-map',r[8])).parabolic_frobenius;if(f.modular_match.coefficient_field_degree!==kind||!f.twist_delta_gp)continue;const target=new N('div');await V39Details.show(r,target);assert(target.textContent.includes(f.lmfdb_label));assert(target.textContent.includes('Quadratic twist δ'));assert(target.textContent.includes('coefficient field degree '+kind));matched=true;break;}assert(matched);}
 get('#reset').listeners.click[0]();
 const hb=await V39Data.map('hb-models'),hf=await V39Data.map('hb-forms');assert.equal(Object.keys(hb).length,632);assert.equal(Object.keys(hf).length,115);
 const oldOptions=get('#rational').children.map(n=>n.value);assert.equal(oldOptions.length,415);assert.equal(oldOptions.filter(x=>/^[HB]\.sqrt/.test(x)).length,115);assert(oldOptions.slice(-115).every(x=>/^[HB]\.sqrt/.test(x)));
 for(const label of Object.keys(hf)){get('#rational').value=label;const found=V39Catalogue.filterRows();assert(found.length);assert(found.every(r=>hb[r[0]]?.label===label));assert.equal(found.length,Object.values(hb).filter(x=>x.label===label).length)}
 get('#rational').value='';get('#query').value='H.sqrt5.451.a';assert(V39Catalogue.filterRows().length);get('#query').value='';
 let clipboard='';Object.defineProperty(global,'navigator',{configurable:true,value:{clipboard:{writeText:async s=>{clipboard=s}}}});
 function walkHB(n){return [n,...n.children.flatMap(walkHB)]}
 for(const label of ['H.sqrt5.451.a','B.sqrt-15.36.a','B.sqrt-15.75.a']){
  const id=Object.keys(hb).find(k=>hb[k].label===label), r=V39Catalogue.rows.find(x=>x[0]===id),target=new N('div');await V39Details.show(r,target);assert(target.textContent.includes(label));assert(target.textContent.includes('Base field class number'));assert(target.textContent.includes('Associated '+(label[0]==='H'?'Hilbert':'Bianchi')+' modular form candidate'));
  const table=walkHB(target).find(n=>n.tagName==='TABLE'&&n.textContent.includes('Reference level')&&n.textContent.includes(label));assert(table);const rows=table.lastChild.children,twistRow=rows.at(-2),buttonRow=rows.at(-1);assert(twistRow.textContent.includes('Quadratic twist'));assert(!walkHB(twistRow).some(n=>n.tagName==='BUTTON'));assert.equal(buttonRow.children.length,1);assert.equal(walkHB(buttonRow).filter(n=>n.tagName==='BUTTON').length,2);const buttons=walkHB(table).filter(n=>n.tagName==='BUTTON');assert.equal(buttons.length,2);await buttons[0].onclick();const pre=walkHB(table).find(n=>n.tagName==='PRE');assert(pre&&pre.textContent.includes('hecke_eigenvalues='));await buttons[1].onclick();assert.equal(clipboard,pre.textContent);assert(clipboard.includes('quadratic_twist='));assert(clipboard.includes('eigenvector='));
 }
 console.log('PASS all 115 Hilbert/Bianchi search options, 632 model mappings, GP disclosure and identical clipboard output');
 console.log('degree-two modular details and combined search OK');
 const mrec=await V39Data.get('record-map',sample[8]);assert(mrec.field.H_gp&&!mrec.source_model&&!mrec.normalized_coordinates);
 const lazy=await V39Data.get('record-map','B0976-01-L1-FAST');assert(!lazy.definitions);assert(lazy.surfaces.every(x=>x.A_gp&&x.B_gp));
 const comp=await V39Data.get('record-map','B0981-07-L1-RECIPE');assert(!comp.compact);assert(comp.field.parameters.length<=3);const v=V39Exact.calculate(comp,[1,2]);assert(v[0].A.gp.includes('t'));assert(!v[0].A.gp.includes('['));assert(!v[0].N&&!v[0].J);assert(comp.fibers.groups.every(g=>g.position_gp&&!g.position_recipe));console.log('explicit parameters, equations, positions and retained rational traces OK');

 const descentCert=JSON.parse(require('zlib').gunzipSync(fs.readFileSync(path.join(root,'audit','v51-descent-certificates.json.gz'))));
 const descentIds=new Set(descentCert.map(c=>c.record_id));let descentCount=0;
 for(const r of V39Catalogue.rows.filter(r=>descentIds.has(r[8]))){
  const record=await V39Data.pair(r[0]),meta=await V39Data.get('model-map',r[0]);
  const target=new N('div');await V39Details.show(r,target);
  const sections=walk(target,n=>n.className==='model-section');const last=sections.at(-1);
  assert(last.children[0].textContent.includes('5. This threefold could be defined over'));
  assert(sections.at(-2).children[0].textContent.includes('4. Parabolic Frobenius traces'));
  const boxes=last.children.filter(n=>n.tagName==='DETAILS');assert.equal(boxes.length,2);
  assert.deepEqual(boxes.map(n=>n.children[0].textContent),['Threefold equation','Birational map']);
  const q=record.threefold_over_Q[meta.surface_order_in_original_record[0]===2?'reversed':'forward'];
  assert.equal(boxes[0].children[1].textContent,'\\['+q.equation_tex+'\\]');
  assert.equal(boxes[1].children[1].textContent,'\\['+q.map_tex+'\\]');
  descentCount++;
 }
 assert.equal(descentCount,76);assert(!qtarget.textContent.includes('This threefold could be defined over'));assert(!qt.textContent.includes('This threefold could be defined over'));
 console.log('V51 verified threefold equation and birational map controls:',descentCount,'models');
})().catch(e=>{console.error(e);process.exitCode=1});
