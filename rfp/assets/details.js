/* Explicit model view: all equations and positions are displayed with the declared field parameters. */
(function(){'use strict';
const D=window.V39Data, X=window.V39Exact;
const el=(tag,txt,cls)=>{const a=document.createElement(tag);if(txt!==undefined)a.textContent=txt;if(cls)a.className=cls;return a};
function add(p,tag,txt,cls){const a=el(tag,txt,cls);p.append(a);return a}
const B=s=>'\\['+s+'\\]';
function math(p,s){return add(p,'div',B(s),'formula')}
async function copyGP(gp,btn){try{await navigator.clipboard.writeText(gp)}catch(e){const x=el('textarea');x.value=gp;document.body.append(x);x.select();let ok=false;try{ok=document.execCommand('copy')}catch(e){}x.remove();if(!ok){btn.textContent='Expand to select';return}}btn.textContent='Copied';setTimeout(()=>btn.textContent='Copy GP',1200)}
function gpMath(p,label,v,suffix='',inline=false){const block=add(p,'div',undefined,'gp-formula'),row=add(block,'div',undefined,'gp-formula-row'),tools=add(row,'div',undefined,'gp-tools'),body=add(row,'div',undefined,'gp-math'),toggle=add(tools,'button','▸ GP'),btn=add(tools,'button','Copy GP'),panel=add(block,'div',undefined,'gp-panel');toggle.type=btn.type='button';toggle.setAttribute('aria-expanded','false');toggle.setAttribute('aria-label','Show or hide GP expression');btn.setAttribute('aria-label','Copy GP expression');panel.hidden=true;let pre;toggle.onclick=()=>{panel.hidden=!panel.hidden;toggle.setAttribute('aria-expanded',String(!panel.hidden));toggle.textContent=panel.hidden?'▸ GP':'▾ GP';if(!panel.hidden&&!pre)pre=add(panel,'pre',v.gp)};btn.onclick=()=>copyGP(v.gp,btn);if(v.tex!==null){const tex=label+v.tex+suffix;if(inline)body.append(inlineMath(tex));else math(body,tex)}else{add(body,'div','\\('+label+'\\)','poly-label');const b=add(body,'div',undefined,'poly-text');const shown=v.displayGp??v.gp;const greek={alpha:'α',beta:'β',gamma:'γ',delta:'δ'};if(shown.length>20000){b.textContent=shown.replace(/\b(alpha|beta|gamma|delta)\b/g,x=>greek[x]).replace(/\*/g,'·')}else{const re=/\b(alpha|beta|gamma|delta)\b|\^(\d+)|\*/g;let last=0,m;while((m=re.exec(shown))){if(m.index>last)b.append(shown.slice(last,m.index));if(m[2])add(b,'sup',m[2]);else b.append(m[1]?greek[m[1]]:'·');last=re.lastIndex}if(last<shown.length)b.append(shown.slice(last))}if(suffix)b.append(suffix)}return block}
// The existing GP controls share a single, lazily loaded reference code payload.
async function hbDetails(p,id){
 const models=await D.map('hb-models'), m=models[id]; if(!m)return;
 const f=(await D.map('hb-forms'))[m.label]; if(!f)throw Error('Missing modular form '+m.label);
 add(p,'h4','Associated '+(f.field>0?'Hilbert':'Bianchi')+' modular form candidate');
 if(f.analyticCandidate){
  const body=el('div'), v=X.expression(m.twist);
  if(v.tex!==null)body.append(inlineMath(v.tex));else body.textContent=m.twist.replace(/\balpha\b/g,'α').replace(/\*/g,'·');
  if(m.referenceConjugate){body.append(' (conjugate reference: ');body.append(inlineMath('\\alpha\\mapsto '+m.conjugationTex));body.append(')');}
  const t=tbl(p,['Property','Value'],[['Label',m.label],['Base field',inlineMath('\\mathbb Q(\\sqrt{'+f.field+'})')],['Base field class number',String(f.classNumber)],['Weight',inlineMath('(4,4)')],['Reference level',f.levelTex?inlineMath(f.levelTex):'/'],['Level norm',String(f.norm)],['Coefficient field',inlineMath('\\mathbb Q')],['Quadratic twist',body]]);
  t.setAttribute('title','Analytic conductor and finite trace candidate; not a certified newform or proven minimal conductor.');
  return;
 }
 const block=el('div',undefined,'gp-formula hb-gp-controls'),row=add(block,'div',undefined,'gp-formula-row'),tools=add(row,'div',undefined,'gp-tools'),body=el('div'),toggle=add(tools,'button','▸ GP'),btn=add(tools,'button','Copy GP'),panel=add(block,'div',undefined,'gp-panel');
 toggle.type=btn.type='button';toggle.setAttribute('aria-expanded','false');toggle.setAttribute('aria-label','Show or hide GP expression');btn.setAttribute('aria-label','Copy GP expression');panel.hidden=true;
 const v=X.expression(m.twist); if(v.tex!==null)body.append(inlineMath(v.tex));else body.textContent=m.twist.replace(/\balpha\b/g,'α').replace(/\*/g,'·');
 let promise,pre;const payload=()=>promise||(promise=Promise.all([D.get('hb-form-map',m.label),D.get('hb-model-detail-map',id)]).then(([code,twist])=>{if(typeof code!=='string'||typeof twist!=='string')throw Error('Missing GP code');return code+'\n'+twist}).catch(e=>{promise=null;throw e}));
 toggle.onclick=async()=>{panel.hidden=!panel.hidden;toggle.setAttribute('aria-expanded',String(!panel.hidden));toggle.textContent=panel.hidden?'▸ GP':'▾ GP';if(!panel.hidden&&!pre){toggle.disabled=true;try{const code=await payload();pre=add(panel,'pre',code)}catch(e){panel.hidden=true;toggle.setAttribute('aria-expanded','false');toggle.textContent='▸ GP';}finally{toggle.disabled=false}}};
 btn.onclick=async()=>{btn.disabled=true;try{await copyGP(await payload(),btn)}finally{btn.disabled=false}};
 const t=tbl(p,['Property','Value'],[['Label',m.label],['Base field',inlineMath('\\mathbb Q(\\sqrt{'+f.field+'})')],['Base field class number',String(f.classNumber)],['Weight',inlineMath('(4,4)')],['Reference level',inlineMath(f.levelTex)],['Level norm',String(f.norm)],['Coefficient field',inlineMath('\\mathbb Q')],['Quadratic twist',body]]);
 const controlsRow=add(t.lastChild,'tr'), controlsCell=add(controlsRow,'td');controlsCell.setAttribute('colspan','2');controlsCell.append(block);
}
// One lazily loaded theta GP certificate per eligible classical form.
async function thetaDetails(p,label){
 if(!label)return;const N=Number(String(label).split('.')[0]);if(!(N>2500&&N<100000))return;
 const map=await D.map('theta-index'),key=map[label];if(!key)return;
 const block=add(p,'div',undefined,'gp-formula theta-gp-controls'),row=add(block,'div',undefined,'gp-formula-row'),tools=add(row,'div',undefined,'gp-tools'),body=add(row,'div','Theta certificate','gp-math'),toggle=add(tools,'button','▸ GP'),btn=add(tools,'button','Copy GP'),panel=add(block,'div',undefined,'gp-panel');
 toggle.type=btn.type='button';toggle.setAttribute('aria-expanded','false');toggle.setAttribute('aria-label','Show or hide theta certificate GP code');btn.setAttribute('aria-label','Copy theta certificate GP code');panel.hidden=true;
 let promise,pre;const payload=()=>promise||(promise=D.map(key).then(x=>{if(typeof x.gp!=='string')throw Error('Missing theta GP code');return x.gp}).catch(e=>{promise=null;throw e}));
 toggle.onclick=async()=>{panel.hidden=!panel.hidden;toggle.setAttribute('aria-expanded',String(!panel.hidden));toggle.textContent=panel.hidden?'▸ GP':'▾ GP';if(!panel.hidden&&!pre){toggle.disabled=true;try{pre=add(panel,'pre',await payload())}catch(e){panel.hidden=true;toggle.setAttribute('aria-expanded','false');toggle.textContent='▸ GP';toggle.setAttribute('title',String(e))}finally{toggle.disabled=false}}};
 btn.onclick=async()=>{btn.disabled=true;try{await copyGP(await payload(),btn)}catch(e){btn.textContent='GP unavailable';setTimeout(()=>btn.textContent='Copy GP',1200)}finally{btn.disabled=false}};
}
function traceCell(row,v,status){const c=add(row,'td',v===null?'—':String(v));if(status)c.setAttribute('title',status==='direct'?'Direct finite-field calculation':status==='transport'?'Exact unramified quadratic-character transport from previous trace':'Not certified');return c}
function modularTraceRow(body,traces,mf){if(!mf?.modular_form_traces)return;const vals=new Map(mf.modular_form_traces),row=add(body,'tr'),th=add(row,'th','Modular form trace');th.setAttribute('scope','row');const source=mf.modular_form_trace_source||'Untwisted classical modular form';th.setAttribute('title',source);for(const [p] of traces){const c=add(row,'td',vals.has(p)?String(vals.get(p)):'—');c.setAttribute('title','Untwisted classical modular form trace at rational p='+p+'; '+source)}}
function horizontal(p,traces,status=[],mf=null){const w=add(p,'div',undefined,'table-scroll'),t=add(w,'table',undefined,'trace-horizontal'),a=add(add(t,'thead'),'tr'),b=add(add(t,'tbody'),'tr');add(a,'th','Prime p').setAttribute('scope','row');add(b,'th','Parabolic Frobenius trace').setAttribute('scope','row');traces.forEach(([prime,v],i)=>{add(a,'th',String(prime)).setAttribute('scope','col');traceCell(b,v,status[i])});modularTraceRow(t.lastChild,traces,mf);if(status.includes('transport'))add(p,'p','Traces not directly certified at some primes are retained only by exact unramified quadratic-character transport. Hover a value for its provenance. A dash means unavailable.');else add(p,'p','A dash means the trace is unavailable, not zero.');}
function primeIdeals(p,traces,status=[],mf=null,degree=2){const w=add(p,'div',undefined,'table-scroll'),t=add(w,'table',undefined,'trace-horizontal'),a=add(add(t,'thead'),'tr'),body=add(t,'tbody'),b=add(body,'tr'),c=add(body,'tr'),d=add(body,'tr');add(a,'th','Prime ideal 𝔭').setAttribute('scope','row');add(b,'th','Norm N𝔭').setAttribute('scope','row');add(c,'th','Prime decomposition').setAttribute('scope','row');add(d,'th','Parabolic Frobenius trace').setAttribute('scope','row');traces.forEach(([prime,norm,root,kind,v],i)=>{const label=root===null?'('+prime+')':typeof root==='string'?'('+prime+', '+root.replace(/\balpha\b/g,'α').replace(/\*/g,'·')+')':'('+prime+', α'+(root===0?'':' − '+root)+')';add(a,'th',label).setAttribute('scope','col');add(b,'td',String(norm));add(c,'td',kind==='index'?'not certified':kind);traceCell(d,v,status[i])});modularTraceRow(body,traces,mf);if(mf?.modular_form_traces)add(p,'p','Modular form trace is the untwisted classical form trace at the underlying rational prime p (Galois-orbit trace for coefficient field degree 2), not a base-change trace at the prime ideal.');add(p,'p',degree===2?'The trace is an integer at each prime ideal of the common number field. In split or ramified columns α reduces to the indicated residue; for an inert prime (p), α satisfies H modulo p in the quadratic residue field. The underlying rational prime p is less than 99. A dash means unavailable, not zero.':'The trace is an integer at each certified prime ideal of the common number field. For a column (p, g(α)), the residue field is defined by the indicated factor g modulo p; for an inert prime (p), use H modulo p. Repeated factors are not certified; their displayed p^f is a formal residue-field size. The underlying rational prime p is less than 99. A dash means unavailable, not zero.');}
function typeLabel(t){return String(t).replace(/\d/g,d=>'₀₁₂₃₄₅₆₇₈₉'[Number(d)]).replace('*','∗')}
function sub(p,title){return add(p,'section',undefined,'model-section').appendChild(el('h3',title)).parentElement}
function tbl(p,heads,rows){const w=add(p,'div',undefined,'table-scroll'),t=add(w,'table'),tr=add(add(t,'thead'),'tr');heads.forEach(x=>add(tr,'th',x));const b=add(t,'tbody');rows.forEach(r=>{const tr=add(b,'tr');r.forEach(x=>{const td=add(tr,'td');if(x instanceof Node)td.append(x);else td.textContent=x??'—'})});return t}
function typeTex(t){const m=/^I(\d+)(\*)?$/.exec(t);return m?'I_{'+m[1]+'}'+(m[2]?'^{*}':''):String(t).replace('*','^{*}')}
function inlineMath(s){return el('span','\\('+s+'\\)')}
function profileText(s){return /^\d{3}$/.test(String(s))?'('+String(s).split('').join(',')+')':String(s)}
function conjugateCell(x,name){const a=el('span',(x.galois_conjugates_identifier||[Number(name.split(',').at(-1))]).join(','));if(x.galois_comparison_incomplete)a.setAttribute('title','Confirmed catalogue conjugates; some cross-record comparisons remain unverified.');return a}
function resolutionInfo(item){const z=item[14];if(!z)return [];const [status,a,b,flags]=z;const labels=['No','Yes but not projective','Projective'];const rows=[['Crepant resolution over C',labels[status]]];if(a!==null&&b!==null){rows.push(['CY threefold (trivial K; h¹(O)=h²(O)=0)','Yes'],['Projective CY threefold',status===2?'Yes':'No'],['Topological data',inlineMath('h^{1,1}='+a+',\\quad h^{2,1}='+b+',\\quad \\chi='+2*(a-b))]);}return rows;}
// Round 26: direct geometric isogeny witnesses, grouped by ordered cyclic degrees.
let isogenyPanelSeq=0;
function fiberPairText(pair){return '('+pair.map(typeLabel).join(', ')+')'}
function signature(groups,order){const counts=new Map();for(const g of groups){const p=JSON.stringify([g[0][order[0]-1],g[0][order[1]-1]]);counts.set(p,(counts.get(p)||0)+g[1])}return JSON.stringify([...counts].sort((a,b)=>a[0]<b[0]?-1:a[0]>b[0]?1:0))}
function orbitLink(orbit,geometry){const a=el('a',geometry||orbit);a.href='?model='+encodeURIComponent(geometry||orbit);return a}
function isogenySection(info,data,item,r,order,orbit){
 const box=add(info,'div',undefined,'isogeny-section');add(box,'h4','Isogeny');
 if(!data){add(box,'p','Isogeny data unavailable.','error');return}
 const [rid,sourceG,repOrder,repSig]=data.rep;
 const currentSig=signature((r.fibers?.groups||[]).map(g=>[g.kodaira_types,g.degree]),order),repGroups=repSig.map(g=>[g.slice(0,2),g[2]]);
 let sourceOrder=order,orientation='current';
 if(item[8]!==rid){const candidates=[[1,2],[2,1]].filter(o=>signature(repGroups,o)===currentSig);if(candidates.length===1){sourceOrder=candidates[0];orientation='transported'}else{sourceOrder=repOrder;orientation=candidates.length?'ambiguous':'representative'}}
 const targetCount=new Set(data.rows.filter(row=>row[0]!==Number(orbit.slice(1))).map(row=>row[0])).size;
 add(box,'p','Isogeny class '+data.class+' · '+data.size+' orbit'+(data.size===1?'':'s')+(targetCount?' · '+targetCount+' other orbit'+(targetCount===1?'':'s'):''),'isogeny-summary');
 if(!data.rows.length){add(box,'p','No nontrivial cyclic isogeny to a catalogue orbit or nontrivial cyclic self-isogeny in the finite classification. Scalar multiplication is not listed.','isogeny-note');return}
 if(item[6]>1){const p=add(box,'p',undefined,'isogeny-note');p.append('Geometric witnesses use representative ',orbitLink(orbit,sourceG),'. They certify orbit-level correspondences over a common constant extension, not the identification of individual complex embeddings.');if(orientation==='transported')p.append(' Fiber types and degrees are reordered to the current displayed surface types.');if(orientation==='ambiguous')p.append(' The two orientations have the same source fiber-type signature; the representative surface order is used.');if(orientation==='representative')p.append(' The representative surface order and fiber types are shown instead of an unverified identification with this record.');}
 if(data.rows.some(row=>row[2]===0||row[3]===0))add(box,'p','CM marks an isotrivial factor: degree 1 is the representative over the algebraic closure, with additional CM self-isogenies not enumerated.','isogeny-note');
 const unverified=data.rows.filter(row=>!row[6].length).length;
 if(unverified)add(box,'p',unverified+' degree candidate'+(unverified===1?' is':'s are')+' not individually certified; no exact fiber-pair arrows are shown for those rows.','isogeny-note');
 const wrap=add(box,'div',undefined,'table-scroll'),table=add(wrap,'table',undefined,'isogeny-table'),head=add(add(table,'thead'),'tr');for(const h of ['Isogeny degree','Target orbit','Surface correspondence','Fiber pairs'])add(head,'th',h).setAttribute('scope','col');const body=add(table,'tbody');
 for(const row of data.rows){
  const [target,swap,n,m,targetG,targetOrder,variants,path]=row,targetOrbit='O'+target,exact=variants.length>0;
  const degree=sourceOrder.map(i=>[n,m][i-1]),mapped=sourceOrder.map(i=>swap?3-i:i),targetSlots=mapped.map(i=>targetOrder.indexOf(i)+1);
  const dtext='deg ('+degree.map(v=>v===0?'1 (CM)':String(v)).join(', ')+')';
  const tr=add(body,'tr',undefined,'isogeny-key-row'+(exact?'':' isogeny-candidate'));
  const dcell=add(tr,'td',dtext);if(!exact)add(dcell,'span','Candidate','isogeny-status');
  const tcell=add(tr,'td');tcell.append(orbitLink(targetOrbit));if(targetOrbit===orbit)add(tcell,'span',' (self)','isogeny-status');
  add(tr,'td','1 → '+targetSlots[0]+', 2 → '+targetSlots[1]);
  const bcell=add(tr,'td'),btn=add(bcell,'button',exact?'▸ Compare':'▸ Status','isogeny-toggle');btn.type='button';btn.setAttribute('aria-expanded','false');btn.setAttribute('aria-label',(exact?'Compare fiber pairs for ':'Show candidate status for ')+dtext+' to '+targetOrbit);
  const disclosure=add(body,'tr',undefined,'isogeny-comparison-row');disclosure.hidden=true;const panel=add(disclosure,'td');panel.setAttribute('colspan','4');const id='isogeny-comparison-'+(++isogenyPanelSeq);disclosure.setAttribute('id',id);btn.setAttribute('aria-controls',id);let built=false;
  btn.onclick=()=>{
   disclosure.hidden=!disclosure.hidden;btn.setAttribute('aria-expanded',String(!disclosure.hidden));btn.textContent=disclosure.hidden?(exact?'▸ Compare':'▸ Status'):'▾ Hide';
   if(disclosure.hidden||built)return;built=true;
   if(!exact){add(panel,'p',targetOrbit===orbit?'This individual cyclic/CM self-map is a finite-field candidate, not a characteristic-zero certificate.':'The orbit equivalence is certified, but this particular degree and surface correspondence is still a finite-field candidate.','isogeny-note');if(path.length)add(panel,'p','Certified orbit path: '+path.join(' → '),'isogeny-note');return}
   const p=add(panel,'p',undefined,'isogeny-note');p.append(orbitLink(orbit,sourceG),' → ',orbitLink(targetOrbit,targetG),' · Target pairs follow the mapped source-factor order.');
   variants.forEach(([pairs,refs],i)=>{
    if(variants.length>1)add(panel,'h5','Fiber correspondence '+(i+1));
    const dataRows=pairs.map(q=>[fiberPairText(sourceOrder.map(j=>q[j-1])),'→',fiberPairText(mapped.map(j=>q[j+1])),String(q[4])]);
    const comparison=tbl(panel,[orientation==='representative'?'Source fiber pair (representative)':'Current fiber pair','','Target fiber pair','Root count'],dataRows);comparison.className='isogeny-pairs';
    const proof=add(panel,'p','Exact witness: '+refs[0].replace(/^~/,'')+(refs[0].startsWith('~')?' (dual)':'')+(refs.length>1?' · '+refs.length+' witness directions for this fiber comparison':''),'isogeny-certificate');proof.setAttribute('title',refs.map(x=>x.startsWith('~')?x.slice(1)+' (dual)':x).join(', '));
   });
  };
 }
}

async function show(item,target){
 const [id,old,name,category,incidence,profile,degree,pairs,rid]=item;
 const [x,r,orbits]=await Promise.all([D.get('model-map',id),D.pair(id),D.map('orbit-map')]);
 const orbit='O'+orbits.byG[Number(old.slice(1))];
 const isogeny=await D.get('isogeny-map',orbit);
 if(!x||!r)throw Error('Missing model data');
 const order=x.surface_order_in_original_record||[1,2];
 target.replaceChildren();

 const info=sub(target,'0. Model information');
 tbl(info,['Property','Value'],[
  ['Geometry identifier',name.replace(/,\d+$/,'')],
  ['Galois conjugates identifier',conjugateCell(x,name)],
  ['G number',orbits.members[orbits.byG[Number(old.slice(1))]].join(',')],
  ['a + b type',category],
  ['Incidence case',incidence],
  ['Profile',profileText(profile)],
  ['Joint support size',String(pairs.length)],
  ['Common field degree',String(degree)],
  ...resolutionInfo(item)
 ]);
 if(item[14]){const n=add(info,'p',item[14][0]===0?'No crepant resolution. Ordinary smooth projective resolutions exist, but are not crepant.':'Crepant resolution status is over C. CY is used here in the trivial-canonical, h¹(O)=h²(O)=0 sense, including non-Kähler Moishezon resolutions. Hodge numbers refer to the indicated crepant resolution.','resolution-note');}

 isogenySection(info,isogeny,item,r,order,orbit);

 const field=sub(target,'1. Common number field');
 math(field,'K=\\mathbb{Q}(\\alpha)'+(Number(degree)===1?'=\\mathbb{Q}':'')+',\\quad H(\\alpha)=0,\\quad [\\mathbb{Q}(\\alpha):\\mathbb{Q}]='+degree);
 gpMath(field,'H(\\alpha)=',X.expression(r.field.H_gp));
 const oldParameters=r.field.parameters||[];
 const parameterBox=add(field,'div');
 const setup=add(field,'div',undefined,'gp-setup');add(setup,'span','GP setup (for exact field evaluation): ');const setupBtn=add(setup,'button','Copy field setup');setupBtn.type='button';
 const gpName=n=>n==='gamma'?'Gamma':n;
 const gpExpr=s=>s.replace(/\bgamma\b/g,'Gamma');
 let activeParameters=oldParameters;
 function showParameters(parameters){activeParameters=parameters;if(window.MathJax?.typesetClear)window.MathJax.typesetClear([parameterBox]);parameterBox.replaceChildren();for(const par of parameters)gpMath(parameterBox,'\\'+par.name+'=',X.expression(par.gp));if(parameters.some(p=>p.name==='gamma'))add(parameterBox,'p','GP uses Gamma for γ because gamma is a built-in function.','gp-parameter-note');}
 showParameters(oldParameters);
 setupBtn.onclick=()=>copyGP('iferr(kill(t),err,0); iferr(kill(alpha),err,0); iferr(kill(beta),err,0); iferr(kill(Gamma),err,0); iferr(kill(delta),err,0); iferr(kill(H),err,0); t; alpha; H = '+r.field.H_gp+'; alpha = Mod(alpha,H);\n'+activeParameters.map(par=>gpName(par.name)+' = '+gpExpr(par.gp)+';').join('\n'),setupBtn);
 const surfaces=sub(target,'2. The two elliptic surfaces');
 math(surfaces,'E_i:y_i^2=x_i^3+A_i x_i+B_i');
 const oldValues=X.calculate(r,order),bodies=[];
 let compact=null,loading=null,control=null;
 const getCompact=()=>{if(!loading)loading=D.get('compact-map',rid).then(v=>{if(!v)throw Error('Missing compact equations');compact=v;return v}).catch(e=>{loading=null;throw e});return loading};
 function draw(i,use){const body=bodies[i];if(window.MathJax?.typesetClear)window.MathJax.typesetClear([body]);body.replaceChildren();const values=use?X.calculate(compact,order):oldValues;for(const key of ['A','B'])gpMath(body,key+'_{'+(i+1)+'}(t)=',values[i][key]);}
 function updateField(use){const wanted=use&&compact?compact.parameters:oldParameters;if(JSON.stringify(wanted)!==JSON.stringify(activeParameters)){showParameters(wanted);parameterBox.dataset.mathDone='';return typesetV39(parameterBox)}}
 if(x.compact_available){const label=add(surfaces,'label',undefined,'compact-toggle');control=add(label,'input');control.type='checkbox';control.checked=false;control.setAttribute('aria-label','Show compact equations for both surfaces');add(label,'span','Compact');}
 for(let i=0;i<2;i++){const box=add(surfaces,'div',undefined,'surface'),h=add(box,'h4',undefined,'surface-heading');add(h,'span','Surface '+(i+1));const body=add(box,'div');bodies.push(body);draw(i,false);}
 async function redraw(use){await updateField(use);for(let i=0;i<2;i++){draw(i,use);bodies[i].dataset.mathDone='';}for(const body of bodies)await typesetV39(body);}
 if(control)control.onchange=async()=>{control.disabled=true;try{if(control.checked)await getCompact();await redraw(control.checked)}catch(e){control.checked=false;await redraw(false);add(bodies[0],'p','Unable to load compact equations: '+e.message,'error')}finally{control.disabled=false}};

 const fs=sub(target,'3. Singular-fiber positions and Kodaira types');
 const fiberRows=(r.fibers?.groups||[]).map(g=>{
  const t1=g.kodaira_types[order[0]-1],t2=g.kodaira_types[order[1]-1];
  const pos=el('div');
  if(g.location==='infinity')gpMath(pos,'',{tex:'t=\\infty',gp:'+oo'},'',true);
  else gpMath(pos,'F(t)=',X.expression(g.position_gp),'=0',true);
  return [typeLabel(t1),typeLabel(t2),String(g.degree),pos];
 });
 tbl(fs,['Surface 1','Surface 2','Root count','Position'],fiberRows);

 if(Number(degree)===1&&r.parabolic_frobenius){
  const pf=sub(target,'4. Parabolic Frobenius traces (p < 99)');
  if(r.parabolic_frobenius.lmfdb_label&&r.parabolic_frobenius.twist_D!==null&&r.parabolic_frobenius.twist_D!==undefined){
   tbl(pf,['Modular form label','Quadratic twist D'],[[r.parabolic_frobenius.lmfdb_label,String(r.parabolic_frobenius.twist_D)]]);
  }
  await thetaDetails(pf,r.parabolic_frobenius.lmfdb_label);
  horizontal(pf,r.parabolic_frobenius.traces,r.parabolic_frobenius.trace_status||[],r.parabolic_frobenius);
 }else if([2,3,4].includes(Number(degree))&&r.parabolic_frobenius?.prime_ideal_traces){
  const pf=sub(target,'4. Parabolic Frobenius traces (p < 99)');
  const f=r.parabolic_frobenius,m=f.modular_match;
  if(f.lmfdb_label&&m){
   const delta=f.twist_delta_gp;
   const twist=delta?delta.replace(/\balpha\b/g,'α').replace(/\*/g,'·'):String(f.twist_D);
   tbl(pf,['LMFDB label (base change candidate)',delta?'Quadratic twist δ':'Quadratic twist D'],[[f.lmfdb_label,twist]]);
   const note='Classical newform with coefficient field degree '+m.coefficient_field_degree+'; experimental match at '+m.matched_prime_ideals+' original and '+m.additional_matched_prime_ideals+' additional prime ideals.'+(m.source_bad_prime_ideals_unchecked?' '+m.source_bad_prime_ideals_unchecked+' prime ideal at the source level was not checked.':'');
   add(pf,'p',note);
  }
  await thetaDetails(pf,f.lmfdb_label);
  await hbDetails(pf,id);
  primeIdeals(pf,r.parabolic_frobenius.prime_ideal_traces,r.parabolic_frobenius.trace_status||[],r.parabolic_frobenius,Number(degree));
 }

 if(Number(degree)>1&&r.threefold_over_Q){
  const q=r.threefold_over_Q[order[0]===2?'reversed':'forward'];
  const n=Number(degree)===2&&r.parabolic_frobenius?.prime_ideal_traces?5:4;
  const ds=sub(target,n+'. This threefold could be defined over \\(\\mathbb Q\\)');
  for(const [label,tex] of [['Threefold equation',q.equation_tex],['Birational map',q.map_tex]]){
   const block=add(ds,'details');block.open=true;add(block,'summary',label);math(block,tex);
  }
 }

 await typesetV39(target);
}
window.V39Details={show};
})();
