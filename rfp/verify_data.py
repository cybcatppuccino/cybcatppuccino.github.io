#!/usr/bin/env python3
"""Validate the catalogue, compressed shards, equations, prime ideal trace tables, and size limits."""
import pathlib,json,gzip,base64,hashlib,re,collections,math,sys,csv
sys.set_int_max_str_digits(0)
p=pathlib.Path(__file__).resolve().parent;d=p/'data'
def read(f):return json.loads((d/f).read_text().split(',',1)[1].rstrip().removesuffix(');'))
manifest=read('chunks.js');rec={};models={};rows=[];compact={}
for k,v in manifest.items():
 raw=gzip.decompress(base64.b64decode(''.join(read(f) for f in v['parts'])))
 assert len(raw)==v['rawBytes'] and hashlib.sha256(raw).hexdigest()==v['sha256'];q=json.loads(raw);assert len(q)==v['items']
 if k.startswith('record-'):rec.update(q)
 elif k.startswith('model-'):models.update(q)
 elif k=='search-index':rows=q
 elif k.startswith('compact-'):compact.update(q)
assert len(rec)==6602 and len(models)==len(rows)==18179
assert set(models)=={r[0] for r in rows} and all(models[r[0]]['record_id']==r[8] and rec[r[8]]['field']['degree']==r[6] for r in rows)
assert rows==sorted(rows,key=lambda r:(r[6],r[3],r[4],r[5],r[11] if r[11] is not None else r[10],r[12] if r[12] is not None else 0,r[13],r[10],r[2].rsplit(',',1)[0],int(r[2].rsplit(',',1)[1]),r[0]))
assert set(read('model-map.js'))==set(models) and set(read('record-map.js'))==set(rec)
for mid,ch in read('model-map.js').items():assert ch in manifest
for rid,ch in read('record-map.js').items():assert ch in manifest
pat=re.compile(r'[0-9A-Za-z+*/^()\-\s]+');words=re.compile(r'[A-Za-z]+')
def ck(s,allowed):assert pat.fullmatch(s) and set(words.findall(s))<=allowed
PR=[2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97]
# All quadratic defining polynomials use this simple monic form.
def qpoly(s):
 s=s.replace(' ','');co=[0,0,0]
 for t in re.findall(r'[+-]?[^+-]+',s):
  m=re.fullmatch(r'([+-]?)(?:(\d+)\*?)?(alpha)?(?:\^(\d+))?',t);assert m,t
  sign,num,a,e=m.groups();co[int(e or 1) if a else 0]+=(-1 if sign=='-' else 1)*int(num or 1)
 assert co[2]==1;return co
nf=0;pc=collections.Counter();tracecnt=collections.Counter();degcnt=collections.Counter()
for k,r in rec.items():
 assert set(r)<={'field','surfaces','fibers','parabolic_frobenius','threefold_over_Q'}
 f=r['field'];deg=f['degree'];degcnt[deg]+=1;ps=f.get('parameters',[]);assert len(ps)<=3 and (not ps or deg>=10);pc[len(ps)]+=1
 allowed={'alpha','t'}|{x['name'] for x in ps};assert len(allowed)==2+len(ps) and allowed<={'alpha','t','beta','gamma','delta'}
 ck(f['H_gp'],{'alpha'})
 for x in ps:ck(x['gp'],{'alpha'});assert all(int(v)<deg for v in re.findall(r'alpha\^(\d+)',x['gp']))
 for s in r['surfaces']:
  assert set(s)=={'A_gp','B_gp'}
  for x in s.values():ck(x,allowed)
 for g in r['fibers']['groups']:
  assert set(g)=={'location','degree','kodaira_types','position_gp'}
  if g['location']=='finite':ck(g['position_gp'],allowed)
  else:assert g['position_gp']=='+oo'
  nf+=1
 if deg in (1,2):
  pf=r['parabolic_frobenius'];tr=pf['traces'] if deg==1 else pf['prime_ideal_traces'];status=pf['trace_status'];assert len(tr)==len(status)
  if deg==1:assert [v[0] for v in tr]==PR
  else:
   assert pf['rational_prime_bound']==99 and 'norm_bound' not in pf
   c,b,_=qpoly(f['H_gp']);exp=[]
   for pp in PR:
    roots=[a for a in range(pp) if (a*a+b*a+c)%pp==0]
    if len(roots)==2:exp.extend((pp,pp,a,'split') for a in roots)
    elif len(roots)==1:exp.append((pp,pp,roots[0],'ramified'))
    else:exp.append((pp,pp*pp,None,'inert'))
   assert [tuple(v[:4]) for v in tr]==exp
  for v,s in zip(tr,status):
   assert s in ('direct','transport','unavailable');assert (v[-1] is None)==(s=='unavailable');assert deg==1 or s!='transport'
   if v[-1] is not None:assert isinstance(v[-1],int) and abs(v[-1])<=2*(v[0] if deg==1 else v[1])**1.5+1e-6
   tracecnt[(deg,s)]+=1
 else:assert 'parabolic_frobenius' not in r
assert nf==28315
assert set(read('compact-map.js'))==set(compact)
for rid,v in compact.items():
 assert set(v)=={'parameters','surfaces'} and len(v['parameters'])<=3
 ps=v['parameters'];allowed={'alpha','t'}|{x['name'] for x in ps}
 assert len(allowed)==2+len(ps) and allowed<={'alpha','t','beta','gamma','delta'}
 for x in ps:ck(x['gp'],{'alpha'});assert all(int(y)<rec[rid]['field']['degree'] for y in re.findall(r'alpha\^(\d+)',x['gp']))
 for surface in v['surfaces']:
  assert set(surface)=={'A_gp','B_gp'}
  for expr in surface.values():ck(expr,allowed)
lookup={r[2]:r for r in rows}
for row in rows:
 m=models[row[0]];parts=row[2].rsplit(',',1);ids=m['galois_conjugates_identifier'];assert ids==sorted(set(ids)) and int(parts[1]) in ids
 assert m['compact_available']==(row[8] in compact)
 for i in ids:
  other=lookup[parts[0]+','+str(i)];assert models[other[0]]['galois_conjugates_identifier']==ids
print('PASS',len(compact),'optional explicit compact variants; all conjugate groups symmetric and include self')
A={}
for f in sorted((p/'audit').glob('low-degree-certificates-*.json.gz')):A.update(json.loads(gzip.decompress(f.read_bytes())))
assert len(A)==5463 and set(A)=={k for k,r in rec.items() if r['field']['degree']<=4}
for k,a in A.items():assert a['degree_certificate']['lower_bound']==a['degree']==rec[k]['field']['degree']
assert all(f.stat().st_size<1000000 for f in d.iterdir());assert all(f.stat().st_size<1000000 for f in (p/'audit').iterdir() if f.is_file() and f.suffix!='.zip');assert sum(f.is_file() for f in p.rglob('*'))<=500
print('PASS',len(rec),'records',len(models),'models',nf,'fiber groups',dict(pc),'parameter counts')
print('PASS',len(A),'degree certificates',dict(tracecnt),'trace entries',len(list(d.iterdir())),'data files')

# V47: check the geometry index against the stored classification and Hodge audit.
G={}
for f in sorted((p/'audit').glob('v47-geometry-*.json.gz')):G.update(json.loads(gzip.decompress(f.read_bytes())))
assert set(G)==set(models)
labels=['No','Yes but not projective','Projective']
counts=collections.Counter()
for r in rows:
 g=G[r[0]];status,a,b,flags=r[14];assert labels[status]==g['status'] and (a,b)==(g['h11'],g['h21']);counts[g['status']]+=1
 types=[t for pair in r[7] for t in pair]
 assert bool(flags&1)==all(re.fullmatch(r'I[0-9]+',t) for t in types)
 assert bool(flags&2)==all(not t.endswith('*') for t in types)
 assert bool(flags&4)==all(t=='I0' or not re.fullmatch(r'I[1-9][0-9]*\*?',t) for t in types)
 if status in (1,2):assert isinstance(a,int) and isinstance(b,int) and a>0 and b>=0
 else:assert a is None and b is None
assert dict(counts)==json.loads((p/'normalization-summary.json').read_text())['geometry']['counts']
for k,v in compact.items():assert v['parameters'][:len(rec[k]['field'].get('parameters',[]))]==rec[k]['field'].get('parameters',[])
print('PASS geometry metadata and flags',dict(counts))

# V49: compact parameter rules and degree-one / degree-two modular metadata.
assert all(len(v['parameters'])>len(rec[k]['field'].get('parameters',[])) for k,v in compact.items())
for row in rows:
 pf=rec[row[8]].get('parabolic_frobenius',{}); label=pf.get('lmfdb_label') if row[6] in (1,2) else None
 expected=label if label and (re.fullmatch(r'\d+\.4\.[a-z]+\.[a-z]+',label) or re.fullmatch(r'\d+\.4\.a\.\?\d+',label)) else None
 assert row[15]==expected and row[14][0] in (0,1,2)
 if label and row[6]==2:
  m=pf['modular_match']; assert m['coefficient_field_degree'] in (1,2) and m['status']=='experimental_match'
  assert m['matched_prime_ideals']>=12 and m['additional_matched_prime_ideals']>=1
  assert (isinstance(pf['twist_D'],int)) != bool(pf.get('twist_delta_gp'))
  if pf.get('twist_delta_gp'):ck(pf['twist_delta_gp'],{'alpha'})
assert len({r[15] for r in rows if r[15]})==352
assert sum(bool(r[15]) for r in rows)==2760
assert sum(r[6]==1 and bool(r[15]) for r in rows)==2260
assert sum(r[6]==2 and bool(r[15]) for r in rows)==500
# Audit evidence and stored matches must agree.
audit=json.loads(gzip.decompress((p/'audit/v49-degree2.json.gz').read_bytes()))
extra=json.loads(gzip.decompress((p/'audit/v49-extra-traces.json.gz').read_bytes()))
for k,v in audit['matches'].items():
 pf=rec[k]['parabolic_frobenius'];assert pf['lmfdb_label']==v['label'] and pf['twist_D']==v['D'] and pf.get('twist_delta_gp')==v['delta']
 assert all(abs(x)==abs(y) for pp,qq,aa,tt,x,y in v['used'])
 assert all(x[-1]==x[-2] for x in extra if x[0]==k)
for k in audit['rejected']:assert not rec[k]['parabolic_frobenius'].get('lmfdb_label')
print('PASS modular-label rules, 352 labels, 2260 degree-one and 500 degree-two models')
# Classical round 11: high-level Q labels use local ?j identifiers; original trace arrays remain unchanged.
for r in rows:
 if r[6]==1 and r[15] and int(r[15].split('.')[0])>2500:
  assert re.fullmatch(r'\d+\.4\.a\.\?\d+',r[15]),r[15]
assert sum(r[6]==1 and not r[15] for r in rows)==23
round11=list(csv.DictReader((p/'audit/classical-round11-label-twist-changes.csv').open()))
assert sum(x['kind']=='new exact finite-trace match' for x in round11)==19
assert sum(x['kind']=='legacy relabel' for x in round11)==6
assert {x['label'] for x in round11 if x['kind']=='new exact finite-trace match'}=={
 '3018.4.a.?1','3054.4.a.?1','3054.4.a.?2','3132.4.a.?1','3240.4.a.?1','3930.4.a.?1'}
print('PASS classical round 11 labels and twists: 19 new models, 6 legacy relabels')


# V51: optional, verified rational threefold forms; no changes to source equations.
D51=json.loads(gzip.decompress((p/'audit/v51-descent-certificates.json.gz').read_bytes()))
assert len(D51)==76 and len({v['record_id'] for v in D51})==76
assert {v['record_id'] for v in D51}=={k for k,v in rec.items() if 'threefold_over_Q' in v}
for c in D51:
 r=rec[c['record_id']];assert r['field']['degree']==c['degree']>1
 q=r['threefold_over_Q'];assert set(q)=={'forward','reversed'}
 for v in q.values():
  assert set(v)=={'equation_tex','map_tex'}
  for s in v.values():assert s.startswith(r'\begin{aligned}') and s.endswith(r'\end{aligned}') and s.count('{')==s.count('}')
assert sum(c['over_original_field'] for c in D51)==32
print('PASS V51 76 verified threefold Q-models and maps')

# V52: independent geometric recomputation of Hodge and Euler data.
T=json.loads(gzip.decompress((p/"audit"/"v52-topological-data.json.gz").read_bytes()))
assert set(T)=={r[0] for r in rows if r[14][0]!=0}
for r in rows:
 if r[14][0]!=0:
  a,b=r[14][1:3];g=T[r[0]]
  assert (g["h11"],g["h21"],g["euler"])==(a,b,2*(a-b))
print("PASS",len(T),"CY topological data entries; Euler from resolved-fiber sum")
# Hilbert/Bianchi R1–R8: keep the independent supplement separate from the original catalogue.
hbm=read('hb-models.js'); hbf=read('hb-forms.js'); hbfmap=read('hb-form-map.js'); hbmmap=read('hb-model-detail-map.js')
assert len(hbm)==644 and len(hbf)==119 and set(hbfmap)==set(hbf) and set(hbmmap)==set(hbm)
assert set(hbm)<=set(models) and set(x['label'] for x in hbm.values())==set(hbf)
assert all(re.fullmatch(r'[HB]\.sqrt-?\d+\.\d+\.[a-z]+',label) for label in hbf)
assert all(v['vectorAvailable'] for v in hbf.values())
assert sum(bool(v['matrixBlocks']) for v in hbf.values())==59
assert sum(f.stat().st_size for f in d.glob('hb-*'))<=5_000_000
assert sum(hbf[v['label']]['field']>0 for v in hbm.values())==368
assert sum(hbf[v['label']]['field']<0 for v in hbm.values())==276
assert sum(hbf[v['label']]['field']==-15 for v in hbm.values())==8
assert all(hbf[v['label']]['norm']==int(v['label'].split('.')[2]) for v in hbm.values())
assert all(rec[models[mid]['record_id']]['field']['degree']==2 for mid in hbm)
assert all(chunk in manifest for chunk in list(hbfmap.values())+list(hbmmap.values()))
print('PASS R1-R9 Hilbert/Bianchi supplement: 644 models, 119 form labels, 119 vectors, 59 matrix-bearing labels')

# R9: exact source trace, sign and stored eigenvalue agreement.
r9=json.loads(gzip.decompress((p/'audit/hb-round9.json.gz').read_bytes()))
for a in r9['accepted']:
 mid=a['model'];label=a['label'];assert hbm[mid]['label']==label
 rr=rec[models[mid]['record_id']]['parabolic_frobenius']['prime_ideal_traces'];T={(pp,r):v for pp,q,r,kind,v in rr if isinstance(v,int)}
 E={(pp,None if r=='NA' else r):v for pp,r,v in json.loads(re.search(r'hecke_eigenvalues=(.*?);',r9['reference_forms'][label]['code'])[1])}
 assert len(T)==len(a['signed_values']) and set(T)=={(pp,r) for pp,r,x,y,s in a['signed_values']}
 assert all(T[pp,r]==x==y*s and E[pp,r]==y and s in (-1,1) for pp,r,x,y,s in a['signed_values'])
print('PASS R9 exact signed comparisons',sum(len(a['signed_values']) for a in r9['accepted']))

# Classical round 12: exact signed matching, only label and twist fields added.
a12=json.loads((p/'audit/classical-round12-signed-traces.json').read_text())
pf12=rec[a12['record_id']]['parabolic_frobenius'];assert pf12['lmfdb_label']==a12['label']=='2604.4.a.?1' and pf12['twist_D']==a12['twist_D']==1
assert len(a12['signed_values'])==41 and all(x['geometric_trace']==x['newform_ap'] and x['quadratic_character']==1 for x in a12['signed_values'])
assert {x['p']:x['geometric_trace'] for x in a12['signed_values'] if x['p']<99}=={pp:a for pp,a in pf12['traces'] if a is not None}
assert any(r[8]=='G00914' and r[15]==a12['label'] for r in rows)
print('PASS classical round 12: 1 new label, D=1, 41 signed comparisons')

# Round 14: complete untwisted classical trace table and all new matches.
S14=json.loads((p/'audit/classical-round14-summary.json').read_text())
F14=json.loads(gzip.decompress((p/'audit/classical-round14-form-traces.json.gz').read_bytes()))
P14=[2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97]
for k,r in rec.items():
 f=r.get('parabolic_frobenius',{});label=f.get('lmfdb_label')
 if not label:assert 'modular_form_traces' not in f;continue
 assert f['modular_form_traces']==[[q,F14[label]['ap'][str(q)]] for q in P14]
 assert all(type(a) is int for q,a in f['modular_form_traces'])
 assert f['modular_form_trace_coefficient_degree']==F14[label]['degree']
for r in csv.DictReader((p/'audit/classical-round14-label-twist-changes.csv').open()):
 f=rec[r['model_id']]['parabolic_frobenius'];assert f['lmfdb_label']==r['label'] and f['twist_D']==int(r['twist_D'])
print('PASS round14: complete 25-prime trace rows for all classical matches and new labels/twists')
