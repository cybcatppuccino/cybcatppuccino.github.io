#!/usr/bin/env python3
"""Validate the catalogue, compressed shards, equations, prime ideal trace tables, and size limits."""
import pathlib,json,gzip,base64,hashlib,re,collections,math,sys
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
 assert set(r)<={'field','surfaces','fibers','parabolic_frobenius'}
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
   c,b,_=qpoly(f['H_gp']);exp=[]
   for pp in PR:
    roots=[a for a in range(pp) if (a*a+b*a+c)%pp==0]
    if len(roots)==2:exp.extend((pp,pp,a,'split') for a in roots)
    elif len(roots)==1:exp.append((pp,pp,roots[0],'ramified'))
    elif pp*pp<99:exp.append((pp,pp*pp,None,'inert'))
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
assert all(f.stat().st_size<1000000 for f in d.iterdir());assert all(f.stat().st_size<1000000 for f in (p/'audit').iterdir() if f.is_file());assert sum(f.is_file() for f in p.rglob('*'))<=500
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

# V48: compact records must introduce new parameters; search labels agree with original rational records.
assert all(len(v['parameters'])>len(rec[k]['field'].get('parameters',[])) for k,v in compact.items())
for row in rows:
 label=rec[row[8]].get('parabolic_frobenius',{}).get('lmfdb_label') if row[6]==1 else None
 expected=label if label and re.fullmatch(r'\d+\.4\.[a-z]+\.[a-z]+',label) else None
 assert row[15]==expected and row[14][0] in (0,1,2)
assert len({r[15] for r in rows if r[15]})==259
assert sum(bool(r[15]) for r in rows)==2147
print('PASS V48 compact parameter, modular label and three-state resolution checks')
