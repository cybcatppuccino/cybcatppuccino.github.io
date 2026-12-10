#!/usr/bin/env python3
"""Recompute topological invariants from Kodaira configuration and generic Hom ranks.
Run from project root. Uses Burek--Cynk arXiv:2609.12522, Table 1, Prop 5.2.
For nonprojective crepant resolutions, divisor computation applies to the
Moishezon resolution using meromorphic line bundles and the ddbar lemma.
"""
import collections,base64,gzip,json,pathlib,re,sys
from verify_low import load
R=load();d=pathlib.Path('data');read=lambda f:json.loads((d/f).read_text().split(',',1)[1].rstrip().removesuffix(');'))
m=read('chunks.js');rows=json.loads(gzip.decompress(base64.b64decode(''.join(read(f) for f in m['search-index']['parts']))));models={}
for k,v in m.items():
 if k.startswith('model-'):models.update(json.loads(gzip.decompress(base64.b64decode(''.join(read(f) for f in v['parts'])))))
def n(t):
 if t=='I0':return 1
 if re.fullmatch(r'I\d+',t):return int(t[1:])
 if re.fullmatch(r'I\d+\*',t):return int(t[1:-1])+5
 return {'II':1,'III':2,'IV':3,'IV*':7,'III*':8,'II*':9}[t]
def e(t):return 0 if t=='I0' else n(t)+int(not re.fullmatch(r'I\d+',t))
def local(a,b):
 if 'I0' in (a,b):return n(a)*n(b),0
 if re.fullmatch(r'I\d+',b):a,b=b,a
 if re.fullmatch(r'I\d+',a):
  k=int(a[1:]);
  if re.fullmatch(r'I\d+',b):l=int(b[1:]);return k*l,2*k*l
  if re.fullmatch(r'I\d+\*',b):l=int(b[1:-1]);return k*(2*l+6),k*(4*l+12)
  if b=='II':return None
  l={'III':2,'IV':3,'IV*':12,'III*':18,'II*':30}[b];return k*l,2*k*l
 if re.fullmatch(r'I\d+\*',b):a,b=b,a
 if re.fullmatch(r'I\d+\*',a):
  k=int(a[1:-1]);return {'II':(3*k+5 if k else 6,6*k+12),'III':(6*k+11 if k else 12,12*k+24),'IV':(12*k+23,24*k+48)}.get(b)
 return {frozenset(['II']):(1,6),frozenset(['III']):(4,12),frozenset(['IV']):(10,24),frozenset(['II','IV*']):(12,24),frozenset(['II','III*']):(23,48),frozenset(['III','IV*']):(35,72)}.get(frozenset((a,b)))
counts=collections.Counter();changes=[];data={};local_counts=collections.Counter();checked_records=set();forbidden=[]
for r in rows:
 rid=r[8];rec=R[rid];order=models[r[0]]['surface_order_in_original_record'];pairs=[]
 for g in rec['fibers']['groups']:
  a,b=[g['kodaira_types'][i-1] for i in order];pairs += [(a,b)]*g['degree']
 assert collections.Counter(pairs)==collections.Counter(map(tuple,r[7])),(r[0],pairs,r[7])
 assert [sum(e(p[i]) for p in pairs) for i in (0,1)]==[12,12],r[0]
 mw=[8-sum(n(p[i])-1 for p in pairs if p[i]!='I0') for i in (0,1)]
 assert min(mw)>=0,(r[0],mw)
 status,h11,h21,flags=r[14];ls=[local(*p) for p in pairs];checked_records.add(rid)
 if any(x is None for x in ls):
  assert status==0 and h11 is None and h21 is None,r[0];forbidden.append(r[0]);continue
 assert status!=0,r[0]
 # Generic Hom rank is the catalogue's incidence classification: non-isotrivial isogenous D=1, CM-isotrivial B=2.
 hom={'B':2,'D':1}.get(r[4],0)
 a=3+hom+sum(mw)+sum(v[0]-1 for v in ls);chi=sum(v[1] for v in ls);assert chi%2==0
 b=a-chi//2;assert a>0 and b>=0
 if (a,b)!=(h11,h21):changes.append([r[0],h11,h21,a,b,chi])
 data[r[0]]={'h11':a,'h21':b,'euler':chi,'MW':mw,'hom_rank':hom};counts[status]+=1
 for p in pairs:local_counts[' x '.join(sorted(p))]+=1
summary={'models_checked':len(rows),'records_checked':len(checked_records),'CY_projective':counts[2],'CY_nonprojective':counts[1],'no_crepant_resolution':forbidden,'Hodge_changes':changes,'local_pairs':dict(sorted(local_counts.items())),'method':'Exact Kodaira data; Shioda–Tate ranks; local Euler and component table; catalogue generic Hom ranks. Moishezon assumption for analytic resolutions.'}
print(json.dumps(summary,indent=2));pathlib.Path('audit/v52-topology-summary.json').write_text(json.dumps(summary,indent=2)+'\n');pathlib.Path('audit/v52-topological-data.json.gz').write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
assert not changes,changes
