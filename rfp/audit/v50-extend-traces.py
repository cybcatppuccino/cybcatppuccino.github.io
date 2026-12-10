#!/usr/bin/env python3
"""Extend only quadratic-field traces to rational primes p<99. Run from project root.
Compile v50-quadratic-trace.cpp with g++ -O3 -std=c++17, then pass executable and work directory.
Requires sympy. Existing traces are retained; small inert primes and V49 extra data are cross-checked.
"""
import pathlib,json,gzip,base64,hashlib,collections,sys,subprocess,concurrent.futures,math
import sympy as S
sys.set_int_max_str_digits(0)
d=pathlib.Path('data'); audit=pathlib.Path('audit'); exe=str(pathlib.Path(sys.argv[1]).resolve()); w=pathlib.Path(sys.argv[2]);w.mkdir(exist_ok=True)
PR=[2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97]
def read(f):return json.loads((d/f).read_text().split(',',1)[1].rstrip().removesuffix(');'))
manifest=read('chunks.js'); records={}; shards={};rows=[]
for k,v in manifest.items():
 if not k.startswith(('record-','search-index')):continue
 o=json.loads(gzip.decompress(base64.b64decode(''.join(read(f) for f in v['parts']))))
 if k.startswith('record-'):records.update(o);shards[k]=o
 else:rows=o
cases={r[8]:r[4] for r in rows}; alpha,t=S.symbols('alpha t'); jobs={p:[] for p in PR if p>=5}; skipped=collections.Counter(); old={}; new={};
# Fixed nonsquare d for each p; every inert alpha field maps into F_p[u]/(u^2-d).
D={p:next(x for x in range(2,p) if pow(x,(p-1)//2,p)==p-1) for p in jobs}
def parse(s,h):
 P=S.Poly(S.sympify(s.replace('^','**')),t);out=[]
 for i in range(P.degree()+1 if not P.is_zero else 0):
  c=S.Poly(S.rem(P.nth(i),h,alpha),alpha);out.append((S.Rational(c.nth(0)),S.Rational(c.nth(1))))
 return out
# Integral square rescaling of short Weierstrass coordinates when denominators occur.
def val(n,p):
 if not n:return 100000
 k=0
 while n%p==0:n//=p;k+=1
 return k
def integral(E,p):
 a,b=E; k=max([0]+[math.ceil((val(int(x.q),p)-val(int(x.p),p))/e) for A,e in [(a,4),(b,6)] for pair in A for x in pair if x]);return [[(x*p**(e*k),y*p**(e*k)) for x,y in A] for A,e in [(a,4),(b,6)]]
def convert(P,p,r,s,monic=False):
 if monic:
  # Multiply by a rational scalar to make the polynomial primitive at this inert prime.
  vals=[val(int(x.p),p)-val(int(x.q),p) for pair in P for x in pair if x];k=min(vals);P=[(a*S.Rational(p)**(-k),b*S.Rational(p)**(-k)) for a,b in P]
 def md(x):return int(x.p)%p*pow(int(x.q),-1,p)%p
 return [((md(a)+md(b)*r)%p)+p*((md(b)*s)%p) for a,b in P]
def fmt(v):return str(len(v))+' '+' '.join(map(str,v))
for i,(rid,r) in enumerate((x for x in records.items() if x[1]['field']['degree']==2)):
 pf=r['parabolic_frobenius']; h=S.sympify(r['field']['H_gp'].replace('^','**'));H=S.Poly(h,alpha);c,b=int(H.nth(0)),int(H.nth(1)); disc=b*b-4*c
 E=[[parse(e[z],h) for z in ('A_gp','B_gp')] for e in r['surfaces']];G=[(g['kodaira_types'],g['degree'],[(S.Integer(1),S.Integer(0))] if g['location']=='infinity' else parse(g['position_gp'],h)) for g in r['fibers']['groups']]
 for p in jobs:
  if pow(disc%p,(p-1)//2,p)!=p-1:continue
  key=f'{rid}:{p}';q=p*p
  if p<10:old[key]=next(x[-1] for x in pf['prime_ideal_traces'] if x[0]==p and x[3]=='inert')
  else:new[key]=None
  rt=(-b*pow(2,-1,p))%p; st=next(x for x in range(1,p) if (4*x*x*D[p]-disc)%p==0)
  try:
   Es=[fmt(convert(P,p,rt,st)) for e in E for P in integral(e,p)]
   Gs=[' '.join(ty)+' '+str(deg)+' '+fmt(convert(P,p,rt,st,True)) for ty,deg,P in G]
   jobs[p].append(' '.join([key,str(p),str(q),str(-D[p]),'0',cases[rid]]+Es+[str(len(Gs))]+Gs))
  except (ValueError,ZeroDivisionError):skipped[p]+=1
 if i%200==0:print('prepared',i,flush=True)
for p,lines in jobs.items():(w/f'{p}.in').write_text('\n'.join(lines)+'\n')
print('jobs',sum(map(len,jobs.values())),flush=True)
def run(p):
 with (w/f'{p}.in').open() as inp,(w/f'{p}.out').open('w') as out:subprocess.run([exe],stdin=inp,stdout=out,check=True)
 res={k:None if v=='null' else int(v) for k,v in (line.split() for line in (w/f'{p}.out').read_text().splitlines())};assert len(res)==len(jobs[p]);print('prime',p,'valid',sum(x is not None for x in res.values()),'total',len(res),flush=True);return res
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for res in pool.map(run,reversed(list(jobs))):
  for k,v in res.items():
   if k in new:new[k]=v
   else:
    assert k in old
    if old[k] is not None and v is not None:assert old[k]==v,(k,old[k],v)
# Cross-check existing independently calculated extended traces from V49 at inert primes.
extra=json.loads(gzip.decompress((audit/'v49-extra-traces.json.gz').read_bytes())); agree=0; mismatches=[]
for rid,p,q,root,expected,v in extra:
 k=f'{rid}:{p}'
 if root is None and k in new and v is not None and new[k] is not None:
  if new[k]!=v:mismatches.append([k,v,new[k]])
  else:agree+=1
assert not mismatches,mismatches
(w/'new.json').write_text(json.dumps(new));print('V49 extra crosschecks',agree,flush=True)
