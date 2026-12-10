#!/usr/bin/env python3
"""Verify modular polynomial identities for the 16 newly classified case-D records.
Run from any directory: python audit/v48-verify-isogenies.py /path/to/gp
Only PARI/GP and the current original record shards are needed.
"""
import pathlib, json, gzip, base64, subprocess, sys, re, math
from fractions import Fraction
p=pathlib.Path(__file__).resolve().parents[1];d=p/'data'
def read(f):return json.loads((d/f).read_text().split(',',1)[1].rstrip().removesuffix(');'))
m=read('chunks.js')
def chunk(k):return json.loads(gzip.decompress(base64.b64decode(''.join(read(f) for f in m[k]['parts']))))
rows=chunk('search-index'); recmap=read('record-map.js'); selected=set(json.loads((p/'normalization-summary.json').read_text())['v48_projectivity_certified']); gp=sys.argv[1]; results={}
def psi(n):
 k=n;v=n
 for q in range(2,n+1):
  if k%q==0:
   v=v//q*(q+1)
   while k%q==0:k//=q
 return v
for r in rows:
 if r[0] not in selected or r[4]!='D':continue
 assert r[6]==1
 R=chunk(recmap[r[8]])[r[8]];A,B,C,D=[s[k] for s in R['surfaces'] for k in ('A_gp','B_gp')]
 d1=sum(int(a[1:]) for a,b in r[7] if re.fullmatch(r'I[1-9]\d*',a)); d2=sum(int(b[1:]) for a,b in r[7] if re.fullmatch(r'I[1-9]\d*',b));assert d1==d2 and d1>0
 cand=[n for n in range(1,d1+1) if d1%psi(n)==0]
 # Restrict candidates using the local Tate identity d*n1/n2 = square.
 def square(q):return math.isqrt(q.numerator)**2==q.numerator and math.isqrt(q.denominator)**2==q.denominator
 cand=[n for n in cand if all(square(Fraction(n*int(a[1:]),int(b[1:]))) for a,b in r[7] if re.fullmatch(r'I[1-9]\d*',a) and re.fullmatch(r'I[1-9]\d*',b))]
 code=f'x;y;z;t;alpha=0;A={A};B={B};C={C};D={D};j1=1728*4*A^3/(4*A^3+27*B^2);j2=1728*4*C^3/(4*C^3+27*D^2);\n'
 code+='hit=0;\n'
 for n in cand:
  if n==1:expr='j1==j2'
  elif n in (4,6,9):
   a,b={4:(2,2),6:(2,3),9:(3,3)}[n]
   expr=f'polresultant(subst(polmodular({a}),x,j1),subst(polmodular({b}),x,j2),y)==0 && j1!=j2'
  elif n==8:expr='polresultant(polresultant(subst(polmodular(2),x,j1),subst(polmodular(2),x,z),y),subst(subst(polmodular(2),x,j2),y,z),z)==0'
  else:expr=f'subst(subst(polmodular({n}),x,j1),y,j2)==0'
  code+=f'if(!hit && ({expr}),print("DEG:{n}");hit=1);\n'
 code+='quit;\n'
 proc=subprocess.run([gp,'-fq','-s','256M'],input=code,text=True,capture_output=True,timeout=30)
 hits=[int(x) for x in re.findall(r'DEG:(\d+)',proc.stdout)]
 if proc.stderr or not hits:raise RuntimeError((r[0],cand,proc.stdout,proc.stderr))
 results[r[0]]={'j_degree':d1,'verified_cyclic_isogeny_degree':hits[0],'candidate_degrees':cand,'fiber_pairs':r[7]};print(r[0],hits,flush=True)
assert len(results)==16
(p/'audit'/'v48-isogeny-check.json').write_text(json.dumps(results,indent=2)+'\n')
