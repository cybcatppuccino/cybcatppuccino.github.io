from inspectdb import *
from loadforms import *
from sympy import factorint,kronecker_symbol
from functools import lru_cache
F=load('../wt4.zip'); F2=load('../wt4dim2.zip'); P=np.array(P); L=sorted(F,key=key); N=np.array([key(l)[0] for l in L]); A=np.array([F[l][P-1] for l in L]); G=N[:,None]%P!=0
@lru_cache(None)
def factors(n):return tuple(int(x) for x in factorint(abs(int(n))))
@lru_cache(None)
def chi(d,p):return int(kronecker_symbol(int(d),int(p)))
@lru_cache(None)
def ds(S):
 v=[1];
 for p in S:v += [p*x for x in v]
 return sorted(v+[-x for x in v],key=lambda d:(abs(d if d%4==1 else 4*d),d<0))
def fund(d):return d if d%4==1 else 4*d
def squarefree(d):return (-1 if d<0 else 1)*math.prod(int(p) for p,e in factorint(abs(d)).items() if e%2)
def mul(d,e):return fund(squarefree(d*e))
def signs(d,ps):return np.array([chi(int(d),int(p)) for p in ps])
if __name__=='__main__':
 canon={}; eq=[]
 for i,l in enumerate(L):
  ids=np.flatnonzero(np.all((~(G[:i]&G[i]))|(np.abs(A[:i])==np.abs(A[i])),axis=1))
  best=(l,1)
  for j in ids:
   ll=L[j]; upper=min(len(F[l]),len(F[ll]));ps=np.array([p for p in primerange(2,upper+1) if int(N[i])*int(N[j])%p!=0]);x=F[l][ps-1];y=F[ll][ps-1]
   if not np.array_equal(abs(x),abs(y)):continue
   nz=x!=0;ps=ps[nz];x=x[nz];y=y[nz]
   if len(ps)<20:continue
   for d in ds(tuple(sorted(set(factors(int(N[i])*int(N[j])))))):
    if np.array_equal(x,y*signs(d,ps)):
     best=(ll,fund(d));eq.append([l,ll,fund(d),len(ps)]);break
   if best[0]!=l:break
  canon[l]=best
 print('canon',len(set(v[0] for v in canon.values())),len(eq),'54',[(l,canon[l]) for l in L if l.startswith('54.4.')],flush=True)
 json.dump(dict(canon=canon,eq=eq),open('canon.json','w'))
 out={}; issues=[]; oldmissing=[]
 for k,r in rec.items():
  if r['field']['degree']!=1:continue
  pf=r['parabolic_frobenius'];old=pf.get('lmfdb_label');od=pf.get('twist_D');tr=dict(pf['traces']);x=np.array([tr[int(p)] or 0 for p in P]);valid=np.array([tr[int(p)] is not None for p in P]);
  if old in canon and od is not None:
   l,d=canon[old]; D=mul(d,od); j=L.index(l);use=valid&G[j]&(signs(D,P)!=0);ok=np.all(x[use]==(A[j]*signs(D,P))[use]);
   if not ok:issues.append([k,old,od,l,D,'old association contradicts source'])
   else:out[k]=dict(label=l,D=D,kind='canonical',n=int(use.sum()),old=old,oldD=od);continue
  if old and old not in canon:oldmissing.append([k,old,od])
  ids=np.flatnonzero(np.all(~(G&valid)|(abs(A)==abs(x)),axis=1)&((G&valid).sum(axis=1)>=15))
  for j in ids:
   l=L[j];S=tuple(sorted(set(factors(int(N[j])))|set(int(p) for p in P[~valid])|{2}));use=valid&G[j]; good=[]
   for d in ds(S):
    sg=signs(d,P[use]);
    if np.all(sg!=0) and np.array_equal(x[use],A[j,use]*sg):good.append(fund(d))
   if good:
    out[k]=dict(label=l,D=good[0],kind='trace rematch',n=int(use.sum()),old=old,oldD=od,alternatives=good);break
 print('Q matched',len(out),'issues',len(issues),'absent old',len(oldmissing),'unmatched',sum(r['field']['degree']==1 for r in rec.values())-len(out),flush=True)
 json.dump(dict(out=out,issues=issues,oldmissing=oldmissing),open('qmatch.json','w'))
