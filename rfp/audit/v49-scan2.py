from match import *
from collections import defaultdict
from sympy import Symbol,Poly,sympify
alpha=Symbol('alpha');
@lru_cache(None)
def Dfield(h):return int(Poly(sympify(h.replace('^','**')),alpha).discriminant())
@lru_cache(None)
def chlab(n,d):
 if d==1:return 'a'
 if n%abs(d) or d<0:return None
 dd=[fund(x) for x in ds(tuple(factors(n))) if n%abs(fund(x))==0 and x!=1];dd.sort(key=lambda x:tuple(chi(x,p) for p in range(1,n+1) if math.gcd(n,p)==1));
 if d not in dd:return None
 i=dd.index(d)+1
 # index 0=a, 26=aa
 return chr(97+i) if i<26 else chr(96+i//26)+chr(97+i%26)
L2=sorted(F2,key=key);N2=np.array([key(l)[0] for l in L2]);A2=np.array([F2[l][P-1] for l in L2]);G2=N2[:,None]%P!=0; canonical=json.load(open('canon.json'))['canon'];
# two possible nebentypus: trivial or K, determine exact char label by quadratic character ordering
fields=sorted({Dfield(r['field']['H_gp']) for r in rec.values() if r['field']['degree']==2});allow={};
for d in fields:
 allow[d]=np.array([1 if l.split('.')[2]=='a' else -1 if chlab(n,d)==l.split('.')[2] else 0 for l,n in zip(L2,N2)])
print('allowed dim2', {d:int(np.count_nonzero(v)) for d,v in allow.items()},flush=True)
pre={}; pre2={};meta={}
for k,r in rec.items():
 if r['field']['degree']!=2:continue
 h=r['field']['H_gp'];D=Dfield(h); ts=[v for v in r['parabolic_frobenius']['prime_ideal_traces'] if v[-1] is not None];meta[k]=(D,h,ts)
 # exclude if split abs disagree (all quadratic twists)
 sp=defaultdict(set)
 for p,q,a,t,x in ts:
  if t=='split':sp[p].add(abs(x))
 if any(len(v)>1 for v in sp.values()):continue
 ids=np.ones(len(L),bool);id2=allow[D]!=0
 for p,q,a,t,x in ts:
  i=np.searchsorted(P,p)
  if t=='ramified':continue
  val=A[:,i] if t=='split' else A[:,i]**2-2*p**3
  ids &= (~G[:,i])|(abs(val)==abs(x))
  if t=='split':id2 &= (~G2[:,i])|(abs(A2[:,i])==2*abs(x))
  else:
   # compute trace a_p^2 from p^2 trace, when T=0 or T nonzero rational a_p
   jj=np.flatnonzero(id2&G2[:,i]);
   for j in jj:
    eps=allow[D][j];T=int(A2[j,i]);v=F2[L2[j]]; pp=p**2
    if T%2:id2[j]=False;continue
    if T:val=(T//2)**2-2*eps*p**3
    elif pp<=len(v):val=int(v[pp-1])//2-eps*p**3
    else:continue
    if abs(val)!=abs(x):id2[j]=False
  if not ids.any() and not id2.any():break
 for j in np.flatnonzero(ids):
  l=L[j]; used=[]
  for p,q,a,t,x in ts:
   if N[j]%p==0:continue
   y=int(F[l][p-1]); y=y*y-2*p**3 if t=='inert' else y
   if abs(y)!=abs(x):break
   used.append([p,q,a,t,x,y])
  else:
   if len(used)>=12 and len(set(v[0] for v in used))>=8:pre.setdefault(k,[]).append([l,used])
 for j in np.flatnonzero(id2):
  l=L2[j];v=F2[l];used=[]
  for p,q,a,t,x in ts:
   if N2[j]%p==0:continue
   ep=allow[D][j] if t=='inert' else 1; T=int(v[p-1]);pp=p*p
   if t=='inert':
    if T%2:break
    y=(T//2)**2-2*ep*p**3 if T else int(v[pp-1])//2-ep*p**3
    if pp<=len(v) and T and int(v[pp-1])!=2*((T//2)**2-ep*p**3):break
   else:
    if T%2:break
    y=T//2
    if pp<=len(v) and int(v[pp-1])!=2*(y*y-p**3):break
   if abs(y)!=abs(x):break
   used.append([p,q,a,t,x,y])
  else:
   if len(used)>=12 and len(set(v[0] for v in used))>=8:pre2.setdefault(k,[]).append([l,used])
print('pre',len(pre),sum(map(len,pre.values())),'pre2',len(pre2),sum(map(len,pre2.values())), 'new dim2',len(set(pre2)-set(pre)),flush=True)
print('dim2 label counts',collections.Counter(l for v in pre2.values() for l,u in v).most_common(40),flush=True)
json.dump(dict(pre=pre,pre2=pre2,meta=meta),open('pre2.json','w'),default=int)
