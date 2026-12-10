#!/usr/bin/env python3
"""Construct and independently verify rational equations and birational maps.
Run from project root: python audit/v51-build.py SEARCH_DIR OUTPUT_JSON.
The maps are over the algebraic closure; when scalings lie in K, they are over K.
All coefficients and substitutions are verified in exact rational arithmetic.
"""
import sys,pathlib,collections,json,math,itertools
import sympy as S
from sympy.polys.domains import QQ
from sympy.polys.rings import ring
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent));from verify_low import load
R=load();work=pathlib.Path(sys.argv[1]);output=pathlib.Path(sys.argv[2]);alpha,t,T,u,v,w,z=S.symbols('alpha t T u v w z');
def parse(s):return S.sympify(s.replace('^','**'),locals={'z':alpha,'alpha':alpha,'t':t})
def tex(x):return S.latex(x,fold_short_frac=False,order='lex')
def texp(x):return tex(x)
def br(s):return r'\left('+s+r'\right)'
def signed_terms(expr):return S.Add.make_args(S.expand(expr))
def isrational(x):return x.is_Rational

def squarefree(n):
 d=-1 if n<0 else 1;m=1
 for p,e in S.factorint(abs(int(n))).items():d*=p**(e%2);m*=p**(e//2)
 return int(d),int(m)

def solve_record(rid,kind,matrix):
 r=R[rid];H=S.Poly(parse(r['field']['H_gp']),alpha);degree=H.degree();assert kind=='chart',kind
 if degree!=2:raise NotImplementedError('higher-degree candidate')
 b,c=H.nth(1),H.nth(0);D,m=squarefree(b*b-4*c);s=S.sqrt(D);ar=(m*s-b)/2
 K=QQ.algebraic_field(s);P,X=ring('T',K);zero=K.zero;one=K.one
 def mk(a,b):return K([QQ.from_sympy(S.Rational(b)),QQ.from_sympy(S.Rational(a))])
 def k(x):
  if not isinstance(x,S.Basic):return K.convert(x)
  f=S.Poly(S.rem(x,H.as_expr(),alpha),alpha);a0,a1=f.nth(0),f.nth(1);return mk(a0-b*a1/2,m*a1/2)
 def pparse(e):
  f=S.Poly(e,t);return P.from_dict({(i[0],):k(co) for i,co in f.terms()})
 def expr(x):return K.to_sympy(x)
 def pair(x):
  c=x.to_list();a=QQ.to_sympy(c[-1]) if c else S.Integer(0);bb=QQ.to_sympy(c[-2]) if len(c)>1 else S.Integer(0);return a,bb
 def cj(x):
  a,b=pair(x);return mk(a,-b)
 def conjpoly(f):return P.from_dict({i:cj(c) for i,c in f.items()})
 def pe(f,variable=T):return S.Add(*(expr(c)*variable**i[0] for i,c in f.items()))
 def components(f,variable=T):
  q=[S.Integer(0),S.Integer(0)]
  for i,c in f.items():
   a,b=pair(c);q[0]+=a*variable**i[0];q[1]+=b*variable**i[0]
  return q
 def pull(f,n,N):
  a,b,c,d=N;return sum((cf*(a*X+b)**i[0]*(c*X+d)**(n-i[0]) for i,cf in f.items()),P.zero)
 def e_pull(e,N):return [pull(e[0],4,N),pull(e[1],6,N)]
 def canon(e):
  a,b=e
  if not a:return [a,b/b.LC]
  if not b:return [a/a.LC,b]
  q=a.LC/b.LC;return [a*q**2,b*q**3]
 def ratio(E,F):
  out=[]
  for e,f in zip(E,F):
   if bool(e)!=bool(f):return None
   if not e:out.append(None);continue
   q=f.LC/e.LC
   if e*q!=f or not q:return None
   out.append(q)
  a,b=out
  if a is not None and b is not None and a**3!=b**2:return None
  return out
 def mm(N,M):
  a,b,c,d=N;e,f,g,h=M;return [a*e+b*g,a*f+b*h,c*e+d*g,c*f+d*h]
 def det(N):return N[0]*N[3]-N[1]*N[2]
 def inv(N):return [N[3],-N[1],-N[2],N[0]]
 def normN(N):
  # A rational overall matrix scaling keeps the chart and can reduce coefficients.
  vals=[p for x in N for p in pair(x)];den=S.ilcm(*[x.q for x in vals]);nums=[int(x*den) for x in vals];g=math.gcd(*nums);return [x*K.convert(S.Rational(den,g)) for x in N]
 def rchart(N):return all(pair(q)[1]==0 for q in N)
 def height(x):return sum(len(str(q)) for q in pair(x))
 def ph(f):return sum(height(c)+2 for c in f.values())
 E=[[pparse(parse(e[key])) for key in ('A_gp','B_gp')] for e in r['surfaces']]
 N0=[k(parse(q)) for q in matrix];assert det(N0)
 # Exact square roots in K (for both nonzero A,B); use rational algebra, not numerical approximations.
 def sqrtK(q):
  a,b=pair(q)
  def sqrQ(x):
   if x<0:return None
   n,d=S.integer_nthroot(int(x.p),2),S.integer_nthroot(int(x.q),2)
   return S.Rational(n[0],d[0]) if n[1] and d[1] else None
  if not b:
   x=sqrQ(a)
   if x is not None:return k(x)
   y=sqrQ(a/D)
   if y is not None:return mk(0,y)
   return None
  n=sqrQ(a*a-D*b*b)
  if n is None:return None
  for nn in (n,-n):
   x=sqrQ((a+nn)/2)
   if x:
    h=mk(x,b/(2*x))
    if h*h==q:return h
  return None
 def geth(rr):
  a,b=rr
  if a is not None and b is not None:
   q=b/a;assert q**2==a and q**3==b
   h=sqrtK(q)
   return (h,2,q) if h is not None else (None,2,q)
  if a is not None:
   q=sqrtK(a)
   if q is not None:
    for q1 in (q,-q):
     h=sqrtK(q1)
     if h is not None:return h,4,a
   return None,4,a
  if b is not None:
   # Try all roots via exact polynomial factorization over K.
   if b==one:return one,6,b
   try:
    Y=S.Symbol('Y');fac=S.factor_list(Y**6-expr(b),Y,extension=s)[1]
    for f,e in fac:
     p=S.Poly(f,Y,extension=s)
     if p.degree()==1:
      h=K.from_sympy(S.cancel(-p.nth(0)/p.nth(1)));assert h**6==b;return h,6,b
   except Exception:pass
   return None,6,b
  raise ValueError('zero discriminant')
 def fval(q,p):
  if not q:return 10**9
  n,d=abs(int(q.p)),int(q.q);a=0
  while n%p==0:n//=p;a+=1
  while d%p==0:d//=p;a-=1
  return a
 def scale_rational(e,step=1):
  # Choose rational weighted content; avoid factoring giant numerators.
  vals=[(a,2+i) for i,f in enumerate(e) for x in f.values() for a in pair(x) if a]
  dens=set()
  for q,_ in vals:dens.update(S.factorint(int(q.q),limit=200))
  # Only common numerator primes can be removed by integral weighted scaling.
  g=math.gcd(*[abs(int(q.p)) for q,_ in vals]);dens.update(S.factorint(g,limit=200))
  q=S.Integer(1)
  for p in dens:
   e0=max(math.ceil(-fval(a,p)/w) for a,w in vals);e0=step*math.ceil(e0/step);q*=S.Integer(p)**e0
  return k(q)
 def ks(e,q):return [e[0]*q**2,e[1]*q**3]
 def score(F,N,rs):
  # Prefer simpler rational equations and short coordinate maps.
  return sum(ph(f) for f in F)+sum(height(x) for x in N)+sum(height(x) for rr in rs for x in rr if x is not None)+(0 if not N[1] and not N[2] and N[0]==N[3] else 20)
 def rationalpoly(f):return all(pair(x)[1]==0 for x in f.values())
 def get_candidates(N):
  # Base reparametrizations over Q. In addition to a small chart set,
  # map any rational singular support point to 0 or infinity, and any triple to 0,1,infinity.
  N=normN(N);yield N;yield normN(mm(N,[zero,one,one,zero]))
  Q=[(one,zero),(zero,one),(one,one)]
  for g in r['fibers']['groups']:
   if g['degree']!=1:continue
   if g['location']=='infinity':p=[one,zero]
   else:
    f=pparse(parse(g['position_gp']));p=[-f.get((0,),zero),f.LC]
   a,b,c,d=inv(N);U,V=a*p[0]+b*p[1],c*p[0]+d*p[1]
   if not V:q=(one,zero)
   else:
    q0=U/V
    if pair(q0)[1]:continue
    q=(q0,one)
   if q not in Q:Q.append(q)
  def dp(a,b):return a[0]*b[1]-a[1]*b[0]
  for p in Q:
   if p[1] and p[0]:yield normN(mm(N,[one,p[0],zero,one]))
  for a,b,c in itertools.permutations(Q,3):
   if not dp(a,b) or not dp(a,c) or not dp(b,c):continue
   M=[a[1]*dp(b,c),-a[0]*dp(b,c),c[1]*dp(b,a),-c[0]*dp(b,a)]
   yield normN(mm(N,inv(M)))
 # First identify exact conjugate/rational pair type (independent of chosen rational chart).
 F=[e_pull(e,N0) for e in E];C=[canon(e) for e in F]
 typ='ordered' if all(rationalpoly(f) for e in C for f in e) else 'swapped'
 if typ=='swapped':assert [conjpoly(f) for f in C[0]]==C[1],rid
 best=None;seen=set()
 # Try a short list of charts, select candidates by height, then exact root checks.
 shortlist=[]
 for N in sorted(get_candidates(N0),key=lambda m:sum(height(x) for x in m))[:35]:
  key=tuple(N)
  if key in seen:continue
  seen.add(key);F=[e_pull(e,N) for e in E];C=[canon(e) for e in F]
  if typ=='swapped':
   # Base charts and either surface as seed, allowing independent constant scaling.
   if C[1]!=[conjpoly(f) for f in C[0]]:continue
   for seed in (F[0],[conjpoly(f) for f in F[1]],C[0]):
    vals=[seed,ks(seed,scale_rational(seed)),ks(seed,scale_rational(seed,2))]
    for W in vals:
     W2=[conjpoly(f) for f in W];rs=[ratio(F[0],W),ratio(F[1],W2)]
     if None in rs:continue
     shortlist.append((score(W,N,rs),N,W,rs))
  else:
   if not all(rationalpoly(f) for e in C for f in e):continue
   W=[];rs=[]
   for e,ce in zip(F,C):
    opts=[ce,ks(ce,scale_rational(ce)),ks(ce,scale_rational(ce,2))]
    if all(rationalpoly(f) for f in e):opts.append(e)
    be=min(opts,key=lambda x:sum(ph(f) for f in x));W+=be;rs.append(ratio(e,be))
   assert None not in rs;shortlist.append((score(W,N,rs),N,W,rs))
 assert shortlist,rid
 # Check all reasonably short choices, prioritizing maps defined over the original K.
 shortlist.sort(key=lambda p:p[0]);best=None
 for sc,N,W,rs in shortlist[:50]:
  hs=[geth(rr) for rr in rs];overK=all(h[0] is not None for h in hs)
  rank=(not overK,sc)
  if best is None or rank<best[0]:best=(rank,N,W,rs,hs)
  if overK:break
 _,N,W,rs,hs=best;F=[e_pull(e,N) for e in E]
 # Independent exact verification of coefficient identities, including all weights.
 target=[W,[conjpoly(f) for f in W]] if typ=='swapped' else [W[:2],W[2:]]
 for i in range(2):
  assert ratio(F[i],target[i])==rs[i]
  h,n,q=hs[i]
  if h is not None:
   assert h**n==q
   assert F[i][0]*h**4==target[i][0] and F[i][1]*h**6==target[i][1]
  else:
   a,b=rs[i]
   if n==2:assert a==q**2 and b==q**3
   elif n==4:assert a==q and b is None
   else:assert n==6 and a is None and b==q
 # Display sqrt(D) using the already-declared alpha when necessary. The choice is fixed by alpha.
 # For sqrt(D) choose the embedding s=(2 alpha+b)/m; alpha is the record parameter.
 def oldexpr(q):
  a,bb=pair(q);return S.expand(a+bb*(2*alpha+H.nth(1))/m)
 a,bn,c,d=N;ident=(not bn and not c and a==d)
 if ident:
  # We may have a scalar chart matrix; display t=T only if denominator=1, else retain scaling.
  var=t
 else:var=T
 def pl(f):return components(f,var)
 if typ=='swapped':
  A0,As=pl(W[0]);B0,Bs=pl(W[1]);assert all(S.Poly(e,var).domain.is_QQ or S.Poly(e,var).domain.is_ZZ for e in (A0,As,B0,Bs))
  # Group polynomial coefficients, rather than introduce auxiliary symbols.
  rhs1=[(1,u**3),(3*D,u*v**2),(A0,u),(D*As,v),(B0,1)]
  rhs2=[(3,u**2*v),(D,v**3),(As,u),(A0,v),(Bs,1)]
  def terms(items):
   ss=''
   for co,mon in items:
    co=S.factor(co)
    if not co:continue
    neg=co.could_extract_minus_sign();e=-co if neg else co
    if mon==1:body=tex(e)
    elif e==1:body=tex(mon)
    else:
     cf=tex(e)
     if e.is_Add:cf=br(cf)
     body=cf+r'\,'+tex(mon)
    ss+=('-' if neg else ('+' if ss else ''))+body
   return ss or '0'
  lhs1=tex(w**2+D*z**2);lhs2=tex(2*w*z)
  eq=r'\begin{aligned}'+lhs1+'&='+terms(rhs1)+r'\\'+lhs2+'&='+terms(rhs2)+r'\end{aligned}'
 else:
  Eqs=[]
  for i in range(2):
   a0,aa=pl(W[2*i]);b0,bb=pl(W[2*i+1]);assert aa==bb==0
   x=S.Symbol(f'X_{i+1}');y=S.Symbol(f'Y_{i+1}')
   Eqs.append(tex(y**2)+'&='+tex(x**3+S.factor(a0)*x+S.factor(b0)))
  eq=r'\begin{aligned}'+r'\\'.join(Eqs)+r'\end{aligned}'
 # Explicit inverse map from Q coordinates to original coordinates; each factor uses the same chosen radical in x,y.
 base_num=oldexpr(a)*var+oldexpr(bn);base_den=oldexpr(c)*var+oldexpr(d)
 tmap='' if ident else r't&='+tex(S.cancel(base_num/base_den))+r'\\'
 def hmul(hinfo,power):
  h,n,q=hinfo
  if h is not None:return tex(oldexpr(h**power))
  qtex=tex(oldexpr(q));root=(r'\sqrt{'+qtex+'}' if n==2 else r'\sqrt['+str(n)+']{'+qtex+'}')
  if n==2 and power==2:return qtex
  if n==2 and power==3:return br(qtex)+root
  return br(root)+'^{'+str(power)+'}'
 def den_tex(i,power):
  h,n,q=hs[i]
  if h is not None:return tex(S.factor(oldexpr(h**power)*base_den**power))
  ht=hmul(hs[i],power);bt=tex(S.factor(base_den**power))
  return (ht if bt=='1' else br(bt)+br(ht))
 def frac(num,den):return num if den=='1' else r'\frac{'+num+'}{'+den+'}'
 st=tex(S.factor((2*alpha+H.nth(1))/m));sdisp=br(st) if S.factor((2*alpha+H.nth(1))/m).is_Add else st
 maps=[]
 for order in [(0,1),(1,0)]:
  if typ=='ordered':
   # Swap both rational equations and corresponding map coordinates when the record view reverses factors.
   eq_order=eq if order==(0,1) else eq.replace('X_{1}','XX2').replace('Y_{1}','YY2').replace('X_{2}','X_{1}').replace('Y_{2}','Y_{1}').replace('XX2','X_{2}').replace('YY2','Y_{2}')
  else:eq_order=eq
  lines=[]
  for i,j in enumerate(order):
   if typ=='swapped':
    sg='+' if j==0 else '-';xn='u'+sg+sdisp+r'\,v';yn='w'+sg+sdisp+r'\,z'
   else:xn=f'X_{{{i+1}}}';yn=f'Y_{{{i+1}}}'
   lines.append(f'x_{{{i+1}}}&='+frac(xn,den_tex(j,2))+r',\qquad '+f'y_{{{i+1}}}='+frac(yn,den_tex(j,3)))
  maps.append({'equation_tex':eq_order,'map_tex':r'\begin{aligned}'+tmap+r'\\'.join(lines)+r'\end{aligned}'})
 # Check linear coordinate change determinant and denominators explicitly.
 assert det(N) and base_den!=0 and D!=0 and all(q for rr in rs for q in rr if q is not None)
 # Record source equations and exact scalars in audit data, not in UI.
 cert={'record_id':rid,'degree':degree,'type':typ,'chart':[str(oldexpr(x)) for x in N],'scales':[{'root_power':n,'radicand':str(oldexpr(q)),'root_in_K':None if h is None else str(oldexpr(h))} for h,n,q in hs],'over_original_field':all(h[0] is not None for h in hs),'D':D,'target_coefficients':[[str(pe(f)) for f in e] for e in target]}
 return {'forward':maps[0],'reversed':maps[1]},cert

def worker(args):
 rid,(kind,M)=args
 try:
  a,c=solve_record(rid,kind,M);return rid,a,c,None
 except Exception as e:
  import traceback;return rid,None,None,traceback.format_exc()

if __name__=='__main__':
 candidates={};errors=[]
 for f in sorted(work.glob('*.out')):
  for line in f.read_text().splitlines():
   if line.startswith('ERR|'):errors.append(line);continue
   parts=line.split('|');assert len(parts)==7,line;rid,kind,sw,*M=parts;candidates[rid]=(kind,M)
 out={};certs=[];fails=[]
 from concurrent.futures import ProcessPoolExecutor,as_completed
 with ProcessPoolExecutor(max_workers=4) as ex:
  for task in as_completed([ex.submit(worker,item) for item in candidates.items()]):
   rid,a,c,err=task.result()
   if err:fails.append([rid,err]);print('FAIL',rid,err,flush=True)
   else:out[rid]=a;certs.append(c);print(rid,c['type'],c['over_original_field'],len(a['forward']['equation_tex']),flush=True)
   output.write_text(json.dumps({'records':out,'certificates':certs,'failures':fails,'scan_errors':errors},ensure_ascii=True,separators=(',',':')))
 output.write_text(json.dumps({'records':out,'certificates':certs,'failures':fails,'scan_errors':errors},ensure_ascii=True,separators=(',',':')));print('FINAL',len(out),'failures',len(fails),'scan errors',len(errors),flush=True)
