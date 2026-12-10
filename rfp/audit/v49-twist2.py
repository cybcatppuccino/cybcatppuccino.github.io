from match import *
from fractions import Fraction as Q
from sympy import Symbol,Poly,sympify
import subprocess,ast,itertools
s=json.load(open('refined.json'));gp=__import__('os').environ.get('GP','gp');alpha=Symbol('alpha');groups={};choices={};
for k in set(s['pre'])|set(s['pre2']):
 D,h,ts=s['meta'][k];missing={v[0] for v in rec[k]['parabolic_frobenius']['prime_ideal_traces'] if v[-1] is None}|{2,3};
 for l,u in s['pre'].get(k,[])+s['pre2'].get(k,[]):
  S=tuple(sorted(missing|set(factors(key(l)[0]))));g=(h,S); groups.setdefault(g,set()).update((p,q,a if a is not None else -1) for p,q,a,t,x,y in u);choices[k,l]=g
G=sorted(groups);script=['default(parisize,200000000);']
# exact squareclass basis: units, S-unit generators in class number one; cyclic class groups with even order handled by class parity kernel + global virtual unit
script.append('basis(b,S)={my(V=concat([b.tu[2]],Vec(b.fu)),P=[],c=b.clgp[2],g,e,piv=0,j,J,E,k); for(i=1,#S,P=concat(P,idealprimedec(b,S[i]))); if(!#c,return(concat(V,bnfsunit(b,P)[1]))); if(#c!=1,error("noncyclic class group")); c=c[1];g=b.clgp[3][1]; if(c%2==0,V=concat(V,[nfbasistoalg(b,bnfisprincipal(b,idealpow(b,g,c))[2])]));e=vector(#P,i,bnfisprincipal(b,P[i],0)[1]);if(c%2==0,for(i=1,#P,if(e[i]%2,piv=i;break)));for(i=1,#P,if(i==piv,next);J=P[i];if(c%2==0&&e[i]%2,J=idealmul(b,J,P[piv]));E=bnfisprincipal(b,J,0)[1];k=0;while((E+2*k)%c,k++);J=idealmul(b,J,idealpow(b,g,2*k));V=concat(V,[nfbasistoalg(b,bnfisprincipal(b,J)[2])]));V};')
script.append('runone(idx,H,S,T)={my(b=bnfinit(H),V=basis(b,S),pr,pp,q,r,slot,u,v,w,ss,poly);for(i=1,#V,poly=lift(V[i]);ss=List();for(j=1,#T,pp=T[j][1];q=T[j][2];r=T[j][3];slot=idealprimedec(b,pp);for(k=1,#slot,pr=slot[k];if(r>=0&&nfmodpr(b,x,pr)!=r,next);v=nfeltval(b,V[i],pr);u=V[i]/nfbasistoalg(b,pr[2])^v;w=nfmodpr(b,u,pr)^((q-1)/2);listput(ss,[v%2,if(w==1,1,-1)]);break));print([idx,Str(polcoef(poly,0)),Str(polcoef(poly,1)),Vec(ss)]))};')
# no p=2 observations? all direct >=5; verify
for i,(h,S) in enumerate(G):
 T=sorted(groups[h,S]);assert all(p>2 for p,q,a in T);script.append(f'runone({i},{h.replace("alpha","x")},{list(S)},{[list(t) for t in T]});')
open('twists.gp','w').write('\n'.join(script)+'\n');proc=subprocess.run([gp,'-q','-f'],input='\n'.join(script)+'\n',text=True,capture_output=True);open('twists.out','w').write(proc.stdout);open('twists.err','w').write(proc.stderr)
if proc.stderr:print('GP errors',proc.stderr[:2500],flush=True)
B=collections.defaultdict(list)
for ln in proc.stdout.splitlines():
 try:i,a,b,v=ast.literal_eval(ln);assert len(v)==len(groups[G[i]]);B[G[i]].append((Q(a),Q(b),v))
 except Exception as e:print('parse',ln[:100],e)
print('groups',len(G),'computed',len(B),'max basis',max(map(len,B.values())),flush=True)
# product modulo H; choose simple representatives by rational then small coefficient size; use rational twist search first
@lru_cache(None)
def squareclasses(g):
 h,S=g;H=Poly(sympify(h.replace('^','**')),alpha);c,b=int(H.nth(0)),int(H.nth(1)); T=sorted(groups[g]);vv=B[g];M=[(Q(1),Q(0),0,0)];
 for a,d,v in vv:
  vm=sum((x[0]&1)<<i for i,x in enumerate(v));sm=sum((x[1]==-1)<<i for i,x in enumerate(v));M += [(a*e-c*d*f,a*f+d*e-b*d*f,x^vm,y^sm) for e,f,x,y in M]
 # clear denominators by square, remove rational square factor; not a complete K-square normalization
 out=[]
 for a,b,vm,sm in M:
  den=math.lcm(a.denominator,b.denominator);a=int(a*den**2);b=int(b*den**2);gcd=math.gcd(a,b);sq=math.prod(int(p)**(e//2) for p,e in factorint(abs(gcd)).items());a//=sq**2;b//=sq**2
  out.append((a,b,vm,sm))
 return T,out
out={}; failed=[];counts=collections.Counter(); canonical=json.load(open('canon.json'))['canon']
for k in sorted(set(s['pre'])|set(s['pre2'])):
 D,h,ts=s['meta'][k]; found=[]
 for dim,ls in [(1,s['pre'].get(k,[])),(2,s['pre2'].get(k,[]))]:
  for l,u in sorted(ls,key=lambda item:key(item[0])):
   g=choices[k,l];S=g[1];T=sorted(groups[g]);inds={t:i for i,t in enumerate(T)};mask=0;neg=0;vm=0
   for p,q,a,t,x,y in u:
    i=inds[p,q,a if a is not None else -1];vm|=1<<i
    if y:mask|=1<<i;neg|=(x!=y)<<i
   # rational twists: restriction chi_D at split/ramified, +1 inert if unramified; prefer smallest discriminant
   rat=[]
   for d in ds(S):
    if all(chi(d,p)!=0 and x==y*(1 if t=='inert' else chi(d,p)) for p,q,a,t,x,y in u):rat.append(fund(d))
   if rat:
    found=dict(label=l,dim=dim,D=rat[0],delta=None,n=len(u),rational_primes=len(set(v[0] for v in u)),alternatives=rat,used=u,excluded=[v for v in ts if key(l)[0]%v[0]==0]);break
   if g not in B:continue
   T,M=squareclasses(g);cand=[(a,b) for a,b,v,z in M if not(v&vm) and z&mask==neg];
   if cand:
    a,b=min(cand,key=lambda x:(abs(x[0])+abs(x[1]),abs(x[1]),x[1]<0,x[0]<0));delta=str(a) if b==0 else f'{a}+({b})*alpha';found=dict(label=l,dim=dim,D=fund(squarefree(a)) if b==0 else None,delta=delta if b else None,n=len(u),rational_primes=len(set(v[0] for v in u)),alternatives_count=len(cand),used=u,excluded=[v for v in ts if key(l)[0]%v[0]==0]);break
  if found:break
 if found:out[k]=found;counts[(found['dim'],found['delta'] is None)]+=1
 else:failed.append(k)
print('MATCH',len(out),counts,'failed',len(failed),flush=True);print('labels',collections.Counter(x['label'] for x in out.values()).most_common(30),flush=True)
json.dump(dict(out=out,failed=failed),open('d2match.json','w'))
