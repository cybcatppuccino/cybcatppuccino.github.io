from match import *
s=json.load(open('pre2.json'));cache={}; counts=collections.Counter()
for k,ls in list(s['pre2'].items()):
 D,h,ts=s['meta'][k];new=[]
 for l,u in ls:
  if (D,l) not in cache:
   v=F2[l];n=key(l)[0]; eps=1 if l.split('.')[2]=='a' else -1
   # Necessary inner twist: trace zero on all n coprime to N*D with chi_K(n)=-1.
   good=abs(D) and all(n%p==0 for p in factors(D));
   if good:
    good=all(not int(v[m-1]) or math.gcd(m,n*D)!=1 or chi(D,m)!=-1 for m in range(1,len(v)+1))
   # nonzero purely anti-invariant coefficient anchor q
   anchors=[p for p in primerange(2,math.isqrt(len(v))+1) if math.gcd(p,n*D)==1 and chi(D,p)==-1 and int(v[p*p-1])+2*eps*p**3!=0]
   # check rationality at split primes with p^2 or p*q available.
   bad=set(); unchecked=set()
   for p in P:
    p=int(p)
    if n%p==0 or chi(D,p)!=1:continue
    T=int(v[p-1]);check=False
    if p*p<=len(v):
     check=True
     if 2*int(v[p*p-1])!=T*T-4*p**3:bad.add(p)
    for q in anchors:
     if p*q<=len(v):
      check=True
      if int(v[p*q-1])!=0:bad.add(p)
    if not check:unchecked.add(p)
   cache[D,l]=(bool(good),bad,unchecked,anchors)
  good,bad,unchecked,anchors=cache[D,l]
  if good and not bad and not any(p in unchecked for p,q,a,t,x,y in u if t=='split'):
   new.append([l,u]);counts['ok']+=1
  else:counts['rejected' if not good or bad else 'unchecked']+=1
 if new:s['pre2'][k]=new
 else:del s['pre2'][k]
print(counts,'records',len(s['pre2']),'new',len(set(s['pre2'])-set(s['pre'])))
json.dump(s,open('refined.json','w'))
