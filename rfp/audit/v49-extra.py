from match import *
import sympy as S,subprocess
alpha,t=S.symbols('alpha t');cases={r[8]:r[4] for r in rows};matches=json.load(open('d2match.json'))['out'];meta={};lines=[]
def coeffs(expr,p,root,h):
 P=S.Poly(S.sympify(expr.replace('^','**')),t);out=[]
 for i in range(P.degree()+1 if not P.is_zero else 0):
  c=S.rem(P.nth(i),h,alpha);a=S.expand(c).coeff(alpha,0);b=S.expand(c).coeff(alpha,1)
  def md(x):return int(x.p)%p*pow(int(x.q),-1,p)%p
  out.append((md(a)+md(b)*root)%p if root is not None else md(a)+p*md(b))
 return str(len(out))+' '+' '.join(map(str,out))
for k,m in matches.items():
 r=rec[k];h=S.sympify(r['field']['H_gp'].replace('^','**'));poly=S.Poly(h,alpha);c,b=int(poly.nth(0)),int(poly.nth(1));l=m['label'];N=key(l)[0];v=(F if m['dim']==1 else F2)[l];dim=m['dim'];ep=1 if l.split('.')[2]=='a' else -1
 if m['delta']:
  d=S.sympify(m['delta']);da,db=int(d.coeff(alpha,0)),int(d.coeff(alpha,1))
 else:da,db=m['D'],0
 norm=da*da-b*da*db+c*db*db
 count=0
 for p in [11,13,17,101,103,107,109,113,127,131,137,139,149,151]:
  if N%p==0 or norm%p==0:continue
  roots=[a for a in range(p) if (a*a+b*a+c)%p==0]
  if not roots and p>17:continue
  if roots and p<99:continue
  if len(roots)==1:continue
  if count>=6:break
  for root in roots or [None]:
   q=p*p if root is None else p
   if dim==1:y=int(v[p-1]);y=y*y-2*p**3 if root is None else y
   else:y=int(v[p*p-1])//2-ep*p**3 if root is None else int(v[p-1])//2
   sig=chi(norm,p) if root is None else chi(da+db*root,p)
   expected=y*sig
   try:
    E=[coeffs(e[x],p,root,h) for e in r['surfaces'] for x in ['A_gp','B_gp']];G=[]
    for g in r['fibers']['groups']:
     z='1 1' if g['location']=='infinity' else coeffs(g['position_gp'],p,root,h)
     G.append(' '.join(g['kodaira_types'])+' '+str(g['degree'])+' '+z)
    id=f'{k}:{p}:{root}';lines.append(' '.join([id,str(p),str(q),str(c%p if root is None else 0),str(b%p if root is None else 0),cases[k]]+E+[str(len(G))]+G));meta[id]=[k,p,q,root,expected];count+=1
   except (ValueError,ZeroDivisionError):continue
print('jobs',len(lines),flush=True)
proc=subprocess.run([__import__('os').environ.get('TRACE','./trace')],input='\n'.join(lines)+'\n',capture_output=True,text=True,check=True);res=[]
for line in proc.stdout.splitlines():
 id,a=line.split();res.append(meta[id]+[None if a=='null' else int(a)])
json.dump(res,open('extra.json','w'));bad=[x for x in res if x[-1] is not None and x[-1]!=x[-2]];print('extra',len(res),'valid',sum(x[-1]!=None for x in res),'bad',len(bad),'records bad',len(set(x[0] for x in bad)),bad[:15],flush=True)
