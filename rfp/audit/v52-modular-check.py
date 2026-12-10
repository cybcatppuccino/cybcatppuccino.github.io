#!/usr/bin/env python3
"""Modular witnesses for nonrational unordered support invariants, and
independent finite-field Kodaira checks for expensive number-field records.
Usage: python audit/v52-modular-check.py GP WORK support|fib [ids.txt].
A differing invariant at two degree-one reductions at the same prime is
an exact obstruction to rationality; a matching reduction is not a proof of descent.
"""
import sys,pathlib,collections,json,subprocess,concurrent.futures,re
from verify_low import load
R=load();gp=sys.argv[1];work=pathlib.Path(sys.argv[2]);work.mkdir(exist_ok=True);mode=sys.argv[3];subset=set(pathlib.Path(sys.argv[4]).read_text().splitlines()) if len(sys.argv)>4 else None;root=pathlib.Path(__file__).resolve().parent
cv=lambda s:re.sub(r'\bgamma\b','Gamma',s.replace('alpha','z'))
header=f'read("{root}/algorithms.gp");read("{root}/v51-descent.gp");read("{root}/v52-descent.gp");default(parisizemax,1024M);\n'
blocks=[]
for rid,r in R.items():
 if subset is not None and rid not in subset:continue
 d=r['field']['degree'];G=collections.defaultdict(lambda:[0,[]])
 for g in r['fibers']['groups']:
  a=G[tuple(g['kodaira_types'])];a[0]+=g['degree'];a[1].append('('+cv(g['position_gp'])+')' if g['location']=='finite' else '1')
 if mode=='support' and (d==1 or 'threefold_over_Q' in r or not all(G.get((b,a),[0])[0]==v[0] for (a,b),v in list(G.items()))):continue
 E='['+','.join('['+','.join(cv(e[k]) for k in ('A_gp','B_gp'))+']' for e in r['surfaces'])+']'
 C='['+','.join('['+json.dumps(a)+','+json.dumps(b)+','+str(v[0])+','+'*'.join(v[1])+']' for (a,b),v in sorted(G.items()))+']'
 pars=''.join(cv(p['name'])+'='+cv(p['gp'])+';' for p in r['field'].get('parameters',[]))
 start=f'id={json.dumps(rid)};z=ZV;H={cv(r["field"]["H_gp"])};good=0;ob=0;'
 ev=f'z=rr[j];{pars}C={C};C=vector(#C,k,[C[k][1],C[k][2],C[k][3],C[k][4]*Mod(1,p)]);'
 if mode=='equiv':
  body=f'{ev}E={E};E=vector(2,k,vector(2,l,E[k][l]*Mod(1,p)));checkfib(E,C);P=modpoints(C,p);if(#P>=3,if(!#P0,P0=P;C0=C;E0=E;first=lift(rr[j]),good++;if(!modequiv(E0,C0,P0,E,C,P),ob=1;print("OBSTRUCT_EQUIV|",id,"|",p,"|",first,"|",lift(rr[j]));break)))'
  code=start+'forprime(p=101,1000000,rr=iferr(polrootsmod(H,p),err,[]);if(#rr<2,next);P0=[];first=0;for(j=1,#rr,iferr('+body+',err,0));if(ob||good>=100,break));if(!ob,print("NO_WITNESS_EQUIV|",id,"|",good));z=ZV;\n'
 elif mode=='support':
  body=f'{ev}val=supportfp(C);if(#val,if(!#V,V=val;first=lift(rr[j]),if(V!=val,ob=1;print("OBSTRUCT|",id,"|",p,"|",first,"|",lift(rr[j]),"|",liftall(V),"|",liftall(val));break)))'
  code=start+'forprime(p=101,2000,rr=iferr(polrootsmod(H,p),err,[]);if(#rr<2,next);V=[];first=0;for(j=1,#rr,iferr('+body+',err,0));if(ob,break);if(#V,good++);if(good>=10,break));if(!ob,print("NO_WITNESS|",id,"|",good));z=ZV;\n'
 else:
  body=f'{ev}E={E};E=vector(2,k,vector(2,l,E[k][l]*Mod(1,p)));checkfib(E,C);good++;print("GOOD|",id,"|",p,"|",lift(rr[j]));'
  code=start+'forprime(p=101,3000,rr=iferr(polrootsmod(H,p),err,[]);for(j=1,#rr,iferr('+body+',err,0));if(good>=5,break));print("CHECKED|",id,"|",good);z=ZV;\n'
 blocks.append((d,rid,code))
blocks.sort();print('MODE',mode,'COUNT',len(blocks),flush=True)
def run(bs):
 code=header+''.join(x[2] for x in bs)+'quit;\n'
 try:p=subprocess.run([gp,'-fq','-s','128M'],input=code,text=True,capture_output=True,timeout=20);lines=p.stdout.splitlines();stderr=p.stderr
 except subprocess.TimeoutExpired as e:lines=(e.stdout or b'').decode().splitlines() if isinstance(e.stdout,bytes) else (e.stdout or '').splitlines();stderr='timeout'
 done={x.split('|')[1] for x in lines if x.startswith(('OBSTRUCT|','NO_WITNESS|','CHECKED|','OBSTRUCT_EQUIV|','NO_WITNESS_EQUIV|'))};missing=[b for b in bs if b[1] not in done]
 if missing:
  if len(bs)==1:lines+=['TIMEOUT|'+bs[0][1]+'|'+stderr[-250:].replace('\n',' ')]
  else:
   m=len(missing)//2 or 1;lines+=run(missing[:m]);lines+=run(missing[m:]) if missing[m:] else []
 return lines
jobs=[blocks[i:i+12] for i in range(0,len(blocks),12)];alllines=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
 for i,f in enumerate(concurrent.futures.as_completed([ex.submit(run,b) for b in jobs])):
  alllines+=f.result();(work/'results.txt').write_text('\n'.join(alllines)+'\n')
  if i%5==0:print(i+1,'/',len(jobs),flush=True)
print(collections.Counter(x.split('|')[0] for x in alllines),flush=True)
