#!/usr/bin/env python3
"""Independent Kodaira validation and additional symmetric covariant charts.
Usage from project root: python audit/v52-scan.py /path/to/gp WORK [fib|descent].
"""
import sys,pathlib,collections,json,subprocess,concurrent.futures,re
from verify_low import load
R=load();gp=sys.argv[1];work=pathlib.Path(sys.argv[2]);work.mkdir(exist_ok=True);mode=sys.argv[3];subset=set(pathlib.Path(sys.argv[4]).read_text().splitlines()) if len(sys.argv)>4 else None;root=pathlib.Path(__file__).resolve().parent
cv=lambda s:re.sub(r'\bgamma\b','Gamma',s.replace('alpha','z'))
header=f'read("{root}/algorithms.gp");read("{root}/v51-descent.gp");read("{root}/v52-descent.gp");default(parisizemax,1024M);\n'
blocks=[];stats=collections.Counter()
for rid,r in R.items():
 if subset is not None and rid not in subset:continue
 d=r['field']['degree'];G=collections.defaultdict(lambda:[0,[]])
 for g in r['fibers']['groups']:
  a=G[tuple(g['kodaira_types'])];a[0]+=g['degree'];a[1].append('('+cv(g['position_gp'])+')' if g['location']=='finite' else '1')
 if mode=='descent':
  if d==1 or 'threefold_over_Q' in r:continue
  if not all(G.get((b,a),[0])[0]==v[0] for (a,b),v in list(G.items())):stats['asymmetric_profile']+=1;continue
 E='['+','.join('['+','.join(cv(e[k]) for k in ('A_gp','B_gp'))+']' for e in r['surfaces'])+']'
 C='['+','.join('['+json.dumps(a)+','+json.dumps(b)+','+str(v[0])+','+'*'.join(v[1])+']' for (a,b),v in sorted(G.items()))+']'
 pars=''.join(cv(p['name'])+'='+cv(p['gp'])+';' for p in r['field'].get('parameters',[]))
 fn='checkfib(E,C)' if mode=='fib' else 'fastfib(E,C)' if mode=='fastfib' else 'newsearch(id,E,C,H)'
 code=f'id={json.dumps(rid)};z=ZV;H={cv(r["field"]["H_gp"])};z=Mod(ZV,H);{pars}E={E};C={C};z=ZV;E=vector(2,i,vector(2,j,redT(E[i][j],H)));C=vector(#C,i,[C[i][1],C[i][2],C[i][3],redT(C[i][4],H)]);iferr({fn};print("PASS|",id),err,print("ERR|",id,"|",err));\n'
 blocks.append((d,rid,code));stats['degree_'+str(d)]+=1
blocks.sort(key=lambda x:(x[0],x[1]));print('MODE',mode,'COUNT',len(blocks),'STATS',dict(stats),flush=True)
def run(bs):
 code=header+''.join(x[2] for x in bs)+'quit;\n';timeout=30 if len(bs)==1 else 30
 try:p=subprocess.run([gp,'-fq','-s','256M'],input=code,text=True,capture_output=True,timeout=timeout);lines=p.stdout.splitlines();stderr=p.stderr
 except subprocess.TimeoutExpired as e:lines=(e.stdout or b'').decode().splitlines() if isinstance(e.stdout,bytes) else (e.stdout or '').splitlines();stderr='timeout'
 done={x.split('|')[1] for x in lines if x.startswith(('PASS|','ERR|'))};missing=[b for b in bs if b[1] not in done]
 if missing:
  if len(bs)==1:lines+=['TIMEOUT|'+bs[0][1]+'|'+stderr[-250:].replace('\n',' ')]
  else:
   m=len(missing)//2 or 1;lines+=run(missing[:m]);lines+=run(missing[m:]) if missing[m:] else []
 return lines
jobs=[];i=0
while i<len(blocks):
 n=40 if blocks[i][0]<=4 else 8 if blocks[i][0]<=10 else 1;jobs.append(blocks[i:i+n]);i+=n
alllines=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
 futs=[ex.submit(run,b) for b in jobs]
 for n,f in enumerate(concurrent.futures.as_completed(futs)):
  alllines+=f.result();(work/'results.txt').write_text('\n'.join(alllines)+'\n')
  if n%10==0:print(n+1,'/',len(jobs),'done',len(alllines),flush=True)
print(collections.Counter(x.split('|')[0] for x in alllines if x.startswith(('PASS|','ERR|','TIMEOUT|'))),'hits',sum('|chart|' in x for x in alllines),flush=True)
