#!/usr/bin/env python3
"""Generate exact GP descent searches; run from project root: python audit/v51-scan.py GP WORK."""
import sys,pathlib,collections,json,subprocess,concurrent.futures
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent));from verify_low import load
R=load();gp=sys.argv[1];work=pathlib.Path(sys.argv[2]);work.mkdir(exist_ok=True);root=pathlib.Path(__file__).resolve().parent
cv=lambda s:s.replace('alpha','z')
blocks=[];stats=collections.Counter()
for rid,r in R.items():
 d=r['field']['degree']
 if d==1:continue
 G=collections.defaultdict(lambda:[0,[]])
 for g in r['fibers']['groups']:
  a=G[tuple(g['kodaira_types'])];a[0]+=g['degree'];a[1].append('('+cv(g['position_gp'])+')' if g['location']=='finite' else '1')
 compatible=all(G.get((b,a),[0])[0]==v[0] for (a,b),v in list(G.items()))
 E='['+','.join('['+','.join(cv(e[k]) for k in ('A_gp','B_gp'))+']' for e in r['surfaces'])+']'
 C='['+','.join('['+json.dumps(a)+','+json.dumps(b)+','+str(v[0])+','+'*'.join(v[1])+']' for (a,b),v in sorted(G.items()))+']'
 if d>2 and not compatible:stats['higher_identity_only']+=1;fn='if(charttype(co(E)),out(id,"chart",matid(2)))'
 elif d>2:stats['higher_full']+=1;fn='searchhi(id,E,C,H)'
 else:stats['quadratic']+=1;fn='if(!search2(id,E,C,H),searchres(id,E,C,H))'
 code=f'id={json.dumps(rid)};H={cv(r["field"]["H_gp"])};E={E};C={C};E=vector(2,i,vector(2,j,redT(E[i][j],H)));C=vector(#C,i,[C[i][1],C[i][2],C[i][3],redT(C[i][4],H)]);iferr({fn},err,print("ERR|",id,"|",err));\n'
 blocks.append((d,rid,code))
blocks.sort(key=lambda v:v[0]);print(stats,flush=True)
header=f'read("{root}/algorithms.gp");read("{root}/v51-descent.gp");default(parisizemax,1024M);\n'
jobs=[]
for i in range(0,len(blocks),100):
 b=blocks[i:i+100];p=work/f'{i:04d}.gp';p.write_text(header+''.join(x[2] for x in b)+'quit;\n');jobs.append(p)
def run(p):
 with p.open() as inp,p.with_suffix('.out').open('w') as out,p.with_suffix('.err').open('w') as err:
  try:subprocess.run([gp,'-fq','-s','256M'],stdin=inp,stdout=out,stderr=err,timeout=180,check=True)
  except Exception as e: print('BATCH',p,e,flush=True)
 print(p.name,'found',sum(not x.startswith('ERR') for x in p.with_suffix('.out').read_text().splitlines()),'errors',sum(x.startswith('ERR') for x in p.with_suffix('.out').read_text().splitlines()),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(run,jobs))
