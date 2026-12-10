#!/usr/bin/env python3
"""Reproduce all V45 low-degree equivalence and degree-lower-bound certificates.
Usage: python audit/verify_low.py /path/to/V44...zip [--gp /path/to/gp] [--limit N]
Requires Python 3 and PARI/GP. Run from the extracted V45 package (any cwd).
"""
import argparse,base64,collections,concurrent.futures,gzip,hashlib,json,pathlib,re,subprocess,sys,time,zipfile
sys.set_int_max_str_digits(0)
root=pathlib.Path(__file__).resolve().parents[1]

def load(z=None):
 if z:
  z=zipfile.ZipFile(z);pre=next(x[:-len('index.html')] for x in z.namelist() if x.endswith('/index.html'))
  read=lambda f:json.loads(z.read(pre+'data/'+f).decode().split(',',1)[1].rstrip().removesuffix(');'))
 else:read=lambda f:json.loads((root/'data'/f).read_text().split(',',1)[1].rstrip().removesuffix(');'))
 R={}
 for k,v in read('chunks.js').items():
  if not k.startswith('record-'):continue
  raw=gzip.decompress(base64.b64decode(''.join(read(f) for f in v['parts'])));assert hashlib.sha256(raw).hexdigest()==v['sha256'];R.update(json.loads(raw))
 return R

def cv(s):return re.sub(r'\balpha\b','z',s)
def eq(r):return '['+','.join('['+','.join(cv(s[k]) for k in ('A_gp','B_gp'))+']' for s in r['surfaces'])+']'
def col(r,labels=False):
 G=collections.defaultdict(list)
 for g in r['fibers']['groups']:G[tuple(g['kodaira_types'])].append(g)
 return '['+','.join('['+((json.dumps(a)+','+json.dumps(b)+',') if labels else '')+str(sum(g['degree'] for g in gs))+','+'*'.join('('+cv(g['position_gp'])+')' if g['location']=='finite' else '1' for g in gs)+']' for (a,b),gs in sorted(G.items()))+']'

def verify(k,r,q,a,gp):
 d=r['field']['degree'];assert q['field']['H_gp']==r['field']['H_gp'];H=cv(r['field']['H_gp']);m=cv(a.get('matrix_old_from_new_gp','[1,0;0,1]'));f=cv(a.get('weighted_multipliers_gp','[[1,1],[1,1]]'));C=col(q);D=col(q,True)
 code=f'read("{root}/audit/algorithms.gp");default(realprecision,80);\nH={H};E={eq(r)};T={eq(q)};M={m};Mul={f};C={C};CC={D};\n'
 code+='''E=vector(2,i,vector(2,j,redT(E[i][j],H)));T=vector(2,i,vector(2,j,redT(T[i][j],H)));M=matrix(2,2,i,j,Mod(M[i,j],H));Mul=vector(2,i,vector(2,j,Mod(Mul[i][j],H)));C=vector(#C,i,[C[i][1],redT(C[i][2],H)]);CC=vector(#CC,i,[CC[i][1],CC[i][2],CC[i][3],redT(CC[i][4],H)]);
if(!matdet(M),error("singular matrix"));for(i=1,2,if(!Mul[i][1]||!Mul[i][2]||Mul[i][1]^3!=Mul[i][2]^2,error("not a quadratic scaling"));for(j=1,2,if(pull(E[i][j],if(j==1,4,6),M)*Mul[i][j]!=T[i][j],error("transform"))));
/* Check serialized fiber positions and Kodaira types exactly. */
F=colors(T);n=0;for(i=1,#CC,P=1;e=0;for(j=1,#F[1],if(F[1][j][1]==CC[i][1]&&F[1][j][2]==CC[i][2],e+=F[1][j][3];if(F[2][j],P*=F[2][j])));if(e!=CC[i][3]||mon(P)!=mon(CC[i][4]),error("fiber mismatch"));n+=e);if(n!=sum(j=1,#F[1],F[1][j][3]),error("fiber count"));
'''
 if d>1:
  inv=a['degree_certificate'];method=inv['method'];expected=cv(inv['invariant_gp']);mp=cv(inv['minimal_polynomial_gp'])
  if method=='standard_covariant_frame_or_absolute_invariant':
   code+='FM=frame(T,C);if(FM,N=vector(2,i,canon(pulle(T[i],FM)));U=vector(2,i,N[i][1]);P=invdeg(coeffs(U),H),P=invdeg(extraInv(T,C),H));\n'
  else:code+='F=lineframe(T,C);if(!F[1],error("no frame"));N=vector(2,i,canon(pulle(T[i],F[1])));U=vector(2,i,N[i][1]);if(F[2]==2,U=torcanon(U)[1]);P=invdeg(coeffs(U),H);\n'
  code+=f'if(P[1]!={d}||P[2]!=Mod({expected},H)||P[3]!=({mp}),error("degree witness mismatch"));\n'
 if a['status']=='height':code+='OH=hstat(E);NH=hstat(T);if(NH[1]>OH[1]+1e-8||NH[2]>OH[2]+1e-8||!(NH[1]<OH[1]-1e-7||NH[2]<OH[2]-1e-7),error("height mismatch"));\n'
 code+='print("PASS");quit;\n'
 try:
  pp=subprocess.run([gp,'-fq','-s','256M'],input=code,text=True,capture_output=True,timeout=15)
  return k,not pp.stderr.strip() and pp.stdout.splitlines()==['PASS'],pp.stderr[-1500:]+pp.stdout[-300:]
 except Exception as e:return k,False,str(e)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('--gp',default='gp');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args();R=load(args.source);Q=load();A={}
 for p in sorted((root/'audit').glob('low-degree-certificates-*.json.gz')):A.update(json.loads(gzip.decompress(p.read_bytes())))
 ids=list(A);ids=ids[:args.limit] if args.limit else ids;errors=[];start=time.time();c=0
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
  for k,ok,msg in ex.map(lambda k:verify(k,R[k],Q[k],A[k],args.gp),ids):
   c+=1
   if not ok:errors.append([k,msg]);print('FAIL',k,msg[:300],flush=True)
   if c%250==0:print(c,'checked',len(errors),'errors',round(time.time()-start,1),'s',flush=True)
 print('CHECKED',c,'ERRORS',len(errors),flush=True)
 if errors:sys.exit(1)
