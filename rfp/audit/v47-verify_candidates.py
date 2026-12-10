import pathlib,json,re,subprocess,concurrent.futures,time,collections
from run import P,R,V,GP,eq,cv,mp,cost
OUT=P/'checked';OUT.mkdir(exist_ok=True)
def make(k,q):
 r=R[k];v=V.get(k,{'parameters':r['field'].get('parameters',[]),'surfaces':r['surfaces']});p0=v['parameters'];p1=q['parameters'];assert len(p1)<=3 and p1[:len(p0)]==p0;assert p1[:len(r['field'].get('parameters',[]))]==r['field'].get('parameters',[])
 for x in p1:assert set(re.findall(r'[A-Za-z]+',x['gp']))<={'alpha'} and all(int(i)<r['field']['degree'] for i in re.findall(r'alpha\^(\d+)',x['gp']))
 for x in q['equations']:assert set(re.findall(r'[A-Za-z]+',x))<={'t','alpha'}|{p['name'] for p in p1};assert '[' not in x
 e='['+','.join(cv(x,mp) for x in eq(v))+']';f='['+','.join(cv(x,mp) for x in q['equations'])+']';H=cv(r['field']['H_gp'],mp)
 assert cost(p1,q['equations'])<cost(p0,eq(v));
 params='['+','.join('['+mp[x['name']]+',Mod('+cv(x['gp'],mp)+',H)]' for x in p1)+']'
 return f'iferr(E={e};F={f};if(E!=F,H={H};P={params};for(i=1,#P,E=subst(E,P[i][1],P[i][2]);F=subst(F,P[i][1],P[i][2]));E=subst(E,a,Mod(a,H));F=subst(F,a,Mod(a,H)));if(E==F,print("OK {k}"),print("FAIL {k}")),err,print("ERROR {k}"));\n'
def batch(items):
 b=[];code='t;a;b;g;d;\n'
 for k,q in items:
  try:code+=make(k,q);b.append(k)
  except Exception as e:(OUT/(k+'.json')).write_text(json.dumps({'ok':False,'reason':'input validation '+str(e)[:100]}))
 try:
  r=subprocess.run([GP,'-fq','-s','512M'],input=code+'quit;\n',text=True,capture_output=True,timeout=30);ok={x[3:] for x in r.stdout.splitlines() if x.startswith('OK ')}
 except subprocess.TimeoutExpired as ex:
  s=ex.stdout or b'';s=s.decode() if isinstance(s,bytes) else s;ok={x[3:] for x in s.splitlines() if x.startswith('OK ')}
 for k in b:(OUT/(k+'.json')).write_text(json.dumps({'ok':k in ok}))
 return len(ok),len(b)
if __name__=='__main__':
 tasks=[]
 for f in sorted((P/'results').glob('*.json')):
  if (OUT/f.name).exists():continue
  try:q=json.load(open(f))
  except Exception:continue
  if q['status']=='accepted':tasks.append((f.stem,q))
 tasks.sort(key=lambda x:x[1]['old']);batches=[];b=[];sz=0
 for x in tasks:
  if b and (len(b)>=100 or sz+x[1]['old']>200000):batches.append(b);b=[];sz=0
  b.append(x);sz+=x[1]['old']
 if b:batches.append(b)
 ok=tot=0;st=time.time()
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  for f in concurrent.futures.as_completed([pool.submit(batch,b) for b in batches]):
   a,n=f.result();ok+=a;tot+=n
 print('Independent equality checks',ok,tot,'in',round(time.time()-st,2),'s',flush=True)
