#!/usr/bin/env python3
"""Apply v50-extend-traces.py output; only add new inert prime columns and update bound metadata."""
import json,gzip,base64,pathlib,hashlib,collections,sys,copy
sys.set_int_max_str_digits(0)
d=pathlib.Path('data');audit=pathlib.Path('audit');new=json.loads(pathlib.Path(sys.argv[1]).read_text());used=set()
def read(f):return json.loads((d/f).read_text().split(',',1)[1].rstrip().removesuffix(');'))
def dump(o):return json.dumps(o,ensure_ascii=True,separators=(',',':')).encode()
manifest=read('chunks.js');counts=collections.Counter();byprime={};added={};records=0;degree2_ids=set()
for k,v in manifest.items():
 if not k.startswith('record-'):continue
 o=json.loads(gzip.decompress(base64.b64decode(''.join(read(f) for f in v['parts']))));changed=False
 for rid,r in o.items():
  if r['field']['degree']!=2:continue
  degree2_ids.add(rid);pf=r['parabolic_frobenius'];old=copy.deepcopy(pf);records+=1
  tr=pf['prime_ideal_traces'];status=pf['trace_status'];extra=[]
  for p in [11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97]:
   key=f'{rid}:{p}'
   if key not in new:continue
   assert not any(x[0]==p for x in tr);used.add(key);val=new[key];assert val is None or isinstance(val,int) and abs(val)<=2*p**3
   s='unavailable' if val is None else 'direct';extra.append(([p,p*p,None,'inert',val],s));counts[s]+=1;byprime.setdefault(p,collections.Counter())[s]+=1
  pairs=sorted(list(zip(tr,status))+extra,key=lambda z:(z[0][0],z[0][2] if z[0][2] is not None else -1))
  pf['prime_ideal_traces']=[z[0] for z in pairs];pf['trace_status']=[z[1] for z in pairs]
  assert [(x,s) for x,s in pairs if x[1]<99]==list(zip(old['prime_ideal_traces'],old['trace_status']))
  assert pf.pop('norm_bound')==99;pf['rational_prime_bound']=99
  pf['source']=old['source'].replace('at prime ideals with norm <99','at prime ideals above rational primes p<99')+' Additional inert traces (p>=11) computed directly using the V50 finite-field kernel.'
  for key in old:
   if key not in ('prime_ideal_traces','trace_status','norm_bound','source'):assert old[key]==pf[key]
  changed=True;added[rid]=len(extra)
 if changed:
  raw=dump(o);z=gzip.compress(raw,compresslevel=9,mtime=0);assert len(v['parts'])==1;f=v['parts'][0];(d/f).write_text('V39register('+json.dumps(f)+','+json.dumps(base64.b64encode(z).decode())+');\n');v.update(rawBytes=len(raw),gzipBytes=len(z),sha256=hashlib.sha256(raw).hexdigest(),items=len(o))
assert used==set(new) and records==1653
(d/'chunks.js').write_text('V39map("chunks",'+dump(manifest).decode()+');\n')
summary={'quadratic_records':records,'new_prime_ideal_columns':len(new),'new_direct_traces':counts['direct'],'new_unavailable_traces':counts['unavailable'],'by_rational_prime':byprime,'max_norm':97**2,'records_with_new_columns':sum(x>0 for x in added.values())}
(audit/'v50-trace-extension-summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
