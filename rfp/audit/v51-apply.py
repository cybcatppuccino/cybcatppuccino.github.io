#!/usr/bin/env python3
"""Append verified threefold equations only. Run from project root with result JSON."""
import pathlib,json,gzip,base64,hashlib,sys,collections,re,copy
import sympy as S
sys.set_int_max_str_digits(0)
d=pathlib.Path('data');audit=pathlib.Path('audit');j=json.loads(pathlib.Path(sys.argv[1]).read_text());assert not j['failures'] and not j['scan_errors']
# Re-render equations from exact coefficient certificates. Independently check the two
# displayed real/imaginary equations against the two conjugate Weierstrass equations.
T,t,u,v,w,z=S.symbols('T t u v w z')
def tex(x):return S.latex(x,fold_short_frac=False,order='lex')
def br(x):return r'\left('+x+r'\right)'
def terms(items):
 ss=''
 for co,mon in items:
  co=S.factor(co)
  if not co:continue
  neg=co.could_extract_minus_sign();e=-co if neg else co
  if mon==1:
   body=tex(e)
   if neg and e.is_Add:body=br(body)
  elif e==1:body=tex(mon)
  else:body=(br(tex(e)) if e.is_Add else tex(e))+r'\,'+tex(mon)
  ss+=('-' if neg else ('+' if ss else ''))+body
 return ss or '0'
for c in j['certificates']:
 rid=c['record_id'];assert c['type']=='swapped';D=c['D'];s=S.sqrt(D);a,b,cc,dd=map(S.sympify,c['chart']);var=t if b==0 and cc==0 and a==dd else T
 A,B,A2,B2=[S.sympify(f).subs(T,var) for e in c['target_coefficients'] for f in e]
 A0,As,B0,Bs=[S.expand(x) for x in ((A+A2)/2,(A-A2)/(2*s),(B+B2)/2,(B-B2)/(2*s))]
 assert all(S.Poly(x,var).domain.is_QQ or S.Poly(x,var).domain.is_ZZ for x in (A0,As,B0,Bs)),rid
 rhs1=[(1,u**3),(3*D,u*v**2),(A0,u),(D*As,v),(B0,1)]
 rhs2=[(3,u**2*v),(D,v**3),(As,u),(A0,v),(Bs,1)]
 r1=sum(q*m for q,m in rhs1);r2=sum(q*m for q,m in rhs2);l1=w*w+D*z*z;l2=2*w*z
 assert S.expand(l1+s*l2-(w+s*z)**2)==0
 assert S.expand(l1-s*l2-(w-s*z)**2)==0
 assert S.expand(r1+s*r2-((u+s*v)**3+A*(u+s*v)+B))==0,rid
 assert S.expand(r1-s*r2-((u-s*v)**3+A2*(u-s*v)+B2))==0,rid
 eq=r'\begin{aligned}'+tex(l1)+'&='+terms(rhs1)+r'\\'+tex(l2)+'&='+terms(rhs2)+r'\end{aligned}'
 for o in j['records'][rid].values():o['equation_tex']=eq
 assert len(eq)<100000 and not any(x in eq for x in ('A_0','B_0','A_s','B_s'))
 for o in j['records'][rid].values():
  for s in o.values():
   assert s.count('{')==s.count('}') and s.startswith(r'\begin{aligned}') and s.endswith(r'\end{aligned}')
   assert not re.search(r'\\alpha[A-Za-z]',s),rid

def read(f):return json.loads((d/f).read_text().split(',',1)[1].rstrip().removesuffix(');'))
def dump(o):return json.dumps(o,ensure_ascii=True,separators=(',',':')).encode()
manifest=read('chunks.js');found=set();changed=[];rows=[]
for k,vv in manifest.items():
 if not k.startswith(('record-','search-index')):continue
 raw=gzip.decompress(base64.b64decode(''.join(read(f) for f in vv['parts'])));assert hashlib.sha256(raw).hexdigest()==vv['sha256'];o=json.loads(raw)
 if k=='search-index':rows=o;continue
 matches=set(o)&set(j['records'])
 if not matches:continue
 for rid in matches:
  r=o[rid];assert r['field']['degree']>1 and 'threefold_over_Q' not in r
  r['threefold_over_Q']=j['records'][rid];found.add(rid)
 raw=dump(o);zz=gzip.compress(raw,compresslevel=9,mtime=0);assert len(vv['parts'])==1;f=vv['parts'][0];(d/f).write_text('V39register('+json.dumps(f)+','+json.dumps(base64.b64encode(zz).decode())+');\n');vv.update(rawBytes=len(raw),gzipBytes=len(zz),sha256=hashlib.sha256(raw).hexdigest(),items=len(o));changed.append(k)
assert found==set(j['records']);(d/'chunks.js').write_text('V39map("chunks",'+dump(manifest).decode()+');\n')
K={c['record_id'] for c in j['certificates'] if c['over_original_field']};degree=collections.Counter(r[6] for r in rows if r[8] in found)
summary={'records_with_explicit_Q_model':len(found),'models_with_explicit_Q_model':sum(degree.values()),'degree_counts':degree,'maps_over_original_field':len(K),'maps_using_algebraic_extensions':len(found-K),'records_with_classical_label':sum(r[8] in found and len(r)>15 and bool(r[15]) for r in rows),'changed_record_shards':len(changed),'search_scope':{'quadratic_records':1653,'higher_degree_records':2666,'higher_degree_symmetric_profile_candidates':186,'higher_degree_last_batch_timeout':19,'quadratic_residual_affine_torus_search':'no further matches'},'scope':'Birational Q-forms of the complex threefold, not a claim that every original K-arithmetic form or chosen crepant resolution descends. Higher-degree search was restricted to split-base charts and a final batch of 19 high-degree records timed out. No claim of exhaustiveness beyond the tested maps.'}
(audit/'v51-descent-certificates.json.gz').write_bytes(gzip.compress(dump(j['certificates']),mtime=0));(audit/'v51-descent-summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
