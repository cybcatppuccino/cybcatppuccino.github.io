from inspectdb import *
import hashlib,copy,csv,shutil
p=pathlib.Path('rfp');d=p/'data';audit=p/'audit';manifest=read('chunks.js');qraw=json.load(open('qmatch.json'));qm=qraw['out'];d2raw=json.load(open('d2match.json'));dm=d2raw['out'];extra=json.load(open('extra.json'));bad={x[0] for x in extra if x[-1] is not None and x[-1]!=x[-2]};ex=collections.Counter(x[0] for x in extra if x[-1] is not None and x[-1]==x[-2]);dm={k:v for k,v in dm.items() if k not in bad};old=copy.deepcopy(rec);oldrows=copy.deepcopy(rows)
for k,v in qm.items():
 pf=rec[k]['parabolic_frobenius'];pf['lmfdb_label']=v['label'];pf['twist_D']=v['D']
for k,v in dm.items():
 pf=rec[k]['parabolic_frobenius'];pf['lmfdb_label']=v['label'];pf['twist_D']=v['D'];
 if v['delta'] is not None:pf['twist_delta_gp']=v['delta']
 pf['modular_match']={'type':'classical_base_change','coefficient_field_degree':v['dim'],'status':'experimental_match','matched_prime_ideals':v['n'],'additional_matched_prime_ideals':ex[k],'source_bad_prime_ideals_unchecked':len(v['excluded'])}
for row in rows:
 if row[6] in (1,2):row[15]=rec[row[8]]['parabolic_frobenius'].get('lmfdb_label')
def dump(obj):return json.dumps(obj,ensure_ascii=True,separators=(',',':')).encode()
def write_chunk(k,obj):
 raw=dump(obj);z=gzip.compress(raw,compresslevel=9,mtime=0);b64=base64.b64encode(z).decode();parts=manifest[k]['parts'];assert len(parts)==1;f=parts[0];(d/f).write_text('V39register('+json.dumps(f)+','+json.dumps(b64)+');\n');manifest[k].update(rawBytes=len(raw),gzipBytes=len(z),sha256=hashlib.sha256(raw).hexdigest(),items=len(obj))
for k,v in manifest.items():
 if k.startswith('record-'):
  original=json.loads(gzip.decompress(base64.b64decode(''.join(read(f) for f in v['parts']))));new={rid:rec[rid] for rid in original};
  if new!=original:write_chunk(k,new)
 elif k=='search-index':write_chunk(k,rows)
(d/'chunks.js').write_text('V39map("chunks",'+dump(manifest).decode()+');\n')
# strict invariance checks
for k,r in rec.items():
 a=copy.deepcopy(r);b=copy.deepcopy(old[k]);
 for obj in (a,b):
  pf=obj.get('parabolic_frobenius',{});
  for name in ('lmfdb_label','twist_D','twist_delta_gp','modular_match'):pf.pop(name,None)
 assert a==b,k
assert all(a[:15]==b[:15] for a,b in zip(rows,oldrows))
labels1={r[15] for r in rows if r[6]==1 and r[15]}; labels2={r[15] for r in rows if r[6]==2 and r[15]};mcounts=collections.Counter(dm[r[8]]['dim'] for r in rows if r[8] in dm);rcounts=collections.Counter(v['dim'] for v in dm.values());
summary={'source_dim1_forms':4020,'source_dim2_orbits':3444,'source_dim1_experimental_classes':1356,'source_dim1_aliases':2664,'degree1_models':2283,'degree1_labeled':sum(r[6]==1 and bool(r[15]) for r in rows),'degree1_rechecked':len(qm),'degree1_unverified_existing':qraw['oldmissing'],'degree1_unlabeled':sum(r[6]==1 and not r[15] for r in rows),'degree1_label_changed':sum(v['old']!=v['label'] for v in qm.values()),'degree1_twist_changed':sum(v['oldD']!=v['D'] for v in qm.values()),'degree1_labels_before':259,'degree1_labels_after':len(labels1),'degree2_models':2198,'degree2_records':1653,'degree2_match_records_by_coefficient_degree':dict(rcounts),'degree2_match_models_by_coefficient_degree':dict(mcounts),'degree2_unmatched_models':sum(r[6]==2 and not r[15] for r in rows),'degree2_labels':len(labels2),'union_labels':len(labels1|labels2),'union_models':sum(bool(r[15]) for r in rows),'degree2_extra_traces_attempted':len(extra),'degree2_extra_traces_matched':sum(x[-1]==x[-2] for x in extra),'degree2_rejected_after_extra':sorted(bad),'degree2_failed_character':d2raw['failed'],'degree2_source_bad_unchecked_records':sum(bool(v['excluded']) for v in dm.values()),'degree2_source_bad_unchecked_models':sum(r[8] in dm and bool(dm[r[8]]['excluded']) for r in rows),'degree2_twist_counts_models':dict(collections.Counter(('dim'+str(dm[r[8]]['dim'])+'_'+('nonrational' if dm[r[8]]['delta'] is not None else 'trivial' if dm[r[8]]['D']==1 else 'rational')) for r in rows if r[8] in dm))}
print(json.dumps(summary,indent=2));(audit/'v49-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
# audit evidence: complete map, Q record check, candidate comparisons and extra checks; compressed to retain file size limits
for name,obj in [('v49-form-equivalence',json.load(open('canon.json'))),('v49-degree1',qraw),('v49-degree2',dict(matches=dm,rejected={k:d2raw['out'][k] for k in bad},failed=d2raw['failed'])),('v49-extra-traces',extra)]:
 (audit/(name+'.json.gz')).write_bytes(gzip.compress(dump(obj),mtime=0))
for f in ['inspectdb.py','loadforms.py','match.py','scan2.py','refine2.py','twist2.py','extra.py','apply.py']:
 shutil.copy(f,audit/('v49-'+f))
# source hashes for verification
(audit/'v49-source-hashes.txt').write_text(''.join(hashlib.sha256(pathlib.Path('../'+f).read_bytes()).hexdigest()+'  '+f+'\n' for f in ['wt4.zip','wt4dim2.zip','rfp_V48.zip']))
with open(audit/'v49-degree1-changes.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['model_id','old_label','old_D','new_label','new_D','matched_primes']);w.writerows([k,v['old'],v['oldD'],v['label'],v['D'],v['n']] for k,v in sorted(qm.items()) if v['old']!=v['label'] or v['oldD']!=v['D'])
with open(audit/'v49-degree2-matches.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['model_id','record_id','field','label','coefficient_field_degree','twist_D','twist_delta_gp','matched_prime_ideals','additional_matched_prime_ideals','source_bad_prime_ideals_unchecked']);w.writerows([r[0],r[8],rec[r[8]]['field']['H_gp'],dm[r[8]]['label'],dm[r[8]]['dim'],dm[r[8]]['D'],dm[r[8]]['delta'],dm[r[8]]['n'],ex[r[8]],len(dm[r[8]]['excluded'])] for r in rows if r[8] in dm)
# Update summary only with current version fields
ns=json.loads((p/'normalization-summary.json').read_text());ns['v49_modularity']=summary;(p/'normalization-summary.json').write_text(json.dumps(ns,indent=2)+'\n')
