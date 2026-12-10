import json,gzip,base64,pathlib,collections,sys
sys.set_int_max_str_digits(0)
d=pathlib.Path('rfp/data')
def read(f):return json.loads((d/f).read_text().split(',',1)[1].rstrip().removesuffix(');'))
rec={};models={};rows=[]
for k,v in read('chunks.js').items():
 if not k.startswith(('record-','model-','search-index')):continue
 q=json.loads(gzip.decompress(base64.b64decode(''.join(read(f) for f in v['parts']))))
 if k.startswith('record-'):rec.update(q)
 elif k.startswith('model-'):models.update(q)
 else:rows=q
if __name__=='__main__':
 print('record example',next((k,r) for k,r in rec.items() if r['field']['degree']==2));print('row example',next(r for r in rows if r[6]==2));print('model example',models[next(r[0] for r in rows if r[6]==2)]);print('Q example',next((r,models[r[0]],rec[r[8]]['parabolic_frobenius']) for r in rows if r[6]==1 and any('4.' in str(x) for x in r)))
 print('degree 2',sum(r[6]==2 for r in rows),sum(r['field']['degree']==2 for r in rec.values()));print(collections.Counter(r['field']['H_gp'] for r in rec.values() if r['field']['degree']==2).most_common(40))
