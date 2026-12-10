import zipfile,re,collections,json,math
import numpy as np
from sympy import primerange
P=list(primerange(2,98))
def load(path):
 F={}
 with zipfile.ZipFile(path) as z:
  for file in z.namelist():
   s=z.read(file).decode(); a,b=s.split('traces =\\');labs=re.findall(r'\d+\.4\.[a-z]+\.[a-z]+',a); tr=b.strip().split('[')[1:];assert len(labs)==len(tr),(len(labs),len(tr));
   for l,t in zip(labs,tr):
    # numpy fromstring faster
    v=np.fromstring(t.strip().rstrip(','),sep=',',dtype=np.int64);F[l]=v
 return F
def key(l):
 n,w,c,o=l.split('.');return int(n),len(c),c,len(o),o
if __name__=='__main__':
 for f in ['../wt4.zip','../wt4dim2.zip']:
  F=load(f);print(f,len(F),collections.Counter(len(v) for v in F.values()),collections.Counter(v[0] for v in F.values()));print('54',[(l,F[l][:15]) for l in F if l.startswith('54.4.')]);
