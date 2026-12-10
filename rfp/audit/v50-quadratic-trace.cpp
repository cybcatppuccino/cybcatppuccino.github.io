#include <bits/stdc++.h>
using namespace std;using V=vector<int>;using ll=long long;
// F_{p^2} = F_p[u]/(u^2-d), d nonsquare; field logarithms for multiplication.
struct FF{int p,q,h0,h1,g;V chi,inv,neg,lg,ex,xx,yy,diag,az,bz;FF(int p_,int q_,int c,int b):p(p_),q(q_),h0(c),h1(b),chi(q),inv(q),neg(q),lg(q,-1),ex(2*(q-1)),xx(q),yy(q),diag(q),az(6),bz(4){
 if(q!=p*p||b!=0)throw runtime_error("quadratic field only");
 auto mod=[&](int x){x%=p;return x<0?x+p:x;};
 auto rawmul=[&](int x,int y){int u=x%p,v=x/p,s=y%p,t=y/p;return mod(u*s-v*t*h0)+p*mod(u*t+v*s);};
 for(int x=0;x<q;x++){xx[x]=x%p;yy[x]=x/p;neg[x]=mod(-xx[x])+p*mod(-yy[x]);}
 for(g=2;g<q;g++){int x=1,k=0;do{x=rawmul(x,g);++k;}while(x!=1&&k<q-1);if(k==q-1)break;}if(g==q)throw runtime_error("no generator");
 int x=1;for(int i=0;i<q-1;i++){ex[i]=ex[i+q-1]=x;lg[x]=i;chi[x]=(i&1)?-1:1;x=rawmul(x,g);}for(x=1;x<q;x++)inv[x]=ex[q-1-lg[x]];
 // For A B != 0, E(A,B) is the quadratic twist by B/A of E(c,c), c=A^3/B^2.
 // Compute all diagonal traces by the exact identity x^3+c(x+1).
 // x=-1 contributes chi(-1)=1, all other x contribute chi(x+1) chi(c+x^3/(x+1)).
 V hist(q);for(x=0;x<q;x++){int z=add(x,1);if(z)hist[mul(pw(x,3),inv[z])]+=chi[z];}
 vector<int> doubled(2*q);for(int y=0;y<p;y++)for(int i=0;i<2*p;i++)doubled[y*2*p+i]=chi[y*p+i%p];
 for(int cy=0;cy<p;cy++)for(int cx=0;cx<p;cx++){int sum=chi[neg[1]];for(int ry=0;ry<p;ry++){int y=cy+ry;if(y>=p)y-=p;const int* a=&hist[ry*p];const int* b=&doubled[y*2*p+cx];for(int rx=0;rx<p;rx++)sum+=a[rx]*b[rx];}diag[cy*p+cx]=-sum;}
 auto direct=[&](int A,int B){int s=0;for(int x=0;x<q;x++)s+=chi[add(add(pw(x,3),mul(A,x)),B)];return -s;};
 for(int j=0;j<6;j++)az[j]=direct(0,ex[j]);for(int j=0;j<4;j++)bz[j]=direct(ex[j],0);
 // Independent ordinary point-count checks for each field's diagonal table.
 for(int c=0;c<q;c+=max(1,q/31))if(diag[c]!=direct(c,c))throw runtime_error("diagonal point-count check failed");
 }
 int add(int x,int y){int a=xx[x]+xx[y],b=yy[x]+yy[y];return (a>=p?a-p:a)+p*(b>=p?b-p:b);}int mul(int x,int y){return x&&y?ex[lg[x]+lg[y]]:0;}int sub(int x,int y){return add(x,neg[y]);}int pw(int x,int n){if(!n)return 1;return x?ex[(1LL*lg[x]*n)%(q-1)]:0;}
 int tr(int A,int B){if(!A)return B?az[lg[B]%6]:0;if(!B)return bz[lg[A]%4];int e=(3*lg[A]-2*lg[B])%(q-1);if(e<0)e+=q-1;return diag[ex[e]]*chi[A]*chi[B];}
 V trim(V x){while(x.size()&&!x.back())x.pop_back();return x;}V mon(V x){x=trim(x);if(x.size()){int u=inv[x.back()];for(int&i:x)i=mul(i,u);}return x;}V plus(V x,const V&y){x.resize(max(x.size(),y.size()));for(size_t i=0;i<y.size();i++)x[i]=add(x[i],y[i]);return trim(x);}V times(V x,int s){for(auto&i:x)i=mul(i,s);return trim(x);}V prod(const V&x,const V&y){if(x.empty()||y.empty())return {};V r(x.size()+y.size()-1);for(size_t i=0;i<x.size();i++)for(size_t j=0;j<y.size();j++)r[i+j]=add(r[i+j],mul(x[i],y[j]));return trim(r);}V power(V x,int n){V r={1};while(n--)r=prod(r,x);return r;}pair<V,V> divrem(V x,const V&y){if(y.empty())throw 1;V r(max(0,int(x.size())-int(y.size())+1));int u=inv[y.back()];while(x.size()>=y.size()){int k=x.size()-y.size(),v=mul(x.back(),u);r[k]=v;for(size_t i=0;i<y.size();i++)x[k+i]=sub(x[k+i],mul(v,y[i]));x=trim(x);}return {trim(r),x};}V gcd(V x,V y){while(y.size()){V r=divrem(x,y).second;x=y;y=r;}return mon(x);}V der(V x){if(x.empty())return x;for(size_t i=1;i<x.size();i++)x[i-1]=mul(x[i],i%p);x.pop_back();return trim(x);}int eval(const V&x,int t){int s=0;for(int i=int(x.size())-1;i>=0;i--)s=add(mul(s,t),x[i]);return s;}
};
map<array<int,4>,unique_ptr<FF>> cache;
int od(string s){if(s=="I0")return 0;if(s=="II")return 2;if(s=="III")return 3;if(s=="IV")return 4;if(s=="IV*")return 8;if(s=="III*")return 9;if(s=="II*")return 10;return stoi(s.substr(1))+6*(s.back()=='*');}
// Required orders for A,B: [minimum, exact]. Discriminant checked independently.
array<int,4> req(string s){if(s=="I0")return {0,0,0,0};if(s=="II")return {1,0,1,1};if(s=="III")return {1,1,2,0};if(s=="IV")return {2,0,2,1};if(s=="I0*")return {2,0,3,0};if(s=="IV*")return {3,0,4,1};if(s=="III*")return {3,1,5,0};if(s=="II*")return {4,0,5,1};if(s.back()=='*')return {2,1,3,1};return {0,1,0,1};}
bool checkord(FF&f,V x,const V&g,int n,int exact){if(g.size()<=1)return true;for(int i=0;i<n;i++){auto r=f.divrem(x,g);if(r.second.size())return false;x=r.first;}return !exact||f.gcd(x,g).size()==1;}
int ordinf(const V&x,int d){return x.empty()?1000:d-int(x.size())+1;}
pair<int,int> leading(FF&f,const V&v,int d,int x){if(x==f.q)return v.empty()?make_pair(1000,0):make_pair(d-int(v.size())+1,v.back());V w=v,lin={f.neg[x],1};int k=0;while(w.size()){int z=f.eval(w,x);if(z)return {k,z};w=f.divrem(w,lin).first;k++;}return {1000,0};}
struct Loc{int type,e,tr,A,B,va,vb;}; // type 0 smooth, 1 mult, 2 star, 3 potentially good
Loc local(FF&f,string s,const array<V,2>&E,int x){if(s=="I0"&&x!=f.q){int A=f.eval(E[0],x),B=f.eval(E[1],x);return {0,0,f.tr(A,B),A,B,A?0:1000,B?0:1000};}auto [va,a]=leading(f,E[0],4,x);auto [vb,b]=leading(f,E[1],6,x);if(s=="I0"){int A=va==0?a:0,B=vb==0?b:0;return {0,0,f.tr(A,B),A,B,va,vb};}if(s.size()>1&&isdigit(s[1])){if(s=="I0*"){int A=va==2?a:0,B=vb==3?b:0;return {3,2,f.tr(A,B),A,B,2,3};}int star=s.back()=='*',A=va==2*star?a:0,B=vb==3*star?b:0;if(!A||!B)throw 1;return {star?2:1,0,f.tr(A,B),A,B,va,vb};}int d=od(s),e=12/std::gcd(12,d),A=3*va==d?a:0,B=2*vb==d?b:0;if(!A&&!B)throw 1;if(!f.add(f.mul(4%f.p,f.pw(A,3)),f.mul(27%f.p,f.pw(B,2))))throw 1;return {3,e,f.tr(A,B),A,B,va,vb};}
int tensor(FF&f,Loc a,Loc b){if(a.type==0||b.type==0){if(a.type==0)swap(a,b);return a.type<=1?a.tr*b.tr:0;}if(a.type==b.type&&(a.type==1||a.type==2))return a.tr*b.tr*(f.q+1);if(a.type==2&&b.type==3&&b.e==2)return a.tr*b.tr;if(b.type==2&&a.type==3&&a.e==2)return a.tr*b.tr;if(a.type!=3||b.type!=3||a.e!=b.e)return 0;int e=a.e;if(e==2)return a.tr*b.tr;if((f.q-1)%e)return 0;int s=0;for(int j=0;j<e;j++){int z=f.pw(f.g,j);auto v=[&](Loc c){return f.tr(f.mul(c.A,f.pw(z,c.va)),f.mul(c.B,f.pw(z,c.vb)));};s+=v(a)*v(b);}if(s%e)throw 1;return s/e;}
struct Group{string s[2];int degree;V F;};
optional<ll> trace(FF&f,char ca,array<array<V,2>,2>&E,vector<Group>&G){try{V rad={1},D[2]={{1},{1}};int di[2]={0,0};vector<array<string,2>> pos(f.q+1,{"I0","I0"});int inf=0;for(auto &e:E)for(auto &v:e)v=f.trim(v);for(auto&g:G){V P=f.mon(g.F);if(P.empty())return {};int n=g.degree-int(P.size())+1;if(n<0||n>1||inf+n>1)return {};inf+=n;if(P.size()>1){if(f.gcd(P,f.der(P)).size()!=1||f.gcd(P,rad).size()!=1)return {};rad=f.prod(rad,P);for(int x=0;x<f.q;x++)if(!f.eval(P,x))pos[x]={g.s[0],g.s[1]};}if(n)pos[f.q]={g.s[0],g.s[1]};for(int i=0;i<2;i++){int d=od(g.s[i]);D[i]=f.prod(D[i],f.power(P,d));di[i]+=n*d;auto reqs=req(g.s[i]);for(int j=0;j<2;j++){if(!checkord(f,E[i][j],P,reqs[2*j],reqs[2*j+1]))return {};if(n){int a=ordinf(E[i][j],j?6:4);if(a<reqs[2*j]||(reqs[2*j+1]&&a!=reqs[2*j]))return {};}}}}
for(int i=0;i<2;i++){V disc=f.plus(f.times(f.power(E[i][0],3),4%f.p),f.times(f.power(E[i][1],2),27%f.p));if(disc.empty()||f.mon(disc)!=D[i]||int(disc.size())-1+di[i]!=12)return {};}
ll sum=0,cor=0;int sign=0;bool Bdone=false;for(int x=0;x<=f.q;x++){Loc a=local(f,pos[x][0],E[0],x),b=local(f,pos[x][1],E[1],x);int s=tensor(f,a,b);sum+=s;if(ca=='D'&&a.type==0&&b.type==0){if(a.tr||b.tr){if(abs(a.tr)!=abs(b.tr))return {};int v=a.tr==b.tr?1:-1;if(sign&&sign!=v)return {};sign=v;}}if(ca=='B'&&a.type==3&&b.type==3&&a.e==3&&b.e==3){if(Bdone&&cor!=s)return {};cor=s;Bdone=true;}if(ca=='B'&&!Bdone&&a.type==0&&b.type==0){a.type=b.type=3;a.e=b.e=3;a.va=b.va=1000;a.vb=b.vb=2;cor=tensor(f,a,b);Bdone=true;}}
if(ca=='D'){if(!sign)return {};cor=ll(f.q)*sign;}if(ca=='B'&&!Bdone)return {};ll ans=(f.q+1)*cor-sum;if(abs(ans)>2.0*f.q*sqrt(double(f.q))+1e-6)return {};return ans;}catch(...){return {};}}
V readv(){int n;cin>>n;V x(n);for(auto&i:x)cin>>i;return x;}
int main(){ios::sync_with_stdio(false);cin.tie(nullptr);string id;int p,q,h0,h1,n;char ca;while(cin>>id>>p>>q>>h0>>h1>>ca){array<array<V,2>,2>E;for(auto &e:E)for(auto &v:e)v=readv();cin>>n;vector<Group> G(n);for(auto&g:G){cin>>g.s[0]>>g.s[1]>>g.degree;g.F=readv();}array<int,4>key={p,q,h0,h1};if(!cache.count(key))cache[key]=make_unique<FF>(p,q,h0,h1);auto r=trace(*cache[key],ca,E,G);cout<<id<<' '<<(r?to_string(*r):"null")<<'\n';}}
