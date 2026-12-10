/* V47 exact symbolic compression. No coordinate changes. */
cl(x)=Strchr(select(c->c!=32,Vec(Vecsmall(Str(x)))));
/* score using full displayed variable names rather than internal single letters */
cs(s)={my(v=Vecsmall(s));#v+4*sum(i=1,#v,v[i]==97||v[i]==103||v[i]==100||v[i]==98)};
sel(s,z)=if(cs(z)<cs(s),z,s);
atom(s)=if(#s==0,"0",Str("(",s,")"));
mon(s,v,i)={if(s=="0",return("0"));if(i==0,return(s));my(x=if(i==1,Str(v),Str(v,"^",i)));if(s=="1",return(x));if(s=="-1",return(Str("-",x)));Str(atom(s),"*",x)};
plus(s,z)=if(s=="0",z,if(z=="0",s,Str(s,if(Vecsmall(z)[1]==45,"","+"),z)));
/* group by each variable, either sparse powers or Horner; also extract content */
shortpoly(f,L,depth=2)={my(best=cl(f),q,z,v,n,V,s,h,c,k,w,F,fac,fs);if(type(f)!="t_POL"||!f||depth<0,return(best));if(#best>50000,return(best));
for(j=1,#L,v=L[j];n=poldegree(f,v);if(n<1||n>90,next);V=vector(n+1,i,polcoef(f,i-1,v));if(depth>0,V=apply(x->shortpoly(x,select(y->y!=v,L),depth-1),V),V=apply(cl,V));s="0";forstep(i=n+1,1,-1,s=plus(s,mon(V[i],v,i-1)));best=sel(best,s);h=V[n+1];k=0;forstep(i=n,1,-1,k++;if(V[i]!="0",h=plus(mon(h,v,k),V[i]);k=0));if(k,h=mon(h,v,k));best=sel(best,h));
/* scalar content across all variables and polynomial content in t */
for(j=1,min(2,#L),v=L[j];if(poldegree(f,v)<1,next);q=vector(poldegree(f,v)+1,i,polcoef(f,i-1,v));c=content(q);if(c&&c!=1&&c!=-1&&c!=f, z=Str(atom(cl(c)),"*",atom(cl(f/c)));best=sel(best,z);if(depth>0&&#best<2000,z=Str(atom(shortpoly(c,L,depth-1)),"*",atom(shortpoly(f/c,L,depth-1)));best=sel(best,z))));return(best)};
/* Rational factorization of the formal polynomial; unlike factor over K, no field extensions. */
ff(f,L)={my(s=shortpoly(f,L,1),F,z="",fac);if(type(f)!="t_POL"||#s>2500,return(s));F=factor(f);for(i=1,matsize(F)[1],fac=shortpoly(F[i,1],L,0);z=Str(z,if(i>1,"*",""),if(type(F[i,1])=="t_POL",atom(fac),fac),if(F[i,2]>1,Str("^",F[i,2]),"")));if(#z,s=sel(s,z));return(s)};
/* exact quotient-field linear directions, using all coefficients, including differences */
aff47(c,v,lab)={my(u=lift(v),w=lift(c),j=poldegree(u,a),q,r);if(j<1||poldegree(w,a)!=j,return(""));q=polcoef(w,j,a)/polcoef(u,j,a);r=w-q*u;if(poldegree(r,a)>0,return(""));cl(q*lab+r)};
normalize47(v,H)={my(w=lift(v)-polcoef(lift(v),0,a),c=content(w));if(!c,return(Mod(0,H)));Mod(w/c,H)};
/* basis with powers, alpha multiples, and pair products; exact affine cancellation. */
monos47(P,aa,n)={my(M=List(),v,l);for(i=1,#P,v=P[i][1];l=P[i][2];for(k=1,min(n-1,4),listput(M,[v^k,l^k]));if(n>2,listput(M,[v*aa,l*a]));for(j=1,i-1,listput(M,[v*P[j][1],l*P[j][2]])));Vec(M)};
rewrite47(C,S,M,H)={my(T=S,c,z,v,l,k,q,r,r2,zz,dd);for(i=1,#C,if(cs(T[i])<7,next);c=C[i];for(j=1,#M,v=M[j][1];l=M[j][2];z=aff47(c,v,l);if(#z,T[i]=sel(T[i],z));if(cs(T[i])<10,next);dd=poldegree(lift(v),a);if(dd<1||poldegree(lift(c),a)!=dd,next);q=polcoef(lift(c),dd,a)/polcoef(lift(v),dd,a);r=lift(c-q*v);if(poldegree(r,a)<=1,z=cl(q*l+r);T[i]=sel(T[i],z));if(cs(T[i])>14,for(k=1,#M,if(k==j,next);r2=aff47(Mod(r,H),M[k][1],M[k][2]);if(#r2,z=cl(q*l+eval(r2));T[i]=sel(T[i],z))))));return(T)};
poly47(S,lo,hi)={my(z="0");forstep(i=hi,lo,-1,z=plus(z,mon(S[i],t,i-lo)));z};
/* Greedy new direction search from pair differences; preserve already-used parameters. */
new47(E,H,P)={my(n=poldegree(H,a),aa=Mod(a,H),C=concat(vector(4,i,vector(if(i%2,5,7),j,polcoef(E[i],j-1,t)))),S=apply(x->cl(lift(x)),C),L=List(),seen=Map(),v,key,lab,prior=P,M,T,best,bv,bs,score,old,Q,eq,ls=[b,g,d]);
if(n<2||n>20,return([P,vector(4,i,cl(lift(E[i])))]));
for(i=1,#C,if(poldegree(lift(C[i]),a)<1,next);for(j=1,2,v=if(j==1,C[i],normalize47(C[i],H));key=cl(lift(v));if(#key>3&&!mapisdefined(seen,key),mapput(seen,key,1);listput(L,v))));
/* Pair differences reveal low-complexity directions hidden by large affine offsets. */
for(i=1,#C,for(j=1,i-1,if(poldegree(lift(C[i]),a)<1||poldegree(lift(C[j]),a)<1,next);v=normalize47(C[i]-C[j],H);key=cl(lift(v));if(#key>3&&cs(key)<min(cs(cl(lift(C[i]))),cs(cl(lift(C[j]))))&&!mapisdefined(seen,key),mapput(seen,key,1);listput(L,v))));
L=Vec(L);if(#L>80,L=vecextract(L,vector(80,i,i)));if(#prior,S=rewrite47(C,S,monos47(prior,aa,n),H));
for(step=#prior+1,3,lab=ls[step];best=0;old=sum(i=1,#S,cs(S[i]));for(j=1,#L,v=L[j];if(sum(i=1,#prior,v==prior[i][1]),next);M=monos47(concat(prior,[[v,lab]]),aa,n);T=rewrite47(C,S,M,H);score=old-sum(i=1,#T,cs(T[i]))-cs(cl(lift(v)))-8;if(score>best,best=score;bv=v;bs=T));if(best<=0,break);prior=concat(prior,[[bv,lab]]);S=bs);
eq=[poly47(S,1,5),poly47(S,6,12),poly47(S,13,17),poly47(S,18,24)];[prior,eq]};
fast47(C,S,M)={my(T=S,z);for(i=1,#C,if(cs(T[i])<7,next);for(j=1,#M,z=aff47(C[i],M[j][1],M[j][2]);if(#z,T[i]=sel(T[i],z))));T};
/* Budgeted version: linear scan for candidate selection, then two-direction exact rewriting of winner. */
newfast47(E,H,P)={my(n=poldegree(H,a),aa=Mod(a,H),C=concat(vector(4,i,vector(if(i%2,5,7),j,polcoef(E[i],j-1,t)))),S=apply(x->cl(lift(x)),C),L=List(),seen=Map(),v,key,lab,prior=P,M,T,best,bv,bs,score,old,eq,ls=[b,g,d]);
if(n<2||n>20,return([P,vector(4,i,cl(lift(E[i])))]));
for(i=1,#C,if(poldegree(lift(C[i]),a)<1,next);for(j=1,2,v=if(j==1,C[i],normalize47(C[i],H));key=cl(lift(v));if(#key>3&&!mapisdefined(seen,key),mapput(seen,key,1);listput(L,v))));
for(i=1,#C,for(j=1,i-1,if(poldegree(lift(C[i]),a)<1||poldegree(lift(C[j]),a)<1,next);v=normalize47(C[i]-C[j],H);key=cl(lift(v));if(#key>3&&cs(key)<min(cs(cl(lift(C[i]))),cs(cl(lift(C[j]))))&&!mapisdefined(seen,key),mapput(seen,key,1);listput(L,v))));
L=Vec(L);if(#L>60,L=vecextract(L,vector(60,i,i)));if(#prior,S=rewrite47(C,S,monos47(prior,aa,n),H));
for(step=#prior+1,3,lab=ls[step];best=0;old=sum(i=1,#S,cs(S[i]));for(j=1,#L,v=L[j];if(sum(i=1,#prior,v==prior[i][1]),next);M=monos47([[v,lab]],aa,n);T=fast47(C,S,M);score=old-sum(i=1,#T,cs(T[i]))-cs(cl(lift(v)))-8;if(score>best,best=score;bv=v;bs=T));if(best<=0,break);prior=concat(prior,[[bv,lab]]);S=rewrite47(C,bs,monos47(prior,aa,n),H));
eq=[poly47(S,1,5),poly47(S,6,12),poly47(S,13,17),poly47(S,18,24)];[prior,eq]};
/* Translating the polynomial expansion, not the base of the surface. */
shiftfmt(f,L)={my(s=ff(f,L),v,z,h,qq,rr);if(type(f)!="t_POL"||poldegree(f,t)<2||#s>2500,return(s));for(i=1,4,h=[1,-1,1/2,-1/2][i];qq=subst(f,t,t+h);z=shortpoly(qq,L,0);z=Strchr(Vec(Vecsmall(z)));rr="";for(j=1,#z,if(Vecsmall(z)[j]==116,rr=Str(rr,"(t",if(h<0,"+","-"),cl(abs(h)),")"),rr=Str(rr,Strchr(Vec(Vecsmall(z)[j])))));s=sel(s,rr));s};
/* Cheap pass: factor-by-variable, group and rational factorization for small expressions. */
quick47(f,L)={my(s=cl(f),z,c,v,n,V,Q,w,F,fac);if(type(f)!="t_POL"||#s>150000,return(s));
for(j=1,#L,v=L[j];n=poldegree(f,v);if(n<1||n>90,next);V=vector(n+1,i,polcoef(f,i-1,v));c=content(V);if(c&&c!=1&&c!=-1&&c!=f,z=Str(atom(cl(c)),"*",atom(cl(f/c)));s=sel(s,z));z="0";forstep(i=n+1,1,-1,z=plus(z,mon(cl(V[i]),v,i-1)));s=sel(s,z));
if(#s<450,s=sel(s,ff(f,L)));s};
