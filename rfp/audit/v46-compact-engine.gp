/* Exact compact-expression search. All candidates evaluated in Q[a]/H. */
sv(x)=Str(x);
clean(x)=Strchr(select(c->c!=32,Vec(Vecsmall(Str(x)))));
clen(x)=#clean(x);
repr(c)=clean(lift(c));
vec(c,n)=vector(n,i,polcoef(lift(c),i-1,a));
nonc(c)=c-polcoef(lift(c),0,a);
/* Fast affine comparison; no factorization or splitting fields. */
aff(c,v,lab,n)={my(u=lift(v),w=lift(c),j=poldegree(u,a),q,b);if(j<1||poldegree(w,a)!=j,return(""));q=polcoef(w,j,a)/polcoef(u,j,a);b=w-q*u;if(type(b)=="t_POL"&&poldegree(b,a)>0,return(""));b=polcoef(b,0,a);return(clean(q*lab+b))};
/* Formal lab variables are actual GP variables: alpha a, beta b, gamma g, delta d. */
term(c,k)={if(c=="0",return(""));if(!k,return(c));my(tk=if(k==1,"t",Str("t^",k)));if(c=="1",return(tk));if(c=="-1",return(Str("-",tk)));return(Str("(",c,")*",tk))};
polystr(S,lo,hi)={my(out="",z);forstep(i=hi,lo,-1,z=term(S[i],i-lo);if(#z,out=Str(out,if(#out&&Vecsmall(z)[1]!=45,"+",""),z)));if(!#out,"0",out)};
/* basis monomials with their exact values */
monos(v,lab,aa,n)={my(L=List(),w=v);for(k=1,min(5,n-1),listput(L,[w,lab^k]);if(k<min(5,n-1),w*=v));if(n>=3,listput(L,[v*aa,lab*a]);listput(L,[v*aa^2,lab*a^2]));Vec(L)};
/* Find short expressions affine in a monomial; also short combinations of powers. */
shorten(C,S,v,lab,aa,n,prior)={my(M=if(n>24,[[v,lab]],monos(v,lab,aa,n)),T=S,z,w,L,mat,sol,pows,formal,idx,lim=min(n-1,4));
for(i=1,#prior,M=concat(M,[[v*prior[i][1],lab*prior[i][2]]]));
for(i=1,#C,if(clen(lift(C[i]))>4,for(j=1,#M,z=aff(C[i],M[j][1],M[j][2],n);if(#z&&#z<#T[i],T[i]=z))));
/* Two-parameter affine expressions; cancel the highest-degree direction first. */
for(i=1,#C,if(#T[i]>12,for(j=1,min(#M,3),my(u=lift(M[j][1]),w=lift(C[i]),k=poldegree(u,a),q,res,z2);if(k<2||poldegree(w,a)!=k,next);q=polcoef(w,k,a)/polcoef(u,k,a);res=w-q*u;if(poldegree(res,a)<=1,z2=clean(q*M[j][2]+res);if(#z2<#T[i],T[i]=z2));for(h=1,#prior,z2=aff(Mod(res,aa.mod),prior[h][1],prior[h][2],n);if(#z2,z2=clean(q*M[j][2]+eval(z2));if(#z2<#T[i],T[i]=z2))))));
/* Recover polynomials of small degree in natural parameters by exact linear algebra. */
if(n>=3&&n<=12, pows=vector(lim+1,j,v^(j-1));mat=matrix(n,lim+1,i,j,polcoef(lift(pows[j]),i-1,a));
 if(matrank(mat)==lim+1,for(i=1,#C,if(#T[i]>9,sol=matinverseimage(mat,Col(vec(C[i],n)));if(#sol,z=clean(Polrev(Vec(sol),lab));if(#z<#T[i],T[i]=z))))));
return(T)};
/* Candidate definitions: actual coefficients, their centered values, and primitive direction. */
candidates(C,n)={my(L=List(),seen=Map(),v,w,den,num,k,base,sc);for(i=1,#C,v=C[i];if(poldegree(lift(v),a)<1,next);w=nonc(v);for(j=1,3,if(j==1,base=v,if(j==2,base=w,den=denominator(lift(w));num=lift(w)*den;sc=content(num);if(!sc,next);base=Mod(num/sc,v.mod)));if(clen(lift(base))<=1,next);k=clean(lift(base));if(!mapisdefined(seen,k),mapput(seen,k,1);listput(L,base))));Vec(L)};
/* Main: greedy minimum combined expression + definition size. */
run46(E,H)={my(n=poldegree(H,a),aa=Mod(a,H),C=concat(vector(4,i,vector(if(i%2,5,7),k,polcoef(E[i],k-1,t)))),S=vector(#C,i,repr(C[i])),P=List(),labs=[b,g,d],cand=candidates(C,n),best,bv,bs,T,old,score,v,lab,prior,defs,eq,starts=[1,6,13,18],ends=[5,12,17,24]);
for(step=1,3,lab=labs[step];best=0;prior=Vec(P);old=sum(i=1,#S,#S[i]);for(j=1,#cand,v=cand[j];if(sum(i=1,#prior,v==prior[i][1]),next);T=shorten(C,S,v,lab,aa,n,prior);score=old-sum(i=1,#T,#T[i])-clen(lift(v))-8;if(score>best,best=score;bv=v;bs=T));if(best<=0,break);listput(P,[bv,lab]);S=bs);
 eq=vector(4,i,polystr(S,starts[i],ends[i]));
 /* Check expressions by evaluating with exact field substitutions. */
 for(i=1,4,my(F=eval(eq[i]));for(j=1,#P,F=subst(F,P[j][2],P[j][1]));F=subst(F,a,aa);if(F!=E[i],error("exact equality failed")));
 return([Vec(P),eq]);};
