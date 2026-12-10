/* Additional unordered descent: symmetric covariants, all possible
   distinct linear covariants, and centered affine charts. */
tryN(E,N)={if(!N||!matdet(N),return(0));charttype(co(vector(2,i,pulle(E[i],N))))};
newsearch(id,E,C,H)={my(U=uncolored(C),L=List(),F=List(),N,Q,P,nn=0,M,base,src,typ,prod=1,deg=0,k=0);
 for(i=1,#U,listput(F,U[i]);prod*=U[i][2];deg+=U[i][1]);listput(F,[deg,prod]);
 if(E[1][1]&&E[2][1],listput(F,[8,E[1][1]*E[2][1]]));if(E[1][2]&&E[2][2],listput(F,[12,E[1][2]*E[2][2]]));
 if(E[1][1]&&E[1][2]&&E[2][1]&&E[2][2],my(A=E[1][1]^3*E[2][2]^2,B=E[2][1]^3*E[1][2]^2);listput(F,[24,A+B]));
 F=Vec(F);for(i=1,#F,if(F[i][1]==1,listput(L,lin(F[i][2]))));
 if(deg==5,for(i=1,#frames(prod),Q=frames(prod)[i];if(Q[1]||Q[2],listput(L,Q))));
 for(i=1,#F,for(j=1,#F,if(F[j][1]==F[i][1]+1,Q=tv(F[i][2],F[i][1],F[j][2],F[j][1],F[i][1]);if(Q,listput(L,lin(Q))))));
 /* Use low-order forms and linear covariants to find extra linear forms.
    Only support forms are used here to avoid large intermediate coefficients. */
 my(nl=min(#L,8));for(i=1,nl,for(j=1,#U,if(U[j][1]>1,Q=tv(U[j][2],U[j][1],(L[i][2]*t-L[i][1])^(U[j][1]-1),U[j][1]-1,U[j][1]-1);if(Q,listput(L,lin(Q))))));
 P=List();for(i=1,#L,if(!L[i][1]&&!L[i][2],next);if(!sum(j=1,#P,det2(L[i],P[j])==0),listput(P,L[i])));P=Vec(P);
 /* A covariant triple is sufficient whenever a rational unordered frame exists. */
 if(#P>=3,for(i=1,min(#P,4),for(j=i+1,min(#P,5),for(k=j+1,min(#P,6),N=matnorm(matadjoint(anchor(P[i],P[j],P[k])));if(tryN(E,N),out(id,"chart",N);return(1))))));
 /* Additional affine charts from centroid and weighted support coefficients. */
 if(#P>=1,for(i=1,min(#P,3),N=matconcat([Col(P[i]),if(P[i][1],[0,1]~,[1,0]~)]);for(j=1,#U,Q=pull(U[j][2],U[j][1],N);my(n=poldegree(Q,t));if(n<2,next);my(h=-polcoef(Q,n-1,t)/(n*pollead(Q,t)));M=N*[1,h;0,1];if(tryN(E,M),out(id,"chart",M);return(1));Q=subst(Q,t,t+h);for(k=0,n-2,if(!polcoef(Q,k,t)||!polcoef(Q,k+1,t),next);my(s=polcoef(Q,k,t)/polcoef(Q,k+1,t));if(s&&tryN(E,M*[s,0;0,1]),out(id,"chart",M*[s,0;0,1]);return(1))))));
 0};
/* Verify the original Kodaira valuation partition and discriminant exactly
   without factoring potentially enormous high-degree coefficients. */
checkfib(E,C)={my(S=1,d=vector(2,i,D(E[i])),e,nn,aa,bb,n,f,c,typ,inf);
 for(j=1,#C,if(poldegree(C[j][4],t)>0,S*=mon(C[j][4])));
 if(poldegree(S,t)>0&&poldegree(gcd(S,deriv(S,t)),t)>0,error("non-squarefree support"));
 for(i=1,2,e=1;nn=0;for(j=1,#C,f=C[j][4];n=C[j][3];inf=n-poldegree(f,t);if(inf<0||inf>1,error("support degree"));
 if(poldegree(f,t)>0,f=mon(f);my(v=vector(3));for(k=1,3,c=if(k==3,d[i],E[i][k]);if(!c,v[k]=if(k==1,4,6),v[k]=0;while(c%f==0,v[k]++;c=c/f));if(c&&poldegree(gcd(c,f),t)>0,error("nonuniform valuation")));typ=kt(v[1],v[2],v[3]);if(typ!=C[j][i],error("Kodaira mismatch",[typ,C[j][i]]));e*=f^v[3];nn+=v[3]*poldegree(f,t));
 if(inf,aa=ordInf(E[i][1],4);bb=ordInf(E[i][2],6);my(vd=ordInf(d[i],12));if(kt(aa,bb,vd)!=C[j][i],error("infinity type"));nn+=vd));
 if(nn!=12||mon(d[i])!=mon(e),error("discriminant not exhausted")));1};
/* Coordinate-free unordered support fingerprint.  For five points, compute
   the characteristic polynomial of the binary-quartic invariant obtained by
   deleting each point, separately for each unordered color.  This is invariant
   under arbitrary PGL2 and exchanging the factors. */
quartinv(a,b,c,d,e)={my(I=12*a*e-3*b*d+c^2,J=72*a*c*e+9*b*c*d-27*a*d^2-27*b^2*e-2*c^3);I^3/(4*I^3-J^2)};
supportfp(C)={my(U=uncolored(C),S=1,n=0,a,M,P,W,f,r,iv,cc,gs);for(i=1,#U,S*=U[i][2];n+=U[i][1]);if(n<4||n>5,return([]));a=0;while(!subst(S,t,a),a++);M=[a,1;1,0];U=vector(#U,i,[U[i][1],mon(pull(U[i][2],U[i][1],M))]);S=prod(i=1,#U,U[i][2]);if(poldegree(S,t)!=n||poldegree(gcd(S,deriv(S,t)),t)>0,error("bad support reduction"));if(n==4,return([quartinv(1,polcoef(S,3,t),polcoef(S,2,t),polcoef(S,1,t),polcoef(S,0,t))]));P=subst(S,t,x);r=Mod(x,P);cc=vector(5,i,polcoef(S,5-i,t));iv=quartinv(1,cc[1]+r,cc[2]+cc[1]*r+r^2,cc[3]+cc[2]*r+cc[1]*r^2+r^3,cc[4]+cc[3]*r+cc[2]*r^2+cc[1]*r^3+r^4);vector(#U,i,polresultant(subst(U[i][2],t,x),v-lift(iv),x))};
/* Complete comparison over the algebraic closure when all support points
   split over the chosen finite field.  A map is determined by three points. */
modpoints(C,p)={my(P=List(),r);for(i=1,#C,if(poldegree(C[i][4],t)<C[i][3],listput(P,[[1,0],C[i][1],C[i][2]]));if(poldegree(C[i][4],t)>0,r=polrootsmod(C[i][4],p);if(#r!=poldegree(C[i][4],t),return([]));for(j=1,#r,listput(P,[[r[j],1],C[i][1],C[i][2]]))));Vec(P)};
/* E and F: two embeddings at the same prime.  Return 1 if equivalent,
   0 if not; use exact weighted ratios, not just the support. */
modequiv(E,C,P,F,D,Q)={my(src=anchor(P[1][1],P[2][1],P[3][1]),M,T,ok,cc);for(sw=0,1,for(i=1,#Q,if(Q[i][2]!=if(sw,P[1][3],P[1][2])||Q[i][3]!=if(sw,P[1][2],P[1][3]),next);for(j=1,#Q,if(j==i||Q[j][2]!=if(sw,P[2][3],P[2][2])||Q[j][3]!=if(sw,P[2][2],P[2][3]),next);for(k=1,#Q,if(k==i||k==j||Q[k][2]!=if(sw,P[3][3],P[3][2])||Q[k][3]!=if(sw,P[3][2],P[3][3]),next);M=matadjoint(anchor(Q[i][1],Q[j][1],Q[k][1]))*src;ok=1;for(a=1,#P,my(V=M*Col(P[a][1]));if(!sum(b=1,#Q,det2(V,Q[b][1])==0&&Q[b][2]==if(sw,P[a][3],P[a][2])&&Q[b][3]==if(sw,P[a][2],P[a][3])),ok=0;break));if(!ok,next);T=vector(2,l,pulle(F[if(sw,3-l,l)],M));if(#getratio(E[1],T[1])&&#getratio(E[2],T[2]),return(1))))));0};
/* Avoid gcds over huge number fields. Exact lower divisibility and discriminant
   identity; upper bounds and disjointness independently certified at a good
   finite-field specialization by checkfib. */
valbounds(typ)={if(typ=="I0",return([0,0,0]));if(typ=="II",return([1,1,2]));if(typ=="III",return([1,2,3]));if(typ=="IV",return([2,2,4]));if(typ=="IV*",return([3,4,8]));if(typ=="III*",return([3,5,9]));if(typ=="II*",return([4,5,10]));my(s=Vecsmall(typ),j=#s,n);if(s[j]==42,n=eval(Strchr(s[2..j-1]));return([2,3,n+6]));n=eval(Strchr(s[2..j]));[0,0,n]};
fastfib(E,C)={my(f,P,nn,inf,dd,v,q);for(i=1,2,P=[1,1,1];nn=0;for(j=1,#C,v=valbounds(C[j][i]);f=C[j][4];inf=C[j][3]-poldegree(f,t);if(inf<0||inf>1,error("support degree"));if(poldegree(f,t)>0,if(pollead(f,t)!=1,f=mon(f));for(k=1,3,if(v[k],P[k]*=f^v[k])));nn+=C[j][3]*v[3];if(inf,if(ordInf(E[i][1],4)<v[1]||ordInf(E[i][2],6)<v[2],error("infinity coefficient order"))));if(nn!=12,error("fiber Euler"));dd=D(E[i]);if(!dd||dd!=pollead(dd,t)*P[3],error("exact discriminant"));for(k=1,2,if(P[k]!=1&&E[i][k]%P[k]!=0,error("coefficient divisibility"))));1};
