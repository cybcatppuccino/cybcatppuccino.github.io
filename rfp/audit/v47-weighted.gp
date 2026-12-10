/* Weighted factorization that preserves the actual polynomial, not a twist. */
cc47(x)=Strchr(select(c->c!=32,Vec(Vecsmall(Str(x)))));
cost47(x)={my(v=Vecsmall(x));#v+4*sum(i=1,#v,v[i]==97||v[i]==98||v[i]==103||v[i]==100)};
weq47(F,G,H,lab)={my(A=F,B=G,aa=Mod(a,H),L=List(),best=[0,cc47(lift(A)),cc47(lift(B)),10^20],ai,bi,d,aa2,bb2,s1,s2,defs,sc,old);
old=cost47(cc47(lift(A)))+cost47(cc47(lift(B)));best[4]=old;
/* Prefer the leading and constant coefficients, where valuation conditions often imply a natural weight-one factor. */
for(j=1,3, ai=if(j==1,pollead(A,t),if(j==2,polcoef(A,0,t),polcoef(A,valuation(A,t),t)));bi=if(j==1,pollead(B,t),if(j==2,polcoef(B,0,t),polcoef(B,valuation(B,t),t)));if(!ai||!bi,next);d=bi/ai;if(poldegree(lift(d),a)<1,next);if(cost47(cc47(lift(d)))>=old,next);aa2=lift(A/d^2);bb2=lift(B/d^3);s1=Str(lab,"^2*(",cc47(aa2),")");s2=Str(lab,"^3*(",cc47(bb2),")");sc=cost47(s1)+cost47(s2)+cost47(cc47(lift(d)))+8;if(sc<best[4],best=[d,s1,s2,sc]));best};
