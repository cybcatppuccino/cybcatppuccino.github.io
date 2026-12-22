/* V64 mate-only resumable AND/OR search.
 * Full mode: all non-forced legal moves, exact bounded decision.
 * Upper mode: restrict BLACK candidate moves by tactical window counts.
 * Every white defense is still covered (or reduced by exact theorems).
 * Upper-mode failure is NEVER a lower certificate. Positive proofs from
 * either mode are valid. Return actual proof distance, not requested cap.
 * No NNUE, positional evaluation, or heuristic white pruning.
 * Build: clang --target=wasm32 -O3 -nostdlib -fno-builtin -Wl,--no-entry
 *   -Wl,--export-all -Wl,--strip-all mate62.c -o mate62.wasm
 */
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32;
typedef unsigned long long u64;
#define N 225
#define W 572
#ifndef TT_BITS
#define TT_BITS 19
#endif
#define TT_N (1u<<TT_BITS)
#define NONE 255
typedef struct {u32 bits[16];u64 hash;u8 side,lo,hi,move,used,refute;} Entry;
static Entry tt[TT_N];
typedef struct {u32 bits[16];u32 bound,move;} Journal;
static Journal journal[2048];static u32 journal_n,journal_overflow;
u32 journal_ptr(void){return (u32)(unsigned long)journal;}
u32 journal_count(void){return journal_n;}
u32 journal_error(void){return journal_overflow;}
void journal_clear(void){journal_n=journal_overflow=0;}

static u8 input[N],win_cells[W][5],by_n[N];
static u16 by[N][20];static u8 by_bit[N][20];
static u64 zob[2][N],sidehash;
static int nw,initialized;
static u64 total_nodes,tt_hits;
static u32 transfer_probes,transfer_hits;
static u8 symmap[8][N];
typedef struct {u8 cap,side,phase,n,next,played,worst,sibling,donor;u8 moves[N];} Frame;
typedef struct {
 u8 board[N],bc[W],wc[W],em[W],threat[2][N],shape[2][2][N];u16 wins[2],five[2],open[6],empty;
 u32 bits[16],shapeMask[2][2][8],threatMask[2][8];u64 hash;int sp,status,result_move,preferred,mode,result_bound;u8 transfer,from,to,ori,deepCover;Frame f[226];
} Search;
static Search s;
static int legacy661;
void set_legacy661(int x){legacy661=!!x;}
static void zero(void *p,u32 n){u8 *a=p;while(n--)*a++=0;}
static u64 mix(u64 x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
static void init(void){
 if(initialized)return;initialized=1;int dy[4]={0,1,1,1},dx[4]={1,0,1,-1};
 for(int y=0;y<15;y++)for(int x=0;x<15;x++)for(int d=0;d<4;d++){
  int yy=y+4*dy[d],xx=x+4*dx[d];if(yy<0||yy>=15||xx<0||xx>=15)continue;
  for(int j=0;j<5;j++){int c=(y+j*dy[d])*15+x+j*dx[d];win_cells[nw][j]=c;by_bit[c][by_n[c]]=1u<<j;by[c][by_n[c]++]=nw;}nw++;
 }
 for(int k=0;k<2;k++)for(int c=0;c<N;c++)zob[k][c]=mix(1+k*N+c);
 sidehash=mix(999);
 for(int c=0;c<N;c++){int y=c/15,x=c%15;int a[8]={c,x*15+14-y,(14-y)*15+14-x,(14-x)*15+y,y*15+14-x,(14-y)*15+x,x*15+y,(14-x)*15+14-y};for(int k=0;k<8;k++)symmap[k][c]=a[k];}
}
static void contribution(int i,int d){
 int b=s.bc[i],w=s.wc[i],mask=s.em[i];
 if(b&&w)return;
 if(!w)s.open[b]+=d;
 int k=w?1:0,n=w?w:b;
 if(n<2)return;
 if(n==2||n==3){
  while(mask){int j=__builtin_ctz((u32)mask);mask&=mask-1;int c=win_cells[i][j],old=s.shape[k][n-2][c],z=old+d;s.shape[k][n-2][c]=z;
   if(!old!=!z)s.shapeMask[k][n-2][c>>5]^=1u<<(c&31);}
 }else if(n==5)s.five[k]+=d;
 else if(n==4){
  int c=win_cells[i][__builtin_ctz((u32)mask)],old=s.threat[k][c],z=old+d;s.threat[k][c]=z;
  if(!old&&z){s.wins[k]++;s.threatMask[k][c>>5]^=1u<<(c&31);}else if(old&&!z){s.wins[k]--;s.threatMask[k][c>>5]^=1u<<(c&31);}
 }
}
static void change(int c,int side,int add){
 int d=add?1:-1;
 s.board[c]=add?side:0;s.empty-=d;
 s.bits[(side-1)*8+(c>>5)]^=1u<<(c&31);s.hash^=zob[side-1][c];
 for(int j=0;j<by_n[c];j++){
  int i=by[c][j];contribution(i,-1);
  if(side==1)s.bc[i]+=d;else s.wc[i]+=d;
  s.em[i]^=by_bit[c][j];contribution(i,1);
 }
}
static int eq(Entry *e,u64 h,u32 *bits,int side){
 if(!e->used||e->hash!=h||e->side!=side)return 0;
 for(int j=0;j<16;j++)if(e->bits[j]!=bits[j])return 0;return 1;
}
static Entry *lookup(u64 h,u32 *bits,int side,int create){
 h^=side==2?sidehash:0;u32 ix=((u32)h&(TT_N/2-1))*2;Entry *a=&tt[ix],*b=a+1,*e;
 if(eq(a,h,bits,side))return a;
 if(eq(b,h,bits,side))return b;
 if(!create)return 0;
 if(!a->used)e=a;else if(!b->used)e=b;
 else{
  int da=a->hi<255?a->hi+4:a->lo,db=b->hi<255?b->hi+4:b->lo;
  e=da<db?a:db<da?b:((h>>32)&1)?a:b;
 }
 for(int j=0;j<16;j++)e->bits[j]=bits[j];
 e->hash=h;e->side=side;e->lo=0;e->hi=255;e->move=255;e->refute=255;e->used=1;return e;
}
/* Exact registered book positions, isolated from the search TT. */
#ifndef BOOK_BITS
#define BOOK_BITS 15
#endif
#define BOOK_N (1u<<BOOK_BITS)
typedef struct {u64 hash;u32 bits[16];u8 bound,move,used;} Book66;
static Book66 book66[BOOK_N];
/* Parent hash buckets store a conservative union of registered reply cells.
 * Collisions add probes; exact child hash+bits still gate every proof. */
#define PARENT_N (1u<<(BOOK_BITS-1))
static u32 bookParents66[PARENT_N][8];
static u8 legacyParents661[65536];
static u32 bookCovered66,bookParentCalls66;
u32 book_covered66(void){return bookCovered66;}
u32 book_parent_calls66(void){return bookParentCalls66;}
static u32 bookHits66,bookHints66,bookSwap66,bookImports66;
static Book66 *book_lookup66(u64 h,u32 *bits){
 Book66 *e=&book66[(u32)h&(BOOK_N-1)];if(!e->used||e->hash!=h)return 0;
 for(int i=0;i<16;i++)if(e->bits[i]!=bits[i])return 0;return e;
}
void clear_book66(void){zero(book66,sizeof(book66));zero(bookParents66,sizeof(bookParents66));zero(legacyParents661,sizeof(legacyParents661));}
u32 book_hits66(void){return bookHits66;}
u32 book_hints66(void){return bookHints66;}
u32 book_swap66(void){return bookSwap66;}
u32 book_imports66(void){return bookImports66;}
int import_book66(int bound,int move,int last){
 init();if(bound<1||bound>31||!(bound&1)||move<0||move>=N||input[move])return 0;
 int nb=0,nw=0;for(int c=0;c<N;c++){if(input[c]==1)nb++;else if(input[c]==2)nw++;else if(input[c])return 0;}
 if(nb!=nw||!nb||bound>N-nb-nw)return 0;
 for(int ori=0;ori<8;ori++){
  u32 bits[16]={0};u64 h=0;for(int c=0;c<N;c++)if(input[c]){int k=input[c]-1,q=symmap[ori][c];bits[k*8+(q>>5)]|=1u<<(q&31);h^=zob[k][q];}
  if(last>=0&&last<N&&input[last]==2){int q=symmap[ori][last];bookParents66[(u32)(h^zob[1][q])&(PARENT_N-1)][q>>5]|=1u<<(q&31);legacyParents661[(u32)(h^zob[1][q])&65535]=1;}
  Book66 *e=&book66[(u32)h&(BOOK_N-1)];e->hash=h;for(int j=0;j<16;j++)e->bits[j]=bits[j];e->bound=bound;e->move=symmap[ori][move];e->used=1;
 }bookImports66++;return 1;
}
/* lo stores greatest disproved horizon + 1 (0 = no lower certificate). */
static void record(int side,int cap,int win,int m,int distance){
 if(!win&&s.mode)return; // selective miss is not a lower bound
 // Constant-time terminal nodes do not need to evict deeper certificates.
 // Keep root/near-root entries for cross-position reuse.
 if(s.sp>2&&(cap<=2||(win&&distance<=1)))return;
 Entry *e=lookup(s.hash,s.bits,side,1);
 if(win){
  int actual=distance;
  int improved=actual<e->hi||(actual==e->hi&&e->move==255&&m<N);
  if(improved){e->hi=actual;e->move=m;}
  if(improved&&side==1&&e->hi<255&&e->move<N&&(e->hi>=13||(s.sp<=2&&e->hi>=7))){
   if(journal_n>=2048)journal_overflow=1;
   else{Journal *j=&journal[journal_n++];for(int k=0;k<16;k++)j->bits[k]=s.bits[k];j->bound=e->hi;j->move=e->move;}
  }
 }
 else if(cap+1>=e->lo){e->lo=cap+1;if(side==2&&m<N&&!s.board[m])e->refute=m;}
}
/* A donor differs only in the last white placement. Its TT is a move
 * ordering oracle, NOT a proof for the target. All actual white replies
 * are still enumerated by enter/finish. The selective mode cannot write
 * negative certificates. Symmetry mapping uses the donor's orientation. */
static int transfer_hint(int cap){
 if(!s.transfer||s.board[s.from]!=2||s.board[s.to]==1)return NONE;
 if(s.deepCover&&s.ori==0&&!s.board[s.to]){u32 bits[16];for(int j=0;j<16;j++)bits[j]=s.bits[j];bits[8+(s.from>>5)]^=1u<<(s.from&31);bits[8+(s.to>>5)]^=1u<<(s.to&31);transfer_probes++;Entry *e=lookup(s.hash^zob[1][s.from]^zob[1][s.to],bits,1,0);if(e&&e->hi<=cap&&e->move<N&&!s.board[e->move]){transfer_hits++;return e->move;}return NONE;}
 u32 bits[16];zero(bits,sizeof(bits));u64 h=0;int swap=s.board[s.to]==0;
 for(int k=0;k<2;k++)for(int j=0;j<8;j++)for(u32 mask=s.bits[k*8+j];mask;mask&=mask-1){
  int c=j*32+__builtin_ctz(mask);if(k&&swap&&c==s.from)c=s.to;
  int q=symmap[s.ori][c];bits[k*8+(q>>5)]|=1u<<(q&31);h^=zob[k][q];
 }
 transfer_probes++;Entry *e=lookup(h,bits,1,0);
 if(!e||e->hi>cap||e->move>=N)return NONE;
 for(int c=0;c<N;c++)if(symmap[s.ori][c]==e->move){if(s.board[c])return NONE;transfer_hits++;return c;}
 return NONE;
}
u32 transfer_probes652(void){return transfer_probes;}
u32 transfer_hits652(void){return transfer_hits;}
/* A three-ply win without an existing immediate black win must create
 * two distinct immediate black winning cells. If white has a single
 * immediate win, the first black move must also occupy that cell. */
static int double_four(int c,int side){
 int first=-1;
 for(int j=0;j<by_n[c];j++){
  int i=by[c][j];if(side==1?(s.bc[i]!=3||s.wc[i]):(s.wc[i]!=3||s.bc[i]))continue;
  int q=win_cells[i][__builtin_ctz((u32)(s.em[i]^by_bit[c][j]))];
  if(first<0)first=q;else if(q!=first)return 1;
 }return 0;
}
/* At a white node with two black turns left and no existing immediate
 * win, black must make a double four after the white reply.
 * White placement cannot create a new black four. For each candidate m,
 * all its immediate winning endpoints are known before the white reply.
 * White can delete only endpoint c, or occupy m itself. A white counter-four
 * must be blocked by m, and two distinct counter-fours refute the horizon.
 * This is an exact enumeration of all legal white replies, not a VCF heuristic.
 */
typedef struct {u8 m,n,a,b;} Double;
static int white_four(void){
 Double ds[N];int nd=0;
 for(int word=0;word<8;word++)for(u32 mask=s.shapeMask[0][1][word];mask;mask&=mask-1){
  int m=32*word+__builtin_ctz(mask);
  int a=-1,b=-1,n=0;
  for(int j=0;j<by_n[m]&&n<3;j++){
   int i=by[m][j];if(s.bc[i]!=3||s.wc[i])continue;
   int q=win_cells[i][__builtin_ctz((u32)(s.em[i]^by_bit[m][j]))];
   if(q==a||q==b)continue;if(!n)a=q;else if(n==1)b=q;n++;
  }
  if(n>=2)ds[nd++]=(Double){m,n,a,b};
 }
 if(nd<2)return 0; // white can occupy the sole double-four move
 u32 relevant[8];for(int j=0;j<8;j++)relevant[j]=s.shapeMask[1][1][j];
 Double first=ds[0];relevant[first.m>>5]|=1u<<(first.m&31);
 if(first.n==2){relevant[first.a>>5]|=1u<<(first.a&31);relevant[first.b>>5]|=1u<<(first.b&31);}
 // Every other white reply leaves the first double-four witness intact
 // and cannot create an immediate white win on its next turn.
 for(int word=0;word<8;word++)for(u32 mask=relevant[word];mask;mask&=mask-1){
  int c=32*word+__builtin_ctz(mask),req=-1;
  if(s.shape[1][1][c]){
   for(int j=0;j<by_n[c];j++){
    int i=by[c][j];if(s.wc[i]!=3||s.bc[i])continue;
    int q=win_cells[i][__builtin_ctz((u32)(s.em[i]^by_bit[c][j]))];
    if(req>=0&&q!=req)return 0;req=q;
   }
  }
  int ok=0;
  for(int j=0;j<nd;j++){Double d=ds[j];
   if(d.m==c||(req>=0&&d.m!=req)||(d.n==2&&(c==d.a||c==d.b)))continue;
   ok=1;break;
  }
  if(!ok)return 0;
 }
 return 1;
}
static int first_threat(int k){for(int j=0;j<8;j++)if(s.threatMask[k][j])return 32*j+__builtin_ctz(s.threatMask[k][j]);return -1;}
static int first_double(int k){
 for(int j=0;j<8;j++)for(u32 mask=s.shapeMask[k][1][j];mask;mask&=mask-1){
  int q=32*j+__builtin_ctz(mask);if(double_four(q,k+1))return q;
 }return -1;
}
/* Exact five-ply theorem, without allocating child DFS frames. */
static u32 fiveCalls661,fiveMoves661;
u32 five_calls661(void){return fiveCalls661;}
u32 five_moves661(void){return fiveMoves661;}
static int five_after_move661(int m){
 change(m,1,1);int ok=0;
 if(s.five[0])ok=1;
 else if(!s.wins[1]&&s.empty){
  if(s.wins[0]>1)ok=1;
  else if(s.wins[0]==1){int w=first_threat(0);change(w,2,1);
   if(!s.five[1]&&s.empty){if(s.wins[0])ok=1;else if(s.wins[1]<2){int f=first_threat(1);ok=f>=0?(s.shape[0][1][f]&&double_four(f,1)):first_double(0)>=0;}}
   change(w,2,0);
  }else ok=white_four();
 }
 change(m,1,0);return ok;
}
static int exact_five661(int forced,int hint){
 fiveCalls661++;
 if(forced>=0){fiveMoves661++;return five_after_move661(forced)?forced:NONE;}
 if(hint<N&&!s.board[hint]&&(s.shape[0][0][hint]||s.shape[0][1][hint])){fiveMoves661++;if(five_after_move661(hint))return hint;}
 for(int j=0;j<8;j++)for(u32 mask=s.shapeMask[0][0][j]|s.shapeMask[0][1][j];mask;mask&=mask-1){int m=32*j+__builtin_ctz(mask);if(m==hint)continue;fiveMoves661++;if(five_after_move661(m))return m;}
 return NONE;
}
/* Pop completed frame; propagate OR/AND result.  No incomplete result enters TT. */
static void finish(int win,int move,int distance){
 for(;;){
  Frame *f=&s.f[s.sp];int side=f->side,cap=f->cap,played=f->played;
  record(side,cap,win,move,distance);
  if(!s.sp){s.status=win?2:1;s.result_move=move;s.result_bound=win?distance:255;return;}
  s.sp--;Frame *p=&s.f[s.sp];change(played,p->side,0);
  if(p->side==1&&win){move=played;distance++;continue;}
  if(p->side==2&&!win){move=played;continue;}
  if(s.deepCover&&move<N&&!s.board[move])p->sibling=move;
  if(s.deepCover&&p->side==2&&win&&move<N)p->donor=played;
  if(p->side==2&&win&&distance+1>p->worst)p->worst=distance+1;
  if(p->next<p->n)return;
  win=p->side==2;move=NONE;distance=win?p->worst:0;
 }
}
static u32 innerNodes,innerCovered,innerCalls,innerRoutes;
static int innerBudget,innerWorst,innerLeft;
static u32 innerRemaining[8];
static void inner_emit(u32 *forbid,int bound){
 int n=0;for(int j=0;j<8;j++){u32 old=innerRemaining[j],z=old&forbid[j];n+=__builtin_popcount(old^z);innerRemaining[j]=z;}
 if(n){innerLeft-=n;innerCovered+=n;innerRoutes++;if(bound>innerWorst)innerWorst=bound;}
}
static void inner_dfs(int cap,int depth,u32 *forbid){
 if(cap<1||innerBudget<=0||!innerLeft||s.five[1])return;
 if(s.wins[0]){
  for(int j=0;j<8;j++)for(u32 mask=s.threatMask[0][j];mask;mask&=mask-1){int m=j*32+__builtin_ctz(mask);u32 f[8];for(int k=0;k<8;k++)f[k]=forbid[k];f[m>>5]|=1u<<(m&31);inner_emit(f,depth+2);}return;
 }
 if(cap<3||s.wins[1]>1)return;
 int forced=first_threat(1);
 for(int j=0;j<8;j++)for(u32 mask=s.shapeMask[0][1][j];mask&&innerBudget>0&&innerLeft;mask&=mask-1){
  int m=j*32+__builtin_ctz(mask);if(forced>=0&&m!=forced)continue;
  innerBudget--;innerNodes++;change(m,1,1);
  if(!s.wins[1]&&s.wins[0]){
   u32 f[8];for(int k=0;k<8;k++)f[k]=forbid[k]|s.threatMask[0][k]|s.shapeMask[1][1][k];f[m>>5]|=1u<<(m&31);
   if(s.wins[0]>1)inner_emit(f,depth+4);
   else{int w=first_threat(0);change(w,2,1);inner_dfs(cap-2,depth+2,f);change(w,2,0);}
  }
  change(m,1,0);
 }
}
static int inner_cover(int cap,u32 *eligible){
 // No immediate black or white win at this white node. Only use the
 // sufficient VCF certificate; any unclassified move remains explicit.
 int count=0;for(int j=0;j<8;j++)count+=__builtin_popcount(s.shapeMask[0][1][j]);
 if(!count||cap<6)return 0;
 innerCalls++;innerBudget=12;innerWorst=0;innerLeft=0;u32 f[8];
 for(int j=0;j<8;j++){innerRemaining[j]=eligible[j];innerLeft+=__builtin_popcount(eligible[j]);f[j]=s.threatMask[1][j];}
 inner_dfs(cap-1<9?cap-1:9,0,f);
 for(int j=0;j<8;j++)eligible[j]=innerRemaining[j];return innerWorst;
}
u32 inner_nodes653(void){return innerNodes;}u32 inner_covered653(void){return innerCovered;}u32 inner_calls653(void){return innerCalls;}u32 inner_routes653(void){return innerRoutes;}
static u32 replayProbes653,replayHits653,siblingHints653;
u32 replay_probes653(void){return replayProbes653;}
u32 replay_hits653(void){return replayHits653;}
u32 sibling_hints653(void){return siblingHints653;}
static int internal_replay(int cap){
 int tries=0;
 for(int i=s.sp-1;i>=0&&tries<2;i--){
  Frame *p=&s.f[i];if(p->side!=2||p->donor>=N)continue;
  int a=s.f[i+1].played,b=p->donor;
  if(a>=N||a==b||s.board[a]!=2||s.board[b])continue;
  tries++;u32 bits[16];for(int j=0;j<16;j++)bits[j]=s.bits[j];
  bits[8+(a>>5)]^=1u<<(a&31);bits[8+(b>>5)]^=1u<<(b&31);
  replayProbes653++;Entry *e=lookup(s.hash^zob[1][a]^zob[1][b],bits,1,0);
  if(e&&e->hi<=cap&&e->move<N&&!s.board[e->move]){replayHits653++;return e->move;}
  Book66 *bk=book_lookup66(s.hash^zob[1][a]^zob[1][b],bits);if(bk&&bk->move<N&&!s.board[bk->move]){bookSwap66++;return bk->move;}
 }return NONE;
}
static void enter(Frame *f){
 int side=f->side,cap=f->cap,turns=(cap+(side==1))/2;
 total_nodes++;
 if(s.five[0]){finish(1,NONE,0);return;}
 if(s.five[1]||!cap||!s.empty){finish(0,NONE,0);return;}
 if(side==1&&s.wins[0]){finish(1,first_threat(0),1);return;}
 if(side==2&&s.wins[1]){finish(0,first_threat(1),0);return;}
 if(side==1&&s.wins[1]>1){finish(0,NONE,0);return;}
 if(side==2&&s.wins[0]>1&&cap>=2){finish(1,NONE,2);return;}
 if((side==1&&cap==1)||(side==2&&cap<=2&&s.wins[0]<=1)){finish(0,NONE,0);return;}
 Entry *e=lookup(s.hash,s.bits,side,0);int hint=NONE;
 if(e){tt_hits++;hint=side==1?e->move:e->refute;if(e->hi<=cap){finish(1,e->move,e->hi);return;}if(e->lo>cap){finish(0,side==2?e->refute:NONE,0);return;}}
 if(s.deepCover&&side==1&&s.sp>0){Book66 *b=book_lookup66(s.hash,s.bits);
  if(b&&b->move<N&&!s.board[b->move]&&(!e||e->lo<=b->bound)){
#ifndef HINT_ONLY66
   if(b->bound<=cap){bookHits66++;finish(1,b->move,b->bound);return;}
#endif
   if(hint>=N){hint=b->move;bookHints66++;}
  }
 }
 int maxopen=5;while(maxopen>=0&&!s.open[maxopen])maxopen--;
 if(maxopen<0||maxopen+turns<5){finish(0,NONE,0);return;}
 if(side==2&&turns==2&&!s.wins[0]){finish(white_four(),NONE,4);return;}
 // At a white node, a single legal move that blocks every feasible
 // black five is a complete refutation of this horizon.
 if(side==2&&maxopen+turns==5){
  int candidates[5],n=0,first=-1;
  for(int i=0;i<nw;i++)if(!s.wc[i]&&s.bc[i]+turns>=5){
   if(first<0){first=i;for(int j=0;j<5;j++){int q=win_cells[i][j];if(!s.board[q])candidates[n++]=q;}}
   else{int k=0;for(int j=0;j<n;j++){int q=candidates[j],found=0;for(int a=0;a<5;a++)if(win_cells[i][a]==q)found=1;if(found)candidates[k++]=q;}n=k;}
   if(!n)break;
  }
  if(n){finish(0,candidates[0],0);return;}
 }
 int forced=side==1?first_threat(1):first_threat(0);
 if(side==1&&cap>=3){
  int m=-1;
  if(forced>=0){if(s.shape[0][1][forced]&&double_four(forced,1))m=forced;}
  else m=first_double(0);
  if(m>=0){finish(1,m,3);return;}
  if(cap<=4){finish(0,NONE,0);return;}
  if(cap==5&&!s.mode&&!legacy661){int q=exact_five661(forced,s.sp==0&&s.preferred<N?s.preferred:hint);finish(q<N,q,q<N?5:0);return;}
 }
 if(side==2&&forced<0){
  int defense=first_double(1);if(defense>=0){finish(0,defense,0);return;}
  Entry *pass=lookup(s.hash,s.bits,1,0);
  if(pass&&pass->lo>cap-1){tt_hits++;finish(0,NONE,0);return;}
 }
 f->n=f->next=f->worst=0;f->sibling=f->donor=NONE;f->phase=1;
 if(forced>=0){f->moves[f->n++]=forced;return;}
 /* Incremental counts replace a full scan of all 572 windows per node.
  * Ordering only, never discard a legal move. */
 if(side==1&&s.transfer&&(!s.deepCover||hint>=N)){int m=transfer_hint(cap);if(m<N)hint=m;
  if(s.deepCover&&hint>=N&&s.ori==0&&s.board[s.from]==2&&!s.board[s.to]){u32 bits[16];for(int j=0;j<16;j++)bits[j]=s.bits[j];bits[8+(s.from>>5)]^=1u<<(s.from&31);bits[8+(s.to>>5)]^=1u<<(s.to&31);Book66 *b=book_lookup66(s.hash^zob[1][s.from]^zob[1][s.to],bits);if(b&&b->move<N&&!s.board[b->move]){hint=b->move;bookSwap66++;}}
 }
 if(s.deepCover&&s.sp>0&&hint>=N){
  if(side==1)hint=internal_replay(cap);
  if(hint>=N){int m=s.f[s.sp-1].sibling;if(m<N&&!s.board[m]){hint=m;siblingHints653++;}}
 }
 if(s.sp==0&&s.preferred<N&&!s.board[s.preferred])hint=s.preferred;
 u32 eligible[8]={0};
 if(side==1&&cap==5&&!s.mode&&!legacy661){
  for(int j=0;j<8;j++)eligible[j]=s.shapeMask[0][0][j]|s.shapeMask[0][1][j];
 }else if(side==1&&maxopen+turns==5){
  if(maxopen==2||maxopen==3){
   for(int j=0;j<8;j++)eligible[j]=s.shapeMask[0][maxopen-2][j];
  }else for(int i=0;i<nw;i++)if(!s.wc[i]&&s.bc[i]==maxopen)
   for(u32 mask=s.em[i];mask;mask&=mask-1){int q=win_cells[i][__builtin_ctz(mask)];eligible[q>>5]|=1u<<(q&31);}
 }else{
  for(int j=0;j<8;j++)eligible[j]=~(s.bits[j]|s.bits[8+j]);
  eligible[7]&=1u;
 }
 if(s.deepCover&&side==2&&cap>=6&&forced<0){
  u32 *registered=bookParents66[(u32)s.hash&(PARENT_N-1)];
  if(legacy661?legacyParents661[(u32)s.hash&65535]:(registered[0]|registered[1]|registered[2]|registered[3]|registered[4]|registered[5]|registered[6]|registered[7])){bookParentCalls66++;int best=NONE,bestBound=0;
   for(int j=0;j<8;j++)for(u32 mask=eligible[j]&(legacy661?~0u:registered[j]);mask;mask&=mask-1){int q=32*j+__builtin_ctz(mask);u32 bit=1u<<(q&31);s.bits[8+j]^=bit;u64 h=s.hash^zob[1][q];Book66 *bk=book_lookup66(h,s.bits);
    if(bk&&bk->move<N&&bk->move!=q&&!s.board[bk->move]){if(bk->bound<=cap-1){Entry *tt=lookup(h,s.bits,1,0);if(!tt||tt->lo<=bk->bound){eligible[j]&=~bit;bookCovered66++;if(bk->bound+1>f->worst)f->worst=bk->bound+1;}}else if(bk->bound>bestBound){best=q;bestBound=bk->bound;}}
    s.bits[8+j]^=bit;
   }if(hint>=N&&best<N)hint=best;
  }
  int d=inner_cover(cap,eligible);if(d>f->worst)f->worst=d;
 }
 if(hint<N&&(eligible[hint>>5]&(1u<<(hint&31)))){f->moves[f->n++]=hint;eligible[hint>>5]&=~(1u<<(hint&31));}
 int protected=f->n;
 if(s.deepCover&&side==1&&s.sp==0&&s.mode>=4){Book66 *bk=book_lookup66(s.hash,s.bits);int q=bk?bk->move:NONE;if(q<N&&(eligible[q>>5]&(1u<<(q&31)))){f->moves[f->n++]=q;eligible[q>>5]&=~(1u<<(q&31));protected++;}}
 for(int r=3;r>=0;r--)for(int j=0;j<8;j++){
  u32 mask=eligible[j];
  if(r==3)mask&=s.shapeMask[side-1][1][j];
  else if(r==2)mask&=s.shapeMask[2-side][1][j];
  else if(r==1)mask&=s.shapeMask[0][0][j];
  eligible[j]&=~mask;
  for(;mask;mask&=mask-1)f->moves[f->n++]=32*j+__builtin_ctz(mask);
 }
 if(s.mode&&side==1&&f->n>s.mode){
  // Select tactical candidates, not a positional evaluation. No white
  // move is dropped. A failed restricted OR node cannot prove a loss.
  int start=protected;
  int k=s.mode-start,n=0;u32 heap[N];
  for(int j=start;j<f->n;j++){
   int m=f->moves[j];u32 score=32*s.shape[0][1][m]+8*s.shape[1][1][m]+3*s.shape[0][0][m]+s.shape[1][0][m];
   u32 z=(score<<16)|((224-j)<<8)|m;
   if(n<k){
    int i=n++;while(i){int p=(i-1)/2;if(heap[p]<=z)break;heap[i]=heap[p];i=p;}heap[i]=z;
   }else if(k&&z>heap[0]){
    int i=0;while(2*i+1<n){int q=2*i+1;if(q+1<n&&heap[q+1]<heap[q])q++;if(heap[q]>=z)break;heap[i]=heap[q];i=q;}heap[i]=z;
   }
  }
  for(int j=start+n-1;j>=start;j--){
   f->moves[j]=heap[0]&255;u32 z=heap[--n];int i=0;
   while(2*i+1<n){int q=2*i+1;if(q+1<n&&heap[q+1]<heap[q])q++;if(heap[q]>=z)break;heap[i]=heap[q];i=q;}if(n)heap[i]=z;
  }
  f->n=s.mode;
 }
 if(!f->n)finish(side==2&&f->worst,NONE,f->worst);
}
u32 input_ptr(void){init();return (u32)(unsigned long)input;}
u32 state_ptr(void){return (u32)(unsigned long)&s;}
u32 state_size(void){return sizeof(s);}
u32 table_size(void){return sizeof(tt);}
u32 nodes_low(void){return (u32)total_nodes;}
u32 hits_low(void){return (u32)tt_hits;}
u32 nodes_high(void){return (u32)(total_nodes>>32);}
u32 hits_high(void){return (u32)(tt_hits>>32);}
int result_move(void){return s.result_move;}
int result_bound(void){return s.result_bound;}
u32 state_used(void){return (u32)((u8*)&s.f[s.sp+1]-(u8*)&s);}
int start_mode(int cap,int side,int preferred,int mode){
 init();zero(&s,(u32)((u8*)&s.f[1]-(u8*)&s));s.empty=N;s.open[0]=nw;s.preferred=preferred;s.mode=mode;for(int i=0;i<nw;i++)s.em[i]=31;
 for(int c=0;c<N;c++)if(input[c]){if(input[c]>2)return -1;change(c,input[c],1);}
 if(cap<0||cap>225||side<1||side>2||mode<0||mode>225)return -1;
 s.f[0].cap=cap;s.f[0].side=side;s.f[0].played=NONE;s.result_move=NONE;s.result_bound=255;return 0;
}
int start_high_mode(int cap,int side,int preferred,int mode){int z=start_mode(cap,side,preferred,mode);if(!z)s.deepCover=1;return z;}
int start_transfer(int cap,int preferred,int from,int to,int ori,int width){
 if(from<0||from>=N||to<0||to>=N||from==to||input[from]!=2||input[to]||ori<0||ori>7||width<1||width>4)return -1;
 int z=start_mode(cap,1,preferred,width);if(z)return z;
 s.transfer=1;s.from=from;s.to=to;s.ori=ori;return 0;
}
int start_book_transfer66(int cap,int preferred,int from,int to,int mode){int z=start_high_mode(cap,1,preferred,mode);if(z)return z;if(from>=0&&from<N&&to>=0&&to<N&&input[from]==2&&!input[to]){s.transfer=1;s.from=from;s.to=to;s.ori=0;}return 0;}
int start(int cap,int side,int preferred){return start_mode(cap,side,preferred,0);}
int step(u32 budget){
 while(!s.status&&budget--&&journal_n<1800){
  Frame *f=&s.f[s.sp];
  if(!f->phase){enter(f);continue;}
  int c=f->moves[f->next++],side=f->side,cap=f->cap;
  change(c,side,1);Frame *g=&s.f[++s.sp];g->cap=cap-1;g->side=3-side;g->phase=0;g->played=c;
 }
 return s.status;
}
/* Query arbitrary board without disturbing suspended DFS. Packed lo+1,hi,move. */
u32 probe(int side){
 init();u32 bits[16];zero(bits,sizeof(bits));u64 h=0;
 for(int c=0;c<N;c++)if(input[c]&&input[c]<=2){int k=input[c]-1;bits[k*8+(c>>5)]|=1u<<(c&31);h^=zob[k][c];}
 Entry *e=lookup(h,bits,side,0);return e?((u32)e->lo|((u32)e->hi<<8)|((u32)e->move<<16)):0x00ffff00u;
}

/* Restore a previously completed same-engine certificate. Called only
 * during bounded cache import, never from an unfinished search. */
int import_certificate(int lo,int hi,int move){
 init();u32 bits[16];zero(bits,sizeof(bits));u64 h=0;int nb=0,nw=0;
 for(int c=0;c<N;c++)if(input[c]){
  if(input[c]>2)return 0;int k=input[c]-1;bits[k*8+(c>>5)]|=1u<<(c&31);h^=zob[k][c];if(k)nw++;else nb++;
 }
 int max=N-nb-nw;if(nb!=nw||!nb||max<1)return 0;
 if(lo!=-1&&(lo<1||lo>max||!(lo&1)))return 0;
 if(hi!=255&&(hi<1||hi>max||!(hi&1)||move<0||move>=N||input[move]))return 0;
 if(hi<=lo||hi==255&&lo<1)return 0;
 Entry *e=lookup(h,bits,1,0);
 if(e&&(e->hi<=lo||hi<e->lo))return 0;
 if(!e)e=lookup(h,bits,1,1);
 if(lo>=1&&lo+1>e->lo)e->lo=lo+1;
 if(hi<e->hi){e->hi=hi;e->move=move;}
 return 1;
}

/* Exact shared-parent 1/3/5-ply batch. No inherited positive or negative
 * certificates: every white reply is evaluated on its actual board. */
static u32 fiveBatch661[N];
u32 five_batch_ptr661(void){return (u32)(unsigned long)fiveBatch661;}
int five_pass661(void){
 zero(fiveBatch661,sizeof(fiveBatch661));if(start_mode(5,1,255,0))return -1;
 if(s.five[0]||s.five[1])return 0;
 int n=0;
 for(int c=0;c<N;c++)if(!s.board[c]){
  change(c,2,1);int m=NONE,b=255,lo=5;
  if(!s.five[1]&&s.empty){
   if(s.wins[0]){m=first_threat(0);b=1;lo=-1;}
   else if(s.wins[1]<2){int f=first_threat(1),q=f>=0?(s.shape[0][1][f]&&double_four(f,1)?f:-1):first_double(0);
    if(q>=0){m=q;b=3;lo=1;}else{q=exact_five661(f,NONE);if(q<N){m=q;b=5;lo=3;}}
   }
  }
  fiveBatch661[c]=(u32)(lo+1)|((u32)b<<8)|((u32)m<<16);if(b<255)n++;
  change(c,2,0);
 }
 return n;
}
/* Multi-route pass-board VCF certificates. A certificate is valid for every
 * extra white placement outside its forbidden mask. The mask includes all
 * black moves, forced defense endpoints, and every possible new white four
 * at each white turn. No heuristic inference or TT seed is used. */
static u32 cover652[N],vcf_nodes652,vcf_budget652,vcf_routes652;
u32 cover_ptr652(void){return (u32)(unsigned long)cover652;}
u32 cover_nodes652(void){return vcf_nodes652;}
u32 cover_routes652(void){return vcf_routes652;}
static void cover_emit652(u32 *mask,int m,int bound){
 vcf_routes652++;
 for(int c=0;c<N;c++)if(!input[c]&&!(mask[c>>5]&(1u<<(c&31)))){
  if(!cover652[c]||bound<(cover652[c]>>8))cover652[c]=(bound<<8)|(m+1);
 }
}
static void cover_dfs652(int cap,int depth,int first,u32 *forbid){
 if(cap<1||vcf_nodes652>=vcf_budget652||s.five[1])return;
 if(s.wins[0]){
  for(int j=0;j<8;j++)for(u32 mask=s.threatMask[0][j];mask;mask&=mask-1){
   int m=j*32+__builtin_ctz(mask);u32 f[8];for(int k=0;k<8;k++)f[k]=forbid[k];f[m>>5]|=1u<<(m&31);cover_emit652(f,first<N?first:m,depth+1);
  }return;
 }
 if(cap<3||s.wins[1]>1)return;
 int forced=first_threat(1);
 for(int j=0;j<8;j++)for(u32 mask=s.shapeMask[0][1][j];mask&&vcf_nodes652<vcf_budget652;mask&=mask-1){
  int m=j*32+__builtin_ctz(mask);if(forced>=0&&m!=forced)continue;
  vcf_nodes652++;change(m,1,1);
  if(!s.wins[1]&&s.wins[0]){
   u32 f[8];for(int k=0;k<8;k++)f[k]=forbid[k]|s.threatMask[0][k]|s.shapeMask[1][1][k];f[m>>5]|=1u<<(m&31);
   if(s.wins[0]>1)cover_emit652(f,first<N?first:m,depth+3);
   else{int w=first_threat(0);change(w,2,1);cover_dfs652(cap-2,depth+2,first<N?first:m,f);change(w,2,0);}
  }
  change(m,1,0);
 }
}
int cover_pass652(int cap,int budget){
 if(cap<1||cap>15||!(cap&1)||budget<1||budget>4096)return -1;
 zero(cover652,sizeof(cover652));vcf_nodes652=vcf_routes652=0;vcf_budget652=budget;
 if(start_mode(cap,1,255,1))return -1;
 if(s.five[0]||s.five[1])return 0;
 u32 f[8];for(int k=0;k<8;k++)f[k]=s.threatMask[1][k];
 cover_dfs652(cap,0,NONE,f);return vcf_routes652;
}
/* Exact batch of the same 1/3-ply theorems used by enter(). No donor
 * assumptions. Reuse the incremental parent board across all white replies. */
static u32 short652[N];
u32 short_ptr652(void){return (u32)(unsigned long)short652;}
int short_pass652(void){
 zero(short652,sizeof(short652));if(start_mode(3,1,255,0))return -1;
 if(s.five[0]||s.five[1])return 0;
 int n=0;
 for(int c=0;c<N;c++)if(!s.board[c]){
  change(c,2,1);int m=NONE,b=255,lo=3;
  if(!s.five[1]&&s.empty){
   if(s.wins[0]){m=first_threat(0);b=1;lo=-1;}
   else if(s.wins[1]<2){int f=first_threat(1),q=-1;if(f>=0){if(s.shape[0][1][f]&&double_four(f,1))q=f;}else q=first_double(0);if(q>=0){m=q;b=3;lo=1;}}
  }
  short652[c]=(lo+1)|(b<<8)|(m<<16);change(c,2,0);n++;
 }return n;
}
/* Verify a shared preparatory black move for every white sibling at cap 5.
 * M and c commute only after rejecting white's immediate terminal move.
 * The remaining white AND node is decided by the existing exact 4-ply
 * theorem (or a forced defense and exact black 3-ply theorem). */
static u32 prep652[N];
u32 prep_ptr652(void){return (u32)(unsigned long)prep652;}
static int after_black5_652(void){
 if(s.five[1])return 0;if(s.five[0])return 1;if(s.wins[1]||!s.empty)return 0;
 if(s.wins[0]>1)return 3;
 if(!s.wins[0])return white_four()?5:0;
 int w=first_threat(0),result=0;change(w,2,1);
 if(!s.five[1]&&s.empty){if(s.wins[0])result=3;else if(s.wins[1]<2){int f=first_threat(1),m=-1;if(f>=0){if(s.shape[0][1][f]&&double_four(f,1))m=f;}else m=first_double(0);if(m>=0)result=5;}}
 change(w,2,0);return result;
}
int prep_pass652(int m){
 zero(prep652,sizeof(prep652));if(m<0||m>=N||input[m]||start_mode(5,1,255,1))return -1;
 if(s.five[0]||s.five[1])return 0;
 u32 bad[8];for(int j=0;j<8;j++)bad[j]=s.threatMask[1][j];
 change(m,1,1);int n=0;
 for(int c=0;c<N;c++)if(!s.board[c]&&!(bad[c>>5]&(1u<<(c&31)))){change(c,2,1);int d=after_black5_652();if(d){prep652[c]=(d<<8)|(m+1);n++;}change(c,2,0);}
 change(m,1,0);return n;
}
