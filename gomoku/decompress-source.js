V25 auxiliary decompression WASM (not game engine).
Build: clang --target=wasm32 -O3 -nostdlib -fno-builtin -Wl,--no-entry -Wl,--export=decode -Wl,--export=__heap_base -Wl,--export-memory -Wl,--strip-all lzdecode.c -o lzdecode.wasm
SHA256: 56158d891f6fc43b7476e43db0257b0ae55a7749622e0be85044a8216fdd27f6
Actual complete C source:

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
static const u8 *src;
static u8 *out;
static u32 ip,sz,range,code,err;
static u16 match[48],rep[12],g0[12],g1[12],g2[12],r0long[48],slot[256],dist[114],alignp[16],lit[6144];
typedef struct {u16 ch[2],lo[32],mid[32],hi[256];} Len;
static Len lm,rm;
static void init(u16 *p,u32 n){for(u32 i=0;i<n;i++)p[i]=1024;}
static inline void norm(void){if(range<0x1000000u){if(ip>=sz){err=1;return;}range<<=8;code=(code<<8)|src[ip++];}}
static inline u32 bit(u16*p,int i){u32 v=p[i],b=(range>>11)*v;if(code<b){range=b;p[i]=v+((2048-v)>>5);norm();return 0;}range-=b;code-=b;p[i]=v-(v>>5);norm();return 1;}
static u32 tree(u16*p,int o,int k){u32 x=1;for(int j=0;j<k;j++)x=x*2+bit(p,o+x);return x-(1u<<k);}
static u32 rev(u16*p,int o,int k){u32 x=1,v=0;for(int j=0;j<k;j++){u32 b=bit(p,o+x);x=x*2+b;v|=b<<j;}return v;}
static u32 direct(int k){u32 v=0;for(int j=0;j<k;j++){range>>=1;u32 b=code>=range;if(b)code-=range;v=v*2+b;norm();}return v;}
static void ilen(Len*p){init(p->ch,2);init(p->lo,32);init(p->mid,32);init(p->hi,256);}
static u32 length(Len*p,int s){return !bit(p->ch,0)?tree(p->lo,s*8,3):!bit(p->ch,1)?8+tree(p->mid,s*8,3):16+tree(p->hi,0,8);}
__attribute__((visibility("default"))) int decode(const u8*s,u32 size,u8*d,u32 n){
 if(size<9||s[4]!=0)return 1;
 src=s;out=d;sz=size;ip=5;range=0xffffffffu;code=0;err=0;
 for(int j=0;j<4;j++)code=(code<<8)|src[ip++];
 init(match,48);init(rep,12);init(g0,12);init(g1,12);init(g2,12);init(r0long,48);init(slot,256);init(dist,114);init(alignp,16);init(lit,6144);ilen(&lm);ilen(&rm);
 u32 pos=0,state=0,r0=0,r1=0,r2=0,r3=0;
 while(pos<n&&!err){
  u32 ps=pos&3,ix=state*4+ps;
  if(!bit(match,ix)){
   int o=(pos?out[pos-1]>>5:0)*0x300;u32 x=1;
   if(state>=7){if(r0>=pos)return 2;u32 m=out[pos-r0-1];do{u32 b=(m>>7)&1;m=(m<<1)&255;u32 q=bit(lit,o+((1+b)<<8)+x);x=x*2+q;if(b!=q)break;}while(x<256);}
   while(x<256)x=x*2+bit(lit,o+x);
   out[pos++]=x-256;state=state<4?0:state<10?state-3:state-6;continue;
  }
  u32 l=0;
  if(bit(rep,state)){
   if(!bit(g0,state)){if(!bit(r0long,ix)){state=state<7?9:11;l=1;}}
   else{u32 d;if(!bit(g1,state))d=r1;else{if(!bit(g2,state))d=r2;else{d=r3;r3=r2;}r2=r1;}r1=r0;r0=d;}
   if(l!=1){l=length(&rm,ps)+2;state=state<7?8:11;}
  }else{
   r3=r2;r2=r1;r1=r0;l=length(&lm,ps)+2;state=state<7?7:10;
   u32 t=l-2;if(t>3)t=3;u32 s=tree(slot,t*64,6);
   if(s<4)r0=s;else{int k=(s>>1)-1;r0=(2|(s&1))<<k;
    if(s<14)r0+=rev(dist,(int)r0-(int)s-1,k);else r0+=direct(k-4)*16+rev(alignp,0,4);
   }
  }
  if(r0>=pos||l>n-pos)return 3;u32 from=pos-r0-1;while(l--)out[pos++]=out[from++];
 }
 return err||pos!=n?4:0;
}
