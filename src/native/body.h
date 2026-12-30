// The player's body: 21 point masses, 23 rigid bones, muscle forces from a controller, ground reaction inside the friction cone.
// Interface: player.py, which keeps the state in one array of doubles (struct Body).
#pragma once
#include <math.h>
#include <string.h>
namespace body {
typedef double d3 __attribute__((ext_vector_type(3)));
enum { PEL, HPL, HPR, NCK, SHL, SHR, HED, ELL, ELR, WRL, WRR, KNL, KNR, ANL, ANR, TOL, TOR, GRP, TIP, SID, HDL, NP };
enum { READY, PREP, SWING, FOLLOW, WIN, IDLE, SERVE_WAIT };
constexpr double HIPGO = .185;            // s before the hit at which the hips are let go
constexpr int NB = 23; constexpr double G = 9.81, HEAD_C = .45, PI = 3.14159265358979323846;
struct V { double a[3]; operator d3() const { return d3{a[0], a[1], a[2]}; } void operator=(d3 b) { a[0] = b.x; a[1] = b.y; a[2] = b.z; } };
struct Body {
  double fz, net_yaw, k, two, vmax, leg, thigh, shank, uarm, farm, hand, hs, hh, ankh, foot, mt, m[NP], floor[NP], L[NB];           // constants of the player
  V x[NP], v[NP], lean, goal, pin[2]; double has_pin[2], stance[2], swT[2], psi, psid, chi, chid, phase, moving, goal_t, face, crouch, jump, t_mode, air, mode;
  V look; double has_look; V req[3]; double has_req; V dob[3], got[3], goth;
  double sw, sT, side, serve; V c, a, l, n, u; double toss, tT; V tc, tu; double has_treq; V tdob, treq; double mu[2];      // friction under each shoe
  V wind; double rho, turn, tire;                                          // air around the body
  double habit, has_reach; V reach;                                        // what the hands do between the points; a place the free hand goes to
  double hipgo, viaT, viaA, viaF, viaY, viaL; V pivot;                     // the forward swing chosen in rehearsal (see Trial): when the hips go, the turning point of the racket
  V brace[5];                                                              // what the trunk muscles add against the pull of the limbs (see step): hips, spine, shoulders, head, tuck of the pelvis
  V push;                                                                  // the horizontal push of the legs: a muscle needs time to build up force
};
static constexpr int GIRD[4][2] = {{HPL, HPR}, {PEL, NCK}, {SHL, SHR}, {NCK, HED}};
static constexpr int BONE[NB][2] = {{PEL, HPL}, {PEL, HPR}, {HPL, HPR}, {NCK, SHL}, {NCK, SHR}, {SHL, SHR}, {PEL, NCK}, {HPL, KNL}, {HPR, KNR}, {KNL, ANL}, {KNR, ANR}, {ANL, TOL}, {ANR, TOR}, {NCK, HED}, {SHL, ELL}, {SHR, ELR}, {ELL, WRL}, {ELR, WRR}, {WRR, GRP}, {WRL, HDL}, {GRP, TIP}, {GRP, SID}, {TIP, SID}};
static inline double dot(d3 a, d3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline double len(d3 a) { return sqrt(dot(a, a)); }
static inline d3 nrm(d3 a) { return a / (len(a) + 1e-12); }
static inline d3 cross(d3 a, d3 b) { return d3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline d3 yawdir(double p) { return d3{sin(p), 0, cos(p)}; }
static inline d3 rightof(d3 f, double h) { return d3{-f.z * h, 0, f.x * h}; }                // the side of the racket: h = 1 right-handed, -1 left-handed
static inline double wrap(double a) { a = fmod(a + PI, 2 * PI); return (a < 0 ? a + 2 * PI : a) - PI; }
static inline double sqr(double x) { return x * x; }
static inline double cl(double x, double a, double b) { return x < a ? a : x > b ? b : x; }
static inline d3 cl(d3 x, double q) { return d3{cl(x.x, -q, q), cl(x.y, -q, q), cl(x.z, -q, q)}; }
static inline d3 ik(d3 a, d3 c, double l1, double l2, d3 pole) { d3 d = c - a; double L = len(d) + 1e-9; d3 e = d / L; L = cl(L, (l1 + l2) * .29, (l1 + l2) * .995); double x = (l1 * l1 - l2 * l2 + L * L) / (2 * L), h = sqrt(fmax(l1 * l1 - x * x, 0.)); return a + e * x + nrm(pole - e * dot(pole, e)) * h; }
static inline d3 bound(d3 a,double max) {
  double q=dot(a,a); return q>max*max?a*(max/sqrt(q)):a;
}
static inline d3 fb(d3 x, d3 v, d3 xT, d3 vT, double T) { return (6. * (xT - x) - 2. * (vT + 2. * v) * T) / (T * T); }
static inline double fb(double x, double v, double xT, double vT, double T) { return (6 * (xT - x) - 2 * (vT + 2 * v) * T) / (T * T); }

// Eliminate the leaves first. After each Schur complement only the adjacent rows
// can have fill. Keep the same two Newton steps and diagonal regularization.
static constexpr int ord[NB]={22,20,21,18,19,16,17,14,15,11,12,9,10,7,8,13,5,3,4,2,0,1,6};
static constexpr int endp(int i, int t) { return BONE[ord[i]][t]; }
struct Pattern {
  unsigned int adj[NB]={};
  constexpr Pattern() {
    for(int i=0;i<NB;i++) for(int j=i+1;j<NB;j++)
      for(int u=0;u<2;u++) for(int v=0;v<2;v++) if(endp(i,u)==endp(j,v)) adj[i]|=1u<<j;
    for(int i=0;i<NB;i++) for(int j=i+1;j<NB;j++) if(adj[i]>>j&1) adj[j]|=adj[i]&(~0u<<(j+1));
  }
};
static constexpr Pattern pat{};
template<unsigned mask, class F> static inline __attribute__((always_inline)) void each(F f) {
  if constexpr(mask) { f.template operator()<__builtin_ctz(mask)>(); each<mask&(mask-1)>(f); }
}
static inline void bones(Body &s, d3 *p, const double *w) {
  d3 n[NB]; double K[NB][NB], b[NB];
  constexpr unsigned all=(1u<<NB)-1;
  each<all>([&]<int i>() {
    constexpr int a=endp(i,0), c=endp(i,1);
    d3 d=p[a]-p[c]; double l=len(d); n[i]=d/l; b[i]=l-s.L[ord[i]];
    K[i][i]=w[a]+w[c]+1e-7;
    each<pat.adj[i]>([&]<int j>() {
      constexpr int e=endp(j,0), g=endp(j,1);
      K[i][j]=(a==e?w[a]:c==g?w[c]:a==g?-w[a]:c==e?-w[c]:0.);
    });
  });
  each<all>([&]<int i>() {
    each<pat.adj[i]>([&]<int j>() { K[i][j]*=dot(n[i],n[j]); });
  });
  each<all>([&]<int i>() {
    double inv=1./fmax(K[i][i],1e-14);
    b[i]*=inv;
    each<pat.adj[i]>([&]<int j>() {
      b[j]-=K[i][j]*b[i];
      double f=K[i][j]*inv;
      each<pat.adj[i]&(~0u<<j)>([&]<int k>() { K[j][k]-=f*K[i][k]; });
      K[i][j]=f;
    });
  });
  each<all>([&]<int t>() {
    constexpr int i=NB-1-t, a=endp(i,0), c=endp(i,1);
    each<pat.adj[i]>([&]<int j>() { b[i]-=K[i][j]*b[j]; });
    p[a]-=n[i]*(w[a]*b[i]); p[c]+=n[i]*(w[c]*b[i]);
  });
}


static inline d3 flat(d3 f,d3 n) { return nrm(f-n*dot(f,n)); }
static inline d3 transport(d3 z,d3 from,d3 to) { return z-(from+to)*(dot(z,to)/fmax(1+dot(from,to),1e-9)); }
// Split impulses: solve the gap in position space. Only the closing part of the
// correction is a velocity impulse. Never turn pre-existing overlap into a kick.
struct Stops {
  d3 *p,*x,*bias; const double *w; double error;
  inline d3 dx(int id) const { return x[id]-p[id]+bias[id]; }
  inline void apply(int id,d3 g,double u,double drift) {
    g*=w[id]; p[id]+=g*u; bias[id]+=g*drift;
  }
  // A plane stop transmits a couple. Resolve its opposite on two independent
  // trunk axes, including their inertia in the same scalar impulse.
  template<bool central=false> inline void push(int i,int j,int k,d3 a,d3 b,d3 c,double gap) {
    if(gap<=0) return;
    double K=dot(a,a)*w[i]+dot(b,b)*w[j]+dot(c,c)*w[k]+1e-15;
    double closing=dot(a,dx(i))+dot(b,dx(j))+dot(c,dx(k));
    int l=(j==KNL || j==KNR || j==ANL || j==ANR)?SHL:HPL, r=l+1;
    d3 g{},h{};
    if constexpr(!central) {
      d3 M=cross(p[i]-p[j],a)+cross(p[k]-p[j],c);
      d3 y=p[NCK]-p[PEL], z=p[l]-p[r], n=cross(y,z);
      h=n*(-dot(M,y)/fmax(dot(n,n),1e-9));
      g=cross(y,M+cross(z,h))/dot(y,y);
      K+=dot(g,g)*(w[NCK]+w[PEL])+dot(h,h)*(w[l]+w[r]);
      closing+=dot(g,dx(NCK)-dx(PEL))+dot(h,dx(l)-dx(r));
    }
    // A nearly folded hinge can have a vanishing cosine derivative. Stay
    // within its linear neighbourhood and re-evaluate on the next pass.
    double inv=1./K;
    if(gap*gap*inv>.000225) gap=.015*sqrt(K);
    double u=gap*inv, drift=u-cl(closing,0.,gap)*inv;
    if constexpr(!central) {
      apply(NCK,g,u,drift); apply(PEL,-g,u,drift);
      apply(l,h,u,drift); apply(r,-h,u,drift);
    }
    apply(i,a,u,drift); apply(j,b,u,drift); apply(k,c,u,drift);
    error=fmax(error,gap*gap*inv);
  }
  // Bound the cosine between consecutive bones.
  inline void angle(int i,int j,int k,d3 a,d3 b,double lo,double hi) {
    double t=dot(a,b), gap=cl(t,lo,hi)-t;
    if(gap==0) return;
    double sign=gap>0?1.:-1.;
    d3 g=(a*t-b)*(sign/len(p[j]-p[i])), h=(a-b*t)*(sign/len(p[k]-p[j]));
    push<true>(i,j,k,g,-g-h,h,fabs(gap));
  }
  // Positive component of the normalized bend towards a permitted half-plane.
  inline void bend(int i,int j,int k,d3 a,d3 b,d3 n,double gap) {
    if(gap<=0) return;
    d3 g=(n-a*dot(a,n))/len(p[j]-p[i]), h=(n-b*dot(b,n))/len(p[k]-p[j]);
    push(i,j,k,g,-g-h,h,gap);
  }
  inline void armContact(int i,int j,d3 trunk,double L,double radius,double height) {
    // Closest points of the whole link and a rounded trunk, including end caps.
    d3 d=p[j]-p[i], r=p[i]-p[NCK]+trunk*L;
    double a=dot(r,trunk), b=dot(d,trunk), c=dot(d,d), e=dot(d,r);
    double t=cl((a*b-e)/fmax(c-b*b,1e-10),0.,1.);
    double y=cl(a+t*b,0.,L);
    t=cl((y*b-e)/c,0.,1.);
    d3 v=r+d*t-trunk*y; double l2=dot(v,v);
    if(l2>=radius*radius) return;
    double l=sqrt(l2); d3 n=v/(l+1e-12);
    // Barycentric reactions on both links.
    double h=(L-y)/height, g=1-t, q=1-h;
    d3 torque=cross(p[NCK]-trunk*(L-y)-(p[PEL]*h+p[NCK]*q),n);
    d3 z=p[SHL]-p[SHR], axis=p[NCK]-p[PEL], m=cross(axis,z);
    d3 lateral=m*(-dot(torque,axis)/fmax(dot(m,m),1e-9));
    d3 axial=cross(axis,torque+cross(z,lateral))/dot(axis,axis);
    d3 gp=-h*n-axial, gn=-q*n+axial;
    double inv=1./(g*g*w[i]+t*t*w[j]+dot(gp,gp)*w[PEL]+dot(gn,gn)*w[NCK]+dot(lateral,lateral)*(w[SHL]+w[SHR]));
    auto dx=[&](int id){return x[id]-p[id]+bias[id];};
    double closing=dot(n,g*dx(i)+t*dx(j))+dot(gp,dx(PEL))+dot(gn,dx(NCK))+dot(lateral,dx(SHL)-dx(SHR)), gap=radius-l;
    double u=gap*inv, drift=u-cl(closing,0.,gap)*inv;
    auto apply=[&](int id,double a){d3 b=n*(a*w[id]);p[id]+=b*u;bias[id]+=b*drift;};
    apply(i,g); apply(j,t); this->apply(PEL,gp,u,drift); this->apply(NCK,gn,u,drift);
    this->apply(SHL,lateral,u,drift); this->apply(SHR,-lateral,u,drift);
    error=fmax(error,gap*gap*inv);
  }
  // Viscous resistance to axial motion of the hinge, in the two bone frames.
  // The derivative of the plane normal grows as 1/sin(flexion).
  inline void roll(int i,int j,int k,d3 a,d3 b,double maxRoll) {
    d3 n=cross(a,b), old=cross(x[j]-x[i],x[k]-x[j]);
    double sn=len(n); n/=sn+1e-12; old=nrm(old);
    d3 delta=cross(n,old);
    double u=dot(delta,a), v=dot(delta,b);
    if(fmax(fabs(u),fabs(v))<=maxRoll) return;
    double t=dot(a,b), e=fabs(u)>fabs(v)?u:v;
    d3 g=n*((fabs(u)>fabs(v)?t:1.)/len(p[j]-p[i])), h=n*((fabs(u)>fabs(v)?1.:t)/len(p[k]-p[j]));
    if(e<0) g=-g,h=-h;
    push(i,j,k,g,-g-h,h,(fabs(e)-maxRoll)*sn);
  }
  // Two solid things cannot be in the same place. Every solid point is a fixed mixture of point masses: q = sum c[i] p[id[i]]. The push acts along the
  // line between the two nearest points, equal and opposite, so it neither moves nor turns the pair as a whole.
  struct Mix { int n; int id[4]; double c[4]; };
  struct Rod { Mix a, b; double ra, rb; };                                 // from a to b, tapering
  struct Near { Rod u, v; bool ball; };                                    // ball: u is a point, u.a only
  Near near_[160]; int nn=0;
  inline d3 at(const Mix &m) const { d3 q{}; for(int i=0;i<m.n;i++) q+=p[m.id[i]]*m.c[i]; return q; }
  static inline Mix one(int i) { return {1,{i},{1.}}; }
  static inline void closest(d3 a,d3 u,d3 b,d3 v,double &h,double &t) {    // points a+u h and b+v t of two segments
    d3 r=a-b; double A=dot(u,u), E=dot(v,v), F=dot(v,r), C=dot(u,r), B=dot(u,v), D=A*E-B*B;
    h=A<1e-12?0.:D>1e-12?cl((B*F-C*E)/D,0.,1.):.5;
    t=E<1e-12?0.:(B*h+F)/E;
    if(t<0) t=0,h=A<1e-12?0.:cl(-C/A,0.,1.); else if(t>1) t=1,h=A<1e-12?0.:cl((B-C)/A,0.,1.);
  }
  inline double apart(const Near &q,double &h,double &t,d3 &n) const {
    d3 a=at(q.u.a), b=at(q.v.a), u=q.ball?d3{}:at(q.u.b)-a, v=at(q.v.b)-b; closest(a,u,b,v,h,t);
    d3 d=a+u*h-b-v*t; double l=len(d); n=d/(l+1e-12); return l-(q.u.ra+(q.u.rb-q.u.ra)*h)-(q.v.ra+(q.v.rb-q.v.ra)*t);
  }
  inline void solid(const Near &q) {
    double h,t; d3 n; double gap=-apart(q,h,t,n); if(gap<=0) return;
    double c[NP]={}; int id[16], m=0; auto add=[&](const Mix &k,double f) { for(int i=0;i<k.n;i++) { int j=0; while(j<m && id[j]!=k.id[i]) j++; if(j==m) id[m++]=k.id[i]; c[k.id[i]]+=f*k.c[i]; } };
    add(q.u.a,1-h); if(!q.ball) add(q.u.b,h); add(q.v.a,t-1); add(q.v.b,-t);
    double K=1e-15, closing=0; for(int i=0;i<m;i++) K+=c[id[i]]*c[id[i]]*w[id[i]], closing+=c[id[i]]*dot(n,dx(id[i]));
    double inv=1./K; gap=fmin(gap,.012); double u=gap*inv, drift=u-cl(closing,0.,gap)*inv;
    for(int i=0;i<m;i++) apply(id[i],n*c[id[i]],u,drift);
    error=fmax(error,gap*gap*inv);
  }
  void gather(const Body &s) {                                             // what could touch during this step
    const double k=s.k, S=1/.615, hc=HEAD_C*S; nn=0;
    auto add=[&](const Rod &u,const Rod &v,bool ball,double reach) { Near q{u,v,ball}; double h,t; d3 n; if(nn<160 && apart(q,h,t,n)<reach) near_[nn++]=q; };
    const Rod body[]={
      {{2,{PEL,NCK},{1.02,-.02}},{2,{PEL,NCK},{.18,.82}},.112*k,.114*k},                                             // middle of the trunk and its two sides
      {{2,{PEL,HPL},{.35,.65}},{3,{SHL,NCK,PEL},{.42,.33,.25}},.124*k,.114*k},
      {{2,{PEL,HPR},{.35,.65}},{3,{SHR,NCK,PEL},{.42,.33,.25}},.124*k,.114*k},
      {one(HED),{2,{HED,NCK},{.6,.4}},.092*k,.060*k},
      {one(SHL),one(ELL),.052*k,.038*k}, {one(SHR),one(ELR),.052*k,.038*k},
      {one(HPL),one(KNL),.106*k,.068*k}, {one(HPR),one(KNR),.106*k,.068*k},
      {one(KNL),one(ANL),.066*k,.036*k}, {one(KNR),one(ANR),.066*k,.036*k},
      {one(NCK),{2,{SHL,NCK},{.72,.28}},.060*k,.066*k}, {one(NCK),{2,{SHR,NCK},{.72,.28}},.060*k,.066*k}};                  // top of the shoulders
    d3 c=p[GRP]+(p[TIP]-p[GRP])*hc;
    if(len(c-(p[PEL]+p[NCK])*.5)<1.5*k) {
      // the strings are a closed surface: five bars along the head, closer together than anything that could slip between them
      static const double Q[5][3]={{0,.10,.613},{.062,.309,.591},{-.062,.309,.591},{.112,.375,.525},{-.112,.375,.525}};
      for(auto &z:Q) {
        double be=z[0]/.125; auto on=[&](double al) { al*=S; return Mix{3,{GRP,TIP,SID},{1-al-be*(1-hc),al-be*hc,be}}; };
        const Rod bar{on(z[1]),on(z[2]),.014,.014};
        for(const Rod &b:body) add(bar,b,false,.07);
      }
    }
    for(int i=0;i<2;i++) add({one(WRL+i),one(i?GRP:HDL),.028*k,.030*k},body[3],false,.05), add({one(ELL+i),one(WRL+i),.040*k,.028*k},body[3],false,.05);
    for(int i=0;i<2;i++) for(int j=6;j<8;j++) add({one(WRL+i),one(i?GRP:HDL),.030*k,.030*k},body[j],false,.05), add({one(ELL+i),one(WRL+i),.042*k,.030*k},body[j],false,.05);
    add({one(ELL),one(WRL),.038*k,.028*k},{one(ELR),one(WRR),.038*k,.028*k},false,.04);
    const Rod foot[2]={{one(ANL),one(TOL),.044*k,.042*k},{one(ANR),one(TOR),.044*k,.042*k}};
    add(body[8],body[9],false,.04); add(foot[0],foot[1],false,.04); add(foot[0],body[9],false,.04); add(foot[1],body[8],false,.04);
    add({one(KNL),{2,{KNL,HPL},{.65,.35}},.056*k,.062*k},{one(KNR),{2,{KNR,HPR},{.65,.35}},.056*k,.062*k},false,.04);
  }
  void limits(Body &s,double dt) {
    if(dt>0) gather(s);
    for(int i=0;i<nn;i++) solid(near_[i]);
    double H=s.turn, L=len(p[NCK]-p[PEL]);
    d3 spine=(p[NCK]-p[PEL])/L, left=nrm(p[HPL]-p[HPR]), sl=nrm(p[SHL]-p[SHR]);
    d3 pf=nrm(cross(left,spine))*H, up=cross(pf,left)*H;
    d3 cf=nrm(cross(sl,spine))*H, cu=cross(cf,sl)*H;
    if(dot(pf,cf)<.54) {
      double sign=dot(sl,pf)>0?-1.:1.;
      // Relative rotation about the spine.
      d3 g=cf*sign, h=-pf*sign;
      double a=dot(p[SHL]-p[SHR],cross(spine,cf)*H), b=dot(p[HPL]-p[HPR],cross(spine,pf)*H);
      d3 M=cross(p[SHL]-p[SHR],g/a)+cross(p[HPL]-p[HPR],h/b), y=cross(spine,M)/L;
      double gap=(.54-dot(pf,cf))/fmax(.4,len(cross(pf,cf)));
      double inv=1./((w[SHL]+w[SHR])/(a*a)+(w[HPL]+w[HPR])/(b*b)+dot(y,y)*(w[PEL]+w[NCK]));
      auto dx=[&](int id){return x[id]-p[id]+bias[id];};
      double dc=dot(g,dx(SHL)-dx(SHR))/a+dot(h,dx(HPL)-dx(HPR))/b+dot(y,dx(NCK)-dx(PEL));
      auto apply=[&](int id,d3 n){ p[id]+=n*(w[id]*gap*inv); bias[id]+=n*(w[id]*(gap-cl(dc,0.,gap))*inv); };
      apply(SHL,g/a); apply(SHR,-g/a); apply(HPL,h/b); apply(HPR,-h/b); apply(NCK,y); apply(PEL,-y); error=fmax(error,gap*gap*inv);
    }
    for(int i=0;i<2;i++) {
      int hip=HPL+i, knee=KNL+i, an=ANL+i, toe=TOL+i;
      double sg=i?-1.:1.;
      d3 a=nrm(p[knee]-p[hip]), b=nrm(p[an]-p[knee]), f=nrm(p[toe]-p[an]);
      d3 axis=nrm(p[an]-p[hip]), z=flat(pf,axis), side=cross(axis,z), d=a-b;
      if(dt>0) roll(hip,knee,an,a,b,15.*dt);
      double sag=dot(d,z), lat=dot(d,side);
      bend(hip,knee,an,a,b,-z,(s.stance[i]>0?.147:.105)-sag);
      d3 n=z*.755-side*copysign(.656,lat);
      bend(hip,knee,an,a,b,-n,-dot(n,d));
      angle(hip,knee,an,a,b,-.88,1.);
      double abd=sg*dot(a,left);
      if(abd<-.55 || abd>.85) {
        d3 g=flat(left,a)*copysign(1.,cl(abd,-.55,.85)-abd)*sg;
        push(hip,knee,an,-g,g,d3{},fabs(cl(abd,-.55,.85)-abd)*s.thigh/fmax(.4,len(cross(a,left))));
      }
      double hf=.83*dot(a,pf)-.56*dot(a,up);
      if(hf<0 && dot(a,up)<0) { d3 g=flat(pf*.83-up*.56,a); push(hip,knee,an,-g,g,d3{},-hf*s.thigh); }
      double hh=.626*dot(a,pf)-.78*dot(a,up);
      if(hh<0 && dot(a,up)>0) { d3 g=flat(pf*.626-up*.78,a); push(hip,knee,an,-g,g,d3{},-hh*s.thigh); }
      angle(knee,an,toe,b,f,-.210,.95);
      d3 cap=flat(a,b), shoe=flat(f,b);
      if(dot(cap,shoe)<.88) {
        // Axial mismatch. Rotate the shoe and the knee about the tibia.
        d3 t=cross(b,cap); double sign=dot(t,shoe)>0?1.:-1.;
        double da=1./fmax(.045,len(cross(p[knee]-p[hip],b))), db=1./fmax(.04,len(cross(p[toe]-p[an],b)));
        d3 g=-t*(sign*da), h=-cross(b,shoe)*(sign*db);
        d3 mid=(g*dot(p[knee]-p[hip],b)-h*dot(p[toe]-p[an],b))/len(p[an]-p[knee]);
        double gap=(.88-dot(cap,shoe))/fmax(.4,fabs(dot(t,shoe)));
        d3 k=-g-mid, l=mid-h;
        double inv=1./(dot(g,g)*w[hip]+dot(k,k)*w[knee]+dot(l,l)*w[an]+dot(h,h)*w[toe]);
        double dc=dot(g,dx(hip))+dot(k,dx(knee))+dot(l,dx(an))+dot(h,dx(toe));
        double u=gap*inv, drift=u-cl(dc,0.,gap)*inv;
        apply(hip,g,u,drift); apply(knee,k,u,drift); apply(an,l,u,drift); apply(toe,h,u,drift);
        error=fmax(error,gap*u);
      }
      int sh=SHL+i, el=ELL+i, wr=WRL+i, hd=i?GRP:HDL;
      a=nrm(p[el]-p[sh]); b=nrm(p[wr]-p[el]); d=b-a;
      d3 ref=nrm(sl*sg-cu), zero=transport(cf,ref,a), er=cross(a,zero)*(-sg*H);
      if(dt>0) roll(sh,el,wr,a,b,(s.mode==SWING?29.:15.)*dt);
      if(dot(ref,a)<-.86) {
        d3 g=flat(ref,a);
        push(sh,el,wr,-g,g,d3{},s.uarm*(-.86-dot(ref,a))/.5);
      }
      // Inside the union of two half-planes (-84..110 deg). Keep a little
      // flexion even at full reach so the olecranon has a definite direction.
      d3 n1=zero*.995+er*.105, n2=zero*.94+er*.342;
      double e1=dot(n1,b), e2=dot(n2,b);
      if(e1<0 && e2<0) {
        // Differentiate transport too: cross-body reaches turn the zero
        // direction almost as quickly as they turn the upper arm.
        d3 normal=e1>e2?n1:n2;
        d3 rest=cf*(e1>e2?.995:.94)+cross(ref,cf)*(-sg*H*(e1>e2?.105:.342));
        double inv=1./fmax(.05,1.+dot(ref,a)), beta=dot(rest,a)*inv;
        d3 da=-b*beta-(rest-ref*beta)*(dot(b,ref+a)*inv);
        d3 g=(a*dot(a,da)-da)/len(p[el]-p[sh]), h=(normal-b*dot(b,normal))/len(p[wr]-p[el]);
        push(sh,el,wr,g,-g-h,h,-fmax(e1,e2));
      }
      if(dot(a,b)>.993) {
        d3 dir=flat(d+zero*.065,a);
        if(dot(dir,zero)<0) dir=zero;
        bend(sh,el,wr,a,b,dir,.125-dot(dir,d));
      }
      angle(sh,el,wr,a,b,-.87,1.);
      d3 c=nrm(p[hd]-p[wr]);
      angle(el,wr,hd,b,c,.265,1.);
      d3 thumb=flat(-a,b);
      if(i) {
        d3 ra=nrm(p[TIP]-p[GRP]), l=flat(p[SID]-p[GRP],ra), xx=cross(thumb,b)*H;
        double tw=.67*dot(l,xx);
        thumb=nrm(thumb+xx*tw);
      }
      double dev=dot(c,thumb);
      if(dev<-.64 || dev>.36) {
        d3 g=flat(thumb,c)*copysign(1.,cl(dev,-.64,.36)-dev);
        push(el,wr,hd,d3{},-g,g,fabs(cl(dev,-.64,.36)-dev)*s.hand/fmax(.45,len(cross(c,thumb))));
      }
      // The upper capsules tilt with the shoulder girdle. Cover the hips separately.
      for(int j=0;j<2;j++) {
        int l=j?wr:el, r=j?hd:wr;
        armContact(l,r,spine,L+.12*s.k,.238*s.k,L);
        armContact(l,r,cu,.285*s.k,(j?.23:.234)*s.k,L);
      }
    }
  }
};



static inline d3 yaw(d3 v, double c, double n) { return d3{c * v.x + n * v.z, v.y, c * v.z - n * v.x}; }
// The racket head comes round the trunk. Where it has to be viaT before the hit: turned back by viaA about the player, lower by viaY, the shaft trailing
// the hand by viaL, with the share viaF of its final speed.
static inline void via(const Body &s, d3 *P, d3 *W) {
  d3 a = s.a, l = s.l, u = s.u, r = (d3)s.c - (d3)s.pivot; r.y = 0; const double sg = r.z * u.x - r.x * u.z > 0 ? -1. : 1.;
  double c = cos(s.viaA), n = sg * sin(s.viaA), c2 = cos(s.viaA + s.viaL), n2 = sg * sin(s.viaA + s.viaL);
  d3 q = (d3)s.pivot + yaw(r, c, n), w = yaw(u, c, n) * s.viaF; q.y = s.c.a[1] - s.viaY; a = yaw(a, c2, n2); l = yaw(l, c2, n2);
  P[0] = q - a * HEAD_C; P[1] = P[0] + a * .615; P[2] = q + l * .125; W[0] = w * .45; W[1] = W[0] + (w - W[0]) * (.615 / HEAD_C); W[2] = w;
}
static void step(Body &s, double dt) {
  const d3 UP = {0, 1, 0}, O = {0, 0, 0}; const double k = s.k, H = s.turn, fresh = 1 - s.tire; d3 x[NP], v[NP], F[NP], A[NP]; for (int i = 0; i < NP; i++) x[i] = s.x[i], v[i] = s.v[i], F[i] = A[i] = O; const double *m = s.m; auto X = [](d3 a, d3 b) { return dot(a, b); };
  s.t_mode += dt; d3 pv = (v[PEL] * 2. + v[HPL] + v[HPR]) / 4., com = (x[HPL] + x[HPR]) * .5; const bool sw = s.sw > 0;
  if (!sw && (s.mode == PREP || s.mode == SWING || s.mode == FOLLOW)) { s.mode = READY; s.t_mode = 0; s.has_req = 0; for (auto &q : s.dob) q = O; }
  const int mode = (int)s.mode; const bool serve = sw && s.serve > 0; const double q = s.side; const bool two = s.two > 0;
  // where to go: velocity command limited by what friction can stop
  d3 d = (d3)s.goal - com; d.y = 0; double dist = len(d); d3 vh = {pv.x, 0, pv.z}; double spd = len(vh);
  d3 vdes = d / (dist + 1e-6) * fmin(fmin(s.goal_t >= 0 ? s.vmax : 1.9, sqrt(2 * 4. * fmax(dist - .02, 0))), dist * 3.5);
  // yaw and twist references
  double face = s.face, tw = 0;
  if ((mode == PREP || mode == SWING || mode == FOLLOW) && sw) {
    auto pick = [&](double a, double b, double c) { return mode == PREP ? a : mode == SWING ? b : c; }; double hip;
    // The turn is stored and let go late, the hips before the shoulders: professionals reach the fastest turn of the hips 75 ms and of the shoulders
    // 57 ms before the ball is struck, after hips turned back by 83 and shoulders by 106 degrees (Landlinger et al. 2010).
    const double hg = s.hipgo > 0 ? s.hipgo : HIPGO; const bool go = s.sT < hg, go2 = s.sT < hg - .048;
    if (serve) hip = pick(-1.30, -.35, .15), tw = pick(-.45, .45, .5);
    else if (q > 0) hip = pick(-1.45, go ? .08 : -1.45, .25), tw = pick(-.46, go2 ? .42 : -.46, .50);
    else hip = pick(1.25, go ? .55 : 1.25, .3), tw = pick(.30, go2 ? (two ? 0. : .20) : .30, two ? -.45 : -.25);
    hip *= H; tw *= H; face = s.net_yaw + hip;
    if (mode == PREP && dist > 1.3 && spd > 2.) {
      face = atan2(vdes.x, vdes.z); const double side = (q > 0 ? -1. : 1.) * H, away = wrap(face - s.net_yaw);
      if (fabs(away) > 1.9) face = s.net_yaw + side * 1.9;                 // a deep ball: drop the outer leg back and run sideways, the eyes stay on the ball
      tw = cl(wrap(s.net_yaw + side * 1.55 - face), -.75, .75);
    }
  } else if (dist > 2.2 && spd > 2.0 && mode == READY) {
    face = atan2(vdes.x, vdes.z); const double away = wrap(face - s.net_yaw); if (fabs(away) > 1.9) face = s.net_yaw + copysign(1.9, away);
    tw = cl(wrap(s.net_yaw - face), -.7, .7);
  }
  double w0 = mode == SWING || mode == FOLLOW ? (serve ? 15. : 21.) : 9.; s.psid += dt * (w0 * w0 * wrap(face - s.psi) - 2 * w0 * s.psid); s.psid = cl(s.psid, -14., 14.); s.psi += dt * s.psid; double wc = w0 * 1.3; s.chid += dt * (wc * wc * (tw - s.chi) - 2 * wc * s.chid); s.chi += dt * s.chid;
  const d3 f = yawdir(s.psi), r = rightof(f, H), fc = yawdir(s.psi + s.chi), rc = rightof(fc, H);
  // how low he wants to stand; only a body that has sunk well below that is falling
  const double run = fmin(spd / 5.5, 1.);
  static const double cr[] = {.14, .08, .05, .03, .0, .02, .02}; double crouch = (cr[mode] + s.crouch) * k * (.75 + .25 * fresh); if (sw && !serve && s.jump <= 0) crouch += 0. * k * (1 - .5 * run);      // the stroke is driven from bent knees and hit out of them if (sw && (mode == PREP || mode == SWING) && !serve) crouch += fmax(0., 1.0 - s.c.a[1]) * .24;
  double h = s.leg + s.ankh - crouch - (serve ? .035 * run : .035 * run + .07 * fmin(1., spd / 1.5));      // a runner sits lower than a standing man
  // feet: gait clock, ground contact, swing leg
  const bool near = dist < .16 && spd < .5; const bool load = serve && mode == PREP && s.toss > 0 && s.tT < -.22;      // the ball is up: the rear foot closes up to the front one
  double wide = (mode == IDLE && s.habit == 6 ? .30 : mode == IDLE || mode == WIN ? .13 : mode == SERVE_WAIT ? .30 : sw && !serve ? .36 : .43) * k * (1 - run) + .075 * run; if (serve) wide = mode == PREP ? (load ? .13 : .30) : .2;      // before a stroke the feet stand well outside the shoulders
  h = fmin(h, sqrt(sqr((s.thigh + s.shank) * .98) - sqr(fmax(0., wide - s.hh))) + s.ankh); const double h_lo = h * .86;      // the wider the feet, the lower the hips
  d3 home[2]; double err = 0; for (int i = 0; i < 2; i++) { home[i] = com + r * ((i ? 1. : -1.) * wide) + f * .02; if (serve && mode == PREP && s.has_pin[0] > 0) home[i] = (d3)s.pin[0] - f * (s.foot * .6) + r * (i ? 2 * wide : 0.); err = fmax(err, hypot(x[TOL + i].x - f.x * s.foot * .6 - home[i].x, x[TOL + i].z - f.z * s.foot * .6 - home[i].z)); }
  bool want = !near || err > (near ? (mode == SERVE_WAIT || s.habit == 6 ? .10 : mode == READY ? .13 : .2) : .1); if (mode == SWING && sw && (serve || spd < 1.2)) want = false; const bool leap = serve && (mode == SWING || mode == FOLLOW) && s.t_mode < .7;
  if (s.jump > 0 || (leap && (s.air > 0 || com.y < (s.leg + s.ankh) * .88))) want = false, s.moving = 0;
  if (serve && mode == PREP) want = load && s.sT > .30 && err > .12;
  if (want && !(s.moving > 0)) { s.moving = 1; s.phase = serve ? 0. : X(x[TOL] - home[0], d + vh * .2) < X(x[TOR] - home[1], d + vh * .2) ? .5 : 0.; }
  const double freq = 1.35 + .10 * fmin(spd, 6.5), duty = 0.56 - 0.24 * run;
  if (s.moving > 0) { s.phase = fmod(s.phase + dt * freq, 1.); if (!want && s.stance[0] > 0 && s.stance[1] > 0) s.moving = 0; }
  const bool moving = s.moving > 0; int ncont = 0; const double reach = (s.thigh + s.shank) * .992; bool ground[2] = {false, false};
  for (int i = 0; i < 2; i++) {
    const int HP = HPL + i, KN = KNL + i, AN = ANL + i, TO = TOL + i; const double ph = fmod(s.phase + .5 * i, 1.), sg = i ? 1. : -1.; const bool st = ph < duty || !moving; const double L = len(x[HP] - x[AN]); double fold = 0;
    const bool kick = i == 1 && serve && mode == FOLLOW && s.t_mode < .40;      // the server lands on the front foot, the other leg swings up behind and keeps the balance
    if (kick && s.stance[1] > 0) s.stance[1] = 0, s.has_pin[1] = 0; if (kick) s.swT[1] = .20;
    if (s.stance[i] > 0) {
      if (serve && mode == PREP && !(i == 1 && moving)) {}                    // the server stands firm until the legs drive him up
      else if (moving && !st && ((com.y > h * .875 && pv.y > -1.4) || ncont + (i == 0 ? (s.stance[1] > 0) : 0) > 1)) s.stance[i] = 0, s.has_pin[i] = 0, s.swT[i] = (1 - ph) / freq;
      else if (L > reach && X(x[HP] - x[AN], pv - v[AN]) > 0 && (x[HP].y > s.leg * .97 + s.ankh || moving)) { s.stance[i] = 0, s.has_pin[i] = 0, s.swT[i] = .16; if (moving) s.phase = fmod(1. + duty - .5 * i, 1.), s.swT[i] = (1 - duty) / freq; }      // a leg drawn out straight carries nothing: its step begins now
    } else {
      s.swT[i] -= dt; if ((x[TO].y <= .045 * k && v[TO].y <= .5 || x[AN].y <= .055 * k && v[AN].y <= .5) && !kick && (L < reach * .985 || X(x[HP] - x[AN], pv - v[AN]) < 0) && (s.swT[i] < .06 || com.y < h_lo || s.air > .05 && s.swT[i] < .14)) { s.stance[i] = 1, s.has_pin[i] = 1, s.pin[i] = x[TO]; if (moving && !st) s.phase = fmod(1. - .5 * i, 1.); }      // the touch of the ground sets the rhythm: a foot that lands early begins its stance now and is not lifted again
      else if (s.swT[i] <= 0) s.swT[i] = .03;
    }
    if (s.stance[i] > 0) {
      if (!(s.has_pin[i] > 0)) s.has_pin[i] = 1, s.pin[i] = d3{x[TO].x, .03 * k, x[TO].z}; s.pin[i].a[1] += (.03 * k - s.pin[i].a[1]) * .08; ncont++; ground[i] = true;
      // planted foot: the ball of the foot is held by friction, the heel rises when the leg trails
      double back = fmax(0., X(x[HP] - x[TO], nrm(vh + f * .3)) - .05), lift = fmin(.13, back * .45 * (run + .15)) + (.05 * fmax(0., s.crouch) + s.jump * .06); d3 fd = nrm(f + r * ((i == 0 ? -.28 : .28) * (1 - run))), tgt = x[TO] - fd * sqrt(fmax(s.foot * s.foot - lift * lift, .003)) + UP * (s.ankh - .03 + lift);
      F[AN] += m[AN] * (1600. * (tgt - x[AN]) - 70. * v[AN]);
    } else {
      double T = fmax(s.swT[i], .02); if (com.y < h_lo) T = fmin(T, .06); d3 lead = vh * (duty / freq * .5) + (vh - vdes) * .06; double ll = len(lead); if (ll > .52 * k) lead *= .52 * k / ll;
      d3 land = com + vh * T + r * (sg * wide) + lead; land.y = 0;
      { const d3 hpT = x[HP] + d3{vh.x, 0, vh.z} * T; d3 g = land - hpT; const double dy = fmin(x[HP].y, h) - s.ankh, r2 = sqr(reach * .99) - dy * dy, gl = hypot(g.x, g.z), most = r2 > .01 ? sqrt(r2) : .1; if (gl > most) land = d3{hpT.x + g.x * most / gl, 0, hpT.z + g.z * most / gl}; }      // no further than the leg reaches from where the hips will be when it lands
      land += UP * fmax(s.ankh - .025 * k, com.y - s.leg * .97); if (serve && mode == PREP) land = d3{home[i].x, s.ankh, home[i].z}; if (s.air > .04 && pv.y < 1. && !moving) T = fmin(T, .08);
      d3 a = fb(x[AN], v[AN], land, vh * .15 - UP * .4, fmax(T, .035)); double sT = (1 - duty) / freq, hc = (.10 + .30 * run) * k; if (T > sT * .45) a.y = fb(x[AN].y, v[AN].y, hc + s.ankh, 0., fmax(T - sT * .40, .03));
      if (s.air > .03 && (!moving || leap)) a = 420. * (x[HP] - UP * (s.leg * .97) + r * (sg * .06) - x[AN]) + 34. * (v[HP] - v[AN]);      // legs reach for the ground after a jump
      if (kick) a = 300. * (x[HP] - yawdir(s.net_yaw) * (.62 * k) - UP * (.22 * k) - x[AN]) + 26. * (v[HP] - v[AN]);
      // A leg trailing out straight cannot pass under the body: its foot would have to go through the ground. The thigh is drawn forward and the knee folds first.
      if (!serve && moving) { fold = cl((T / sT - .30) / .30, 0., 1.) * fmax(0., L - 0.8 * (s.thigh + s.shank)); a += (x[HP] - x[AN]) * (fold * 1500 / L); }
      a = bound(a, serve ? 240. : 240.); A[AN] += a; d3 fd = nrm(f * (1 - .35 * run) + vh * .12); double p = -.25 - .55 * run * fmin(1., fmax(T / sT - .35, 0) * 1.5); d3 td = nrm(fd + UP * (x[AN].y > .14 ? p : -.36));
      A[TO] += a + 1200. * (x[AN] + td * s.foot - x[TO]) + 55. * (v[AN] - v[TO]); if (x[TO].y < .028 * k) F[TO].y += m[TO] * (4000 * (.028 * k - x[TO].y) - 60 * v[TO].y);
    }
    d3 kp = ik(x[HP], x[AN] + (x[HP] - x[AN]) * (fold / L), s.thigh, s.shank, nrm(f + r * (sg * .20)) + flat(x[TO]-x[AN],UP)*.50); A[KN] += (fold > 0 ? 1500 : 700.) * (kp - x[KN]) + 40. * ((v[HP] + v[AN]) * .5 - v[KN]);
  }
  // body support through planted legs (ground reaction: unilateral, inside the friction cone)
  d3 acom = O, ax = O, cv = O; for (int i = 0; i < NP; i++) cv += v[i] * m[i]; cv = cv / s.mt; cv.y = 0;       // balance is a matter of the whole mass, not of the hips
  if (ncont) {
    double y = com.y, vy = pv.y, e = h - y, vyd = e < .03 ? fmax(-1.2, 9. * e) : fmin(9. * e, sqrt(2 * G * .55 * e)), ay = (22. - 6. * run) * (vyd - vy) + G; if (leap && mode == FOLLOW && vy < 0) ay = fmin(ay + 14., 40.); if (s.jump > 0) ay = G + s.jump * 26.; ay = fmin(fmax(ay, 0.), (3.1 + .7 * fresh) * G);
    if (moving || spd > .3) ax = (5.8 + 1.7 * fresh) * (vdes - cv); else { d3 c = O; for (int i = 0; i < 2; i++) if (ground[i]) c += (d3)s.pin[i]; c.y = 0; if (mode == READY && ncont == 2) c += r * (2 * .035 * k * sin(2 * PI * .8 * s.t_mode)); ax = 30. * (c / (double)ncont - f * .06 - com) - 9. * vh; } ax.y = 0;
    double la = len(ax), mx = fmin((ground[0] && ground[1] ? .5 * (s.mu[0] + s.mu[1]) : ground[0] ? s.mu[0] : s.mu[1]) * fmax(ay, 4.), 8.2 + 1.3 * fresh); if (la > mx) ax *= mx / la; s.push = (d3)s.push + (ax - (d3)s.push) * fmin(1., dt / .045); ax = bound((d3)s.push, mx); acom = ax + UP * ay; s.air = 0;
  } else s.air += dt, ax = s.push;                                          // in the air the trunk keeps the lean it will need on landing
  // trunk
  d3 lean = ax * .028 + vh * .006 + fc * (mode == READY || mode == PREP ? .10 : .05) - (d3)s.wind * (.40 * s.rho * k * k * len((d3)s.wind) / (s.mt * G)); if (mode == IDLE || mode == SERVE_WAIT) lean += fc * (.16 * s.tire); if (sw && !serve) lean += fc * (fmax(0., .9 - s.c.a[1]) * .5 + (mode == SWING || mode == FOLLOW && s.t_mode < .25 ? .12 : 0.)); if (mode == IDLE && s.habit == 6) lean += fc * .42;
  if (serve) { const d3 nd = yawdir(s.net_yaw), nr = rightof(nd, H); lean = mode == PREP ? (load ? -nd * .30 - nr * .05 - f * .02 : -nd * .04) : mode == SWING ? nd * .42 - nr * 1.0 : s.t_mode < .45 ? nd * .95 - nr * .12 : nd * .25; }
  s.lean = (d3)s.lean + (lean - (d3)s.lean) * fmin(1., dt * (serve && mode != PREP ? 17 : 6.5)); const d3 up = nrm(UP + (d3)s.lean);
  A[PEL] += 900. * (com + UP * (.09 * k) - f * .03 - x[PEL]) + 45. * (pv - v[PEL]); A[NCK] += 650. * (x[PEL] + up * (.47 * k) + f * .02 - x[NCK]) + 45. * (v[PEL] - v[NCK]);
  for (int i = 0; i < 2; i++) A[HPL + i] += 900. * (com + r * ((i ? 1. : -1.) * s.hh) - x[HPL + i]) + 48. * (pv - v[HPL + i]);
  double tilt = serve ? (mode == PREP ? -.45 : mode == SWING ? .70 : mode == FOLLOW ? -.1 : 0.) : .22 * (cl((x[ELR].y - x[NCK].y) / (.30 * k) + .55, 0., 1.) - cl((x[ELL].y - x[NCK].y) / (.30 * k) + .55, 0., 1.));      // the shoulder blade turns up with the raised arm
  d3 rr = nrm(rc - up * X(rc, up) + up * tilt);
  for (int i = 0; i < 2; i++) A[SHL + i] += 1100. * (x[NCK] + rr * ((i ? 1. : -1.) * s.hs) - up * (.035 * k) - x[SHL + i]) + 48. * (v[NCK] - v[SHL + i]);
  d3 look = s.has_look > 0 ? nrm((d3)s.look - x[HED]) : yawdir(s.net_yaw), hd = x[NCK] + nrm(up * .5 + UP * .5) * (.185 * k) + look * (.035 * k); A[HED] += 900. * (hd - x[HED]) + 50. * (v[NCK] - v[HED]);
  // A leg weighs as much as the pelvis it hangs from: swung forward it turns the hips back. The trunk muscles know the pull of their own limbs and tighten
  // against it beforehand (anticipatory adjustment); what they add is learnt from the turn that was wanted and the turn that came, up to their strength.
  // A serve throws the trunk like a whip: muscles that hold it still would only brake it, so they let go; in the other strokes they loosen.
  const double hold = serve ? 0. : mode == SWING ? 70. : 160.;
  d3 wish[4]; for (int i = 0; i < 4; i++) { const int a = GIRD[i][0], b = GIRD[i][1]; wish[i] = A[b] - A[a]; const double q = m[a] / (m[a] + m[b]); A[b] += (d3)s.brace[i] * q; A[a] -= (d3)s.brace[i] * (1 - q); }
  const double hq = m[PEL] / (m[PEL] + m[HPL] + m[HPR]); const d3 tuck = (A[HPL] + A[HPR]) * .5 - A[PEL]; for (int i = 0; i < 2; i++) A[HPL + i] += (d3)s.brace[4] * hq; A[PEL] -= (d3)s.brace[4] * (1 - hq);      // belly and buttocks keep the pelvis from swinging under the spine
  // arms and racket
  const d3 bv = v[NCK], o = x[NCK], nf = {0, 0, s.fz}; d3 racc[3] = {O, O, O}; const int idx[3] = {GRP, TIP, SID};
  if (mode != SWING || !sw) {
    double wn = 14.5 + 2.5 * fresh; d3 g, a, sd;
    if (mode == PREP && serve) { g = o + rc * (.34 * k) + UP * (.10 * k) - fc * .16; a = nrm(UP * .95 - rc * .25 - fc * .15); sd = fc; if (s.t_mode < .55) g = o + rc * .32 - UP * (.42 * k) - fc * .22, a = nrm(-fc * .9 + rc * .4 - UP * .2); }
    else if (mode == PREP && q > 0) g = o + rc * (.36 * k) - UP * (.16 * k) + fc * .16 - nf * .10, a = nrm(UP * .75 - fc * .25 + rc * .5), sd = fc;
    else if (mode == PREP) g = o - rc * (.20 * k) - UP * (.28 * k) + fc * .26, a = nrm(UP * .6 - rc * .75 + fc * .05), sd = fc;
    else if (mode == FOLLOW) { wn = 13.; if (serve) g = o - rc * .24 - UP * (.62 * k) + fc * .28, a = nrm(-UP * .7 - rc * .6 - fc * .15); else if (q > 0) g = o - rc * .17 + UP * (.05 * k) + fc * .24, a = nrm(-fc * .75 - rc * .35 + UP * .25); else g = o + rc * .34 + UP * (.10 * k) + fc * .22, a = nrm(rc * .55 + UP * .65 - fc * .35); sd = UP; }
    else if (mode == WIN) g = o + rc * .26 + UP * (.50 * k) + fc * .08, a = nrm(UP + rc * .25 + fc * .1), sd = rc, wn = 11.;
    else if (mode == SERVE_WAIT) g = o + rc * .06 - UP * (.44 * k) + fc * .34, a = nrm(-rc * .62 + fc * .50 - UP * .42), sd = UP, wn = 10.;      // the racket points to where the ball will go, the ball rests on its throat
    else if (mode == IDLE && s.habit == 1) { g = o + rc * .17 - UP * (.30 * k) + fc * .30; a = nrm(-rc * .80 + UP * .30 + fc * .32); sd = cross(a, nrm(-fc * .55 + UP * .75)); wn = 9.; }      // looks at the strings
    else if (mode == IDLE) g = o + rc * (s.habit == 6 ? .30 : .25) - UP * (.50 * k) + fc * (.05 - (run > .1 ? .16 * sin(2 * PI * s.phase) * fmin(1, run * 2) : 0.)), a = nrm(fc * .42 - rc * .10 - UP * .85), sd = rc, wn = 9.;      // hangs from the arm
    else g = o + rc * .05 - UP * (.36 * k) + fc * (.38 * k), a = nrm(fc * .55 - rc * .42 + UP * .6), sd = rc;
    if (run > .5 && mode == READY) g += fc * (.10 * sin(2 * PI * s.phase)) - UP * .02;
    sd = nrm(sd - a * X(sd, a)); { d3 ra = nrm(x[TIP] - x[GRP]), c = x[GRP] + ra * HEAD_C, l = nrm(x[SID] - c - ra * X(x[SID] - c, ra)); if (X(sd, l) < 0) sd = -sd; }
    const d3 T[3] = {g, g + a * .615, g + a * HEAD_C + sd * .125}; for (int i = 0; i < 3; i++) racc[i] = cl(wn * wn * (T[i] - x[idx[i]]) + 2 * .85 * wn * (bv - v[idx[i]]), 260);
  } else {
    double T = s.sT; if (T > -.02) {
      double Te = fmax(T, .010), hand = serve ? .34 : .30; d3 a = s.a, u = s.u, c = s.c, vg = u * hand, vt = vg + (u - vg) * (.615 / HEAD_C), gt = c - a * HEAD_C; d3 P[3] = {gt, gt + a * .615, c + (d3)s.l * .125}, W[3] = {vg, vt, u};
      if (!serve && s.viaT > 0 && T > s.viaT + .008) {                       // first round the turning point behind the ball, then straight through it
        via(s, P, W); Te = T - s.viaT; T = Te;
      }
      for (int i = 0; i < 3; i++) { d3 p = x[idx[i]], w = v[idx[i]]; racc[i] = cl(T > .014 ? (6. * (P[i] - p) - 2. * (W[i] + 2. * w) * Te) / (Te * Te) : (W[i] - w) / .006, 3500);
        if (s.has_req > 0) s.dob[i] = cl((d3)s.dob[i] * .995 + .35 * ((d3)s.req[i] - (d3)s.got[i]), 3500); s.req[i] = racc[i]; racc[i] += (d3)s.dob[i]; } s.has_req = 1;      // the arm's inertia loads the racket, the muscles make up for it
    } else s.has_req = 0;
  }
  for (int i = 0; i < 3; i++) A[idx[i]] += racc[i];
  d3 ra = nrm(x[TIP] - x[GRP]), ws = nrm(x[ELR] - x[GRP]) - ra * .20, wr = x[GRP] + nrm(ws) * s.hand; A[WRR] += (mode != SWING ? 900. : 1500.) * (wr - x[WRR]) + 40. * (v[GRP] - v[WRR]) + racc[0];
  d3 pole = -UP * .8 + rc * .45 - fc * .35; if (serve && mode != FOLLOW) pole = rc * .9 - fc * .3 - UP * .1; if (sw && q < 0 && (mode == PREP || mode == SWING)) pole = -UP * .8 + fc * .5;
  // Aim the flexor surface forwards even when hand and shoulder line up.
  d3 reachR=nrm(x[WRR]-x[SHR]), reachL=nrm(x[WRL]-x[SHL]);
  pole=flat(pole,reachR)-transport(fc,nrm(rc-UP),reachR)*.83;
  d3 e = ik(x[SHR], x[WRR], s.uarm, s.farm, pole); A[ELR] += .5 * racc[0] + 500. * (e - x[ELR]) + 32. * ((v[SHR] + v[WRR]) * .5 - v[ELR]);
  // free arm
  d3 hl; double wn = 15.; bool loose = false; const bool ps = mode == PREP || mode == SWING;
  if (s.toss > 0 && s.tT > 0) { double Te = fmax(s.tT, .012); hl = cl(s.tT > .016 ? fb(x[HDL], v[HDL], s.tc, s.tu, Te) : ((d3)s.tu - v[HDL]) / .008, 600); if (s.has_treq > 0) s.tdob = cl((d3)s.tdob * .995 + .3 * ((d3)s.treq - (d3)s.goth), 500); else s.tdob = O; s.has_treq = 1; s.treq = hl; hl += (d3)s.tdob; }
  else {
    d3 g; if (s.has_reach > 0) g = s.reach, wn = 22.;
    else if (serve && mode == SWING) g = o - rc * .08 - UP * (.26 * k) + fc * .19;      // folds in front of the belly and stops the turn
    else if (mode == PREP && serve) g = s.toss > 0 ? o - rc * .10 + UP * (.52 * k) + fc * .20 : o - UP * (.42 * k) + fc * .40 - rc * .08;
    else if (ps && sw && q > 0 && !serve) { g = mode == PREP ? o + fc * (.52 * k) - rc * .32 + UP * (.02 * k) : o - rc * (.75 * k) + UP * (.05 * k) + fc * .20; loose = true; if (mode == SWING) wn = 27.; }      // points at the ball, then opens wide to the other side: it stops the turn of the chest and keeps the balance
    else if ((ps && sw && q < 0) || (mode == FOLLOW && q < 0 && two && s.t_mode < .45)) { if (two) g = x[GRP] + ra * .085, wn = 30.; else if (mode == PREP) g = x[GRP] + ra * .22, wn = 22.; else g = o - rc * .45 - fc * .30 - UP * (.22 * k); }
    else if (mode == FOLLOW && q > 0 && !serve && s.t_mode <= .10) g = o - rc * (.75 * k) + UP * (.05 * k) + fc * .20, wn = 27., loose = true;
    else if (mode == FOLLOW && q > 0 && !serve) g = x[GRP] + ra * .16;      // catches the racket at the throat over the other shoulder
    else if (mode == FOLLOW) { g = q > 0 ? o - rc * .30 - UP * (.25 * k) + fc * .25 : o - rc * .42 - fc * .15 - UP * (.3 * k); if (serve) g = o - rc * .12 - UP * (.35 * k) + fc * .22; }
    else if (mode == WIN) g = o - rc * .34 + UP * (.42 * k) + fc * .10, wn = 11.;
    else if (mode == SERVE_WAIT) g = x[GRP] + ra * .20 - UP * .03, wn = 11.;
    else if (mode == IDLE && s.habit == 1) { d3 n = nrm(cross(ra, x[SID] - x[GRP])); if (n.y < 0) n = -n; const double w = 2 * PI * 1.3 * s.t_mode; g = x[GRP] + ra * (HEAD_C - .04 + .045 * sin(w)) + n * .035 + nrm(cross(n, ra)) * (.04 * sin(w * .37)); wn = 11.; }      // straightens the strings
    else if (mode == IDLE && s.habit == 2) g = x[HED] + fc * .125 + UP * .045 + rc * (.06 * sin(2 * PI * .9 * s.t_mode)), wn = 11.;      // wipes the brow
    else if (mode == IDLE && s.habit == 3) g = o - rc * .25 - UP * (.06 * k) + fc * .27 + UP * (.06 * sin(2 * PI * 2.2 * s.t_mode)), wn = 14.;      // a fist after a hard point
    else if (mode == IDLE || mode == SERVE_WAIT) { g = o - rc * .24 - UP * (.46 * k) + fc * (mode == SERVE_WAIT ? .22 : .06); if (run > .1) g += fc * (.2 * sin(2 * PI * s.phase) * fmin(1, run * 2)); wn = 10.; }
    else { g = x[GRP] + ra * .25; if (run > .5) g = o - rc * .22 - UP * (.25 * k) + fc * (.18 + .30 * sin(2 * PI * s.phase + PI)); }
    if (loose) { const d3 u = nrm(x[WRL] - x[ELL]) * s.hand; hl = cl(wn * wn * (g - u - x[WRL]) + 1.8 * wn * (bv - v[WRL]), 200); A[HDL] += 1500. * (x[WRL] + u - x[HDL]) + 60. * (v[WRL] - v[HDL]); }      // an empty hand is carried by the arm: the wrist leads, the hand trails in line with the forearm
    else hl = cl(wn * wn * (g - x[HDL]) + 1.8 * wn * (bv - v[HDL]), 200);
  }
  A[HDL] += hl; d3 lw = x[HDL] + nrm(x[ELL] - x[HDL]) * s.hand; A[WRL] += (loose ? O : 700. * (lw - x[WRL]) + 38. * (v[HDL] - v[WRL])) + hl; e = ik(x[SHL], x[WRL], s.uarm, s.farm, flat(-UP * .8 - rc * .5 - fc * .2,reachL)-transport(fc,nrm(-rc-UP),reachL)*.83); A[ELL] += .5 * hl + 500. * (e - x[ELL]) + 32. * ((v[SHL] + v[WRL]) * .5 - v[ELL]);
  // Disturbance feedback may demand an unreachable strike. Limit muscle
  // force before reacting it on the torso, especially at a locked-out arm.
  if(mode==SWING || s.has_treq>0) {
    A[ELR]=bound(A[ELR],310.); A[WRR]=bound(A[WRR],620.);
    A[GRP]=bound(A[GRP],2350.); A[ELL]=bound(A[ELL],180.);
    A[WRL]=bound(A[WRL],360.); A[HDL]=bound(A[HDL],650.);
  }
  // internal forces cancel (the reaction goes to the trunk); external: gravity and ground
  d3 tot = O; for (int i = 0; i < NP; i++) { d3 a = A[i] * m[i]; if (ncont) a.y += m[i] * G; tot += a; F[i] += a; } double mc = 0; for (int i = 0; i < 6; i++) mc += m[i]; d3 react = s.mt * acom - tot; for (int i = 0; i < 6; i++) F[i] += react * (m[i] / mc);
  // wind pushes on every part by its area; the body leans against the steady push
  if (s.rho > 0) { static const double AR[NP] = {.10, .03, .03, .14, .03, .03, .05, .03, .03, .02, .02, .05, .05, .04, .04, .01, .01, .004, .012, 0, .01}; for (int i = 0; i < NP; i++) { d3 q = (d3)s.wind - v[i] * (i == TIP ? .15 : 1.); F[i] += q * (.55 * s.rho * AR[i] * k * k * len(q)); } }
  d3 p[NP]; double w[NP]; for (int i = 0; i < NP; i++) { w[i] = 1 / m[i]; v[i] += dt * F[i] * w[i]; v[i].y -= G * dt; p[i] = x[i] + dt * v[i]; } for (int i = 0; i < 2; i++) if (ground[i]) p[TOL + i] = s.pin[i], w[TOL + i] = 0;
  d3 bias[NP]={}; Stops stop{p,x,bias,w};
  for(int it=0;it<28;it++) {
    for(int i=ANL;i<=TOR;i++) if(p[i].y<s.floor[i]) p[i].y=s.floor[i];
    stop.error=0;
    stop.limits(s,it?0:dt);
    bones(s,p,w);
    if(it && stop.error<3e-7) break;
  }
  // A subsequent Newton step can feed split drift back into the velocity.
  // Bound the work of the combined internal impulse (stationary pins do no work).
  double work=0, norm=0;
  for(int i=0;i<NP;i++) if(w[i]) {
    d3 u=v[i]*dt, dv=p[i]-x[i]-bias[i]-u;
    work+=m[i]*dot(u,dv); norm+=m[i]*dot(dv,dv);
  }
  if(2*work+norm>0) {
    double q=cl(1.+work/(norm+1e-25),0.,1.);
    for(int i=0;i<NP;i++) if(w[i]) bias[i]+=(p[i]-x[i]-bias[i]-v[i]*dt)*q;
  }
  for (int i = 0; i < 4; i++) {
    const int a = GIRD[i][0], b = GIRD[i][1]; const d3 e = nrm(p[b] - p[a]); d3 miss = wish[i] - ((p[b] - x[b] - bias[b]) / dt - (d3)s.v[b] - (p[a] - x[a] - bias[a]) / dt + (d3)s.v[a]) / dt;
    miss -= e * dot(miss, e); d3 z = (d3)s.brace[i] * (1 - 4. * dt) + miss * .12; s.brace[i] = bound(z - e * dot(z, e), hold);
  }
  { auto got = [&](int i) { return ((p[i] - x[i] - bias[i]) / dt - (d3)s.v[i]) / dt; }; const d3 e = nrm((p[HPL] + p[HPR]) * .5 - p[PEL]); d3 miss = tuck - ((got(HPL) + got(HPR)) * .5 - got(PEL)); miss -= e * dot(miss, e);
    d3 z = (d3)s.brace[4] * (1 - 4. * dt) + miss * .12; s.brace[4] = bound(z - e * dot(z, e), hold); }
  for (int i = 0; i < NP; i++) { if (p[i].y < s.floor[i]) p[i].y = s.floor[i]; d3 vo = s.v[i], vn = (p[i] - x[i] - bias[i]) / dt; for (int j = 0; j < 3; j++) if (i == idx[j]) s.got[j] = (vn - vo) / dt; if (i == HDL) s.goth = (vn - vo) / dt; s.v[i] = vn * (1 - .15 * dt); s.x[i] = p[i]; }
  if (sw) s.sT -= dt; if (s.toss > 0) s.tT -= dt;
}
// A player knows his own body: while the ball is on its way he tries the stroke in his mind, with this very physics, and keeps the way of swinging that meets
// the ball with the wanted face and speed, does not lock or wrap the arm and costs the least force.
enum { Q_TSW, Q_VT, Q_VA, Q_VF, Q_VY, Q_VL, Q_HIP, Q_PHI, Q_GX, Q_GZ, Q_C, Q_U = Q_C + 3, Q_R = Q_U + 3, NQ = Q_R + 3 };
struct Trial { double q[NQ], J, miss[9], sig, seed, n, flex, side, speed; V goal; };        // the best so far; miss: place, speed, face
static void begin(Body &s, const double *want, const double *q) {
  auto w = [&](int i) { return d3{want[3 * i], want[3 * i + 1], want[3 * i + 2]}; }; auto v = [&](int i) { return d3{q[i], q[i + 1], q[i + 2]}; };
  d3 a = w(1), n = w(3); a = a * cos(q[Q_PHI]) + cross(n, a) * sin(q[Q_PHI]);
  d3 r = v(Q_R); a = nrm(a + cross(r, a)); n = nrm(n + cross(r, n)); a = nrm(a - n * dot(a, n)); d3 l = cross(n, a);
  d3 x0 = s.x[GRP], ra = nrm((d3)s.x[TIP] - x0); if (dot((d3)s.x[SID] - x0 - ra * HEAD_C, l) < 0) l = -l;                     // the two faces are equivalent
  s.c = w(0) + v(Q_C); s.a = a; s.l = l; s.n = n; s.u = w(4) + v(Q_U); s.viaT = q[Q_VT]; s.viaA = q[Q_VA]; s.viaF = q[Q_VF]; s.viaY = q[Q_VY]; s.viaL = q[Q_VL]; s.hipgo = q[Q_HIP];
  s.pivot = (d3)s.x[NCK] + (d3)s.v[NCK] * (.5 * s.sT); s.mode = SWING; s.t_mode = 0; s.has_req = 0; for (auto &d : s.dob) d = d3{0, 0, 0};
}
constexpr double EFF = 95;
static double attempt(Body s, const double *want, const double *q, d3 goal, double dt, double *miss, double *note) {
  s.goal = goal + d3{q[Q_GX], 0, q[Q_GZ]}; double effort = 0, low = 0; int n = 0; s.hipgo = q[Q_HIP];
  while (s.sT > dt * .5) { if (s.mode == PREP && s.sT < q[Q_TSW]) begin(s, want, q); step(s, dt); if (s.mode == SWING) { d3 e{}; for (int i = 0; i < 3; i++) e += (d3)s.got[i]; e = e / 3.; effort += sqr(dot(e, e)); n++; d3 up = nrm((d3)s.x[NCK] - (d3)s.x[PEL]); low = fmax(low, acos(cl(up.y, -1., 1.)) * 180 / PI); } if (n > 400) break; }
  auto w = [&](int i) { return d3{want[3 * i], want[3 * i + 1], want[3 * i + 2]}; };
  d3 g = s.x[GRP], a = nrm((d3)s.x[TIP] - g), c = g + a * HEAD_C, l = nrm((d3)s.x[SID] - c - a * dot((d3)s.x[SID] - c, a)), f = cross(a, l), u = (d3)s.v[GRP] + ((d3)s.v[TIP] - (d3)s.v[GRP]) * (HEAD_C / .615);
  if (dot(f, w(3)) < 0) f = -f; d3 dc = w(0) - c, du = w(4) - u, dr = cross(f, w(3)); for (int i = 0; i < 3; i++) miss[i] = dc[i], miss[3 + i] = du[i], miss[6 + i] = dr[i];
  d3 sh = s.x[SHR], b1 = nrm((d3)s.x[ELR] - sh), b2 = nrm((d3)s.x[WRR] - (d3)s.x[ELR]), sl = nrm(sh - (d3)s.x[SHL]);
  const double flex = acos(cl(dot(b1, b2), -1., 1.)) * 180 / PI, side = dot((d3)s.x[WRR] - sh, sl); auto sq = [](double x) { return x * x; }; const bool fh = s.side > 0;
  note[0] = flex; note[1] = side; note[2] = len(u);
  return dot(dc, dc) / sq(.02) + dot(du, du) / sq(1.) + dot(dr, dr) / sq(.05) + (fh ? sq(fmax(0., 32 - flex) / 5) + sq(fmax(0., .12 - side) / .04) : 0.) + sq(fmax(0., flex - 60) / 12) + sqrt(effort / fmax(1., n)) / sq(EFF) + (sq(q[Q_GX]) + sq(q[Q_GZ])) * 8 + sq((q[Q_HIP] - .190) / .025) + sq(fmax(0., low - 30) / 7);
}
static void rehearse(const Body &s, const double *want, Trial &t, double dt, int tries) {
  static const double q0[] = {.30, .10, 1.2, .45, .12, .5, .185, 0, 0, 0}, dq[] = {.04, .02, .25, .10, .07, .25, .02, .14, .07, .07}, lo[] = {.16, .05, .3, .1, -.2, -.3, .09, -.8, -.4, -.4}, hi[] = {.46, .17, 2.2, .85, .5, 1.5, .28, .8, .4, .4};
  unsigned long long z = (unsigned long long)t.seed; auto rnd = [&]() { double a = 0; for (int i = 0; i < 6; i++) z = z * 25214903917ull + 11 & (1ull << 48) - 1, a += (double)(z >> 16) / 4294967296.; return (a - 3) * 1.414; };
  for (int k = 0; k < tries; k++) {
    double q[NQ] = {}, miss[9], note[3]; const int m = (int)t.n++;
    if (t.J > 1e8) { if (t.q[Q_TSW] > 0) memcpy(q, t.q, sizeof q); else { memcpy(q, q0, sizeof q0); if (m == 0) q[Q_VT] = 0, q[Q_TSW] = .28; } }        // the ball turned out to come otherwise: start from the stroke already in mind
    else if (m < 4 || m % 7 == 0) { memcpy(q, q0, sizeof q0); if (m > 3) for (int i = 0; i < 10; i++) q[i] = cl(q[i] + dq[i] * 1.3 * rnd(), lo[i], hi[i]); q[Q_GX] = t.q[Q_GX]; q[Q_GZ] = t.q[Q_GZ]; if (m == 2) q[Q_VA] = .8, q[Q_VF] = .3; }
    else {
      memcpy(q, t.q, sizeof q); for (int i = 0; i < 9; i++) q[Q_C + i] += t.miss[i] * (.45 + .35 * fabs(rnd())); for (int i = 0; i < 3; i++) q[Q_C + i] = cl(q[Q_C + i], -.25, .25), q[Q_U + i] = cl(q[Q_U + i], -9., 9.), q[Q_R + i] = cl(q[Q_R + i], -.5, .5);
      if (m % 3) for (int i = 0; i < 10; i++) if (rnd() > -.3) q[i] = cl(q[i] + dq[i] * t.sig * rnd(), lo[i], hi[i]); if (t.q[Q_VT] == 0) q[Q_VT] = 0;
    }
    double J = attempt(s, want, q, t.goal, dt, miss, note); if (!(J < 1e7)) J = 1e7;
    if (J < t.J) { t.J = J; memcpy(t.q, q, sizeof q); memcpy(t.miss, miss, sizeof miss); t.flex = note[0]; t.side = note[1]; t.speed = note[2]; t.sig = fmin(1.6, t.sig * 1.25); } else t.sig = fmax(.15, t.sig * .94);
  }
  t.seed = (double)z;
}
}
API int b_trial() { return sizeof(body::Trial) / 8; }
API void b_rehearse(const body::Body *b, const double *want, body::Trial *t, double dt, int tries) { body::rehearse(*b, want, *t, dt, tries); }
API void b_begin(body::Body *b, const double *want, const double *q) { body::begin(*b, want, q); }
API int b_size() { return sizeof(body::Body) / 8; }
API void b_step(body::Body *b, double dt) { body::step(*b, dt); }
