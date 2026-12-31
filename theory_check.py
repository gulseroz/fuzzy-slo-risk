#!/usr/bin/env python3
"""Numerical checks of the propositions and theorems in the theory section (no data needed)."""
import numpy as np
rng=np.random.default_rng(1); D=1.0
G={ # name: (cdf g, sampler of S, subadditive?)
'linear':(lambda s,d=.4:np.clip(s/d,0,1),lambda u,d=.4:d*u,True),
'power.5':(lambda s,d=.4:np.clip(s/d,0,1)**.5,lambda u,d=.4:d*u**2,True),
'power2':(lambda s,d=.4:np.clip(s/d,0,1)**2,lambda u,d=.4:d*u**.5,False),
'smooth':(lambda s,d=.4:(lambda z:z*z*(3-2*z))(np.clip(s/d,0,1)),None,False),
'texp':(lambda s,l=.2:(1-np.exp(-np.clip(s,0,1)/l))/(1-np.exp(-1/l)),lambda u,l=.2:-l*np.log(1-u*(1-np.exp(-1/l))),True)}
P=np.r_[rng.random((60000,3)),np.sort(rng.random((60000,3)),1)]
for n,(g,inv,sub) in G.items():
    mu=lambda x,y:np.where(y>=x,g(np.maximum(y-x,0)),0.); L=lambda x,y:1-mu(y,x); E=lambda x,y:1-g(abs(x-y)); x,y,z=P.T; e=1e-12
    mt=(mu(x,z)>=np.minimum(mu(x,y),mu(y,z))-e).all(); mx=(mu(x,z)>=np.where((mu(x,y)>0)&(mu(y,z)>0),np.maximum(mu(x,y),mu(y,z)),0)-e).all()
    tl=lambda a,b:np.maximum(a+b-1,0)
    Lt=(L(x,z)>=tl(L(x,y),L(y,z))-e).all(); Et=(E(x,z)>=tl(E(x,y),E(y,z))-e).all()
    Er=(E(x,y)<=L(x,y)+e).all(); an=(tl(L(x,y),L(y,x))<=E(x,y)+e).all(); st=np.allclose(np.minimum(L(x,y),1-L(y,x)),mu(x,y))
    ext=(mu(z,y)>=tl(E(x,z),mu(x,y))-e).all()
    # representation, bounds, estimation
    X=rng.beta(2,3,20); t=.6; r=1-mu(X,t).mean(); rep='-'
    if inv:
        S=inv((np.arange(200000)+.5)/200000); rep=abs(np.mean([(X>t-s).mean() for s in S[::20]])-r)<2e-3
    else:
        a=np.linspace(0,.4,40001); dg=np.diff(g(a)); m=(a[1:]+a[:-1])/2; rep=abs(sum((xx>t-m)@dg for xx in X)/20-r)<1e-3
    print(f'{n:8} min-tr {mt} max-form {mx} | L trans {Lt} E trans {Et} (expect {sub}) Erefl {Er} antisym {an} strict=mu {st} E-ext {ext} | repr {rep}')
g=G['linear'][0]
# hinge decomposition, overlap, band limits
x=rng.gamma(9,.05,(500,20)); t=.6; d=.2; R=(1-g(np.maximum(t-x,0),d)*(x<=t)).mean(1); H=np.maximum(0,(x-(t-d))/d).mean(1)
print('hinge = risk + overshoot/δ',np.allclose(H,R+np.maximum(x-t,0).mean(1)/d))
ds=np.linspace(.01,.6,60); Rd=np.array([(1-np.where(x<=t,np.clip((t-x)/q,0,1),0)).mean(1) for q in ds]); print('risk nondecreasing in δ',(np.diff(Rd,axis=0)>=-1e-12).all())
q=t; print('wide band affine',np.allclose((1-np.where(x<=t,np.clip((t-x)/q,0,1),0)).mean(1),1-t/q+np.minimum(x,t).mean(1)/q))
r=rng.random((500,20))*x; c=.2; x2=np.maximum(0,x-c*r); f=lambda v:1-np.where(v<=t,np.clip((t-v)/d,0,1),0)
D1=(f(x)-f(x2)).mean(1); ov=np.maximum(0,np.minimum(x,t)-np.maximum(x2,t-d)).mean(1)/d; print('Δ = overlap length',np.allclose(D1,ov))
c=1e-7; x2=x-c*r; B=(x>t-d)&(x<=t); print('small c: band mean',np.allclose((f(x)-f(x2)).mean(1)/c,(B*r).mean(1)/d,atol=1e-5))
# uniform bound: sup over generators/targets, coverage
n=20; eps=np.sqrt(np.log(2/.05)/(2*n)); u=np.sort(rng.random((20000,n)),1); i=np.arange(1,n+1); ks=np.maximum(i/n-u,u-(i-1)/n).max(1)
T=np.linspace(0,1,41); W=np.linspace(.01,1,40); viol=0; worst=0
for k in range(1500):
    a=u[k]; best=0
    for w in W:
        emp=1-np.clip((T[:,None]-a)/w,0,1).mean(1); true=1-np.where(T>w,T-w/2,T*T/(2*w)); best=max(best,abs(emp-true).max())
    viol+=best>ks[k]+1e-9; worst=max(worst,best/ks[k])
print('eps(20)=%.3f'%eps,'DKW coverage miss',(ks>eps).mean(),'sup_g exceeds KS in',viol,'of 1500, max ratio %.3f'%worst)
# complement identity: 1 - F_mu = P{t <=_mu X} + E[E_g(X, t)], and the examples of Bayramoglu (2022)
for n_,(g_,_,_) in G.items():
    X_=rng.random(5000); t_=.55; below=np.where(X_<=t_,g_(np.maximum(t_-X_,0)),0.); above=np.where(X_>=t_,g_(np.maximum(X_-t_,0)),0.)
    print(f'{n_:8} complement identity',np.isclose(1-below.mean(),above.mean()+(1-g_(abs(X_-t_))).mean()))
N=1_000_000; Z=rng.random(N)+1-np.sqrt(1-rng.random(N)); t_=.8
print('uniform X, g=1-(1-s)^2: F_mu(.8) %.4f, P(X+S<=.8) %.4f'%((1-t_)**3/3+t_-1/3,(Z<=t_).mean()))
print('exponential X, g=1-exp(-2s): mean 1.5, E[X+S] %.3f'%(rng.exponential(1,N)+rng.exponential(.5,N)).mean())
