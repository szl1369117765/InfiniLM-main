"""TP-local arithmetic. Keep each pair of residual adds in FP32 within a layer."""
import torch,triton,triton.language as tl
from torch._inductor.runtime.triton_helpers import libdevice

@triton.jit
def _norm(X,R,A,W,Y,S,MODE:tl.constexpr):
    col=tl.arange(0,8192)
    i=tl.program_id(0)*8192+col
    x=tl.load(X+i).to(tl.float32)
    if MODE>0:
        r=tl.load(R+i).to(tl.float32)
        if MODE==2:
            r=r+tl.load(A+i).to(tl.float32)
        x=x+r
    scale=tl.rsqrt(tl.sum(x*x,0)*(1.0/8192.0)+1.e-6)
    w=tl.load(W+col).to(tl.float32)
    if MODE==2:
        tl.store(S+i,x)
    tl.store(Y+i,x*scale*w)

def norm(x,w,r=None,a=None):
    y=torch.empty_like(x)
    s=torch.empty_like(x) if a is not None else x
    mode=0 if r is None else (1 if a is None else 2)
    _norm[(len(x),)](x,r,a,w,y,s,mode,num_warps=8,num_stages=1)
    return y,s

@triton.jit
def _act(X,Y,N):
    i=tl.program_id(0)*1024+tl.arange(0,1024)
    j=i+i//3696*3696
    a=tl.load(X+j,i<N,0.).to(tl.float32)
    b=tl.load(X+j+3696,i<N,0.).to(tl.float32)
    tl.store(Y+i,(a/(1.+libdevice.exp(-a)))*b,i<N)

def activate(x):
    y=x.new_empty((len(x),3696))
    _act[(triton.cdiv(y.numel(),1024),)](x,y,y.numel(),num_warps=2,num_stages=1)
    return y

@triton.jit
def _rotate(X,P,T,Q,K):
    i=tl.program_id(0)*256+tl.arange(0,256)
    j=i//512*3072+i%512*2-i%64
    p=tl.load(P+i//512)
    t=p*128+i%64
    c=tl.load(T+t).to(tl.float32)
    s=tl.load(T+t+64).to(tl.float32)
    for h in tl.static_range(2):
        x=tl.load(X+j+h*1024).to(tl.float32)
        y=tl.load(X+j+64+h*1024).to(tl.float32)
        out=Q if h==0 else K
        off=i*2-i%64
        tl.store(out+off,x*c-y*s)
        tl.store(out+off+64,y*c+x*s)

def rotate(x,p,tab):
    q=x.new_empty((len(x),1024))
    k=torch.empty_like(q)
    _rotate[(len(x)*2,)](x,p,tab,q,k,num_warps=2)
    return q,k,x[:,2048:]
