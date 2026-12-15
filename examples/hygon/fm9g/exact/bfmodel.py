"""FM9G TP8 BF16, exact-mode model executor."""
import os,torch,torch.distributed as dist,time
from pathlib import Path
from inputs09 import prompts
from fm_math import norm,rotate,activate
from flash_attn import flash_attn_varlen_func

import flash_attn_2_cuda
bf=torch.bfloat16
rank=int(os.environ["LOCAL_RANK"])
device=torch.device("cuda",rank)
def log(*args):
    if rank==0: print(time.strftime("%T"),*args,flush=True)
def init():
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",device_id=device)
    assert dist.get_world_size()==8
    torch.set_grad_enabled(False)
    log("ready")
def rope():
    inv=1.0/(1000000.0**(torch.arange(0,128,2,dtype=torch.float,device=device)/128))
    f=torch.outer(torch.arange(32768,dtype=torch.float,device=device),inv)
    return torch.cat([f.cos(),f.sin()],dim=1).to(bf)
def attention(q,k,v,kv,blocks,offset,table,cu,lens,mq,mk):
    kc,vc=kv.unbind(1)
    q=q.view(-1,8,128)
    kc[blocks,offset]=k.view_as(q)
    vc[blocks,offset]=v.view_as(q)
    y=torch.empty(q.shape,dtype=bf,device=device)
    if mq==1:
        flash_attn_2_cuda.varlen_fwd(q.contiguous(),kc,vc,y,cu,cu,lens,None,table,None,mq,mk,0.,128**-.5,False,True,-1,-1,0.,False,None,None,None,None,None)
    else:
        flash_attn_varlen_func(q=q,k=kc,v=vc,out=y,cu_seqlens_q=cu,max_seqlen_q=mq,seqused_k=lens,max_seqlen_k=mk,softmax_scale=128**-.5,causal=True,window_size=(-1,-1),block_table=table,softcap=0.,fa_version=2,layout="bshd")
    return y.view(-1,1024)
class Model:
    def __init__(self,depth,pages):
        self.comm=None
        self.rot=rope()
        s=torch.load(Path(os.environ["FM_SRC"])/"pytorch_model.bin.partial",weights_only=True,mmap=True,map_location="cpu")
        assert len(s)==963 and all(x.dtype==bf for x in s.values())
        self.embed=s["model.embed_tokens.weight"].to(device)
        self.layers=[]
        for i in range(depth):
            p=f"model.layers.{i}."
            def read(k): return s[p+k].to(device)
            def col(names,n=1024,suffix=".weight"):
                return torch.cat([s[p+k+suffix][rank*n:(rank+1)*n].to(device) for k in names])
            def row(name,n):return s[p+name+".weight"][:,rank*n:(rank+1)*n].contiguous().to(device).T.contiguous()
            names=["self_attn."+x+"_proj" for x in "qkv"]
            self.layers.append((read("input_layernorm.weight"),col(names).T.contiguous(),col(names,suffix=".bias"),row("self_attn.o_proj",1024),read("post_attention_layernorm.weight"),col(["mlp.gate_proj","mlp.up_proj"],3696).T.contiguous(),row("mlp.down_proj",3696)))
            if i%10==0:log("loaded",i)
        self.norm=s["model.norm.weight"].to(device)
        self.head=torch.nn.functional.pad(s["lm_head.weight"][rank*9184:(rank+1)*9184].to(device),(0,0,0,24 if rank==7 else 0))
        self.kv=[torch.empty((pages,2,64,8,128),device=device,dtype=bf) for _ in range(depth)]
    def reduce(self,x):
        if self.comm is not None:
            y=self.comm.custom_all_reduce(x)
            if y is not None:return y
        dist.all_reduce(x)
        return x
    def run(self,ids,pos,blocks,offset,table,cu,lens,mq,mk,last,observe=None):
        x=self.embed[ids]
        res=None
        for i,(w,qkv,b,o,z,gu,down) in enumerate(self.layers):
            if i==0:
                x,res=norm(x,w)
            else:
                x,res=norm(x,w,res,a)
            q,k,v=rotate(torch.addmm(b,x,qkv),pos,self.rot)
            y=attention(q,k,v,self.kv[i],blocks,offset,table,cu,lens,mq,mk)
            if observe:observe(i,q,k,v,y)
            a=self.reduce(y@o)
            h,_=norm(a,z,res)
            x=self.reduce(activate(h@gu)@down)
        x,_=norm(x,self.norm,res,a)
        logits=torch.nn.functional.linear(x[last],self.head)
        buf=logits.new_empty((8*len(last),9184))
        dist.all_gather_into_tensor(buf,logits)
        return buf.view(8,len(last),9184).transpose(0,1).reshape(len(last),-1)[:,:73448].argmax(1)
