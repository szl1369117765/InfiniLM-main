"""Standalone InfiniLM paged scheduler adapter for equal length, static TP8 batches."""
from bfmodel import *
from contextlib import nullcontext
import sys,json
from infinilm.llm.scheduler import Scheduler
from infinilm.llm.request import InferenceRequest,FinishReason
from infinilm.llm.sampling_params import SamplingParams

def gpu(x,dtype=torch.long):return torch.tensor(x,device=device,dtype=dtype)
class Engine:
    def __init__(self,pages):
        self.pages=pages
        self.model=Model(80,pages)
        if os.getenv("CUSTOM","1")=="1":
            from vllm_hcu.distributed.device_communicators.custom_all_reduce import CustomAllreduce
            self.model.comm=CustomAllreduce(dist.new_group(backend="gloo"),device)
            log("custom disabled",self.model.comm.disabled)
        self.graph=None
    def decode(self,ids,pos,tab):
        b=len(ids)
        def step(ids,pos,tab):
            idx=torch.arange(b,device=device)
            return self.model.run(ids,pos,tab[idx,pos//64],pos%64,tab,torch.arange(b+1,device=device,dtype=torch.int32),(pos+1).int(),1,8192,idx)
        if b!=16 or os.getenv("EAGER"):return step(ids,pos,tab)
        if self.graph is None:
            self.inputs=[x.clone() for x in (ids,pos,tab)]
            for _ in range(2):step(*self.inputs)
            torch.cuda.synchronize()
            self.graph=torch.cuda.CUDAGraph()
            with self.model.comm.capture() if self.model.comm else nullcontext():
                with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
                    self.out=step(*self.inputs)
            log("graph captured")
        for x,y in zip(self.inputs,(ids,pos,tab)):x.copy_(y)
        self.graph.replay()
        return self.out.clone()

    def generate(self,L,N):
        t=time.perf_counter()
        data=prompts(16,L)
        scheduler=Scheduler(max_batch_size=16,num_blocks=self.pages,block_size=64,max_num_batched_tokens=16*L,enable_prefix_caching=False)
        params=SamplingParams(temperature=1.,top_k=1,top_p=1.,max_tokens=N,ignore_eos=True,seed=50128,do_sample=False)
        reqs=[InferenceRequest(request_id=str(i),prompt_token_ids=p,sampling_params=params,eos_token_ids=[2,73440]) for i,p in enumerate(data)]
        for r in reqs:scheduler.add_request(r)
        so=scheduler.schedule()
        assert so.is_prefill and so.scheduled_requests==reqs
        for r in reqs:
            scheduler.cache_manager.append_slots(r.block_table,L+1,N-1)
        tab=gpu([r.block_table+[0]*(128-len(r.block_table)) for r in reqs],torch.int32)
        start=[0]*16
        outputs=[[] for i in reqs]
        prompt=gpu(data)
        while min(start)<L:
            budget=4096
            rows=[];positions=[];tokens=[];cu=[0];lengths=[];chosen=[]
            for i,p in enumerate(start):
                if not budget:break
                n=min(L-p,budget) if p<L else 1
                if len(outputs[i])>=N:continue
                rows.extend([i]*n)
                positions.extend(range(p,p+n))
                tokens.append(prompt[i,p:p+n] if p<L else outputs[i][-1].view(1))
                start[i]+=n
                lengths.append(n)
                chosen.append(i)
                cu.append(cu[-1]+n)
                budget-=n
            # V2 orders requests by chunk length within each scheduling step.
            order=sorted(range(len(lengths)),key=lengths.__getitem__)
            if order!=list(range(len(order))):
                rows=[v for j in order for v in rows[cu[j]:cu[j+1]]]
                positions=[v for j in order for v in positions[cu[j]:cu[j+1]]]
                tokens=[tokens[j] for j in order]
                chosen=[chosen[j] for j in order]
                cu=[0]
                for j in order:cu.append(cu[-1]+lengths[j])
            p=gpu(positions)
            lens=[start[i] for i in chosen]
            nxt=self.model.run(torch.cat(tokens),p,tab[gpu(rows),p//64],p%64,tab[chosen],gpu(cu,torch.int32),gpu(lens,torch.int32),max(lengths),max(lens),gpu(cu[1:])-1)
            for j,i in enumerate(chosen):
                if start[i]>=L:outputs[i].append(nxt[j])
        log("prefill",L,[len(x) for x in outputs],float(torch.cuda.memory_allocated()/2**30))
        while min(map(len,outputs))<N:
            chosen=[i for i,x in enumerate(outputs) if len(x)<N]
            p=gpu([L+len(outputs[i])-1 for i in chosen])
            idx=torch.stack([outputs[i][-1] for i in chosen])
            nxt=self.decode(idx,p,tab if len(chosen)==16 else tab[chosen])
            for j,i in enumerate(chosen):outputs[i].append(nxt[j])
            if len(outputs[-1])%512==0:
                torch.cuda.synchronize()
                log("step",len(outputs[-1]),time.perf_counter()-t)
        ids=torch.stack([torch.stack(x) for x in outputs]).tolist()
        scheduler.accept_model_output(reqs,[None]*16,None)
        for r,row in zip(reqs,ids):
            for token in row:r.append_generated_token_id(token)
            r.num_computed_tokens=L+N-1
            scheduler.commit_computed_tokens(r,r.num_computed_tokens)
            r.mark_finished(FinishReason.LENGTH)
        scheduler.complete_requests(reqs)
        assert scheduler.cache_manager.get_total_usable_blocks()==self.pages
        assert scheduler.cache_manager.try_free_blocks(self.pages)
        assert scheduler.cache_manager.get_num_free_blocks()==self.pages
        assert all(len(r.generated_token_ids)==N for r in reqs)
        log("done",L,N,round(time.perf_counter()-t,3),ids[0][:12])
        return data,[list(r.generated_token_ids) for r in reqs]
def main():
    init()
    out=Path(sys.argv[1])
    if not rank:out.mkdir()
    cases=[tuple(map(int,x.split("x"))) for x in sys.argv[2:]]
    assert cases and all(l in (128,1024,4096) and 16<n<=l and rounds>0 for l,n,rounds in cases)
    assert len(set((l,n) for l,n,_ in cases))==len(cases)
    with torch.cuda.stream(torch.cuda.Stream()):
        engine=Engine(max(16*((l+n+63)//64) for l,n,_ in cases))
        if os.getenv("FM_EXACT_WARM")=="1":
            for l,n,_ in cases:
                engine.generate(l,min(n,32))
            log("warmup complete")
        for l,n,rounds in cases:
            for i in range(1,rounds+1):
                data,ids=engine.generate(l,n)
                if not rank:
                    (out/f"16-{l}-prompt.json").write_text(json.dumps(data))
                    (out/f"16-{l}-{n}-tokens-{i}.json").write_text(json.dumps(ids))
        torch.cuda.synchronize()
        # Free the captured RCCL work before the communicator is destroyed.
        if engine.graph is not None:
            engine.graph.reset()
            engine.graph=None
        torch.cuda.synchronize()
        dist.barrier()
        if engine.model.comm:engine.model.comm.close()
        del engine
        torch.cuda.synchronize()
        log("released")
    dist.destroy_process_group()
if __name__=="__main__":main()
