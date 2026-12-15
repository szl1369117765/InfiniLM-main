"""Cold load excluded. All timed calls include queue, prefill, decode and returning IDs."""
import os,sys,time,argparse,math,traceback
from pathlib import Path
from unittest.mock import patch
from models09 import prepare,require,save,read,sha,QW
from inputs09 import prompts,CASES,DTYPES,digest

def init_vllm(model,dtype,out):
    import torch
    from vllm import LLM,SamplingParams
    eng=LLM(model=str(model),skip_tokenizer_init=True,generation_config='vllm',dtype=dtype,tensor_parallel_size=8,max_model_len=8192,
        max_num_batched_tokens=4096,max_num_seqs=16,gpu_memory_utilization=.96,
        enable_prefix_caching=False,enforce_eager=False,disable_log_stats=True,seed=50128,
        compilation_config={'cudagraph_capture_sizes':[1,2,4,8,16],'max_cudagraph_capture_size':16},
        profiler_config={'profiler':'torch','torch_profiler_dir':str(out/'trace')})
    cfg=eng.llm_engine.vllm_config
    require(cfg.model_config.dtype==getattr(torch,dtype),cfg.model_config.dtype)
    cache=cfg.cache_config
    print('CACHE',cache,flush=True)
    cap=cache.kv_cache_size_tokens or (cache.num_gpu_blocks*cache.block_size)
    require(cap>=65536,('vLLM cache below required 65536 tokens',cap))
    split=8 if cap<131072 else 16
    config=dict(max_batch=16,capacity=cap,blocks=cache.num_gpu_blocks,page=cache.block_size,large_batch=split,
                dtype=str(cfg.model_config.dtype),memory_fraction=.96)
    def call(ts,n):
        params=SamplingParams(temperature=0.,ignore_eos=True,max_tokens=n,seed=50128,detokenize=False)
        outputs=eng.generate([dict(prompt_token_ids=t) for t in ts],params,use_tqdm=False)
        return [list(r.outputs[0].token_ids) for r in outputs]
    def trace():
        eng.start_profile()
        try:call(prompts(4,128),3)
        finally:eng.stop_profile()
    return config,call,trace,lambda:None

def init_infini(model,dtype,out,split):
    import torch
    import _infinilm
    from infinilm import LLM,SamplingParams,modeling_utils
    from infinilm.llm.request import InferenceRequest
    from infinilm._core.utils import to_torch_dtype
    lib=Path(os.environ['IND09_LIB']).resolve()
    libraries={Path(r.split()[-1]).resolve() for r in Path('/proc/self/maps').read_text().splitlines()
               if 'libinfiniops.so' in r and r.split()[-1].startswith('/')}
    require(libraries=={lib},libraries)
    mod=Path(_infinilm.__file__).resolve()
    require(mod.parent==lib.parent,mod)
    require(os.environ['INFINILM_REQUIRE_DEVICE_GRAPH']=='1','device graph is mandatory')
    # Use the same partition as vLLM. Restrict the short graph to a dedicated process.
    blocks=32 if os.environ.get('FM_SET')=='short' else split*32
    options=dict(model_path=str(model),device='hygon',pre_transpose=True,dtype=dtype,tensor_parallel_size=8,
        cache_type='paged',max_batch_size=16,max_tokens=4096,num_blocks=blocks,
        block_size=256,max_cache_len=8192,enable_graph=True,attn_backend='paged-attn',
        enable_prefix_caching=False,temperature=1.,top_k=1,top_p=1.)
    peer=None
    if os.getenv('IND09_USE_PEER')=='1':
        import ctypes
        peer=ctypes.CDLL(str(lib.parent/'libq9collective.so'))
        require(peer.q9tp_init()==0 and peer.q9tp_active()==1,'TP8 peer setup')
    if dtype=='bfloat16':
        eng=LLM(**options)
    else:
        old=modeling_utils._load_checkpoint_shard
        def read_torch(*args,**kw):return old(*args,**dict(kw,raw=False))
        threads=torch.get_num_threads()
        try:
            torch.set_num_threads(8)
            with patch.object(modeling_utils,'_load_checkpoint_shard',read_torch):eng=LLM(**options)
        finally:torch.set_num_threads(threads)
    effective=to_torch_dtype(eng.engine.model_runner.model_engine.dtype)
    require(effective==getattr(torch,dtype),effective)
    config=dict(max_batch=16,capacity=blocks*256,blocks=blocks,page=256,large_batch=split,
                dtype=str(effective),peer=peer is not None,peer_sha256=sha(lib.parent/'libq9collective.so') if peer is not None else None,
                library_sha256=sha(lib),module_sha256=sha(mod))
    serial=0
    def call(ts,n):
        nonlocal serial
        if os.getenv('FM_SHORT_256'):
            require(dtype=='bfloat16' and len(ts)<=16 and all(len(t)+n<=256 for t in ts),'special kernel guard')
        requests=[]
        params=SamplingParams(temperature=1.,top_k=1,top_p=1.,max_tokens=n,
                              ignore_eos=True,seed=50128,do_sample=False)
        for t in ts:
            serial+=1
            req=InferenceRequest(request_id=f'q9-{serial}',prompt_token_ids=list(t),
                                 sampling_params=params,eos_token_ids=eng.engine.eos_token_ids)
            eng.engine.add_request(req)
            requests.append(req)
        for i in range(len(ts)*(n+2)+32):
            if all(req.is_finished() for req in requests):
                return [list(req.generated_token_ids) for req in requests]
            # The request set is finite and fits in KV. Prefill all admitted
            # requests first, then replay a single batch size until all finish.
            eng.engine.scheduler._last_batch_was_prefill=False
            eng.engine.step()
            if i==20 and n>=64:
                lens=[len(req.generated_token_ids) for req in requests]
                require(len(set(lens))==1 and min(lens)>0,('partial batch',lens))
        raise RuntimeError('incomplete generation')
    def trace():
        outpath=out/'trace'
        outpath.mkdir(exist_ok=True)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            call(prompts(4,128),3)
        prof.export_chrome_trace(str(outpath/'infini.json.gz'))
    def close():
        if peer is not None:require(peer.q9tp_check()==0,'TP8 peer synchronization failure')
        eng.close()
    return config,call,trace,close

def run(a):
    import torch
    require(torch.cuda.device_count()==8,'8 HCU devices required')
    root=a.out.resolve()
    out=root/f'{a.engine}-{a.dtype}'
    out.mkdir(exist_ok=True,parents=True)
    model=prepare('fm9g',a.engine,a.dtype,root/'models')
    state=dict(engine=a.engine,dtype=a.dtype,checkpoint=QW.name,status='loading',cases={},
               seed=50128,tp=8,smoke=a.smoke,config_sha256=sha(model/'config.json'))
    def log(msg):
        state['status']=msg
        save(out/'model.json',state)
        print(time.strftime('%F %T'),a.engine,a.dtype,msg,flush=True)
    log('loading')
    t=time.perf_counter()
    if a.engine=='vllm':
        cfg,call,trace,close=init_vllm(model,a.dtype,out)
    else:
        baseline=root/f'vllm-{a.dtype}'/'model.json'
        split=read(baseline)['config']['large_batch']
        cfg,call,trace,close=init_infini(model,a.dtype,out,split)
    state.update(config=cfg,loading_s=time.perf_counter()-t)
    log('loaded')
    try:
        vocab=read(QW/'config.json')['vocab_size']
        def generate(ts,n,sub):
            require(n>0 and all(0<len(row)<=8192-n for row in ts),'out of range')
            generated=[]
            start=time.monotonic_ns()
            for i in range(0,len(ts),sub):generated.extend(call(ts[i:i+sub],n))
            stop=time.monotonic_ns()
            generate.clock=(start,stop)
            elapsed=(stop-start)*1e-9
            require(len(generated)==len(ts) and all(len(t)==n and all(0<=v<vocab for v in t)
                                                   for t in generated),'output length or token range')
            return generated,elapsed
        try:generate([[1]],8192,1)
        except ValueError:state['rejected_oversize']=True
        else:raise RuntimeError('invalid request accepted')
        short=os.environ['FM_SET']=='short'
        for b,l,n in ([(4,128,4),(16,128,8)] if short else [(4,128,4),(16,128,8),(4,1024,4)]):
            ts=prompts(b,l)
            gen,elapsed=generate(ts,n,b)
            print('warm',b,l,n,elapsed,gen[0][:8],flush=True)
        # Compile the same full short generation on both engines before measuring it.
        # Keep both timing records separate from the five consecutive acceptance samples.
        state['full_warmups']=[]
        # Use identical preheating in the paired engines for each precision.
        for j in range(2 if a.dtype=='float16' else 0):
            result,sec=generate(prompts(16,128),128,16)
            state['full_warmups'].append(dict(seconds=sec,output_hash=digest(result)))
            print('warm-full 16 128',j+1,sec,flush=True)
        log('warm')
        order=[z for z in CASES if (z==(16,128))==short]
        if a.smoke:order=order[:1]
        for b,l in order:
            sub=cfg['large_batch'] if (b,l)==(16,4096) else b
            ts=prompts(b,l)
            key=f'{b}-{l}'
            entry=dict(batch=b,length=l,sub=sub,input_hash=digest(ts),rounds=[])
            state['cases'][key]=entry
            save(out/(key+'-prompt.json'),ts)
            log('begin '+key)
            if os.getenv('WXY_RUN') and not a.smoke:
                begin=time.monotonic_ns()
                entry['warmups']=[]
                while time.monotonic_ns()-begin<5_000_000_000:
                    _,s=generate(ts,l,sub)
                    entry['warmups'].append(s)
            for j in range(1 if a.smoke else 5):
                result,sec=generate(ts,l,sub)
                rate=b*l/sec
                token_file=f'{key}-tokens-{j+1}.json'
                save(out/token_file,result)
                entry['rounds'].append(dict(start_ns=generate.clock[0],end_ns=generate.clock[1],seconds=sec,rate=rate,output_hash=digest(result),
                                            first=[r[0] for r in result],file=token_file))
                log(f'{key} #{j+1} {sec:.4f} s {rate:.2f} tok/s')
            if a.pilot:break
        log('profiling')
        if not a.smoke:trace()
    finally:close()
    log('completed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('engine',choices=['vllm','infini'])
    p.add_argument('dtype',choices=DTYPES)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--pilot',action='store_true')
    run(p.parse_args())
