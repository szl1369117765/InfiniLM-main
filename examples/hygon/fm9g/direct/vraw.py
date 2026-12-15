"""Direct FM9G load. Spawned worker entry runs the same module under __mp_main__."""
import os,sys,torch,runpy,time,json
from pathlib import Path
src=(Path(os.environ['FM_SRC'])/'pytorch_model.bin.partial').resolve()
orig=torch.load
def mapped(file,*args,**kw):
    if isinstance(file,(str,os.PathLike)) and Path(file).resolve()==src:
        assert src.stat().st_size==161629488798
        kw.update(weights_only=True,mmap=True,map_location='cpu')
        state=orig(file,*args,**kw)
        assert len(state)==963 and all(t.dtype==torch.bfloat16 for t in state.values())
        print('FM9G_MAPPED',os.getpid(),len(state),src,flush=True)
        return state
    return orig(file,*args,**kw)
torch.load=mapped
if __name__=='__main__':
    path=Path(os.environ['FM_CACHE'])
    cfg=json.loads((src.parent/'config.json').read_text())
    cfg.pop('auto_map',None)
    cfg.update(model_type='qwen2',architectures=['Qwen2ForCausalLM'],use_sliding_window=False,attention_bias=True)
    (path/'config.json').write_text(json.dumps(cfg,indent=2))
    from compare import run
    import argparse
    run(argparse.Namespace(out=Path(sys.argv[1]),engine="vllm",dtype=sys.argv[3],pilot=False,smoke="--smoke" in sys.argv))
