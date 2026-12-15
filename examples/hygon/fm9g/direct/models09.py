"""Local checkpoint views. Never execute code from downloaded model repositories."""
import os,json,hashlib
from pathlib import Path
ROOT=Path(os.environ.get('MODELS09',Path.home()/'models'))
QW=Path(os.environ['FM_SRC'])
MODELS={'fm9g':QW}
def read(p):return json.loads(p.read_text(encoding="utf8"))
def save(p,v):
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    t.replace(p)
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def require(b,m):
    if not b:raise ValueError(str(m))
def link(src,dst):
    if not dst.is_symlink():dst.symlink_to(src.resolve())
    require(dst.resolve()==src.resolve() and src.is_file(),str(src))

def prepare(key,engine,dtype,root):
    store=Path(os.environ['FM_CACHE'])
    cfg=read(store/'config.json') if engine=='vllm' else read(QW/'config.json')
    cfg.pop('auto_map',None)
    dest=root/f'{engine}-{key}-{dtype}'
    dest.mkdir(parents=True,exist_ok=True)
    path=QW/'pytorch_model.bin.partial'
    require(path.stat().st_size==161629488798,'unexpected weight size')
    link(path,dest/'pytorch_model.bin')
    for name in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json'):link(store/'fm_tokenizer'/name,dest/name)
    cfg.update(dtype=dtype,torch_dtype=dtype)
    save(dest/'config.json',cfg)
    return dest
