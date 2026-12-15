"""Deterministic token ID inputs shared by InfiniLM and vLLM."""
import hashlib,json
from functools import lru_cache
from models09 import QW,read,require
CASES=[(4,1024),(4,4096),(16,128),(16,1024),(16,4096)]
DTYPES=['bfloat16','float16']
def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
@lru_cache(1)
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(QW/'tokenizer.json'))
@lru_cache(128)
def ids(row,n):
    enc=lambda text:tokenizer().encode(text,add_special_tokens=False).ids
    start=enc(f'<|im_start|>user\n第{row+1}组数据。')
    body=enc(f'测站{row+1}按小时采集风速、湿度和气温，质控人员核对记录后再汇总日平均值。')
    end=enc(f'\n请用中文列出气象观测数据质量检查的步骤。从数字1开始编号，每步给出一个例子。<|im_end|>\n<|im_start|>assistant\n')
    pad=n-len(start)-len(end)
    require(pad>=0,n)
    return start+(body*(pad//len(body)+1))[:pad]+end
def prompts(b,n):
    rows=[ids(i,n) for i in range(b)]
    require(all(len(t)==n for t in rows) and len(set(map(tuple,rows)))==b,(b,n))
    return rows
