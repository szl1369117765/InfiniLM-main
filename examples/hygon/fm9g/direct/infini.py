"""Resolve the tokenizer only. InfiniLM still receives model_type=fm9g7b."""
import os,sys,runpy,json
from pathlib import Path
from unittest.mock import patch
from infinilm.processors import AutoInfinilmProcessor
from infinilm.processors.basic_llm_processor import BasicLLMProcessor

def processor(path, **kw):
    cfg=json.loads((Path(path)/'config.json').read_text())
    assert cfg['model_type']=='fm9g7b'
    p=BasicLLMProcessor(str(Path(os.environ['FM_CACHE'])/'fm_tokenizer'))
    assert len(p.get_tokenizer())==73448
    return p

if __name__=='__main__':
    assert sys.argv[2]=='infini'
    with patch.object(AutoInfinilmProcessor,'from_pretrained',side_effect=processor):
        runpy.run_path(str(Path(__file__).with_name('compare.py')),run_name='__main__')
