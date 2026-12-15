import os,shutil,json
from pathlib import Path
src=Path(os.environ['FM_SRC'])
dest=Path(os.environ['FM_CACHE'])
tok=dest/'fm_tokenizer'
tok.mkdir(exist_ok=True,parents=True)
for n in ['tokenizer.json','special_tokens_map.json','added_tokens.json','generation_config.json']:
    if not (tok/n).exists():(tok/n).symlink_to(src/n)
cfg=json.loads((src/'tokenizer_config.json').read_text())
cfg.pop('auto_map',None)
cfg.update(tokenizer_class='TokenizersBackend',model_max_length=32768)
(tok/'tokenizer_config.json').write_text(json.dumps(cfg,ensure_ascii=False))
