"""Hygon single-device VideoNSA inference configuration."""
def boot(root):
    from infinilm import LLM
    return LLM(model_path=str(root),dtype="bfloat16",device="hygon",tensor_parallel_size=1,
       cache_type="paged",attn_backend="paged-attn",max_batch_size=16,max_tokens=67000,
       num_blocks=560,block_size=256,max_cache_len=8704,weight_load_mode="sync",
       enable_graph=False,enable_prefix_caching=False,temperature=0.,top_k=1)
