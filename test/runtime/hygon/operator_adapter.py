"""Mainline Runtime adapters. Reference adapters are supplied separately."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace


def _pin_moe_submitter():
    """Opt in to a dedicated HIP submission thread on a NUMA-local CPU.

    Set INFINILM_HYGON_MOE_SUBMIT_CPU to a CPU in the launcher's affinity
    mask. The calling thread stays pinned for subsequent graph replays.
    Existing workers retain their affinity. Leave unset for shared hosts.
    """
    requested = os.environ.get("INFINILM_HYGON_MOE_SUBMIT_CPU")
    if requested is None:
        return
    cpu = int(requested)
    allowed = os.sched_getaffinity(0)
    if cpu not in allowed:
        raise ValueError(f"MoE submit CPU {cpu} outside allowed CPUs {sorted(allowed)}")
    if allowed != {cpu}:
        os.sched_setaffinity(0, {cpu})


def prepare(case, inputs, role):
    if role != "candidate":
        raise ValueError("native adapter is candidate-only")
    import torch
    root = Path(os.environ["INFINI_HYGON_TEST_BRIDGES"])
    paths = list(root.glob("_benchmark_native*.so"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected a single _benchmark_native extension in {root}")
    spec = importlib.util.spec_from_file_location("_benchmark_native", paths[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    session = module.Session(torch.cuda.current_device())
    stream = torch.cuda.ExternalStream(session.stream)
    keep = []
    def wrap(value):
        if value is None:
            return None
        keep.append(value)
        return module.borrow(value.data_ptr(),list(value.shape),list(value.stride()),str(value.dtype),value.device.index)
    reset=lambda:None
    stateful=False
    v = inputs
    kind = case["module"]
    if kind == "moe_route":
        if v.get("num_fused_shared_experts",0) or v.get("scoring_func") != "sqrtsoftplus" or not v.get("renormalize"):
            raise NotImplementedError("route contract does not match mainline native operator")
        _pin_moe_submitter()
        weights = torch.empty((v["gating_output"].shape[0],v["topk"]), device="cuda",dtype=torch.float32)
        ids = torch.empty_like(weights,dtype=torch.int64)
        args = [wrap(t) for t in (v["gating_output"],v["correction_bias"].float(),weights,ids)]
        scale = v["routed_scaling_factor"] if v.get("apply_routed_scaling_factor_on_output") else 1.
        def run():
            session.route(*args,scale)
            return weights, ids
    elif kind == "flashmla":
        q = v["q"]
        if q.ndim != 4 or q.shape[1] != 1 or v["head_dim_v"] != 512:
            raise NotImplementedError("MLA supports one query per row and 512 head dimension")
        out = torch.empty((q.shape[0],q.shape[2],512),device="cuda",dtype=q.dtype)
        extra = v.get("extra_k_cache")
        args = [wrap(t) for t in (
            q[:,0].contiguous(),v["k_cache"].view(torch.uint8).reshape(v["k_cache"].shape[0],-1),
            v["indices"].reshape(q.shape[0],-1).int().contiguous(),v["topk_length"].reshape(-1).int().contiguous(),
            v["attn_sink"],None if extra is None else extra.view(torch.uint8).reshape(extra.shape[0],-1),
            None if extra is None else v["extra_indices_in_kvcache"].reshape(q.shape[0],-1).int().contiguous(),
            None if extra is None else v["extra_topk_length"].reshape(-1).int().contiguous())]
        target = wrap(out)
        def run():
            session.mla(*args,0 if extra is None else extra.shape[1],v["softmax_scale"],target)
            return out[:,None]
    elif kind == "mamba_path":
        conv,scan=v["conv"],v["scan"]
        initial_conv=conv["state"].clone();initial_scan=scan["state"].clone()
        stateful=True
        def reset():
            conv["state"].copy_(initial_conv);scan["state"].copy_(initial_scan)
        out=torch.empty_like(conv["x"]);conv_out=torch.empty_like(out)
        ids=torch.arange(out.shape[0],device="cuda",dtype=torch.int32)
        ca=[wrap(t) for t in (conv["x"],conv["weight"],conv["state"],conv["bias"],ids,conv_out)]
        sa=[wrap(t) for t in (out,conv_out,scan["dt"],scan["b"],scan["c"],scan["a_log"],scan["d"],scan["gate"],scan["dt_bias"],scan["state"])]
        def run():
            session.conv(*ca);session.scan(*sa)
            return dict(conv=conv_out,out=out,conv_state=conv["state"],ssm_state=scan["state"])
    elif kind == "attention":
        q=v["q"];k=v["k_cache"];values=v["v_cache"]
        out=torch.empty_like(q)
        args=[wrap(t) for t in (q,k,values,v["table"],v["lens"],v["cu"])]
        target=wrap(out)
        def run():
            session.attention(*args,v["scale"],target)
            return out
    elif kind == "int8_quant":
        x=v["x"].contiguous()
        q=torch.empty_like(x,dtype=torch.int8)
        scales=torch.empty((x.shape[0],1),device="cuda",dtype=torch.float32)
        args=[wrap(t) for t in (x,q,scales)]
        def run():
            session.quant(*args)
            return q,scales
    elif kind == "matmul":
        x=v["x"].contiguous(); weight=v["weight"].contiguous()
        out=torch.empty((x.shape[0],weight.shape[0]),device="cuda",dtype=x.dtype)
        args=[wrap(t) for t in (x,weight,out)]
        def run():
            session.gemm(*args)
            return out
    elif kind == "int8_linear":
        if v.get("bias") is not None or v["strategy"]!=1:
            raise NotImplementedError("linear adapter supports unbiased per-channel W8A8 strategy 1 only")
        x=v["x"].contiguous()
        if v.get("input_quant_args") is not None:
            q,scales=v["input_quant_args"];quant_args=None
        else:
            q=torch.empty_like(x,dtype=torch.int8)
            scales=torch.empty((x.shape[0],1),device="cuda",dtype=torch.float32)
            quant_args=[wrap(t) for t in (x,q,scales)]
        weight=v["weight"].T.contiguous()
        out=torch.empty((x.shape[0],weight.shape[0]),device="cuda",dtype=x.dtype)
        args=[wrap(t) for t in (q,scales,weight,v["weight_scale"].reshape(-1,1),out)]
        def run():
            if quant_args is not None:session.quant(*quant_args)
            session.i8gemm(*args)
            return out
    elif kind == "int8_gemm":
        if v.get("bias") is not None:
            raise NotImplementedError("bias contract needs a dedicated adapter")
        weight=v["weight"].T.contiguous()
        out=torch.empty((v["x_q"].shape[0],weight.shape[0]),device="cuda",dtype=v["out_dtype"])
        args=[wrap(t) for t in (v["x_q"],v["x_scale"],weight,v["weight_scale"].reshape(-1,1),out)]
        def run():
            session.i8gemm(*args)
            return out
    else:
        raise NotImplementedError(f"Mainline native adapter unavailable for {kind}")
    torch.cuda.synchronize()
    return SimpleNamespace(run=run, reset=reset, stream=stream, owners=keep,
        provenance={"implementation":str(paths[0]),"native_sources":[str(Path(__file__).with_name("operator_bridge.cpp"))],
                    "source_root":os.environ.get("INFINI_SRC"),"stateful":stateful})
