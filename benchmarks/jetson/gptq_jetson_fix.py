"""Import GPTQModel on the Jetson without its import-time cuSOLVER warm-up.

When GPTQModel 4.2.5 is imported, gptqmodel/quantization/gptq.py runs torch.linalg.cholesky once on the GPU
("warm-up" for the quantization code). On the Jetson this fails, because the Jetson PyTorch build expects a newer
cuSOLVER than the one of JetPack's CUDA 12.6 (undefined symbol cusolverDnXsyevBatched_bufferSize). The LLM
environment without GPTQModel has the same problem, but the benchmarks never call torch.linalg.cholesky.

Running a model that is already quantized (inference) does not need Cholesky, so this module replaces
torch.linalg.cholesky only while GPTQModel is imported and puts the original function back right after.

GPTQModel also sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True when it is imported. If PYTORCH_CUDA_ALLOC_CONF
was already set before (run_jetson.sh sets expandable_segments:False on the Orin Nano, the PyTorch default), that
value is kept.

Import this module before Transformers loads a GPTQ checkpoint:

    import benchmarks.jetson.gptq_jetson_fix  # noqa: F401  (must come before from_pretrained of a GPTQ model)
"""
import os

import torch

_alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
_real_cholesky = torch.linalg.cholesky
torch.linalg.cholesky = lambda A, *args, **kwargs: A      # only GPTQModel's warm-up calls it during the import
try:
    import gptqmodel  # noqa: F401
finally:
    torch.linalg.cholesky = _real_cholesky

if _alloc_conf is not None and os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != _alloc_conf:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = _alloc_conf
    try:
        torch.cuda.memory._set_allocator_settings(_alloc_conf)
    except Exception as e:  # the environment variable alone is enough if CUDA was not used yet
        print(f"gptq_jetson_fix: _set_allocator_settings not applied ({type(e).__name__}: {e})", flush=True)
print(f"gptq_jetson_fix: PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}", flush=True)
