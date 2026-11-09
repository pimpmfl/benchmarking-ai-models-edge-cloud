"""Helpers shared by the benchmark scripts."""
import logging
import warnings

# bitsandbytes LLM.int8() (variant q8) casts BF16/FP32 inputs to FP16 and reports this in the forward pass of every
# 8-bit layer ("MatMul8bitLt: inputs will be cast from ... to float16 during quantization"). Since bitsandbytes 0.50
# the message is logged for every call, which floods the output. The cast is expected, so the message is not shown
# (older bitsandbytes versions issue it as a Python warning instead).
_MATMUL8BIT_CAST = "MatMul8bitLt: inputs will be cast"
logging.getLogger("bitsandbytes.autograd._functions").addFilter(
    lambda record: not str(record.msg).startswith(_MATMUL8BIT_CAST))
warnings.filterwarnings("ignore", message=_MATMUL8BIT_CAST)


def check_visible_gpus(num_gpus):
    """Stop if the number of GPUs on the command line differs from the number of GPUs the process can see.

    The models are spread over all visible GPUs, so the number only fits the output folder (``<num_gpus>x<gpu>``)
    if exactly these GPUs are visible (``CUDA_VISIBLE_DEVICES``).
    """
    import sys
    import torch
    visible = torch.cuda.device_count()
    if num_gpus != visible:
        example = ",".join(str(i) for i in range(max(num_gpus, 1)))
        sys.exit(f"error: {num_gpus} GPU(s) given on the command line, but {visible} visible. Make exactly "
                 f"{num_gpus} GPU(s) visible, e.g. CUDA_VISIBLE_DEVICES={example}")


def end_process(exit_code=0):
    """End the process right away, without Python's shutdown phase (called at the end of the speech and VLM scripts).

    When a large Parquet file is streamed (LibriSpeech, VQAv2), pyarrow can still be downloading the next part of
    it in a background thread when the benchmark is done. If Python shuts down during such a download, the
    process aborts with "Fatal Python error: PyGILState_Release ...". All result files are closed at this point,
    so the shutdown phase is skipped.
    """
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
