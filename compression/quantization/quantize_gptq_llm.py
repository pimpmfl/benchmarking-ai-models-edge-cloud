#!/usr/bin/env python3
"""3-bit GPTQ quantization of the LLMs with GPTQModel 4.2.5.

Calibration data: the first documents of the C4 training file ``en/c4-train.00001-of-01024.json.gz``.
The quantized checkpoint is saved as ``<output-dir>/<org>/<model>-gptqmodel-3bit`` and loaded by the
benchmarks with ``--variant q3`` (Transformers + Optimum, no quantization_config passed).

Defaults: bits 3, group size 128, desc_act False, act_group_aware True, 512 calibration documents,
batch size 1. ``--desc-act --no-act-group-aware`` switches to desc_act True and act_group_aware False.

Needs GPTQModel and Optimum (see the README).

    python compression/quantization/quantize_gptq_llm.py --models meta-llama/Llama-3.2-1B-Instruct
"""
import argparse
import gc
import traceback


def cleanup():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", required=True, help="Hugging Face IDs")
    p.add_argument("--output-dir", default="checkpoints/gptq", help="default: checkpoints/gptq")
    p.add_argument("--calibration-samples", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--desc-act", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--act-group-aware", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)

    from datasets import load_dataset
    from gptqmodel import GPTQModel, QuantizeConfig

    samples = args.calibration_samples
    print("Loading calibration dataset...", flush=True)
    calibration_dataset = load_dataset(
        "allenai/c4",
        data_files="en/c4-train.00001-of-01024.json.gz",
        split="train"
    ).select(range(samples))["text"]
    print(f"Calibration samples: {len(calibration_dataset)}", flush=True)

    quant_config = QuantizeConfig(bits=3, group_size=128, desc_act=args.desc_act,
                                  act_group_aware=args.act_group_aware)

    for model_name in args.models:
        quant_path = f"{args.output_dir}/{model_name}-gptqmodel-3bit"
        print(f"\n=== Starting: {model_name} ===", flush=True)
        try:
            model = GPTQModel.load(model_name, quant_config)

            model.quantize(calibration_dataset, batch_size=args.batch_size, auto_gc=True)
            print("Quantization finished.", flush=True)

            model.save(quant_path)
            print(f"Model saved to: {quant_path}", flush=True)

            del model
            cleanup()
        except Exception as e:
            print(f"FAILED for {model_name}: {e}", flush=True)
            traceback.print_exc()
            cleanup()
            raise


if __name__ == "__main__":
    main()
