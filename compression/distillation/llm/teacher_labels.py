#!/usr/bin/env python3
"""Step 1 of the LLM distillation: answers of the teacher (Meta-Llama-3-70B-Instruct) for SQuAD.

The teacher answers the first 50,000 questions of the SQuAD v1.1 training split with vLLM (BF16,
tensor parallelism over 4 GPUs, temperature 0, at most 50 new tokens). Prompt and answer of every
question are written to a JSONL file ({"instruction": ..., "teacher_label": ...}), which is the
training data of ``train_student.py``.

Needs vLLM (see the README).

    python compression/distillation/llm/teacher_labels.py --output kd_data/squad_teacher_answers.jsonl
"""
import argparse
import json
import os


def build_prompt(item):
    """Llama 3 chat format with the short-phrase instruction of the benchmark."""
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        f"Context:\nAnswer with a SHORT PHRASE copied from the context. "
        f"Output ONLY the phrase (no extra words, no punctuation). "
        f"Context: {item['context']}\nQuestion: {item['question']}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--teacher", default="meta-llama/Meta-Llama-3-70B-Instruct")
    p.add_argument("--samples", type=int, default=50000, help="first N questions of the SQuAD training split")
    p.add_argument("--tensor-parallel-size", type=int, default=4)
    p.add_argument("--output", default="kd_data/squad_teacher_answers.jsonl")
    args = p.parse_args(argv)

    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    dataset = load_dataset("rajpurkar/squad", split=f"train[:{args.samples}]")

    llm = LLM(model=args.teacher, dtype="bfloat16", tensor_parallel_size=args.tensor_parallel_size)
    sampling_params = SamplingParams(temperature=0, max_tokens=50)  # greedy

    prompts = [build_prompt(item) for item in dataset]
    outputs = llm.generate(prompts, sampling_params)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        for i, output in enumerate(outputs):
            f.write(json.dumps({
                "instruction": prompts[i],
                "teacher_label": output.outputs[0].text.strip(),
            }) + "\n")


if __name__ == "__main__":
    main()
