# Benchmarking LLMs, VLMs and Speech Models on the Edge-Cloud Continuum

Scripts that measure latency, power, memory and accuracy of large language models (LLMs),
vision-language models (VLMs) and speech recognition models on discrete NVIDIA GPUs (e.g. RTX 2070,
RTX 4090, L40S, A100) and NVIDIA Jetson devices (Orin Nano, Orin NX), uncompressed and compressed with
quantization, pruning and knowledge distillation. Written for the bachelor thesis _Benchmarking and A
Comparative Study of LLM Models and Compressed Architectures on the Edge-Cloud Continuum_ (University
of Innsbruck).

**Contents:**
[Quick start](#quick-start) ·
[Repository layout](#repository-layout) ·
[How a benchmark run works](#how-a-benchmark-run-works) ·
[Running the benchmarks](#running-the-benchmarks) ·
[Output files](#output-files) ·
[Compression](#compression) ·
[Environments](#environments) ·
[Notes](#notes) ·
[License](#license)

## Quick start

Linux with an NVIDIA GPU, Python 3.12 and [uv](https://docs.astral.sh/uv/). All scripts are started
from the repository root.

```
git clone https://github.com/pimpmfl/benchmarking-ai-models-edge-cloud.git && cd benchmarking-ai-models-edge-cloud
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install transformers accelerate bitsandbytes datasets psutil
export HF_TOKEN=...      # only for gated models such as Llama (accept the license on Hugging Face first)

# one SQuAD question, Qwen2.5-1.5B-Instruct with 4-bit weights on one GPU called "4090" in the output folder
python benchmarks/gpu/llm_benchmark.py 1 4090 --variant q4 --models Qwen/Qwen2.5-1.5B-Instruct --samples 1
```

The results are in `results/llm/Qwen2.5-1.5B-Instruct/q4/1x4090/` (see [Output files](#output-files)).
VLMs and speech models work the same way with their own scripts and environments
(see [Environments](#environments)):

```
python benchmarks/gpu/vlm_benchmark.py 1 4090 --model internvl3-9b --variant q4 --samples 1
python benchmarks/gpu/speech_benchmark.py 1 4090 --model speecht5 --variant q0 --samples 1
```

## Repository layout

```
benchmarks/
  gpu/
    llm_benchmark.py            LLMs on GPUs: SQuAD v1.1, exact match (EM)
    vlm_benchmark.py            VLMs on GPUs: VQAv2, soft accuracy
    speech_benchmark.py         speech recognition on GPUs: LibriSpeech, word error rate (WER)
  jetson/
    llm_benchmark.py            LLMs on the Jetson Orin Nano / Orin NX
    speech_benchmark.py         speech recognition on the Jetson devices
    vlm_benchmark.py            R-4B on the Jetson devices (does not fit into the Orin Nano, see the file)
    run_jetson.sh               runs all Jetson benchmarks on one device
    gptq_jetson_fix.py          imports GPTQModel without its cuSOLVER warm-up (3-bit LLMs on the Jetson devices)
  common/
    llm_utils.py                LLM timing, KV cache measurement, EM, CSV logging
    vlm_utils.py                VQA prompt, soft accuracy, CSV logging, precision and weight size
    speech_utils.py             speech timing and the benchmark loop of all speech models
    data.py                     loading the first N rows of a dataset (streaming or download)
    resources_logger.py         nvidia-smi + psutil logger (GPUs)
    resources_logger_jetson.py  tegrastats + psutil logger (Jetson devices)
  models/
    speech.py                   SpeechT5, SeamlessM4T v2, Qwen2-Audio: classes, inputs, decoding, token limits
    vlm_internvl.py             InternVL3-9B/38B/78B-Instruct and SAIL-VL-1d6-8B
    vlm_ovis.py                 Ovis2-16B
    vlm_r4b.py                  R-4B
compression/
  quantization/
    quantize_gptq_llm.py        3-bit GPTQ quantization of the LLMs (GPTQModel)
  pruning/
    prune_llm.py                width pruning of the LLMs (OptiPFair, GLU MLP blocks)
    prune_phi3.py               the same for Phi-3-mini-4k-instruct (fused MLP matrix)
    prune_internvl3.py          language model of InternVL3-9B/38B/78B-Instruct
    prune_sail_vl.py            language model of SAIL-VL-1d6-8B
    prune_ovis2.py              language model of Ovis2-16B
    prune_r4b.py                language model of R-4B
    prune_qwen2_audio.py        language model of Qwen2-Audio-7B-Instruct
    prune_speecht5.py           depth pruning of SpeechT5
    prune_seamless_m4t.py       depth pruning of SeamlessM4T v2
    common.py                   command-line options and helpers of the pruning scripts
  distillation/
    llm/teacher_labels.py       step 1: teacher answers (Meta-Llama-3-70B-Instruct, vLLM) for SQuAD
    llm/train_student.py        step 2: LoRA fine-tuning of a student (Unsloth, TRL)
    llm/merge_checkpoints.py    merges the checkpoints of single epochs into full models
    vlm/teacher_labels.py       step 1: teacher answers (InternVL3-78B-Instruct) for VQAv2
    vlm/internvl3_9b/           step 2+3 for InternVL3-9B-Instruct (official InternVL training code)
    vlm/r4b/                    step 2+3 for R-4B (Transformers Trainer + PEFT)
requirements.txt                package versions of the LLM and speech environment
requirements-vlm.txt            package versions of the VLM environment (InternVL3, SAIL-VL, Ovis2)
requirements-r4b.txt            package versions of the R-4B environment
requirements-gptq.txt           package versions of the 3-bit GPTQ environment
```

Every script starts with a docstring that describes its settings and gives examples; `--help` lists
the options.

## How a benchmark run works

For every model, variant and setup, a benchmark script:

1. loads the model (with the quantization of the variant, if any) and writes its precision and weight
   size to the log file
2. loads the first `--samples` rows of the dataset (default 100): SQuAD v1.1 validation (LLMs),
   VQAv2 validation (VLMs) or LibriSpeech clean validation (speech)
3. runs a warm-up generation on the first sample
4. for every sample:
   - measures the KV cache with one prefill forward pass (LLMs, VLMs)
   - measures the TTFT: duration of a `generate` call with one new token
   - measures the TTST: duration of a `generate` call with two new tokens minus the TTFT (separate calls)
   - generates the answer with the token limit of the model type and measures the inference time and
     the tokens per second, while the resource logger samples power, GPU utilization, GPU memory, CPU
     utilization and RSS about once per second
   - scores the answer: SQuAD EM (LLMs; a leading "Answer:" is removed first), VQAv2 soft accuracy
     min(1, matches/3) (VLMs) or WER (speech)
5. writes the mean accuracy to the log file

LLMs answer greedily; the timed answers of the VLMs and speech models are sampled with temperature 0.2
and top-p 0.9. On the GPUs, the logger reads `nvidia-smi` and runs only during the timed answers. On the
Jetson devices, it reads `tegrastats` (power of the whole module `VDD_IN`, RAM of the whole device) and
runs over the whole question loop of a model.

## Running the benchmarks

The two positional arguments are the number of GPUs and the GPU name used in the output folder
(`1 L40S`, `4 2070`, `1 NanoOrin`, ...). The scripts do not choose the GPUs themselves: a model is spread over
all GPUs the process can see. Make exactly these GPUs visible, e.g. `CUDA_VISIBLE_DEVICES=0,1,2,3` for
`4 L40S`; the GPU scripts stop with an error if the number differs from the number of visible GPUs.

If a run fails, the error is written to its log file and the script ends with exit code 1 (the LLM scripts
first run the remaining models of `--models`).

### Variants

| variant | LLMs                                                                     | VLMs                                                            | speech models                                 |
| ------- | ------------------------------------------------------------------------ | --------------------------------------------------------------- | --------------------------------------------- |
| `q0`    | uncompressed (BF16 on GPUs with compute capability >= 8, otherwise FP16) | uncompressed (same rule; R-4B always FP32)                      | uncompressed, loaded without a dtype argument |
| `q8`    | bitsandbytes LLM.int8()                                                  | same                                                            | same                                          |
| `q4`    | bitsandbytes NF4, double quantization                                    | same                                                            | same                                          |
| `q3`    | GPTQ checkpoint from `quantize_gptq_llm.py`, passed with `--models`      | HQQ 3-bit, group size 128, applied when loading                 | –                                             |
| pruned  | `pruning`, checkpoint from `compression/pruning`                         | `p10`, `p20`, `p30` + `--model-path`                            | `p10`, `p20`, `p30` + `--model-path`          |
| `kd`    | merged student from `compression/distillation/llm`                       | InternVL3-9B-Instruct and R-4B, merged student + `--model-path` | –                                             |

On the Jetson devices, the LLMs and speech models are loaded in FP16.

### Options

| option                                                                    | meaning                                                                                                                |
| ------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `--variant`                                                               | see the table above                                                                                                    |
| `--samples N`                                                             | number of questions or recordings (default 100)                                                                        |
| `--max-new-tokens N`                                                      | token limit of the timed answers (defaults: LLMs 256, VLMs 32, SpeechT5 128, SeamlessM4T v2 and Qwen2-Audio 32)        |
| `--no-streaming`                                                          | LLMs and VLMs: download the whole dataset split first (default: streaming)                                             |
| `--models` (LLMs, one or more), `--model` + `--model-path` (VLMs, speech) | Hugging Face ID or local checkpoint folder                                                                             |
| `--output-root`, `--label`, `--output-name`                               | folders of the results (see [Output files](#output-files))                                                             |
| `--visible-gpus-only` (`gpu/llm_benchmark.py`)                            | log only the GPUs listed in `CUDA_VISIBLE_DEVICES` (for machines where `nvidia-smi` shows more GPUs than the run uses) |
| `--log-nvidia-smi` (`gpu/vlm_benchmark.py`)                               | write the `nvidia-smi` output to the log file before loading (InternVL3, SAIL-VL)                                      |
| `--sleep-between-models N` (`jetson/llm_benchmark.py`)                    | wait N seconds after each model, so that the memory is released (default 0)                                            |

The datasets are streamed: SQuAD v1.1 (`rajpurkar/squad`), VQAv2 (`lmms-lab/VQAv2`) and LibriSpeech
(`openslr/librispeech_asr`). Only the rows that are used are downloaded, so a test with `--samples 1`
loads one question or recording (plus the model). Streaming and `--no-streaming` give the same rows in
the same order.

### LLMs

Any instruction-tuned causal language model with a chat template can be passed with `--models`
(Hugging Face ID or local folder). Tested with Llama-3.2-1B-Instruct, Qwen2.5-1.5B-Instruct,
gemma-2-2b-it, Llama-3.2-3B-Instruct, Phi-3-mini-4k-instruct, gemma-1.1-7b-it, Mistral-7B-Instruct-v0.3,
Qwen2-7B-Instruct, Meta-Llama-3-8B-Instruct, Meta-Llama-3-70B-Instruct and Qwen2-72B-Instruct.
The models are loaded with PyTorch SDPA attention. If the installed Transformers version does not support SDPA
for a model (gemma-2-2b-it in newer versions), the model is loaded with eager attention and the log file says so.

```
# several models one after the other
python benchmarks/gpu/llm_benchmark.py 1 L40S --variant q8 --models meta-llama/Llama-3.2-1B-Instruct Qwen/Qwen2.5-1.5B-Instruct

# a 70B model with 4-bit weights on four GPUs
python benchmarks/gpu/llm_benchmark.py 4 L40S --variant q4 --models meta-llama/Meta-Llama-3-70B-Instruct

# 3-bit GPTQ checkpoint and pruned checkpoint (local folders)
python benchmarks/gpu/llm_benchmark.py 1 2070 --variant q3 --models checkpoints/gptq/meta-llama/Llama-3.2-1B-Instruct-gptqmodel-3bit
python benchmarks/gpu/llm_benchmark.py 4 2070 --variant pruning --models checkpoints/pruned/llm/meta-llama__Llama-3.2-1B-Instruct_p20

# shorter answers, 10 questions
python benchmarks/gpu/llm_benchmark.py 1 4090 --variant q0 --models google/gemma-2-2b-it --samples 10 --max-new-tokens 16
```

### VLMs

Models (`--model`): `internvl3-9b`, `internvl3-38b`, `internvl3-78b` (OpenGVLab/InternVL3-\*-Instruct),
`sail-vl` (BytedanceDouyinContent/SAIL-VL-1d6-8B), `ovis2-16b` (AIDC-AI/Ovis2-16B), `r-4b` (YannQi/R-4B).
The VLMs need their own environment, R-4B a separate one (see [Environments](#environments)).

```
python benchmarks/gpu/vlm_benchmark.py 2 L40S --model internvl3-38b --variant q8
python benchmarks/gpu/vlm_benchmark.py 1 4090 --model ovis2-16b --variant q3
python benchmarks/gpu/vlm_benchmark.py 1 L40S --model r-4b --variant p20 --model-path checkpoints/pruned/vlm/YannQi__R-4B_p20
python benchmarks/gpu/vlm_benchmark.py 1 L40S --model internvl3-9b --variant kd --model-path checkpoints/kd/InternVL3-9B-Instruct-kd
```

### Speech models

Models (`--model`): `speecht5` (microsoft/speecht5_asr), `seamless` (facebook/seamless-m4t-v2-large),
`qwen2-audio` (Qwen/Qwen2-Audio-7B-Instruct).

```
python benchmarks/gpu/speech_benchmark.py 1 4090 --model seamless --variant q8
python benchmarks/gpu/speech_benchmark.py 1 L40S --model speecht5 --variant p20 --model-path checkpoints/pruned/speech/speecht5_asr_depth_p20
```

### Jetson devices

The Jetson runs used JetPack 6.2.1 (CUDA 12.6, Python 3.10). No environments are provided for the Jetson
devices: PyTorch and bitsandbytes have to fit the JetPack and CUDA version of the device, so the
environments have to be set up for each device (packages as in the requirements files).

```
# single runs
python benchmarks/jetson/llm_benchmark.py 1 NanoOrin --variant q4 --models meta-llama/Llama-3.2-1B-Instruct
python benchmarks/jetson/speech_benchmark.py 1 NxOrin --model seamless --variant q8

# all benchmarks on this device; checks the power mode (Orin Nano MAXN_SUPER, Orin NX MAXN)
LLM_VENV=.venv SPEECH_VENV=.venv-speech GPTQ_VENV=.venv-3bit PRUNED=checkpoints/jetson/ bash benchmarks/jetson/run_jetson.sh all
EXTRA_ARGS="--samples 5" DRY=1 bash benchmarks/jetson/run_jetson.sh llm    # only print the commands
```

`run_jetson.sh` has the stages `llm`, `pruned`, `kd`, `speech`, `q3` and `all` (the comments at the top
list the device settings). `PRUNED` is the folder with the pruned and distilled checkpoints (copied there
from `checkpoints/pruned/llm/`, `checkpoints/pruned/speech/` and `checkpoints/kd/`). The 3-bit LLMs need a
separate environment with GPTQModel and Optimum (as in `requirements-gptq.txt`). Their checkpoints are
made on a GPU with `quantize_gptq_llm.py` and copied to `checkpoints/gptq/` on the Jetson, where
`run_jetson.sh` looks for them (`GPTQ_DIR`).

## Output files

```
<output root>/<model>/<variant>/<num_gpus>x<gpu>/
    llm_metrics.csv     first_token_time, second_token_time, tokens_per_sec, inference_time,
                        input_ids_length (LLMs, VLMs) or audio_seconds (speech); one row per sample, in seconds
    llm_responses.csv   generated_text, one row per sample
    llm_memory.csv      KV cache per sample: sequence_length, kv_measured_total_bytes, kv_theoretical_total_bytes,
                        per-GPU values as JSON (LLMs, VLMs)
    gpu_logs.csv        timestamp, gpu_name, power.draw [W], utilization.gpu [%], memory.used [MiB] (Jetson: [MB]),
                        cpu.usage.total [%], cpu.proc.raw [%], cpu.proc.norm [%], rss.now [MiB]; one row per GPU and query
    process_log.txt     precision, weight size, accuracy and errors (LLMs)
    general_logs.txt    the same for the VLMs and the speech models (speech: also the transcript and the WER of every sample)
```

| script                                                  | output root (`--output-root`) | model folder                                                                                  | variant folder (`--label`)          |
| ------------------------------------------------------- | ----------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------- |
| `gpu/llm_benchmark.py`, `jetson/llm_benchmark.py`       | `results/llm`                 | last part of the model path                                                                   | variant name                        |
| `gpu/vlm_benchmark.py`, `jetson/vlm_benchmark.py`       | `results/vlm`                 | last part of the model path (`--output-name`)                                                 | variant name, `pruning` for p10-p30 |
| `gpu/speech_benchmark.py`, `jetson/speech_benchmark.py` | `results/speech`              | `speecht5_asr`, `seamless-m4t-v2-large`, `Qwen2-Audio-7B-Instruct` (+ `_p10`, `_p20`, `_p30`) | variant name, `pruning` for p10-p30 |

Errors, e.g. when a model does not fit into the GPU memory, are written to the log file.

## Compression

Each compression script writes a checkpoint that the benchmark scripts load with `--models` /
`--model-path`. The packages are listed in [Environments](#environments).

### 3-bit GPTQ (LLMs)

```
# calibration data: documents of the C4 training set; output: checkpoints/gptq/<org>/<model>-gptqmodel-3bit
python compression/quantization/quantize_gptq_llm.py --models Qwen/Qwen2.5-1.5B-Instruct
python benchmarks/gpu/llm_benchmark.py 1 L40S --variant q3 --models checkpoints/gptq/Qwen/Qwen2.5-1.5B-Instruct-gptqmodel-3bit
```

The 8-bit, 4-bit and VLM 3-bit variants need no separate step (`--variant q8/q4/q3`).

### Pruning (10, 20 and 30 %)

```
python compression/pruning/prune_llm.py --model Qwen/Qwen2.5-1.5B-Instruct          # -> checkpoints/pruned/llm/Qwen__Qwen2.5-1.5B-Instruct_p10/_p20/_p30
python compression/pruning/prune_llm.py --model google/gemma-2-2b-it --levels 20
python compression/pruning/prune_phi3.py
python compression/pruning/prune_internvl3.py --model OpenGVLab/InternVL3-9B-Instruct
python compression/pruning/prune_speecht5.py                                         # -> checkpoints/pruned/speech/speecht5_asr_depth_p10/...
# also prune_sail_vl.py, prune_ovis2.py, prune_r4b.py, prune_qwen2_audio.py, prune_seamless_m4t.py

python benchmarks/gpu/llm_benchmark.py 1 L40S --variant pruning --models checkpoints/pruned/llm/Qwen__Qwen2.5-1.5B-Instruct_p20
```

The LLMs and the language models of the VLMs and of Qwen2-Audio are width-pruned (intermediate size of
the GLU MLP blocks); SpeechT5 and SeamlessM4T v2 have no GLU blocks and are depth-pruned (whole layers).
`--output-root` changes the folder (default `checkpoints/pruned`).

### Knowledge distillation

```
# LLMs: Meta-Llama-3-70B-Instruct -> Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct, Meta-Llama-3-8B-Instruct
python compression/distillation/llm/teacher_labels.py           # vLLM, 4 GPUs -> kd_data/squad_teacher_answers.jsonl
python compression/distillation/llm/train_student.py --student meta-llama/Llama-3.2-1B-Instruct   # Unsloth, TRL
python benchmarks/gpu/llm_benchmark.py 1 L40S --variant kd --models checkpoints/kd/Llama-3.2-1B-Instruct-kd

# VLMs: InternVL3-78B-Instruct -> InternVL3-9B-Instruct, R-4B
python compression/distillation/vlm/teacher_labels.py           # -> kd_data/images/ + kd_data/teacher_answers.jsonl
OUTPUT_DIR=InternVL3-9B-Instruct-kd-lora bash finetune_lora.sh  # in InternVL/internvl_chat, see vlm/internvl3_9b/finetune_lora.sh
python compression/distillation/vlm/internvl3_9b/merge_lora.py --lora-path <InternVL/internvl_chat>/InternVL3-9B-Instruct-kd-lora \
       --output checkpoints/kd/InternVL3-9B-Instruct-kd
torchrun --nproc_per_node=4 compression/distillation/vlm/r4b/train_student.py
python compression/distillation/vlm/r4b/merge_lora.py --adapter checkpoints/kd/R-4B-kd-lora/final_lora_adapter \
       --output checkpoints/kd/R-4B-kd
python benchmarks/gpu/vlm_benchmark.py 1 L40S --model r-4b --variant kd --model-path checkpoints/kd/R-4B-kd
```

## Environments

Each group of scripts runs in its own environment, because the remote code of some VLMs needs older
Transformers versions. The requirements files list the exact package versions of four environments. They
were tested on one NVIDIA L40S with Python 3.12 and the PyTorch wheels for CUDA 12.6; other GPUs, CUDA
versions and edge devices may need other versions.

| file                    | scripts                                       | main packages                                                      |
| ----------------------- | --------------------------------------------- | ------------------------------------------------------------------ |
| `requirements.txt`      | LLM and speech benchmarks, LLM pruning        | PyTorch 2.14.1, Transformers 5.22.2, OptiPFair 0.3.0               |
| `requirements-vlm.txt`  | VLM benchmarks (InternVL3, SAIL-VL, Ovis2)    | PyTorch 2.9.1, Transformers 4.49.0, flash-attn 2.8.3               |
| `requirements-r4b.txt`  | R-4B                                          | PyTorch 2.9.1, Transformers 4.57.6                                 |
| `requirements-gptq.txt` | 3-bit GPTQ quantization and q3 LLM benchmarks | PyTorch 2.9.0, Transformers 4.57.1, Optimum 2.0.0, GPTQModel 4.2.5 |

Each environment is installed from its file, e.g. the LLM and speech environment (the R-4B environment
in the same way with `requirements-r4b.txt`):

```
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
```

The speech benchmarks also need the FFmpeg libraries for the audio decoding.

flash-attn is built against the installed PyTorch, so it is installed after the other packages of the VLM
environment (`--no-cache` keeps uv from reusing a build for another PyTorch version):

```
uv venv .venv-vlm --python 3.12 && source .venv-vlm/bin/activate
uv pip install -r requirements-vlm.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
uv pip install flash-attn==2.8.3 --no-build-isolation --no-cache
```

GPTQModel is installed the same way, without its CUDA kernels (`BUILD_CUDA_EXT=0`; the 3-bit models use
its Torch/Triton kernels):

```
uv venv .venv-gptq --python 3.12 && source .venv-gptq/bin/activate
uv pip install -r requirements-gptq.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
BUILD_CUDA_EXT=0 uv pip install gptqmodel==4.2.5 --no-build-isolation --no-cache
```

For other versions, start every environment with PyTorch and add the packages of the following table:

```
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

| scripts                                       | additional packages                                                                                                                                                                                                                                                             | tested with                                                                                    |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| LLM benchmarks                                | `transformers accelerate bitsandbytes datasets psutil`                                                                                                                                                                                                                          | Transformers 5.5.0 and 5.22.2                                                                  |
| speech benchmarks                             | `transformers accelerate bitsandbytes "datasets[audio]" evaluate jiwer librosa soundfile psutil sentencepiece protobuf`; `torchcodec` from the same PyTorch index as torch (e.g. `--index-url https://download.pytorch.org/whl/cu126`); FFmpeg libraries for the audio decoding | Transformers 5.1.0 and 5.22.2                                                                  |
| VLM benchmarks (InternVL3, SAIL-VL, Ovis2)    | `transformers==4.49.0 accelerate bitsandbytes hqq datasets psutil pillow timm einops sentencepiece`, then `flash-attn` (needed for SAIL-VL, which runs only on Ampere or newer GPUs; install with `--no-build-isolation`)                                                       | Transformers 4.49.0, PyTorch 2.9.1                                                             |
| R-4B                                          | `transformers==4.57.6 accelerate bitsandbytes hqq datasets psutil pillow einops sentencepiece protobuf`                                                                                                                                                                         | Transformers 4.57.6, PyTorch 2.9.1                                                             |
| pruning                                       | `optipfair==0.3.0` in the environment of the model type                                                                                                                                                                                                                         | LLMs: Transformers 5.5.0 and 5.22.2; Ovis2-16B and InternVL3-78B-Instruct: Transformers 4.49.0 |
| 3-bit GPTQ quantization and q3 LLM benchmarks | `transformers==4.57.1 optimum gptqmodel==4.2.5 accelerate datasets psutil`                                                                                                                                                                                                      | GPTQModel 4.2.5                                                                                |
| LLM distillation                              | teacher: `vllm`; students: `unsloth trl peft`                                                                                                                                                                                                                                   | vLLM 0.20.0, Unsloth 2026.4.8, TRL 0.24.0                                                      |
| VLM distillation                              | teacher and InternVL3-9B: the requirements of the [InternVL training code](https://github.com/OpenGVLab/InternVL); R-4B: `transformers accelerate datasets peft`                                                                                                                | Transformers 5.9.0, PEFT 0.19.1                                                                |

`HF_TOKEN` is needed for gated models (Llama, Gemma); `HF_HOME` sets the download cache.

## Notes

- R-4B runs in FP32 in all variants; the processor of the pruned R-4B comes from `YannQi/R-4B`.
- The depth pruning of SpeechT5 also reduces the number of encoder layers of the saved configuration,
  so the pruned SpeechT5 models use only the first 5/4/3 of their 12 encoder layers (see
  `compression/pruning/prune_speecht5.py`).
- The TTST is the difference of two separate `generate` calls (two tokens minus one token), not the
  time between two tokens of the same call.

## License

MIT License, see [LICENSE](LICENSE).
