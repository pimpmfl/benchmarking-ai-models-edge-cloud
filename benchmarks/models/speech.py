"""Model adapters for the speech recognition benchmarks.

Each adapter holds what differs between the speech models:

* the Hugging Face ID, the model and processor classes and the base name of the output folder
* the extra ``generate`` arguments (SeamlessM4T v2: target language English, text output only)
* the token limit of the timed transcription (SpeechT5 128, SeamlessM4T v2 and Qwen2-Audio 32)
* the target sampling rate, the input preparation and the decoding of the generated ids

TTFT and TTST always use ``max_new_tokens`` 1 and 2 with greedy decoding; the timed transcription
samples with temperature 0.2 and top-p 0.9 (see ``benchmarks/common/speech_utils.py``).
"""
import torch

QWEN_SYSTEM_PROMPT = "You are a helpful assistant."
QWEN_TRANSCRIBE_PROMPT = ("Transcribe the speech verbatim. Return ONLY the transcript text. No preface, no quotes, "
                          "no punctuation commentary.")


class SpeechT5:
    name = "speecht5"
    hf_id = "microsoft/speecht5_asr"
    folder = "speecht5_asr"
    max_new_tokens = 128
    gen_kwargs = {}

    @staticmethod
    def classes():
        from transformers import SpeechT5ForSpeechToText, SpeechT5Processor
        return SpeechT5ForSpeechToText, SpeechT5Processor

    @staticmethod
    def target_sampling_rate(processor):
        return processor.feature_extractor.sampling_rate

    @staticmethod
    def prepare_inputs_gpu(processor, audio_array, target_sampling_rate, device):
        inputs = processor(audio=[audio_array], sampling_rate=target_sampling_rate, return_tensors="pt", padding=True)
        return inputs.to(device)

    @staticmethod
    def prepare_inputs_jetson(processor, audio_array, target_sampling_rate, device):
        inputs = processor(audio=[audio_array], sampling_rate=target_sampling_rate, return_tensors="pt", padding=True)
        # move to the GPU and cast only floating-point tensors to FP16 (the model runs in FP16 on the Jetson devices)
        return {k: v.to(device, dtype=torch.float16 if v.is_floating_point() else None) for k, v in inputs.items()}

    @staticmethod
    def decode(processor, generate_ids, inputs):
        response = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        num_tokens = generate_ids.shape[1]
        return response, num_tokens


class SeamlessM4Tv2:
    name = "seamless"
    hf_id = "facebook/seamless-m4t-v2-large"
    folder = "seamless-m4t-v2-large"
    max_new_tokens = 32
    gen_kwargs = {"tgt_lang": "eng", "generate_speech": False}

    @staticmethod
    def classes():
        from transformers import AutoProcessor, SeamlessM4Tv2Model
        return SeamlessM4Tv2Model, AutoProcessor

    @staticmethod
    def target_sampling_rate(processor):
        return 16_000

    @staticmethod
    def prepare_inputs_gpu(processor, audio_array, target_sampling_rate, device):
        inputs = processor(audio=[audio_array], sampling_rate=16_000, return_tensors="pt", padding=True)
        return inputs.to(device)

    prepare_inputs_jetson = prepare_inputs_gpu  # same input preparation on the Jetson devices

    @staticmethod
    def decode(processor, generate_ids, inputs):
        seq = generate_ids[0]
        if seq.ndim == 2:
            seq = seq[0]

        response = processor.decode(seq.tolist(), skip_special_tokens=True)

        # safety: if decode ever returns list, take first element
        if isinstance(response, list):
            response = response[0]

        num_tokens = int(seq.numel())
        return response, num_tokens


class Qwen2Audio:
    name = "qwen2-audio"
    hf_id = "Qwen/Qwen2-Audio-7B-Instruct"
    folder = "Qwen2-Audio-7B-Instruct"
    max_new_tokens = 32
    gen_kwargs = {}

    @staticmethod
    def classes():
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        return Qwen2AudioForConditionalGeneration, AutoProcessor

    @staticmethod
    def target_sampling_rate(processor):
        return processor.feature_extractor.sampling_rate

    @staticmethod
    def prepare_inputs_gpu(processor, audio_array, target_sampling_rate, device):
        conversation = [
            {"role": "system", "content": QWEN_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "audio", "audio": audio_array},
                {"type": "text", "text": QWEN_TRANSCRIBE_PROMPT},
            ]},
        ]
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

        inputs = processor(text=text, audio=[audio_array], return_tensors="pt", padding=True)
        return inputs.to(device)

    prepare_inputs_jetson = None  # not available on the Jetson devices

    @staticmethod
    def decode(processor, generate_ids, inputs):
        generate_ids = generate_ids[:, inputs["input_ids"].size(1):]  # drop the prompt
        response = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        num_tokens = generate_ids.shape[1]
        return response, num_tokens


MODELS = {m.name: m for m in (SpeechT5, SeamlessM4Tv2, Qwen2Audio)}
