"""Loading the first rows of a Hugging Face dataset split (SQuAD v1.1, VQAv2).

``streaming=True`` (default of the benchmark scripts) reads only the rows that are needed, so a test
with a few samples does not download the whole split. ``streaming=False`` downloads the split and
selects the first rows. Both return the same rows in the same order.
(The speech benchmarks stream LibriSpeech in ``speech_utils.run_speech_benchmark``.)
"""
from datasets import load_dataset


def load_first_rows(dataset_id, n, streaming=True, split="validation"):
    """First ``n`` rows of ``dataset_id`` (all rows if ``n`` is None)."""
    if streaming:
        ds = load_dataset(dataset_id, split=split, streaming=True)
        return list(ds if n is None else ds.take(n))
    ds = load_dataset(dataset_id, split=split)
    return ds if n is None else ds.select(range(n))
