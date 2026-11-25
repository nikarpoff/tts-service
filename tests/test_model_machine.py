"""
Tests of the model machine: F5-TTS on CUDA (MT-4).

They run where the GPU environment is installed (`uv sync --frozen --extra gpu --extra f5tts`)
and the reference voices lie in `<ARTIFACTS_PATH>/f5tts/voices/`. A test with `cuda` in its
name checks the GPU in its first line, before any weights are loaded: without a GPU it fails
in seconds, it is never skipped (G-3). The backend libraries are imported inside the tests
only, so the module is collected in the fast environment too.

The text goes the way of a request: normalization, sentences, the model, the sound processing.
"""

import os

from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pytest

from app.core.backends import build_backend
from app.core.config import Settings
from app.core.pipeline import SpeechPipeline
from conftest import leading_silence_ms, pcm_samples, peak_dbfs

pytestmark = pytest.mark.model

PHRASES_PATH = Path(__file__).resolve().parent.parent / "configs" / "prewarm_phrases.txt"
SAMPLE_RATE = 24000
MS_PER_CHAR = (40.0, 150.0)         # Russian speech at the usual speed is 60-80 ms per character
MIN_RMS_DB = -30.0                  # below the peak: speech, not a click in silence


def require_cuda() -> None:
    """Fails the test at once when there is no GPU: a CUDA test is never skipped."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None:
        pytest.fail("CUDA is not available: torch is not installed (uv sync --frozen --extra gpu --extra f5tts)", pytrace=False)
    if not torch.cuda.is_available():
        pytest.fail(f"CUDA is not available: torch {torch.__version__}, CUDA_VISIBLE_DEVICES={visible!r}", pytrace=False)


def phrase() -> str:
    """A phrase the service warms its cache with: the longest one, the most speech to measure."""
    phrases = [line.strip() for line in PHRASES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return max(phrases, key=len)


@pytest.fixture(scope="module")
def f5tts() -> Iterator[Callable[[], SpeechPipeline]]:
    # The model is built by the first test that asks for it, after its GPU check
    pipelines = []

    def get() -> SpeechPipeline:
        if not pipelines:
            # No .env and no fake of the fast tests; ARTIFACTS_PATH comes from the environment
            settings = Settings(_env_file=None, MODEL_BACKEND="f5tts", MODEL_NAME=None, TARGET_PLATFORM="cuda")
            pipelines.append(SpeechPipeline(build_backend(settings)))
        return pipelines[0]

    yield get
    for pipeline in pipelines:
        pipeline.backend.close()


def render(pipeline: SpeechPipeline, text: str) -> bytes:
    voice = pipeline.voice(None)
    return pipeline.render_all(pipeline.sentences(pipeline.normalize(text)), voice, SAMPLE_RATE, 1.0)


def test_f5tts_speaks_plausible_length_cuda(f5tts):
    require_cuda()
    pipeline = f5tts()
    assert pipeline.backend.device == "cuda"
    pipeline.backend.warmup()

    text = phrase()
    samples = pcm_samples(render(pipeline, text))

    duration_ms = samples.size / SAMPLE_RATE * 1000
    per_char = duration_ms / len(text)
    assert MS_PER_CHAR[0] <= per_char <= MS_PER_CHAR[1], f"{duration_ms:.0f} ms for {len(text)} chars"

    # Speech: loud enough on average, normalized and starting at once (TTS-4)
    rms_db = 20 * np.log10(np.sqrt(np.mean(samples ** 2)))
    assert rms_db - peak_dbfs(samples) >= MIN_RMS_DB
    assert -1.5 <= peak_dbfs(samples) <= -0.5
    assert leading_silence_ms(samples, SAMPLE_RATE) <= 50


def test_f5tts_same_text_same_audio_cuda(f5tts):
    require_cuda()
    from app.core.backends import f5tts as module

    pipeline = f5tts()
    assert pipeline.backend.device == "cuda"
    # The sound repeats at these settings: the cache and the measurements rely on it (TTS-3)
    assert module.NFE_STEPS == 16 and module.SEED == 0
    assert pipeline.backend.params()["nfe_steps"] == 16

    text = phrase()
    first, second = render(pipeline, text), render(pipeline, text)
    assert len(first) > 0
    assert first == second, f"{len(first)} and {len(second)} bytes differ"
