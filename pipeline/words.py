"""Step 2: word start times of the original speech -> words.json [[seconds, word], ...].
Uses YouTube's automatic captions (they carry per-word times); without them, Whisper on the separated voice.
Also writes reference.txt: human captions and the video description, which help fix misheard words.
usage: words.py <video_dir>

Whisper fallback (no timed captions): the audio is transcribed in overlapping windows
(WHISPER_CHUNK_S seconds long, WHISPER_STRIDE_S seconds of overlap on each side) instead of
the old fixed 30 s cuts. A word is kept only from the window whose "core" region it falls in,
so words at a cut are heard once, with context on both sides, instead of being cut in half
or doubled. WHISPER_BACKEND=faster-whisper (needs `pip install faster-whisper`) additionally
runs VAD, so windows are split at silences, and is much faster on CPU than the transformers
pipeline; WHISPER_MODEL picks the model, e.g. openai/whisper-large-v3-turbo for Turkish.
"""
import glob
import os
import re
import sys

from common import cfg, ffmpeg, save_json, WHISPER_LANG

SR16K = 16000
DEDUP_TOL_S = 0.05  # two copies of the same word this close together are one word
TS = r"(\d+):(\d\d):(\d\d)\.(\d\d\d)"


def secs(m):
    return int(m[0]) * 3600 + int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000


def vtt_words(path):
    W = []
    for block in open(path, encoding="utf-8").read().split("\n\n"):
        m = re.search(TS + " -->", block)
        if not m or "<c>" not in block:
            continue
        line = block.split("\n")[-1]
        first = re.match(r"([^<]+)", line)
        if first and first.group(1).strip():
            W.append([round(secs(m.groups()), 3), first.group(1).strip()])
        for ts, w in re.findall(r"<(\d+:\d\d:\d\d\.\d\d\d)><c>([^<]*)</c>", line):
            if w.strip():
                W.append([round(secs(re.match(TS, ts).groups()), 3), w.strip()])
    return W


def vtt_text(path):
    lines, prev = [], None
    for block in open(path, encoding="utf-8").read().split("\n\n"):
        if "-->" not in block:
            continue
        for ln in block.split("\n")[1:]:
            ln = re.sub(r"<[^>]+>", "", ln).strip()
            if ln and ln != prev:
                lines.append(ln)
                prev = ln
    return " ".join(lines)


def faster_whisper_model_name(model):
    """Map a Hugging Face id (openai/whisper-small) to the faster-whisper name ('small').

    faster-whisper takes short names: tiny, base, small, medium, large-v1/2/3, large-v3-turbo.
    A bare name passes through unchanged.
    """
    name = model.split("/")[-1]
    if name.startswith("whisper-"):
        name = name[len("whisper-"):]
    return name or model


def chunk_windows(n_samples, sr, chunk_s, stride_s):
    """Overlapping transcription windows.

    Each window is chunk_s long; neighbours overlap by stride_s on each side, so the
    step is chunk_s - 2*stride_s (like the transformers pipeline's chunk_length_s /
    stride_length_s). Returns [(start_sample, end_sample, keep_from_s, keep_to_s)]:
    the keep region is the window minus the stride on each side (first window keeps
    from 0, last window keeps to the end), so the keep regions tile the audio with
    no gaps and no overlaps -- each word is kept from exactly one window.
    """
    chunk_s, stride_s = float(chunk_s), float(stride_s)
    if chunk_s <= 0:
        raise ValueError(f"chunk_s must be > 0, got {chunk_s}")
    if stride_s < 0 or 2 * stride_s >= chunk_s:
        raise ValueError(f"need 0 <= stride_s < chunk_s/2, got stride_s={stride_s}, chunk_s={chunk_s}")
    duration = n_samples / sr
    step_s = chunk_s - 2 * stride_s
    windows, start = [], 0.0
    while start < duration:
        end = min(start + chunk_s, duration)
        keep_from = start if start == 0.0 else start + stride_s
        keep_to = end if end >= duration else start + chunk_s - stride_s
        windows.append((int(round(start * sr)), int(round(end * sr)),
                        round(keep_from, 3), round(keep_to, 3)))
        if end >= duration:
            break
        start += step_s
    return windows


def dedupe_words(words, tol=DEDUP_TOL_S):
    """Sort by time; drop a word whose normalised text already appeared within tol seconds.

    Catches the same word transcribed twice in the overlap of two windows; genuine
    repeats ("Allah Allah") are further apart than tol and survive.
    """
    kept = []
    for t, w in sorted(words, key=lambda p: p[0]):
        norm = w.strip().casefold()
        if norm and any(kw.strip().casefold() == norm and abs(t - kt) <= tol
                        for kt, kw in kept):
            continue
        kept.append([t, w])
    return kept


def transcribe_words(audio, sr, transcribe_chunk, chunk_s=30, stride_s=5, dedupe=True):
    """Transcribe audio in overlapping windows; keep each word once, from its core window.

    transcribe_chunk(samples, offset_s) transcribes one window and returns
    [[seconds, word], ...] with times relative to the window start; offset_s is the
    window's start in the full audio. Words outside the window's keep region are
    dropped (the neighbouring window hears them with full context instead).
    """
    words = []
    for a, b, keep_from, keep_to in chunk_windows(len(audio), sr, chunk_s, stride_s):
        offset = a / sr
        for t, w in transcribe_chunk(audio[a:b], offset):
            at = round(offset + t, 3)
            if w.strip() and keep_from <= at < keep_to:
                words.append([at, w.strip()])
    words.sort(key=lambda p: p[0])
    return dedupe_words(words) if dedupe else words


def _transformers_chunk(asr, lang):
    def run(samples, offset_s):
        import numpy as np
        r = asr(samples.astype(np.float32), return_timestamps="word",
                generate_kwargs={"language": lang, "task": "transcribe"})
        return [[c["timestamp"][0], c["text"]]
                for c in r["chunks"]
                if c["text"].strip() and c["timestamp"][0] is not None]
    return run


def _faster_whisper_chunk(model, lang):
    from faster_whisper import WhisperModel
    fw = WhisperModel(faster_whisper_model_name(model), device="cpu", compute_type="int8")

    def run(samples, offset_s):
        # VAD splits the window at silences, so a word is never cut at a window edge
        # just because the window happened to end mid-word.
        segments, _ = fw.transcribe(samples.astype("float32"), language=lang, task="transcribe",
                                    word_timestamps=True, vad_filter=True)
        return [[w.start, w.word] for s in segments for w in s.words if w.word.strip()]
    return run


def whisper_fallback_words(wav16, src_lang):
    """Word times for audio with no timed captions, via the configured Whisper backend.

    src_lang is the config code ("tr"); transformers wants the full name
    ("turkish"), faster-whisper wants the ISO code ("tr").
    """
    import numpy as np
    import soundfile as sf
    model = cfg("WHISPER_MODEL")
    backend = cfg("WHISPER_BACKEND")
    chunk_s = float(cfg("WHISPER_CHUNK_S"))
    stride_s = float(cfg("WHISPER_STRIDE_S"))
    x, sr = sf.read(wav16)
    if sr != SR16K:
        raise ValueError(f"expected 16 kHz audio, got {sr} Hz")
    if backend == "faster-whisper":
        transcribe_chunk = _faster_whisper_chunk(model, src_lang)
    elif backend == "transformers":
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model=model, device="cpu")
        transcribe_chunk = _transformers_chunk(asr, WHISPER_LANG.get(src_lang, src_lang))
    else:
        raise ValueError(f"unknown WHISPER_BACKEND {backend!r}: use 'transformers' or 'faster-whisper'")
    return transcribe_words(x, sr, transcribe_chunk, chunk_s=chunk_s, stride_s=stride_s)


def compare_words(ref, hyp, tol=0.5):
    """How close hyp word times are to ref (e.g. caption) word times.

    Greedy match in time order: a hyp word matches a ref word with the same
    normalised text within tol seconds. Returns counts plus the median / p90
    absolute start-time error over matched words.
    """
    import statistics
    ref = sorted(ref, key=lambda p: p[0])
    hyp = sorted(hyp, key=lambda p: p[0])
    used, errors = set(), []
    for rt, rw in ref:
        best = None
        for i, (ht, hw) in enumerate(hyp):
            if i in used or hw.strip().casefold() != rw.strip().casefold():
                continue
            if abs(ht - rt) <= tol and (best is None or abs(ht - rt) < abs(hyp[best][0] - rt)):
                best = i
        if best is not None:
            used.add(best)
            errors.append(abs(hyp[best][0] - rt))
    errors.sort()
    p90 = errors[int(0.9 * (len(errors) - 1))] if errors else None
    return {
        "ref_words": len(ref),
        "hyp_words": len(hyp),
        "matched": len(errors),
        "match_rate": round(len(errors) / len(ref), 3) if ref else 0,
        "median_abs_err_s": round(statistics.median(errors), 3) if errors else None,
        "p90_abs_err_s": round(p90, 3) if p90 is not None else None,
        "extra_hyp_words": len(hyp) - len(used),
        "missing_ref_words": len(ref) - len(errors),
    }


def main():
    I = os.path.abspath(sys.argv[1])
    vtts = sorted(glob.glob(f"{I}/src.*.vtt"), key=lambda p: "-orig" not in p)  # the -orig file first
    timed = [p for p in vtts if "<c>" in open(p, encoding="utf-8").read()]
    human = [p for p in vtts if p not in timed]
    words = vtt_words(timed[0]) if timed else []

    if not words:
        print("no timed captions: transcribing with Whisper (slow on CPU)...", flush=True)
        import soundfile as sf
        wav16 = f"{I}/vocals16k.wav"
        ffmpeg("-i", f"{I}/stems/htdemucs/audio/vocals.wav", "-ac", "1", "-ar", "16000", wav16)
        lang = cfg("SRC_LANG")
        words = whisper_fallback_words(wav16, lang)
        os.remove(wav16)
    save_json(words, f"{I}/words.json")

    ref = []
    for p in human:
        ref.append("HUMAN CAPTIONS:\n" + vtt_text(p))
    if os.path.exists(f"{I}/src.description"):
        ref.append("VIDEO DESCRIPTION:\n" + open(f"{I}/src.description", encoding="utf-8").read())
    open(f"{I}/reference.txt", "w", encoding="utf-8").write("\n\n".join(ref))
    print(f"{len(words)} words from {'captions' if timed else 'Whisper'}; reference text: {sum(map(len, ref))} chars")


if __name__ == "__main__":
    main()
