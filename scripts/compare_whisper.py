"""Compare the Whisper fallback against a whole-file reference (#9).

Builds a ~75 s Turkish test clip from the repo's own example voice references
(examples/*/ref.wav -- real Hocaefendi speech, no captions exist for them),
then transcribes it three ways with the same faster-whisper model:

  ref  whole file at once (word_timestamps + VAD, no manual chunking)
  old  the pre-#9 behaviour: fixed 30 s cuts, no overlap, no dedup
  new  overlapping windows (30 s chunk, 5 s stride) + dedup

and prints compare_words() stats for old-vs-ref and new-vs-ref. The point is
to isolate the chunking: same model, same audio -- only the windowing differs.

Needs faster-whisper + soundfile + numpy, e.g. the environment that has them:
  <venv>/bin/python scripts/compare_whisper.py [--model tiny] [--out work/compare-whisper-9]

Outputs (words JSON + stats) go to --out (default work/compare-whisper-9,
git-ignored). No YouTube download: the examples ship in the repo.
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import words  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 16000
GAP_S = 1.0


def build_clip(out_wav):
    """Concatenate examples/*/ref.wav (44.1 kHz) into one 16 kHz mono wav with 1 s gaps."""
    import tempfile
    parts = []
    for ref in sorted(os.path.join(ROOT, "examples", d, "ref.wav")
                      for d in sorted(os.listdir(os.path.join(ROOT, "examples")))
                      if os.path.isfile(os.path.join(ROOT, "examples", d, "ref.wav"))):
        tmp = tempfile.mktemp(suffix=".wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", ref,
                        "-ac", "1", "-ar", str(SR), tmp], check=True)
        x, sr = sf.read(tmp)
        assert sr == SR
        parts.append(x)
        parts.append(np.zeros(int(GAP_S * SR), dtype=x.dtype))
        os.remove(tmp)
    clip = np.concatenate(parts[:-1])  # drop the trailing gap
    sf.write(out_wav, clip, SR)
    return len(clip) / SR


def whole_file_words(model, wav, lang="tr"):
    from faster_whisper import WhisperModel
    fw = WhisperModel(words.faster_whisper_model_name(model), device="cpu", compute_type="int8")
    x, _ = sf.read(wav)  # numpy input: avoids decode_audio/PyAV version issues with file paths
    segments, _ = fw.transcribe(x.astype("float32"), language=lang, task="transcribe",
                                word_timestamps=True, vad_filter=True)
    return [[round(w.start, 3), w.word.strip()] for s in segments for w in s.words
            if w.word.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny", help="faster-whisper model (default: tiny)")
    ap.add_argument("--out", default=os.path.join(ROOT, "work", "compare-whisper-9"))
    ap.add_argument("--lang", default="tr")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    clip = os.path.join(args.out, "clip16k.wav")
    dur = build_clip(clip)
    print(f"test clip: {clip} ({dur:.1f} s, {args.model})", flush=True)

    ref = whole_file_words(args.model, clip, args.lang)
    print(f"ref (whole file): {len(ref)} words", flush=True)
    with open(os.path.join(args.out, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, indent=1)

    x, sr = sf.read(clip)
    for tag, chunk_s, stride_s, dedupe in [("old", 30, 0, False), ("new", 30, 5, True)]:
        print(f"{tag}: transcribing windows ...", flush=True)
        hyp = words.transcribe_words(
            x, sr, words._faster_whisper_chunk(args.model, args.lang),
            chunk_s=chunk_s, stride_s=stride_s, dedupe=dedupe)
        stats = words.compare_words(ref, hyp)
        print(f"{tag}: {len(hyp)} words  {json.dumps(stats)}", flush=True)
        with open(os.path.join(args.out, f"{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(hyp, f, ensure_ascii=False, indent=1)
        with open(os.path.join(args.out, f"{tag}-stats.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=1)
    print("done:", args.out)


if __name__ == "__main__":
    main()
