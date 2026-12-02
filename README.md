# translate-vaaz

Dub the talks (vaaz) of M. Fethullah Gülen (Hocaefendi) from Turkish into Kyrgyz **in his own voice**, timed
to his speech and pauses, with the original background kept. Arabic verses, hadith and duas stay in his
original voice, with their meaning in the subtitles. The pipeline is general, so other speakers and language
pairs can be added.

```
./dub_video.sh https://www.youtube.com/watch?v=PE6t4qJ8BBc        # part 1: free, stops for your review
./dub_video.sh https://www.youtube.com/watch?v=PE6t4qJ8BBc --go   # part 2: voice + finished video
```

## Responsible use

The voice model in this project is a clone of a real person's voice. Use it only to dub what he actually
said, faithfully translated. Never use it to make him say anything he did not say. When you publish a dub,
mark it as AI-dubbed (on YouTube: "altered or synthetic content"), and credit and link the original video.
Respect the rights of the channels that publish the original talks.

## How it works

| step | what happens | tool | cost |
|---|---|---|---|
| 1 | download the video, captions and description; split the voice from the background | yt-dlp, Demucs | free |
| 2 | start time of every word | YouTube auto-captions, or Whisper | free |
| 3 | split the talk into lines, clean the text, mark Arabic quotations to keep in the original voice | Claude | Claude usage |
| 4 | measure where the speaker talks and pauses in each line; cut a 24 s voice reference | numpy | free |
| 5 | translate each line so it takes as long as the original, with `\|` where the speaker pauses; check the fit, retry misfits | Claude | Claude usage |
| — | **you review `work/<id>/REVIEW.md`** and edit any line | you | |
| 6 | read each line with an ElevenLabs voice (per-character times); Seed-VC converts it to his voice and evens its length (0.90–1.15×) | ElevenLabs, Seed-VC | ≈ 700 credits per video minute |
| 7 | cut each line at its pauses, place each piece where the original phrase starts, keep quotations in the original voice, mix with the background, subtitles, mp4s | numpy, ffmpeg | free |

Typical result: most phrases start within 0.3 s of the original. `work/<id>/dub/timing.md` shows every line.

**No captions?** Step 2 falls back to Whisper, transcribed in overlapping windows
(`WHISPER_CHUNK_S=30`, `WHISPER_STRIDE_S=5`) so words at a window edge are heard once,
with context, instead of being cut or doubled. `WHISPER_MODEL` picks the model
(e.g. `openai/whisper-large-v3-turbo` for Turkish); `WHISPER_BACKEND=faster-whisper`
needs `pip install faster-whisper`, splits windows at silences (VAD), and is much faster
on CPU. See `scripts/compare_whisper.py` for the caption-vs-fallback comparison.

## Setup (macOS or Linux)

You need: Python 3.11 and 3.10 (or [uv](https://github.com/astral-sh/uv)), git, Node.js (helps yt-dlp),
[Claude Code](https://claude.com/claude-code) logged in (`claude`), and an ElevenLabs account.

```
./setup.sh
```

This makes `.venv`, installs [Seed-VC](https://github.com/Plachtaa/seed-vc) into `seed-vc/`, downloads the
fine-tuned Hocaefendi voice model (412 MB, from this repo's
[release](https://github.com/bek-sam/translate-vaaz/releases/tag/voice-model-v1)) into `models/hoca/`, and
creates `config.env`. Then:

1. Make an ElevenLabs voice for the first pass (Seed-VC then turns it into his voice). An Instant Voice Clone
   from the reference clips works:
   `.venv/bin/python pipeline/elevenlabs.py clone "Hocaefendi" examples/*/ref.wav`
   and put the printed id in `config.env` as `ELEVENLABS_VOICE_ID`.
2. Give it your ElevenLabs key: `export ELEVENLABS_API_KEY=...`, or set `ELEVENLABS_ENV_FILE=` to a file that
   contains that line. Never commit it.

Claude runs through the `claude` CLI, so it uses your Claude login. An `ANTHROPIC_API_KEY` in your shell is
ignored unless you set `DUB_CLAUDE_SUBSCRIPTION_ONLY=0`.

## Usage

```
./dub_video.sh <url>                # part 1 -> opens work/<id>/REVIEW.md
./dub_video.sh <url> --go           # part 2 -> work/<id>/dub/<id>_ky_subs_burned.mp4
./dub_video.sh <url> --redo 3,10    # make lines 3 and 10 again
```

In `REVIEW.md`, edit only the text after `DUB:` (and `SUBTITLE:` for quotations). Keep the same number of
`|`: each is a place where the speaker pauses. Lines marked ⚠ may run long or short. `--go` takes your edits
and only remakes lines whose text changed; old takes are moved to `dub/old_tryN/`, never deleted.

If a line still runs into the next one, let it be read faster: add `{"10": 0.85}` to
`work/<id>/la_min.json` and run `--redo 10`.

The three talks in [`examples/`](examples/) come with reviewed lines and translations: run
`./dub_video.sh` with their links to go straight to the voice part.

Outputs in `work/<id>/dub/`: `<id>_<lang>_subs_burned.mp4`, `<id>_<lang>.mp4` (switchable subtitles),
`<lang>.srt`, `mix.wav`, `voice_only.wav`, `timing.md`.

To translate again from scratch, move `translation.json` out of the work folder and run part 1 again.

## Help improve the voice

The goal is a dub you cannot tell from him: his timbre, pauses, breathing, emphasis and emotion. Where it is
today (our own listening, out of 10): timing 9, translation 7.5, voice likeness 6.5, naturalness 6–7,
audio quality 6.

Known weak points and ideas, all welcome as pull requests:

- **Voice likeness.** `models/hoca/ft_model.pth` is Seed-VC (whisper-small + wavenet, 22 kHz) fine-tuned for
  a few hundred steps on clips of his talks. More data, longer training, the 44 kHz Seed-VC model, or other
  converters (RVC, OpenVoice, CosyVoice/F5 zero-shot) may sound closer. Fine-tuning with batch size 1 crashes
  (BatchNorm); use 2 or more.
- **Expression.** ElevenLabs reads every line in an even tone; his rises, slows down and stresses words.
  Ideas: transfer his pitch contour per phrase, pick the TTS take closest to his prosody, or use
  speech-to-speech on his own Turkish.
- **Pauses inside a piece.** Only pauses of 0.5 s or more are matched. Shorter breaths are not.
- **Speed.** Each line gets one even speed factor (0.90–1.15). Per-phrase factors could match better.
- **Audio.** Demucs leaves some of his voice in the background track, and the 22 kHz model sounds dull.

To compare a change, dub one of the `examples/` talks before and after, and listen to the same lines
(`timing.md` gives the numbers for timing). Please share short before/after clips in the pull request.

## Project layout

```
dub_video.sh          the one command
setup.sh              one-time setup (environments, Seed-VC, voice model)
config.example.env    settings (copied to config.env, which is git-ignored)
pipeline/             one script per step: fetch, words, segment, measure, translate, review, synth, assemble
                      + common.py, elevenlabs.py, claude_call.py, fitcheck.py
prompts/              the Claude prompts; style_<lang>.md = language rules for the translation
examples/             reviewed lines, translations and voice references for three talks
work/<video id>/      everything for one video (git-ignored)
models/               voice models (git-ignored; downloaded by setup.sh)
seed-vc/              Seed-VC checkout (git-ignored)
```

## Adding a language

1. Add `prompts/style_<code>.md` with the language's rules (script, religious terms, register).
2. Add its vowels to `VOWELS` in `pipeline/common.py` (used to count syllables).
3. Set `TGT_LANG`, `TGT_LANG_NAME` and `SYLL_RATE` (syllables in a few TTS lines ÷ their spoken seconds).

## Contributing

Issues and pull requests are welcome. Keep each step a small script that reads and writes files in
`work/<id>/`, and never commit videos, API keys or `config.env`.

## License

The code is MIT (see `LICENSE`). Seed-VC is a separate project under GPL-3.0, downloaded by `setup.sh`.
The talks belong to their publishers. ElevenLabs and Claude are used under their own terms.
