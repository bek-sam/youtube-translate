# translate-vaaz

One YouTube link in, the same video out in other languages: **each speaker in their own (cloned) voice**,
every phrase starting and pausing where the original does, the original music and sounds kept, accurate
translation. It began as a Turkish → Kyrgyz dub of the talks (vaaz) of M. Fethullah Gülen (Hocaefendi),
where Arabic verses, hadith and duas stay in his original voice with their meaning in the subtitles; it now
handles any source and target language (100+ listed, any OmniVoice language works) and several speakers.

```
./dub_video.sh <youtube-url> --langs ky,ru,en           # part 1: stops for your review (REVIEW.md per language)
./dub_video.sh <youtube-url> --langs ky,ru,en --go      # part 2: voices, checks, finished videos and dub tracks
./dub_video.sh <youtube-url> --langs ky,ru,en --auto    # both, no stop: the checks flag lines for you
.venv/bin/python app/server.py                          # the same in a local web page: http://localhost:8765
```

## Responsible use

The voices this project makes are clones of real people's voices. Use them only to dub what they actually
said, faithfully translated. Never use them to make anyone say anything they did not say. Dub only videos
you own or have the rights holder's permission for. When you publish a dub, mark it as AI-dubbed (on
YouTube: "altered or synthetic content"), and credit and link the original video.

## How it works

| step | what happens | tool | cost |
|---|---|---|---|
| 1 | download the video, captions, title and description; split the voice from the background | yt-dlp, RoFormer (Demucs as fallback) | free |
| 2 | start time of every word | YouTube auto-captions, or Whisper large-v3-turbo | free |
| 3 | who speaks when | pyannote community-1 (needs `HF_TOKEN`) | free |
| 4 | split into lines (one speaker each), clean the text, mark lines to keep in the original voice | Claude | Claude usage |
| 5 | measure where each speaker talks and pauses; cut each speaker's voice reference | numpy | free |
| 6 | per language: measure the voice's speaking rate (first time only); translate each line in 2–3 versions that take as long as the original, with `\|` at each pause, keep the best fit; translate quotation subtitles, title and description | Claude | Claude usage |
| — | **you review `work/<id>/lang/<code>/REVIEW.md`** (or skip with `--auto`) | you | |
| 7 | read each line in its speaker's voice: **ElevenLabs** for the 90+ eleven_v4 languages, **OmniVoice** (local) for the rest, each piece at the exact length of the original phrase; Seed-VC brings it closer to that speaker | ElevenLabs / OmniVoice, Seed-VC | ElevenLabs ≈ 700 credits per video minute per language; OmniVoice free |
| 8 | check every line without listening: back-transcription (Whisper, or Meta MMS for languages Whisper lacks, e.g. Kyrgyz) and length; lines that do not fit go back to Claude and are read again (closed loop) | Whisper / MMS, Claude | free + a little Claude |
| 9 | place each piece where the original phrase starts, mix with the background at the original loudness, exactly the video's length; subtitles, mp4s, the YouTube dub track, `quality.md` | numpy, ffmpeg | free |
| 10 | all languages in one MKV, and `UPLOAD.md`: what to upload where | ffmpeg | free |
| (opt.) | `ONTEXT=on`: read text shown on screen, translate it, write it over the original | Apple Vision OCR, Claude, ffmpeg | free + a little Claude |

Typical result: most phrases start within 0.3 s of the original. Each language's `quality.md` gives the
numbers (timing, back-transcription error, flagged lines).

## Setup (macOS or Linux)

You need: [uv](https://github.com/astral-sh/uv), git, Node.js (helps yt-dlp),
[Claude Code](https://claude.com/claude-code) logged in (`claude`), and an ElevenLabs account (optional if
every language goes through OmniVoice).

```
./setup.sh
```

This makes `.venv`, one environment per tool in `envs/` (RoFormer, OmniVoice, pyannote: each needs its own
PyTorch), installs [Seed-VC](https://github.com/Plachtaa/seed-vc) into `seed-vc/`, downloads the fine-tuned
Hocaefendi voice model (412 MB) into `models/hoca/`, and creates `config.env`. Models are downloaded on first
use (RoFormer 640 MB, OmniVoice, Whisper turbo 1.6 GB, MMS 3.9 GB). Then:

1. ElevenLabs: make a voice for the first pass (Seed-VC then turns it into each speaker's voice), e.g. an
   Instant Voice Clone, `.venv/bin/python pipeline/elevenlabs.py clone "Name" clip1.wav clip2.wav`, and put
   the id in `config.env` as `ELEVENLABS_VOICE_ID`. Give it your key: `export ELEVENLABS_API_KEY=...`, or
   `ELEVENLABS_ENV_FILE=` a file with that line. Never commit it.
2. Several speakers: accept the conditions of
   [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
   on Hugging Face and `export HF_TOKEN=...` (a read token). Without it every video is one speaker.

Claude runs through the `claude` CLI, so it uses your Claude login. An `ANTHROPIC_API_KEY` in your shell is
ignored unless you set `DUB_CLAUDE_SUBSCRIPTION_ONLY=0`.

## Usage

```
./dub_video.sh <url> --langs ky,ru         # part 1 -> work/<id>/lang/<code>/REVIEW.md
./dub_video.sh <url> --langs ky,ru --go    # part 2 -> work/<id>/lang/<code>/dub/
./dub_video.sh <url> --langs ky,ru --auto  # both
./dub_video.sh <url> --redo 3,10 --lang ky # read lines 3 and 10 of Kyrgyz again
./dub_video.sh <url> --clip 60-150 ...     # only that part of the video (a test), in work/<id>@60-150
```

Settings are in `config.env` (all explained in `config.example.env`); any of them can be given for one run,
e.g. `ENGINE_ky=omnivoice CONTENT=vaaz ./dub_video.sh <url>`.

In `REVIEW.md`, edit only the text after `DUB:` (and `SUBTITLE:` for quotations). Keep the same number of
`|`: each is a place where the speaker pauses. Lines marked ⚠ may run long or short, or were flagged by the
voice check. `--go` takes your edits and only remakes lines whose text changed; old takes are moved to
`dub/old_tryN/`, never deleted.

**Speakers and voices.** After part 1, `work/<id>/speakers.json` lists each speaker with a voice profile:
`auto` (Seed-VC's base model aimed at that person's own clip), `default` (the model in `config.env`), or the
name of a folder in `voices/` (e.g. `voices/hoca/profile.json`: a fine-tuned Seed-VC model and optionally an
ElevenLabs voice id). Change a profile and run `--go`.

Outputs per language in `work/<id>/lang/<code>/dub/`: `<id>_<code>_subs_burned.mp4`, `<id>_<code>.mp4`
(switchable subtitles), `<code>_track.m4a` / `.wav` (the YouTube dub track: exactly the video's length),
`<code>.srt`, `timing.md`; and `../quality.md`, `../meta.json` (translated title and description). For the
video: `work/<id>/<id>_all_languages.mkv` and `UPLOAD.md`.

**YouTube, one video in every language.** Studio → Languages → Add language → Dub: upload `<code>_track.m4a`,
and paste the translated title and description from `UPLOAD.md`. YouTube has no API for these tracks, so
this step is by hand. Instagram has no way to add your own dubs to a Reel: post one Reel per language.

The three talks in [`examples/`](examples/) come with reviewed lines and Kyrgyz translations: run
`./dub_video.sh` with their links to go straight to the voice part.

## Match report: does the dub match the original?

After each language is assembled, `pipeline/match.py` compares every dubbed line with the line it replaces and
writes `work/<id>/lang/<code>/match.md` (and `match.json`; the web app links both). It only reports, it never
re-reads a line, and it runs on your computer (`envs/eval`, ~5 GB of models on first use, then ~1-2 minutes per
video). No voice credits; one Claude call for the meaning judge.

| what | how | trust (from our tests) |
|---|---|---|
| timing | where each phrase lands vs the original (start/end offset, speech overlap) | exact |
| same voice | ECAPA-TDNN speaker embeddings: dub vs this speaker's voice vs the other speakers | good: picked the right speaker in 19/19 lines across languages (WavLM-sv did not, so it is not used for flags) |
| delivery / prosody | Meta AutoPCP-multilingual-v2 (built for cross-language prosody) | useful: matching pairs 2.5 vs mismatched 1.9 |
| emotion | emotion2vec+ large label, audEERING arousal/valence/dominance | label changes only; the similarity score barely separates matching from mismatched lines |
| questions | Parselmouth pitch at the end of lines that end with "?" | rough |
| meaning | COMET-Kiwi + a Claude judge (meaning and tone, 1-5) | judge is the most useful; COMET-Kiwi is weaker for low-resource languages |
| broken audio | UTMOSv2 | only very low scores mean anything (dubbing research finds MOS predictors do not track human ratings) |

Flag levels are in `LIMITS` at the top of `pipeline/match.py`; tune them by listening. Licences: AutoPCP and
COMET-Kiwi are CC-BY-NC, the audEERING model CC-BY-NC-SA. `MATCH_NONCOMMERCIAL=off` skips them, `MATCH=off`
skips the report. COMET-Kiwi is gated: accept its terms once at huggingface.co/Unbabel/wmt22-cometkiwi-da
(with the same account as your `HF_TOKEN`).

## Adding a language

Most languages need nothing: `pipeline/langs.py` lists 100+ with their script, ISO code and engine, and any
other code goes to OmniVoice. For better translations add `prompts/style_<code>.md` with the language's rules
(the first run drafts one with Claude: review it). The speaking rate is measured on the first run and kept
in `models/rates.json`.

## Help improve the voice

The goal is a dub you cannot tell from the speaker: timbre, pauses, breathing, emphasis and emotion. Where it
is today for Hocaefendi in Kyrgyz (our own listening, out of 10): timing 9, translation 7.5, voice likeness
6.5, naturalness 6–7, audio quality 6.

Known weak points and ideas, all welcome as pull requests:

- **Voice likeness.** `models/hoca/ft_model.pth` is Seed-VC (whisper-small + wavenet, 22 kHz) fine-tuned for
  a few hundred steps on clips of his talks. More data, longer training, the 44 kHz Seed-VC model, or other
  converters may sound closer. Fine-tuning with batch size 1 crashes (BatchNorm); use 2 or more.
- **Expression.** The voices read in an even tone; real speakers rise, slow down and stress words. Ideas:
  transfer the pitch contour per phrase, pick the take closest to the original prosody.
- **Overlapping speech.** Speaker detection keeps one speaker at a time; people talking over each other get
  one voice.
- **Speed.** ElevenLabs lines get one even speed factor (0.90–1.15); OmniVoice reads each piece at its exact
  length.

To compare a change, dub a 90 s clip (`--clip`) before and after and compare `quality.md` and the same lines
by ear. Please share short before/after clips in the pull request. `pytest tests/` runs the fast checks.

## Project layout

```
dub_video.sh          the one command
setup.sh              one-time setup (environments, Seed-VC, voice model)
config.example.env    settings (copied to config.env, which is git-ignored)
pipeline/             one script per step: fetch, words, speakers, segment, measure, calibrate, translate, meta,
                      review, synth, qc, assemble, package, ontext + common.py, langs.py, elevenlabs.py,
                      claude_call.py, fitcheck.py
tools/                workers that run inside envs/: separation, OmniVoice, speaker detection
app/                  the local web app (server.py + index.html)
prompts/              the Claude prompts; style_<lang>.md = language rules, content_<kind>.md = content rules
voices/<name>/        voice profiles (profile.json)
examples/             reviewed lines, translations and voice references for three talks
tests/                fast checks (pytest)
work/<video id>/      everything for one video (git-ignored); lang/<code>/ for each language
models/, envs/, seed-vc/   models, tool environments, Seed-VC (git-ignored; made by setup.sh)
```

## Contributing

Issues and pull requests are welcome. Keep each step a small script that reads and writes files in
`work/<id>/`, and never commit videos, API keys or `config.env`.

## License

The code is MIT (see `LICENSE`). Seed-VC is a separate project under GPL-3.0, downloaded by `setup.sh`.
OmniVoice is Apache-2.0; the pyannote model is CC-BY-4.0 (gated); audio-separator is MIT. The videos belong
to their publishers. ElevenLabs and Claude are used under their own terms.
