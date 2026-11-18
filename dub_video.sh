#!/bin/zsh
# Dub a YouTube video into other languages, each speaker in their own (cloned) voice, timed to the original.
#
#   ./dub_video.sh <url>                       part 1: download, separate, speakers, lines, timing,
#                                              translation -> stops at work/<id>/lang/<code>/REVIEW.md
#   ./dub_video.sh <url> --go                  part 2: voices, checks, finished videos and dub tracks
#   ./dub_video.sh <url> --auto                both parts, no stop (REVIEW.md lists only flagged lines)
#   ./dub_video.sh <url> --redo 3,10           read lines 3 and 10 again (old takes kept in dub/old_tryN/)
# options: --langs ky,ru,en   target languages (default TGT_LANGS or TGT_LANG in config.env)
#          --lang ky          with --redo: which language
#          --clip 60-150      only that part of the video (seconds), in its own folder <id>@60-150
# <url> can also be the video id or its work/<id> folder. Settings: config.env (see config.example.env).
set -e
ROOT=${0:A:h}
PY=$ROOT/.venv/bin/python
P=$ROOT/pipeline
[ -x $PY ] || { echo "Run ./setup.sh first"; exit 1; }
[ -n "$1" ] || { sed -n '2,13p' $0 | sed 's/^# \{0,1\}//'; exit 1; }
URL=$1; shift
MODE=prep; LANGS=""; REDO=""; ONE=""
while [ $# -gt 0 ]; do
  case $1 in
    --go) MODE=go ;;
    --auto) MODE=auto ;;
    --redo) MODE=redo; REDO=$2; shift ;;
    --langs) LANGS=$2; shift ;;
    --lang) ONE=$2; shift ;;
    --clip) export CLIP=$2; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
  shift
done
[ -n "$LANGS" ] && export TGT_LANGS=$LANGS
cfg() { $PY -c "import sys; sys.path.insert(0, '$P'); from common import cfg; print(cfg(sys.argv[1]))" "$1"; }
LANGS=$($PY -c "import sys; sys.path.insert(0, '$P'); from common import tgt_langs; print(' '.join(tgt_langs()))")
[ -n "$ONE" ] && LANGS=$ONE
DIR=$($PY -c "import sys; sys.path.insert(0, '$P'); from common import video_dir; print(video_dir(sys.argv[1]))" "$URL")
step() { echo "\n== $1"; }
# the video's language once fetch.py / words.py found it (SRC_LANG=auto): every later step reads it
src() { [ -f $DIR/src_lang.txt ] && export SRC_LANG=$(cat $DIR/src_lang.txt) || true; }
lname() { $PY -c "import sys; sys.path.insert(0, '$P'); from langs import name; print(name(sys.argv[1]))" "$1"; }

prep() {
  step "1/6 download and split the voice from the background"
  $PY $P/fetch.py "$URL"
  src
  ID=${DIR:t}
  if [ -d $ROOT/examples/$ID ] && [ ! -f $DIR/segments.json ]; then
    echo "using the reviewed lines and translation from examples/$ID"
    mkdir -p $DIR/lang/ky
    for f in segments.json ref.wav; do [ -f $ROOT/examples/$ID/$f ] && cp $ROOT/examples/$ID/$f $DIR/; done
    for f in translation.json translation_notes.json la_min.json; do
      [ -f $ROOT/examples/$ID/$f ] && cp $ROOT/examples/$ID/$f $DIR/lang/ky/
    done
    [ -f $DIR/lang/ky/settings.json ] || echo '{"pause_min": 0.5}' > $DIR/lang/ky/settings.json
  fi
  step "2/6 word timings"
  [ -f $DIR/words.json ] || $PY $P/words.py $DIR
  src
  echo "source language: $(lname $(cfg SRC_LANG))"
  step "3/6 speakers"
  [ -f $DIR/segments.json ] || $PY $P/speakers.py $DIR
  step "4/6 split into lines (Claude)"
  if [ -f $DIR/segments.json ]; then echo "segments.json exists: kept"; else $PY $P/segment.py $DIR; fi
  step "5/6 measure the pauses, cut each speaker's voice reference"
  $PY $P/measure.py $DIR > $DIR/measure.log && tail -1 $DIR/measure.log
  $PY $P/speakers.py refs $DIR
  $PY $P/voicematch.py $DIR || echo "(voice match failed: base voice from config.env)"
  for L in ${=LANGS}; do
    step "6/6 translate into $(lname $L) (Claude)"
    export TGT_LANG=$L
    $PY $P/calibrate.py $DIR
    if [ -f $DIR/lang/$L/translation.json ]; then echo "translation.json exists: kept"; else $PY $P/translate.py $DIR; fi
    $PY $P/meta.py $DIR || echo "(no translated title: skipped)"
    [ -f $DIR/lang/$L/REVIEW.md ] || $PY -c "import sys; sys.path.insert(0, '$P'); from review import write_review; write_review('$DIR')"
  done
}

voice() {
  src
  for L in ${=LANGS}; do
    export TGT_LANG=$L
    [ -f $DIR/lang/$L/translation.json ] || { echo "Run part 1 first for $L: ./dub_video.sh $URL --langs $L"; exit 1; }
    step "$(lname $L): taking your edits from REVIEW.md"
    $PY $P/review.py apply $DIR
    step "$(lname $L): voices"
    $PY $P/synth.py $DIR
    step "$(lname $L): checking every line (closed loop)"
    $PY $P/qc.py $DIR --fix
    step "$(lname $L): assemble"
    $PY $P/assemble.py $DIR
    $PY $P/qc.py $DIR --timing
    if [ -f $DIR/lang/$L/dub/.reassemble ]; then rm $DIR/lang/$L/dub/.reassemble; step "$(lname $L): assemble again with the shorter lines"; $PY $P/assemble.py $DIR; fi
    $PY $P/qc.py $DIR --report
    if [ "$(cfg MATCH)" != off ]; then step "$(lname $L): match report (voice, emotion, prosody, timing, meaning)"; $PY $P/match.py $DIR || echo "(match report failed: skipped)"; fi
    if [ "$(cfg ONTEXT)" = on ]; then step "$(lname $L): on-screen text (experimental)"; $PY $P/ontext.py $DIR || echo "(on-screen text failed: skipped)"; fi
    [ $MODE = auto ] && $PY -c "import sys; sys.path.insert(0, '$P'); from review import write_review; write_review('$DIR', only_flagged=True)"
  done
  step "package: all languages in one file + upload checklist"
  $PY $P/package.py $DIR ${LANGS// /,}
}

case $MODE in
  prep)
    prep
    echo "\nPart 1 done. Check and edit:"
    for L in ${=LANGS}; do echo "  $DIR/lang/$L/REVIEW.md"; done
    echo "Then run:  ./dub_video.sh $URL --go${TGT_LANGS:+ --langs $TGT_LANGS}${CLIP:+ --clip $CLIP}"
    [ -t 1 ] && command -v open >/dev/null && open $DIR/lang/${${=LANGS}[1]}/REVIEW.md || true
    ;;
  go) voice ;;
  auto) prep; voice ;;
  redo)
    for L in ${=LANGS}; do
      export TGT_LANG=$L
      $PY $P/review.py apply $DIR
      $PY $P/synth.py $DIR --only $REDO --force
      $PY $P/qc.py $DIR --only $REDO
      $PY $P/assemble.py $DIR
      $PY $P/qc.py $DIR --report
    if [ "$(cfg MATCH)" != off ]; then step "$(lname $L): match report (voice, emotion, prosody, timing, meaning)"; $PY $P/match.py $DIR || echo "(match report failed: skipped)"; fi
    done
    ;;
esac
echo "\nDone: $DIR"
