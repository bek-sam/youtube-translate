"""Fast checks of the shared pieces (no models, no network): pytest tests/"""
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import common  # noqa: E402
import langs  # noqa: E402


def test_units_match_old_kyrgyz_syllables():
    old = set("аеёиоөуүыэюяАЕЁИОӨУҮЫЭЮЯ")
    t = "Чынында, бир мүминдин максатында күн сайын тереңдөөгө карай умтулуу болушу керек."
    assert langs.units(t, "ky") == sum(c in old for c in t)


def test_units_for_scripts_without_vowels():
    assert langs.units("你好世界", "zh") == 4
    assert langs.units("مرحبا بالعالم", "ar") == 12
    assert langs.units("Hello world", "en") == 3


def test_engine_router_defaults():
    assert langs.engine("ky") in ("elevenlabs", "omnivoice")
    assert langs.engine("tk") == "omnivoice"          # not in ElevenLabs v4
    assert langs.info("xx")["script"] == "letters"     # unknown code still works


def test_groups_follow_pause_threshold():
    seg = {"start": 10.0, "timing": {"speech_start": 10.0, "speech_end": 16.0,
                                     "pauses": [[1.0, 0.35], [3.0, 0.6]]}}
    assert len(common.groups(seg, 0.5)[0]) == 2
    assert len(common.groups(seg, 0.3)[0]) == 3


def test_ldir_moves_old_layout(tmp_path, monkeypatch):
    I = tmp_path / "vid"
    (I / "dub").mkdir(parents=True)
    (I / "translation.json").write_text('{"1": "a | b"}')
    (I / "segments.json").write_text(json.dumps([{"id": 1, "subtitle": "sub"}]))
    monkeypatch.setenv("TGT_LANG", "ky")
    L = common.ldir(str(I), "ky")
    assert os.path.exists(f"{L}/translation.json") and os.path.isdir(f"{L}/dub")
    assert not (I / "translation.json").exists()
    assert json.load(open(f"{L}/settings.json"))["pause_min"] == 0.5
    assert json.load(open(f"{L}/subtitles.json")) == {"1": "sub"}
    assert common.CTX["pause_min"] == 0.5


def test_new_language_uses_new_pause_threshold(tmp_path):
    L = common.ldir(str(tmp_path), "ru")
    assert json.load(open(f"{L}/settings.json"))["pause_min"] == float(common.cfg("PAUSE_MIN"))


def test_stems_prefer_roformer(tmp_path):
    I = str(tmp_path)
    assert common.stems(I)[1].endswith("htdemucs/audio/no_vocals.wav")
    os.makedirs(f"{I}/stems/roformer")
    for n in ("vocals", "background"):
        sf.write(f"{I}/stems/roformer/{n}.wav", np.zeros(100), 44100)
    assert common.stems(I) == (f"{I}/stems/roformer/vocals.wav", f"{I}/stems/roformer/background.wav")


def test_cer(tmp_path):
    sys.argv = ["qc.py", str(tmp_path)]
    from qc import cer
    assert cer("Салам дүйнө", "салам дүйнө!") == 0
    assert 0 < cer("абвгд", "абвгж") <= 0.2


def test_speaker_at():
    from speakers import speaker_at
    turns = [[0, 5, "A"], [5, 12, "B"]]
    assert speaker_at(turns, 3, 11) == "B"
    assert speaker_at([], 0, 1) is None


def test_cer_mixed_alphabets(tmp_path, monkeypatch):
    import importlib, sys as _s
    monkeypatch.setattr(_s, "argv", ["qc.py", str(tmp_path)])
    qc = importlib.import_module("qc")
    assert qc.cer("кош келиңиз", "кош келиңиз") == 0
    assert qc.cer("он жыл өттү", "on жыl өтtү") < 0.15      # same words, alphabets mixed
    assert qc.cer("Мына", "Келди") > 0.5


def test_match_overlap_and_flags(tmp_path, monkeypatch):
    import importlib, sys as _s
    monkeypatch.setattr(_s, "argv", ["match.py", str(tmp_path)])
    m = importlib.import_module("match")
    assert m.overlap([[0, 2]], [[0, 2]]) == 1
    assert abs(m.overlap([[0, 2]], [[1, 3]]) - 1 / 3) < 1e-6
    good = {"src": "Hello.", "start_off": 0.1, "end_off": 0.2, "overlap": 0.9, "spk_ecapa_own": 0.6,
            "spk_ecapa_other": 0.3, "spk_ecapa_orig_own": 0.7, "autopcp": 2.8, "judge_meaning": 5, "judge_tone": 5}
    assert m.flags_for(good) == []
    bad = dict(good, start_off=0.9, spk_ecapa_other=0.7, autopcp=1.5, src="Really?", end_slope_orig=9,
               end_slope_dub=-9, emo_orig="happy", emo_orig_p=0.9, emo_dub="sad", emo_dub_p=0.8,
               arousal_orig=0.7, arousal_dub=0.4, valence_orig=0.7, valence_dub=0.3)
    f = " | ".join(m.flags_for(bad))
    for w in ("starts", "another speaker", "AutoPCP", "question", "emotion changes"):
        assert w in f
