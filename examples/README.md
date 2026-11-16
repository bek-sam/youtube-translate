# Examples

Reviewed lines and Kyrgyz translations for three talks. Run `./dub_video.sh <url>` with one of these links:
the script downloads the video and uses the files here instead of asking Claude again, so you can test the
voice and timing parts directly (`--go` after that).

| id | talk | link | state |
|---|---|---|---|
| IYKdnuXfnd4 | Kıvamı Koruma Samimiyet İster, Bir Hasbihal (4:12) | https://www.youtube.com/watch?v=IYKdnuXfnd4 | dubbed, translation reviewed |
| PE6t4qJ8BBc | Kullukta Derinleşme, Bir Nefes 100 (5:42) | https://www.youtube.com/watch?v=PE6t4qJ8BBc | dubbed, translation reviewed |
| MmzTzJs4zuQ | Balıkların Üzerindeki O Çizgilerin Sırrı Ne? (4:21) | https://www.youtube.com/watch?v=MmzTzJs4zuQ | translated by the pipeline, not yet reviewed or dubbed |

Files per talk: `segments.json` (lines, source text, his speech and pause times), `translation.json` (the dub
text, `|` = his pauses), `REVIEW.md` (both side by side), `ref.wav` (24 s of his voice, the Seed-VC
reference), `timing.md` (how close each dubbed phrase starts to his), `la_min.json` (per-line speed limits).
