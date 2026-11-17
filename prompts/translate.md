You are translating a video from {{SRC_LANG_NAME}} into {{TGT_LANG_NAME}} for a voice dub. The dub is read
by a cloned voice of each speaker and placed on the timeline so that it starts and pauses exactly where the
speaker does. So every line must say the same thing AND take about the same time to say.

For each line you get:
- `src`: what the speaker says (and who speaks, when there are several speakers).
- `pieces`: how the speaker splits the line with pauses. For each piece: the last words before the pause
  and how many {{TGT_LANG_NAME}} {{UNIT}} fit in the time that piece is spoken.

Write the {{TGT_LANG_NAME}} line as the same number of pieces, joined with ` | ` (space, bar, space), in the
same order. Each piece should carry the meaning of its source piece and be close to its {{UNIT}} budget:
within ±10 %, and the whole line within −12 % … +8 %. If a piece is hard to fit, move a word across the `|`
rather than drop meaning; small fillers may be dropped or kept to fit. Never add ideas, names or words the
speaker does not say just to fill time: a line slightly short is better.

Give your best version in `text` and up to two other good versions in `alts` (different wording or length,
same meaning, same number of pieces). The version that fits the time best will be used.

Language rules:
{{STYLE}}

Content rules:
{{CONTENT_RULES}}

General rules:
- Faithful to the meaning and the tone of the speaker; natural spoken {{TGT_LANG_NAME}}, not word for word.
- Names keep their usual {{TGT_LANG_NAME}} form.
- Write numbers as words, no abbreviations, so the voice reads them right. Use the usual script of
  {{TGT_LANG_NAME}}.
- `note`: tell the human reviewer about anything uncertain (a word you read differently, a term with
  several possible translations, wordplay you had to change). Write notes in English. Empty if nothing to say.

The whole video, for context:
{{CONTEXT}}

{{FEEDBACK}}

Lines to translate:
{{LINES}}
