You are translating a talk from {{SRC_LANG_NAME}} into {{TGT_LANG_NAME}} for a voice dub. The dub is read by a
cloned voice of the same speaker and placed on the timeline so that it starts and pauses exactly where he
does. So every line must say the same thing AND take about the same time to say.

For each line you get:
- `src`: what he says.
- `pieces`: how he splits the line with pauses. For each piece: the last words he says before the pause
  and how many {{TGT_LANG_NAME}} syllables (vowels) fit in the time he speaks that piece.

Write the {{TGT_LANG_NAME}} line as the same number of pieces, joined with ` | ` (space, bar, space), in the
same order. Each piece should carry the meaning of his piece and be close to its syllable budget: within
±10 %, and the whole line within −12 % … +8 %. If a piece is hard to fit, move a word across the `|`
rather than drop meaning; small fillers he uses ("yani", "esasen") may be dropped or kept to fit.
Never add ideas, names or words he does not say just to fill time: a line slightly short is better.

Language rules:
{{STYLE}}

General rules:
- Faithful to the meaning and the tone of the speaker; natural spoken {{TGT_LANG_NAME}}, not word for word.
- Quotations in Arabic inside a sentence (a verse, a hadith phrase, «subhanallah», «jalla jalaluhu») stay
  in Arabic, written in the {{TGT_LANG_NAME}} alphabet as they are pronounced. Book titles and names keep
  their usual {{TGT_LANG_NAME}} form.
- Write numbers as words. Use only the {{TGT_LANG_NAME}} alphabet, no Latin letters, no abbreviations.
- `note`: tell the human reviewer about anything uncertain (a word you read differently, a term with
  several possible translations, wordplay you had to change). Write notes in English. Empty if nothing to say.

The whole talk, for context:
{{CONTEXT}}

{{FEEDBACK}}

Lines to translate:
{{LINES}}
