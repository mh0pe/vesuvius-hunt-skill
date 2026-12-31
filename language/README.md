# Optional language checks

Use these checks after recording the shapes and letter weights from the images. Freeze the rows, alternatives, orientation, mirror control and comparison plan before searching for words. Keep the input, index, results and logs in an authorized private folder outside the repository. The index encodes the texts and can be reversed.

## Build the word and character models

Set `WORK` to an absolute working directory outside the repository. Prepare a UTF-8 JSON Lines file with one document per line, a `source` of `papyrus` or `general`, and Greek text in `text`. Keep word boundaries. Include a word of 2–16 letters and a continuous run of at least seven letters. The builder works in memory.

```sh
export HUNT_LANGUAGE_DIR="$WORK/language"
python -B language/build_assets.py --jsonl "$WORK/documents.jsonl"
```

Keep the variable set when you run the tools. The builder generates word counts, a vocabulary, a seven-character model and widths, plus a checksum manifest. Widths default to 3 mm. To supply measured widths use `--widths widths.json` with one value in millimetres per Greek capital, each between 1.2 and 6.4. Rebuilt models depend on your texts and widths. Only load pickle files you generated or trust. For a synthetic test in a fresh directory, use `--demo` in place of `--jsonl FILE`. Synthetic scores have no linguistic meaning.

## Choose a check

Run from the repository root. Set `WORK` to an existing private directory. Each run needs a fresh output directory.

```sh
python3 -B language/context.py "$WORK/rows.json" "$WORK/word-run" --fit --order
python3 -B language/context.py "$WORK/rows.json" "$WORK/parallel-run" --index "$WORK/letters.npz"
```

- `--fit` runs the ladder word fitter for rows with at least three weighted signs. It uses the ladder's trusted word counts.
- `--order` checks rows with at least four weighted signs. It uses the ladder's language model, widths and vocabulary. When a word appears, each of 60 shuffled decodes uses its own scores.
- `--index` searches for parallel passages. This step only needs Python, NumPy, SciPy and the local index. It can run separately or with the other two options. Use `--all` to force every eligible group through the full index.

The first two options call the sibling [ladder kit](../kit/ladder/kit/) and require its dependencies and trusted local assets. They accept previously recorded letter weights without running the image reader again. Review their private logs if a stage fails.

## Prepare the passage index once

The passage search uses its own numeric index. Use the same JSON Lines format and include at least 400 usable papyrus letters with enough intact runs for sampling. The builder strips accents, spaces and punctuation and treats a token containing `~` as one unknown sign. It places papyri first, keeps input order within each set and adds 60 unknown positions after each document.

```sh
python3 -B language/prepare.py --jsonl "$WORK/documents.jsonl" "$WORK/letters.npz"
```

Record the corpus edition, permissions and index checksum privately. Changing the corpus changes the comparison. No source editions or indexes are bundled.

## Record one surface per input

Use a JSON object with a `rows` array, top to bottom. Each row has an integer `line`, an array of `slots` in reading order and optionally a second array `mirrored` measured on a mirrored image. Use the same horizontal origin for all rows. The following is a synthetic example of the format.

```json
{"rows":[{"line":1,"slots":[
  {"x":0,"p":{"Α":0.5,"Ω":0.2}},
  {"x":3,"letters":"Ξ"},
  {"gap":[0,1]},
  {"x":9,"p":{"Β":0.4,"Ν":0.3}},
  {"x":12,"p":{"Ζ":0.6}}
]}]}
```

Give `x` in millimetres. Use a Greek capital to weight mapping for `p` or 24 values in alphabet order. With `letters` alone, the first alternative receives weight 1 and the others 0.6. An unweighted sign occupies one position. Use `gap` for a range of missing positions. Passage search tests the two endpoints and keeps up to four combinations per row. Keep rows within 60 positions.

## Interpret results

`plan.json` records the input checksum and counts. Files `r0.json`, `r1.json` and so on follow the input order starting at zero. A mirror is scored separately. The joint check uses rows with at least two weighted signs when two qualify and the surface has six or more. It tests line lengths from 14 to 34 and allows two positions of horizontal drift.

Each eligible row gets 200 papyrus shuffles and 40 simulated positive controls. The full index runs automatically for ordinary rows or joint groups with eight or more weighted signs, or whenever either papyrus comparison reaches 0.05. Mirrored rows use that same cutoff. Full searches use up to 199 shuffles and stop once both measures have ten ties or better. A null result field means that comparison was skipped.

`papyri` and `all` give the best score, count within half a bit of it and log₂ mean fit. Each `best_*` entry gives the score, absolute offset, document number and offset within that document, all offsets and numbers starting at zero. Check that any proposed match lies within one intact document. Padding marks boundaries but a joint alignment can jump across them.

Treat shuffle fractions as exploratory comparisons. The controls estimate retrieval under assumptions about weight quality. Neither validates a reading. Count every trial and check any hypothesis independently against the images.

This portable adaptation of the December 28 runner uses NumPy and SciPy, a fixed shuffle seed and anonymous offsets. To accelerate the inner loops with the optional C kernel ([`fast_search.c`](fast_search.c), AVX-512 with portable C99 fallback), compile:

```sh
cc -O3 -std=c99 -shared -fPIC -o language/libfast_search.so language/fast_search.c -lm
```

Set `HUNT_DISABLE_FAST_SEARCH=1` to force the pure NumPy/SciPy fallback for parity checks. Run the offline synthetic test with `python3 -B language/test_local.py`.

