# Reading a view by eye

For people and AI agents who look at ink maps. It comes before any model names a letter. It doesn't replace the [letter rule](protocol.md#5-test-letters-artifacts-and-scribal-marks) or the [blind pack](run-guards.md#a-blind-reader). Readings stay in your private work folder.

## Look first, then ask a model

1. Look at the whole view, then at every reader and depth by itself. If a second look shows only haze and fibres as well, write that down and go on. An empty view is a result.
2. Write down every possible letter from its strokes, with a confidence, and a second name where there is one. Do this before you see a score, a text or another reader's work.
3. Drop only what you can explain, and say why: a fibre, the edge of a hole, a tile seam, a blot that the back has too. Faint ends and spots beside a letter stay.
4. [Tune the patch](photocraft.md#tuning-for-faint-ink) where a clear row breaks off or a letter lacks a stroke.
5. Outline the strokes, lay them over the view and look again. What you add now is round 2.
6. Now ask for scores. If a score changes a name, keep both.

## Outline the strokes

A reading is a JSON file in the pixels of its picture. Every point of a stroke carries its own width, because strokes swell and thin. Leave `name` out for strokes that have no name yet.

```json
{
  "reader": "A",
  "picture": "view.png",
  "size": [4000, 3000],
  "mm": 0.03,
  "letters": [
    {
      "name": "Α",
      "second": "Λ",
      "confidence": 0.7,
      "round": 1,
      "strokes": [[[412, 300, 14], [430, 342, 22], [447, 391, 16]]]
    }
  ]
}
```

```sh
python scripts/readings.py draw "$WORK/reader-1.json" "$WORK/reader-1.svg" --picture view.png
```

[`readings.py`](../scripts/readings.py) draws each stroke at its own width, half transparent, so the ink under it stays visible. Blue is a guess, yellow is even, red is certain. A dashed edge marks a later round. Names, confidence, rounds, centre lines and widths are stored in the SVG as well.

## Two readers and a third

Give the same view to two readers who don't see each other's work.

```sh
python scripts/readings.py compare "$WORK/reader-1.json" "$WORK/reader-2.json" \
  "$WORK/third" "$WORK/third-key.json"
python scripts/readings.py settle "$WORK/third-key.json" "$WORK/reader-3.json" "$WORK/table.json"
```

`compare` joins letters whose middles lie within 1.5 mm. The folder `third` is for a third reader, together with the view. It lists the places where the two differ or only one saw a letter, without any names, mixed with as many letters on which both agree. Keep the key where the reader cannot look.

`settle` takes a name when two of three readers give it. Everything else stays in the table as open, with all names. Open is not wrong. It also says how many of the agreed letters the third reader named. If that is few, the other answers of this reader count for little.

Two readers can agree on noise. So give them views of the back in between, unmarked, about one in ten, and use the [blind pack](run-guards.md#a-blind-reader) for the letters you want to report.

## What flatters a reading

- **Letters picked by eye on the same map.** Original B2 named 88% of 895 letters that people had marked on the very map it read, and 64% of 849 letters that were named on another surface, by papyrologists or from an edition. Test a letter reader on the second kind.
- **The best of many tries.** See [how much the best placement adds](run-guards.md#the-best-of-75-placements).
- **The mirror.** Real ink stays real ink in a mirror. It tests one-way letters. It says nothing about dots and bars, or about whether there is writing at all.
- **Places beside a letter.** A model often names the neighbour there.
- **“No ink marked here.”** That doesn't make a place blank. Use the back, or ground that a person has checked.
- **Level strokes.** Fibres run level on the written face and upright on the back. Test bars and dashes on the back as it is and turned by a quarter.
- **Fluent text.** A language model can make good Greek out of crossed fibres. Freeze the letters first, and try the model on letters you have hidden.

## Many readers at once

- Save after every view. What exists only in an agent's memory is gone when it stops.
- Give each reader a folder of its own. Shared helper files get overwritten.
- Keep the same agent for the second round and send your comments there.
- Ask for the scripts, for what helped and for what failed.
