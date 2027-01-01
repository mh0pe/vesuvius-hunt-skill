# Run guards and noise checks

Tools for work that costs hours or money, and for the question what a pass is worth. They read the job files of [`letter_rule.py`](../kit/letters/letter_rule.py) and load no model. Records, packs and keys stay in your private work folder. The tools refuse to write into this checkout. See them all on a made-up sheet with made-up scores:

```sh
python -B scripts/guards_demo.py "$WORK/guards-demo"
```

## Before a big run

Copy [`examples/run.json`](../examples/run.json) next to your jobs. Add to each job the sheet you mean, the areas you want covered and a few spots you know by eye, in stored pixels.

```json
{
  "scroll": "demo",
  "sheet": "sheet",
  "wanted": {"row": [20, 170, 820, 330]},
  "known": {"ink": {"upright of k5": [709, 250]}, "bare": {"below p1": [115, 400]}}
}
```

```sh
python scripts/check_run.py before "$WORK/run.json"
```

[`check_run.py`](../scripts/check_run.py) runs [`check_job.py`](../scripts/check_job.py) on every job and then refuses the run for any of these reasons.

- **Wrong maps.** Every map must match the list `sums` that `sha256sum` wrote where the maps were made. A list made from your own copies proves nothing. Names in the kit's form must show the scroll and the sheet you mean.
- **Missing papyrus.** Less than `least_cover` of a wanted area is on all maps, or a place lies off the papyrus. A search can only say “nothing here” about the part it covered.
- **Wrong place.** A known ink spot shows no ink, or a bare one does. Take these spots from the same source and through the same conversion as your places. Then a wrong frame, flip or shift shows at once.
- **Too much time or money.** Time a `pilot` on the machine that will do the work, with its storage and all its workers, fetching included. The tool scales it to all places, adds `start_minutes` and compares both limits. Control jobs count as well.

## On a rented machine

1. Write the limit in hours and dollars before you rent. Set a stop that works without you, such as the provider's time limit. An agent that watches is no stop.
2. Write the name of every machine and disk into `rented` when you start it. Never touch one that is not in your list.
3. Keep a listing while they run. Use a command that shows every state, stopped machines and disks too. Without such a command, save the provider's answer word for word and list that file with `cat`. The answers are kept beside the run in `run.machines.json`, so use a command that prints no keys.
4. Bring the results home with a checksum list made on the machine and name it in `results`. Then delete machines and disks. Stopped ones can still cost money, and they can come back when an empty account is filled again.
5. List again with the same command. Enter what you `spent` from the bill and check the end.

```sh
python scripts/check_run.py list "$WORK/run.json" -- your-provider list --all
python scripts/check_run.py after "$WORK/run.json"
```

`after` passes only if all results are home and unchanged, the run kept its limits, and each rented name showed in an earlier listing and is gone from a later one by the same command. A name that never showed proves nothing by its absence.

## How often does noise pass?

A pass is worth little if the same search passes as often where nothing is written. On blank backs of PHerc. 841 sharp models passed 33 of 51. Count it for every batch.

```sh
python scripts/null_audit.py make "$WORK/job.json" "$WORK/null" --each 3
for c in mirror back shifted; do
  python kit/letters/letter_rule.py "$WORK/null/$c.json" "$WORK/$c.json" --scroll "$SCROLL"
done
python scripts/null_audit.py count "$WORK/scores.json" mirror="$WORK/mirror.json" \
  back="$WORK/back.json" shifted="$WORK/shifted.json" --without "$WORK/known.json"
```

- `mirror` reads the same places reflected. Α or Ο look the same there, so only the one-way letters ΒΓΕΖΚΝΞΡΣ count.
- `back` reads the same places on the outer face.
- `shifted` reads places 3.5 to 10 mm beside the named ones. Nearer than that, B2 still names the same letter from the side. On a written sheet some places hit letters you have not named, so this count is an upper limit for noise. A dense sheet may have no room for them.

Keep every place you tried in the front job, the failed ones too. A list of winners always stands out. Each control is a full job under the full rule. The mirror and back values inside `scores.json` have to meet less and are no fair count. `--without` keeps letters you already know from helping your candidates. [`null_audit.py`](../scripts/null_audit.py) says how many passes noise alone would give for the places you tried, and whether the front has clearly more. If it says “too few to tell”, report that. Places on one sheet are not independent, so treat the chance as a screen. If you chose the best of several maps or settings, let the controls choose in the same way.

### The best of 75 placements

`letter_rule.py` tries 75 placements on each map, three sizes and small shifts, and keeps the best one. That helps with faint letters and with noise. So each result also says what the average of all 75 gives (`average`) and whether the letter passes there as well (`holds_on_average`). Count with that question too:

```sh
python scripts/null_audit.py count "$WORK/scores.json" mirror="$WORK/mirror.json" \
  back="$WORK/back.json" shifted="$WORK/shifted.json" --average
```

Measured on 1 January 2027 with original B2 and the kit's pass marks, on 1,705 letters with settled names (17 scrolls) and 3,957 places on the backs of 13 scrolls. Maps at one depth, by Readers V3 and V4 and the Studio model.

| Maps and placement | Letters that pass | Of these right | Blank backs that pass |
|---|---:|---:|---:|
| three readers together, best placement | 54% | 90% | 13.7% |
| three readers together, also on average | 38% | 98% | 1.0% |
| V3 alone, best placement | 88% | 71% | 56% |
| V3 alone, average | 43% | 92% | 3.9% |

The average costs real letters, too. Keep those as leads. Never take a pass from one map and one placement for evidence. The full rule also asks for five depths, which this test didn't have.

A test that finds nothing proves no bare papyrus either, until it has shown that it finds letters you know. The last section counts that.

For words and rows, `null_audit.py rows "$WORK/rows.json" "$WORK/null-rows.json"` shuffles the letters within each row. Put both files through the same [language check](../language/README.md) and the same rule, write the outcomes down as `{"1": true, "2": false}`, and count them in the same way.

## A blind reader

```sh
python scripts/blind_pack.py make "$WORK/job.json" "$WORK/pack" "$WORK/key.json" --letters "$WORK/letters.json"
python scripts/blind_pack.py score "$WORK/key.json" "$WORK/reader-1.json" "$WORK/reader-2.json"
```

`letters.json` holds your readings, `{"proposed": {"p1": "Β"}, "known": {"k1": "Ε"}}`. [`blind_pack.py`](../scripts/blind_pack.py) cuts pictures of one size and scale and gives them numbers for names. It mixes your candidates with known letters and with controls: the same places on the back, mirrored one-way letters and shifted places. Give a fresh AI reader the pack folder and nothing else. Keep the key where it cannot look, and score when all answers are in.

To read a whole view instead of single places, and to settle it with a third reader, see [reading a view by eye](reading.md#two-readers-and-a-third).

A reader that misses known letters cannot tell you that a place is empty. One that names letters on many controls cannot support a reading. Agreement between two readers means little if they agree on letters in the controls too.

## Which step lost the letter?

```sh
python scripts/where_lost.py "$WORK/known.json" --job "$WORK/job.json" letter="$WORK/scores.json" ladder="$WORK/ladder.json"
```

Use letters that an edition or another tracing already settles, as `{"k1": "Ε"}`. [`where_lost.py`](../scripts/where_lost.py) follows each one from the `sheet` (is the place on this surface?) to the `map` (does any stroke stand out?), the letter score and the later steps you name. Work on the step that loses most before you train another reader. A letter lost at the score and back at the ladder came from its neighbours. It was not seen.

Check the places before you blame a step. Six drawn letters on one made-up map were named by B2 (fold 3) in 48 of 48 tries from 1 mm beside their centre, in 29 from 2 mm and in 3 from 3 mm.
