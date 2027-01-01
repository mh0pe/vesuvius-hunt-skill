"""Offline tests of the run check, null audit, blind pack and lost-letter table on a made-up sheet."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import struct
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "language"), str(ROOT / "kit/letters"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import blind_pack
import check_run
import context
import guards_demo
import letter_rule
import null_audit
import where_lost


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Run the whole demo once. Tests work on copies of its folder."""
    folder, said = tmp_path_factory.mktemp("guards") / "demo", io.StringIO()
    with redirect_stdout(said):
        guards_demo.main([str(folder)])
    return folder, said.getvalue()


@pytest.fixture
def work(demo, tmp_path):
    # copy2 keeps the times, which `after` compares with the last listing.
    return Path(shutil.copytree(demo[0], tmp_path / "work"))


def edit(path, **changes):
    """Change a JSON record. None takes a key out."""
    data = json.loads(path.read_text(encoding="utf-8")) | changes
    data = {k: v for k, v in data.items() if v is not None}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def cli(tool, *words, capsys):
    """Run a command line in this process. Return exit code and all it printed."""
    capsys.readouterr()
    try:
        tool.main([str(w) for w in words])
        code = 0
    except SystemExit as stop:
        code = stop.code
    said = capsys.readouterr()
    return code, said.out + said.err


def test_demo_shows_every_tool(demo):
    folder, said = demo
    for line in (
        "Ready. 4 jobs on 20 maps.",
        "32 places need about 0.43 h and $0.26.",
        "front: 4 of 4 pass, 3 with a one-way letter",
        "The front stands out from every control.",
        "k3 (Β) was lost at sheet.",
        "k2 (Κ) was lost at map.",
        "k4 (Ν) was lost at letter, read as Η with 0.62, numerical_pass. It is back at ladder.",
        "2 of 5 known letters came through to ladder.",
        "false letters on controls: 15 of 15",
        "Gone: demo-machine, demo-disk.",
    ):
        assert line in said
    assert str(folder) not in said


def test_demo_refuses_the_checkout_and_old_folders(demo, capsys):
    for folder in (ROOT / "examples/demo", demo[0]):
        assert cli(guards_demo, folder, capsys=capsys)[0] == 2
    assert not (ROOT / "examples/demo").exists()


# ---- check_run.py before ---------------------------------------------------


def repaint(path, change):
    """Change the pixels of one map and keep its name."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    change(image)
    assert cv2.imwrite(str(path), image)


def relist(work):
    """Write the checksum list again, as if these maps came from their maker."""
    maps = sorted((work / "maps").iterdir())
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()} *maps/{p.name}\n" for p in maps]
    (work / "maps.sha256").write_text("".join(lines), encoding="utf-8")


def a_map(work, reader="v3g", face="rev", depth="+0"):
    return work / "maps" / f"demo__sheet__{reader}__{face}__{depth}.png"


def other_bytes(work):
    repaint(a_map(work), lambda image: image.__setitem__((5, 5), 99))


def unlisted(work):
    lines = (work / "maps.sha256").read_text(encoding="utf-8").splitlines(keepends=True)
    (work / "maps.sha256").write_text("".join(lines[1:]), encoding="utf-8")


def empty_copy(work):
    a_map(work).write_bytes(b"")


def other_sheet(work):
    edit(work / "job.json", sheet="sheet2")


def hole(work):
    repaint(
        a_map(work, depth="+8"),
        lambda image: image.__setitem__((slice(170, 330), slice(300, 600)), 0),
    )
    relist(work)


def thin_strip(work):
    """Take away a strip above the letters. Every place and spot stays covered."""
    image = a_map(work, "v5r1g", "fwd", "-4")
    repaint(image, lambda image: image.__setitem__((slice(170, 200), slice(None)), 0))
    relist(work)


def off_papyrus(work):
    signs = json.loads((work / "job.json").read_text(encoding="utf-8"))["signs"]
    edit(work / "job.json", signs=signs | {"p9": [870, 250]})


def flipped_frame(work):
    """Turn every map over and list it again. Only the known spots can tell."""
    for path in (work / "maps").iterdir():
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        image[:, :845] = image[:, 844::-1]
        cv2.imwrite(str(path), image)
    relist(work)


@pytest.mark.parametrize(
    "spoil, message",
    [
        (other_bytes, "differs from the listed original"),
        (unlisted, "is not in the maker's list"),
        (empty_copy, "v3 rev +0 requires a PNG."),
        (other_sheet, "names another scroll or sheet"),
        (hole, "3 of 10 places lie off the papyrus, such as p3"),
        (thin_strip, "Do not start.\njob.json: row: 81% of 2.0 cm² is on every map"),
        (off_papyrus, "1 of 11 places lie off the papyrus, such as p9"),
        (flipped_frame, "upright of k5 should be ink but has"),
        (lambda w: edit(w / "job.json", sheet=None), "Name scroll and sheet."),
        (
            lambda w: edit(w / "job.json", wanted={"row": [20, 120]}),
            "Name the wanted areas and give each as a box.",
        ),
        (
            lambda w: edit(w / "job.json", wanted=None),
            "Name the wanted areas and give each as a box.",
        ),
        (lambda w: edit(w / "job.json", fold=1), "requires B2 fold 3"),
        (lambda w: edit(w / "run.json", limit={"hours": 0.4, "dollars": 9}), "is enough for 28."),
        (lambda w: edit(w / "run.json", limit={"hours": 9, "dollars": 0.2}), "is enough for 20."),
        (lambda w: edit(w / "run.json", pilot={"places": 8, "minutes": 0}), "Time a pilot first."),
        (
            lambda w: edit(w / "run.json", start_minutes=-1),
            "Give start_minutes as a number from 0.",
        ),
        (lambda w: edit(w / "run.json", limit=None), "The run record lacks 'limit'."),
        (lambda w: edit(w / "run.json", jobs=[]), "List the jobs."),
        (lambda w: (w / "maps.sha256").write_text("", encoding="utf-8"), "lists no file"),
        (
            lambda w: (w / "maps.sha256").write_text("abc  maps/x.png\n", encoding="utf-8"),
            "needs lines as sha256sum",
        ),
        (lambda w: (w / "run.json").unlink(), "No such file"),
    ],
)
def test_before_refuses(work, capsys, spoil, message):
    assert cli(check_run, "before", work / "run.json", capsys=capsys)[0] == 0
    spoil(work)
    code, said = cli(check_run, "before", work / "run.json", capsys=capsys)
    assert code == 1 and message in said and "Ready" not in said


def test_before_names_every_problem_at_once(work, capsys):
    other_bytes(work)
    off_papyrus(work)
    edit(work / "run.json", limit={"hours": 0.1, "dollars": 9})
    _, said = cli(check_run, "before", work / "run.json", capsys=capsys)
    assert said.count("differs from the listed original") == 1
    assert "off the papyrus" in said and "is enough for 0." in said


def test_before_accepts_a_free_run_with_other_names(work, capsys):
    """Names without the five parts say nothing. A run without a price needs no stop."""
    job = json.loads((work / "job.json").read_text(encoding="utf-8"))
    for reader in ("v3g", "v5r1g"):
        for path in list((work / "maps").glob(f"*__{reader}__*")):
            face, depth = path.stem.split("__")[3:]
            path.rename(path.with_name(f"{reader[:2]}-{face}-{depth}.png"))
    relist(work)
    maps = {r: f"maps/{r}-{{face}}-{{d}}.png" for r in job["maps"]}
    edit(work / "job.json", maps=maps, known=None)
    edit(work / "run.json", jobs=["job.json"], dollars_per_hour=0)
    code, said = cli(check_run, "before", work / "run.json", capsys=capsys)
    assert code == 0 and "Ready. 1 jobs on 20 maps." in said
    assert "No known ink given." in said and "shutdown" not in said


def test_pixels_and_centres(tmp_path):
    cv2.imwrite(str(tmp_path / "color.png"), np.zeros((4, 4, 3), np.uint8))
    for name in ("color.png", "none.png"):
        with pytest.raises(ValueError, match="Cannot decode"):
            check_run.pixels(tmp_path / name)
    assert check_run.centre([1, 2, 3, 6]) == (2, 4, 0.0)
    assert check_run.centre([1, 2]) == (1, 2, 0.0) and check_run.centre([1, 2, 5]) == (1, 2, 5)
    maps = [np.full((9, 9), v, np.uint8) for v in (1, 255)]
    assert check_run.ink(maps, 4, 4, 1).tolist() == [[0.5] * 3] * 3
    assert check_run.ink(maps, 0, 0, 1).shape == (2, 2)


# ---- check_run.py list and after -------------------------------------------


def listing(work, text, capsys):
    (work / "provider.txt").write_text(text, encoding="utf-8")
    return cli(
        check_run, "list", work / "run.json", "--", "cat", work / "provider.txt", capsys=capsys
    )


def fresh(work):
    """Start again with a machine that nobody has listed yet."""
    (work / "run.machines.json").unlink()


def test_after_needs_a_listing_that_once_showed_the_machine(work, capsys):
    fresh(work)
    code, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert code == 1 and said.count("so its absence proves nothing") == 2
    listing(work, "no machines", capsys)
    code, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert code == 1 and "demo-disk was in no listing while it ran" in said


def test_after_finds_what_is_left(work, capsys):
    fresh(work)
    code, said = listing(work, "demo-machine on\ndemo-disk 20 GB", capsys)
    assert code == 0 and "Shows demo-machine, demo-disk." in said
    _, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert said.count("was still there at 20") == 2
    # A longer name is another machine. A stopped disk is still ours.
    listing(work, "demo-machine-2 on\nstopped: demo-disk", capsys)
    code, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert code == 1 and "demo-disk was still there" in said and "demo-machine was" not in said
    listing(work, "demo-machine-2 on", capsys)
    assert cli(check_run, "after", work / "run.json", capsys=capsys)[0] == 0


def test_after_rejects_a_failed_or_an_old_listing(work, capsys):
    fresh(work)
    listing(work, "demo-machine on\ndemo-disk 20 GB", capsys)
    (work / "provider.txt").unlink()
    command = "list", work / "run.json", "--", "cat", work / "provider.txt"
    code, said = cli(check_run, *command, capsys=capsys)
    assert code == 0 and "Exit 1. Shows none of ours." in said
    code, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert code == 1 and said.count("failed") == 2
    listing(work, "no machines", capsys)
    assert cli(check_run, "after", work / "run.json", capsys=capsys)[0] == 0
    later = (work / "run.machines.json").stat().st_mtime + 60
    os.utime(work / "scores.json", (later, later))
    code, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert code == 1 and "last checked before the results came" in said


def test_after_wants_the_same_command_that_showed_the_machine(work, capsys):
    fresh(work)
    listing(work, "demo-machine on\ndemo-disk 20 GB", capsys)
    cli(check_run, "list", work / "run.json", "--", "echo", "all quiet", capsys=capsys)
    code, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert code == 1 and said.count("was still there") == 2


def test_after_checks_results_and_limits(work, capsys):
    edit(work / "run.json", spent={"hours": 1.5, "dollars": 0.9})
    _, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert "1.5 hours spent of 1" in said and "dollars spent" not in said
    edit(work / "run.json", spent={"hours": 0.5, "dollars": 0.3}, machines=3)
    _, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert "name every rented machine and disk" in said
    (work / "scores.json").write_text("{}", encoding="utf-8")
    _, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert "scores.json differs from the listed original" in said
    (work / "scores.json").unlink()
    _, said = cli(check_run, "after", work / "run.json", capsys=capsys)
    assert "scores.json is missing" in said


def test_list_keeps_records_private_and_needs_a_command(work, capsys):
    code, said = cli(check_run, "list", work / "run.json", capsys=capsys)
    assert code == 1 and "Give the listing command" in said
    command = "echo", "--all", "-h", "demo-disk"
    code, said = cli(check_run, "list", work / "run.json", "--", *command, capsys=capsys)
    assert code == 0 and "Shows demo-disk." in said
    entry = check_run.read(work / "run.machines.json")[-1]
    assert entry["command"] == list(command) and entry["text"] == "--all -h demo-disk\n"
    code, said = cli(check_run, "list", work / "run.json", "--", "no-such-command", capsys=capsys)
    assert code == 1 and "no-such-command" in said
    code, said = cli(check_run, "list", ROOT / "examples/run.json", "--", "true", capsys=capsys)
    assert code == 1 and "outside this checkout" in said
    assert not (ROOT / "examples/run.machines.json").exists()


# ---- null_audit.py ---------------------------------------------------------


def test_controls_turn_the_same_places_and_move_others(work, tmp_path, capsys):
    job = check_run.read(work / "job.json")
    null_audit.make(work / "job.json", tmp_path / "null", each=3, seed=5)
    mirror, back, shifted = (
        check_run.read(tmp_path / "null" / f"{name}.json") for name in ("mirror", "back", "shifted")
    )
    assert mirror["signs"] == back["signs"] == job["signs"]
    assert (mirror["written"], mirror["back"], mirror["mirror"]) == ("rev", "fwd", True)
    assert (back["written"], back["back"], back["mirror"]) == ("fwd", "rev", True)
    assert (shifted["written"], shifted["back"], shifted["mirror"]) == ("rev", "fwd", False)
    assert mirror["control"] == "mirror" and "known" not in back
    ok = check_run.support(work / "job.json", job)
    named = [check_run.centre(v)[:2] for v in job["signs"].values()]
    places = [v[:2] for v in shifted["signs"].values()]
    assert 8 <= len(places) <= 24
    for i, (x, y) in enumerate(places):
        others = named + places[:i]
        assert min(np.hypot(x - u, y - v) for u, v in others) * job["mm"] >= 3.5
        assert min(np.hypot(x - u, y - v) for u, v in named) * job["mm"] <= 10.1
        assert ok[y - 108 : y + 109, x - 108 : x + 109].all() and min(x, y) >= 108
    again = null_audit.shifted(job, ok, 3, 5)
    assert again == shifted["signs"] != null_audit.shifted(job, ok, 3, 6)
    for folder in (tmp_path / "null", ROOT / "examples/null"):
        assert cli(null_audit, "make", work / "job.json", folder, capsys=capsys)[0] == 1
    assert not (ROOT / "examples/null").exists()


def test_no_room_beside_the_letters(work, tmp_path, capsys):
    edit(work / "job.json", mm=0.16)
    code, said = cli(null_audit, "make", work / "job.json", tmp_path / "null", capsys=capsys)
    assert code == 0 and "shifted: 8 of 8 places" in said
    edit(work / "job.json", mm=0.01)
    code, said = cli(null_audit, "make", work / "job.json", tmp_path / "null2", capsys=capsys)
    assert code == 0 and "shifted: 0 of 8 places" in said
    assert not (tmp_path / "null2/shifted.json").exists()


def made_up_reader(always=False, steady=True):
    """Stand in for B2. Ink that leans left is an Ε, even ink an Ο. Or everything is an Ε.

    If not steady, it sees them at the best placement only.
    """

    def onemap(_, a, places, mm, flip, turn, *, with_support=False):
        shares, covered = np.full((len(places), 24), 0.02), []
        for i, (x, y, _) in enumerate(places):
            x, y = round(x), round(y)
            columns = a[y - 12 : y + 13, x - 30 : x + 31].mean(0)[:: -1 if flip else 1]
            left, right = columns[:25].max(), columns[-25:].max()
            if always or left > right + 20:
                shares[i, 4] = 0.9
            elif left > 60 and left > right - 20:
                shares[i, letter_rule.LET.index("Ο")] = 0.9
            covered.append(a[y - 75 : y + 76, x - 75 : x + 76].all())
        return shares, np.array(covered), shares if steady else shares / 3

    return onemap


def score_all(work, monkeypatch, **how):
    """Send the front and all controls through the kit's own letter rule."""
    monkeypatch.delenv("READER", raising=False)
    monkeypatch.setattr(letter_rule, "reader", lambda fold: None)
    monkeypatch.setattr(letter_rule, "onemap", made_up_reader(**how))
    found = {}
    for name in ("job", "null/mirror", "null/back", "null/shifted"):
        found[Path(name).name] = work / f"{Path(name).name}-scored.json"
        letter_rule.main(work / f"{name}.json", found[Path(name).name])
    return found.pop("job"), found


def test_a_reader_that_sees_ink_stands_out(work, monkeypatch, capsys):
    front, controls = score_all(work, monkeypatch)
    report = null_audit.count(front, controls)
    assert (report["front"]["passed"], report["front"]["one_way"]) == (7, 3)
    assert (report["mirror"]["passed"], report["mirror"]["one_way"]) == (4, 0)
    assert report["back"]["passed"] == report["shifted"]["passed"] == 0
    assert report["back"]["front_has"] == report["shifted"]["front_has"] == "clearly more"
    # Three one-way letters of eight could not stand out from any mirror.
    assert report["mirror"]["front_has"] == "too few to tell"
    words = [f"{name}={path}" for name, path in controls.items()]
    code, said = cli(
        null_audit, "count", front, *words, "--out", work / "counts.json", capsys=capsys
    )
    assert code == 0 and "Still open. Too few letters for: mirror." in said
    assert check_run.read(work / "counts.json") == report


def test_a_reader_that_sees_letters_everywhere_does_not(work, monkeypatch, capsys):
    front, controls = score_all(work, monkeypatch, always=True)
    words = [f"{name}={path}" for name, path in controls.items()]
    code, said = cli(null_audit, "count", front, *words, capsys=capsys)
    assert code == 0 and "Do not report these letters. Noise does as well:" in said
    # The veto applies to the controls as it does to the front, so nothing passes at all.
    assert null_audit.count(front, controls)["front"]["passed"] == 0


def test_letters_of_the_best_placement_alone_can_be_left_out(work, monkeypatch, capsys):
    front, controls = score_all(work, monkeypatch)
    usual = null_audit.count(front, controls)
    assert null_audit.count(front, controls, average=True) == usual
    front.unlink()
    for path in controls.values():
        path.unlink()
    front, controls = score_all(work, monkeypatch, steady=False)
    assert null_audit.count(front, controls) == usual
    words = [f"{name}={path}" for name, path in controls.items()]
    code, said = cli(null_audit, "count", front, *words, "--average", capsys=capsys)
    assert code == 0 and "hold on the average of all placements" in said
    assert "front: 0 of 8 pass" in said and "mirror: 0 of 8 pass" in said
    results = check_run.read(front)
    guards_demo.save(work / "older.json", {
        name: {k: v for k, v in result.items() if k != "holds_on_average"}
        for name, result in results.items()
    })
    plain = write_plain(work / "plain.json", 3, 1)
    for old in (work / "older.json", plain):
        code, said = cli(null_audit, "count", old, f"back={old}", "--average", capsys=capsys)
        assert code == 1 and "has no averages" in said
        assert cli(null_audit, "count", old, f"back={old}", capsys=capsys)[0] == 0


def test_one_way_letters_are_the_ones_the_rule_calls_directional():
    assert null_audit.ONE_WAY == set(letter_rule.LET) - letter_rule.SAME
    assert blind_pack.GREEK == letter_rule.LET


def write_plain(path, yes, no, unusable=0):
    answers = [True] * yes + [False] * no + [None] * unusable
    guards_demo.save(path, {str(i): a for i, a in enumerate(answers)})
    return path


def test_count_by_hand(tmp_path, capsys):
    front = write_plain(tmp_path / "front.json", 7, 1)
    none = write_plain(tmp_path / "none.json", 0, 8, 2)
    some = write_plain(tmp_path / "some.json", 4, 4)
    report = null_audit.count(front, {"none": none, "some": some})
    assert report["none"]["chance"] == round(8 / 11440, 4)  # 8 of the 11440 ways to place 7 passes
    assert report["none"]["tried"] == 10 and report["none"]["usable"] == 8
    assert report["some"]["front_has"] == "no more" and report["some"]["on_front"][0] == 4
    # Two passes of two can never stand out from two tries.
    few = write_plain(tmp_path / "few.json", 2, 0), write_plain(tmp_path / "two.json", 0, 2)
    assert null_audit.count(few[0], {"two": few[1]})["two"]["front_has"] == "too few to tell"
    code, said = cli(null_audit, "count", few[0], f"two={few[1]}", capsys=capsys)
    assert code == 0 and "Still open. Too few letters for: two." in said
    # Known letters must not help the candidates, and no control may pose as the front.
    guards_demo.save(tmp_path / "known.json", {"0": "Β", "1": "Ε"})
    words = "count", front, f"some={some}", "--without", tmp_path / "known.json"
    assert "front: 5 of 6 pass" in cli(null_audit, *words, capsys=capsys)[1]
    for wrong in ([f"front={some}"], [f"back={some}", f"back={none}"], [some]):
        assert cli(null_audit, "count", front, *wrong, capsys=capsys)[0] == 1
    # Without any pass on the front there is nothing to wait for.
    assert null_audit.count(few[1], {"two": few[1]})["two"]["front_has"] == "no more"


def test_mirror_only_counts_one_way_letters(work, tmp_path):
    job = check_run.read(work / "job.json")
    names = [f"p{i}" for i in range(8)]
    for letter, verdict in (("Ο", "too few to tell"), ("Ε", "clearly more")):
        front, mirror = tmp_path / f"{letter}.json", tmp_path / f"{letter}-mirror.json"
        guards_demo.save(front, guards_demo.scores(job, dict.fromkeys(names, (letter, 0.9))))
        guards_demo.save(mirror, guards_demo.scores(job, dict.fromkeys(names, ("Ο", 0.9))))
        report = null_audit.count(front, {"mirror": mirror, "back": mirror})
        assert report["mirror"]["passed"] == 8 and report["mirror"]["front_has"] == verdict
        assert report["back"]["front_has"] == "no more"


def test_count_refuses_unlike_and_unusable_scores(work, tmp_path, capsys):
    job = check_run.read(work / "job.json")
    one = guards_demo.scores(job, {"p1": ("Ε", 0.9)})
    guards_demo.save(tmp_path / "front.json", one)
    for change in ({"fold": 0}, {"depths": ["+0"]}, {"reader_order": ["v3"]}):
        guards_demo.save(tmp_path / "other.json", {"p1": one["p1"] | change})
        words = tmp_path / "front.json", f"back={tmp_path / 'other.json'}"
        code, said = cli(null_audit, "count", *words, capsys=capsys)
        assert code == 1 and "different folds, readers or depths" in said
    guards_demo.save(tmp_path / "other.json", {"p1": one["p1"] | {"provisional": True}})
    assert "has no usable result" in cli(null_audit, "count", *words, capsys=capsys)[1]
    guards_demo.save(tmp_path / "other.json", {"p1": "yes"})
    assert "Use true, false or null" in cli(null_audit, "count", *words, capsys=capsys)[1]


def test_shuffled_rows_keep_places_and_letters(tmp_path, capsys):
    slots = [
        {"x": 0, "p": {"Α": 0.5, "Ω": 0.2}},
        {"x": 3, "letters": "Ξ"},
        {"gap": [0, 1]},
        {"x": 9, "p": {"Β": 0.4}},
        {"x": 12, "p": {"Ζ": 0.6}},
    ]
    rows = {
        "rows": [{"line": 4, "slots": slots, "mirrored": slots}, {"line": 5, "slots": slots[:1]}]
    }
    guards_demo.save(tmp_path / "rows.json", rows)
    words = "rows", tmp_path / "rows.json", tmp_path / "null.json", "--times", "6"
    code, said = cli(null_audit, *words, capsys=capsys)
    assert code == 0 and "12 shuffled rows, 6 for each row in order" in said
    made = check_run.read(tmp_path / "null.json")["rows"]
    assert [row["line"] for row in made] == list(range(1, 13))
    letters = sorted(json.dumps(s | {"x": 0}, sort_keys=True) for s in slots)
    for row in made[:6]:
        for side in ("slots", "mirrored"):
            assert [s.get("x", "gap") for s in row[side]] == [0, 3, "gap", 9, 12]
            assert row[side] != slots and row[side][2] == {"gap": [0, 1]}
            assert sorted(json.dumps(s | {"x": 0}, sort_keys=True) for s in row[side]) == letters
        context.row(row["slots"], row["line"])
    assert made[6]["slots"] == slots[:1] and "mirrored" not in made[6]
    assert cli(null_audit, *words, capsys=capsys)[0] == 1  # never overwrites


# ---- blind_pack.py ---------------------------------------------------------


def chunks(path):
    data, at, names = path.read_bytes(), 8, []
    while at < len(data):
        (length,), name = struct.unpack(">I", data[at : at + 4]), data[at + 4 : at + 8]
        names.append(name)
        at += 12 + length
    return set(names)


def test_pack_gives_nothing_away(demo):
    pack, key = demo[0] / "pack", check_run.read(demo[0] / "key.json")
    pictures = sorted(pack.glob("*.png"))
    assert [p.stem for p in pictures] == [f"{i:03}" for i in range(1, 24)] == list(key["items"])
    assert {p.name for p in pack.iterdir()} - {p.name for p in pictures} == {"QUESTION.txt"}
    assert {cv2.imread(str(p)).shape for p in pictures} == {(448, 448, 3)}
    for path in pictures:
        assert chunks(path) == {b"IHDR", b"IDAT", b"IEND"}
        assert key["items"][path.stem]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    question = (pack / "QUESTION.txt").read_text(encoding="utf-8")
    assert key["pack"] in question and "PACK" not in question
    assert not any(word in question for word in ("demo", "p1", "k1", "candidate", "known"))
    kinds = [item["kind"] for item in key["items"].values()]
    count = {kind: kinds.count(kind) for kind in set(kinds)}
    assert count == {"candidate": 6, "known": 2, "back": 6, "mirror": 3, "shifted": 6}
    # In order of their kinds the pictures would change kind only four times.
    assert sum(one != two for one, two in zip(kinds, kinds[1:])) > 5


def test_views_follow_the_scorer(work, tmp_path):
    """The cut matches letter_rule.py's own crop, and flips and turns as it does."""
    job = check_run.read(work / "job.json")
    (v3, v5), place = check_run.maps_at(work / "job.json", job, "rev"), (203, 250, 7.0)
    crops = []

    class Camera:
        def run(self, _, feed):
            crops.append(feed["x"][:, 0])
            return [np.zeros((len(feed["x"]), 25), np.float32)]

    for flip in (False, True):
        for turn in (False, True):
            crops.clear()
            letter_rule.onemap(Camera(), v3.astype("f4"), [place], job["mm"], flip, turn)
            middle = np.concatenate(crops)[25 + 12]  # scale 1.1, no offset, 6.4 mm wide
            page = blind_pack.view([v3, v3], place, job["mm"], flip, turn)
            inner = 255 - page[24:-24, 24:-24, 0].astype("f4")
            side = round(64 * 0.1 / blind_pack.FINE)
            cut = inner[200 - side // 2 : 200 + side // 2, 200 - side // 2 : 200 + side // 2]
            small = cv2.resize(cut, (64, 64), interpolation=cv2.INTER_AREA)
            assert np.corrcoef(small.ravel(), middle.ravel())[0, 1] > 0.98
    straight = blind_pack.view([v3, v5], (203, 250, 0.0), job["mm"], False, False)[24:-24, 24:-24]
    mirrored = blind_pack.view([v3, v5], (203, 250, 0.0), job["mm"], True, False)[24:-24, 24:-24]
    assert np.array_equal(mirrored, straight[:, ::-1])
    edge = blind_pack.view([v3, v5], (844, 250, 0.0), job["mm"], False, False)
    assert edge[224, 300].tolist() == [255, 210, 160] and edge[224, 150, 0] > 200


def test_answers_in_many_spellings():
    say = blind_pack.leading
    assert [say(c) for c in "BbCcςϲϹP"] == list("ΒΒΣΣΣΣΣΡ")
    assert say({"Β": 60, "B": 5, "-": 30}) == "Β" and say(" - ") == "-"
    assert say({"Ρ": 50, "Β": 30, "-": 20}) == "Ρ" and say({"Ρ": 50, "-": 50}) is None
    assert say({"Ρ": 40, "Β": 35, "-": 30}) is None and say({}) is None and say({"Α": 0}) is None
    for wrong in ("W", "", "ΑΒ", {"Α": -1}, {"Α": "x"}):
        with pytest.raises(ValueError):
            say(wrong)


def test_score_by_hand(tmp_path, capsys):
    kinds = ["candidate"] * 3 + ["known"] * 2 + ["back"] * 3 + ["shifted"] * 2
    letters = ["Β", "Ε", None, "Κ", "Ρ"] + [None] * 5
    items = {f"{i:03}": {"kind": k, "letter": c} for i, (k, c) in enumerate(zip(kinds, letters), 1)}
    guards_demo.save(tmp_path / "key.json", {"pack": "x1", "items": items})
    said = {"one": "BEOKP-----", "two": "BH-K-B-T--"}
    for name, answers in said.items():
        sheet = {"pack": "x1", "reader": name, "answers": dict(zip(items, answers))}
        guards_demo.save(tmp_path / f"{name}.json", sheet)
    files = tmp_path / "one.json", tmp_path / "two.json"
    words = "score", tmp_path / "key.json", *files, "--out", tmp_path / "counts.json"
    assert cli(blind_pack, *words, capsys=capsys)[0] == 0
    report = check_run.read(tmp_path / "counts.json")
    one, two = report["readers"].values()
    assert one["known letters right"] == [2, 2] and two["known letters right"] == [1, 2]
    assert one["proposed letters named"] == [2, 2] and two["proposed letters named"] == [1, 2]
    assert one["any letter on candidates"] == [3, 3] and two["any letter on candidates"] == [2, 3]
    assert one["false letters on controls"] == [0, 5] and two["false letters on controls"] == [2, 5]
    assert one["chance"] == round(1 / 56, 4)  # one of the 56 ways to put 3 letters on 8 pictures
    assert list(report["agreement"].values()) == [{"candidates": [1, 3], "controls": [3, 5]}]


def test_score_refuses_partial_and_foreign_answers(work, capsys):
    words = "score", work / "key.json", work / "careful.json"
    assert cli(blind_pack, *words, capsys=capsys)[0] == 0
    sheet = check_run.read(work / "careful.json")
    fewer = {n: a for n, a in sheet["answers"].items() if n != "007"} | {"099": "-"}
    edit(work / "careful.json", answers=fewer)
    code, said = cli(blind_pack, *words, capsys=capsys)
    assert code == 1 and "needs one answer for 007, 099" in said
    edit(work / "careful.json", answers=sheet["answers"], pack="another")
    code, said = cli(blind_pack, *words, capsys=capsys)
    assert code == 1 and "answered another pack" in said


def test_pack_keeps_the_key_apart(work, tmp_path, capsys):
    def make(pack, key, **letters):
        guards_demo.save(tmp_path / "letters.json", letters)
        words = "make", work / "job.json", pack, key, "--letters", tmp_path / "letters.json"
        return cli(blind_pack, *words, capsys=capsys)

    pack, key = tmp_path / "pack", tmp_path / "key.json"
    assert "Keep the key outside the pack." in make(pack, pack / "key.json")[1]
    assert "outside this checkout" in make(pack, ROOT / "examples/key.json")[1]
    assert "outside this checkout" in make(ROOT / "examples/pack", key)[1]
    assert "Not in the job: p7, p8." in make(pack, key, known={"p8": "Β"}, proposed={"p7": "Ε"})[1]
    signs = check_run.read(work / "job.json")["signs"]
    assert "no candidates" in make(pack, key, known=dict.fromkeys(signs, "Ε"))[1]
    assert not pack.exists() and not key.exists()
    assert make(pack, key)[0] == 0
    assert "Use a new pack" in make(pack, tmp_path / "key2.json")[1]
    assert "Use a new pack" in make(tmp_path / "pack2", key)[1]
    assert not (tmp_path / "pack2").exists()


def test_backs_are_read_from_their_own_side(work, tmp_path):
    """Put the front's ink on the back maps. A back view shows it the other way round."""
    for reader in ("v3g", "v5r1g"):
        shutil.copy(a_map(work, reader, "rev"), a_map(work, reader, "fwd"))
        repaint(a_map(work, reader, "fwd"), lambda image: image.__setitem__((0, 0), 77))
    blind_pack.make(work / "job.json", tmp_path / "pack", tmp_path / "key.json", {})
    items = check_run.read(tmp_path / "key.json")["items"]
    seen = {
        item["kind"]: cv2.imread(str(tmp_path / "pack" / f"{n}.png"))[24:-24, 24:-24]
        for n, item in items.items()
        if item["sign"] == "p2"
    }
    assert np.array_equal(seen["back"], seen["candidate"][:, ::-1])
    assert not np.array_equal(seen["back"], seen["candidate"])


def test_the_seed_repeats_a_pack_and_the_default_does_not(work, tmp_path, capsys):
    packs = []
    for name, seed in (("a", 3), ("b", 3), ("c", None), ("d", None)):
        blind_pack.make(work / "job.json", tmp_path / name, tmp_path / f"{name}.json", {}, seed)
        packs.append(check_run.read(tmp_path / f"{name}.json"))
    assert packs[0] == packs[1] and packs[2]["seed"] != packs[3]["seed"]


# ---- where_lost.py ---------------------------------------------------------


def test_sheet_and_map_steps(work):
    known = {"p1": "Ε", "k2": "Κ", "gone": "Β", "p4": "Ο", "k5": "Β"}
    steps = where_lost.first_steps(work / "job.json", known)
    assert steps["sheet"] == {"p1": True, "k2": True, "gone": False, "p4": True, "k5": True}
    assert steps["map"] == {"p1": True, "k2": False, "p4": True, "k5": True}
    # A hole over a fifth of the letter loses it at the sheet. A letter that only
    # shows at one outer depth is still on the map.
    repaint(
        a_map(work, depth="-8"),
        lambda image: image.__setitem__((slice(210, 291), slice(100, 118)), 0),
    )
    for reader in ("v3g", "v5r1g"):
        deep = cv2.imread(str(a_map(work, reader, depth="-8")), cv2.IMREAD_UNCHANGED)
        for depth in ("-4", "+0", "+4", "+8"):
            blank = cv2.imread(str(a_map(work, reader, "fwd", depth)), cv2.IMREAD_UNCHANGED)
            blank[0, 0] = 77  # the preflight refuses two maps with equal pixels
            cv2.imwrite(str(a_map(work, reader, "rev", depth)), blank)
        assert deep[250, 709] > 100
    steps = where_lost.first_steps(work / "job.json", known)
    assert steps["sheet"]["p1"] is False and steps["sheet"]["p4"] is True
    assert steps["map"]["p4"] is True and steps["map"]["k2"] is False


def test_trace_counts_each_letter_once(work, tmp_path, capsys):
    job = check_run.read(work / "job.json")
    scored = guards_demo.scores(
        job, {"a": ("Ε", 0.9), "b": ("Κ", 0.4), "c": ("Ρ", 0.9), "i": ("Ι", 0.8)}
    )
    scored["c"]["provisional"] = True
    scored["i"].update(passes=False, status="upright_only")
    known = {"a": "Ε", "b": "Κ", "c": "Ρ", "i": "Ι", "z": "Ω"}
    guards_demo.save(tmp_path / "known.json", known)
    guards_demo.save(tmp_path / "letter.json", scored)
    guards_demo.save(tmp_path / "row.json", {"a": "E", "b": "K", "c": "Β", "i": True, "z": False})
    words = (
        tmp_path / "known.json",
        f"letter={tmp_path / 'letter.json'}",
        f"row={tmp_path / 'row.json'}",
    )
    code, said = cli(where_lost, *words, "--out", tmp_path / "table.json", capsys=capsys)
    table = check_run.read(tmp_path / "table.json")
    assert code == 0 and table["steps"] == [
        {"step": "letter", "came": 5, "kept": 2, "lost": 1, "not measured": 2, "back": 0},
        {"step": "row", "came": 4, "kept": 2, "lost": 2, "not measured": 0, "back": 1},
    ]
    assert table["lost"]["b"] == "letter, read as Κ with 0.40, open" and table["back"] == {
        "b": "row"
    }
    assert "c (Ρ) was lost at row, read as Β." in said and "z (Ω) was lost at row." in said
    assert "2 of 5 known letters came through to row." in said
    assert "at least one step" in cli(where_lost, tmp_path / "known.json", capsys=capsys)[1]
    guards_demo.save(tmp_path / "row.json", {"a": 0.5})
    assert "Use a letter, true, false or null." in cli(where_lost, *words, capsys=capsys)[1]


@pytest.mark.parametrize(
    "tool", ["check_run", "null_audit", "blind_pack", "where_lost", "guards_demo"]
)
def test_command_lines_start(tool, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [f"{tool}.py", "--help"])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(ROOT / "scripts" / f"{tool}.py"), run_name="__main__")
    assert stop.value.code == 0 and "WORK" in capsys.readouterr().out
