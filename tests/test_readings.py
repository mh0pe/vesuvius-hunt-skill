"""Offline tests of the outlines and the comparison of readers, on made-up strokes."""

import json
import math
from pathlib import Path
import runpy
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import readings

SVG = "{http://www.w3.org/2000/svg}"


def letter(name, x, y, confidence=0.6, **more):
    """An upright 80 px tall that swells in its middle, and a dot beside it."""
    strokes = [[[x, y - 40, 10], [x, y, 20], [x, y + 40, 10]], [[x + 20, y, 8]]]
    return {"name": name, "confidence": confidence, "strokes": strokes, **more}


def save(path, letters=(), reader="A", **more):
    data = {"reader": reader, "picture": "view.png", "size": [1000, 600], "mm": 0.05}
    data |= {"letters": list(letters), **more}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def cli(*words, capsys):
    capsys.readouterr()
    try:
        readings.main([str(w) for w in words])
        code = 0
    except SystemExit as stop:
        code = stop.code
    said = capsys.readouterr()
    return code, said.out + said.err


def area(shape):
    turned = shape[1:] + shape[:1]
    return abs(sum(x * v - u * y for (x, y), (u, v) in zip(shape, turned))) / 2


def test_outlines_follow_the_widths():
    caps = area(readings.ribbon([[0, 0, 10]], steps=90))
    assert caps == pytest.approx(math.pi * 25, rel=1e-3)
    for end in ([100, 0], [0, 100], [-60, 80]):
        straight = readings.ribbon([[0, 0, 10], [*end, 10]], steps=90)
        assert area(straight) == pytest.approx(1000 + math.pi * 25, rel=1e-3)
    # A stroke that swells from 10 to 30 covers the mean width.
    swelling = readings.ribbon([[0, 0, 10], [100, 0, 30]], steps=90)
    assert area(swelling) == pytest.approx(2000 + math.pi * (25 + 225) / 2, rel=1e-3)
    assert min(x for x, _ in swelling) == pytest.approx(-5)
    assert max(x for x, _ in swelling) == pytest.approx(115)
    # A point drawn twice does not turn the stroke.
    twice = readings.ribbon([[0, 0, 10], [0, 0, 10], [50, 50, 10]])
    assert twice == readings.ribbon([[0, 0, 10], [50, 50, 10]])


def test_drawing(tmp_path, capsys, monkeypatch):
    letters = [
        letter("E", 200, 300, 1, second="Σ & <?>", round=2),
        letter("Α", 400, 300, 0.25),
        letter("-", 600, 300, 0),
        letter(None, 800, 300, 0.5),
    ]
    source, target = save(tmp_path / "a.json", letters), tmp_path / "a.svg"
    words = "draw", source, target, "--picture", "view.png"
    code, said = cli(*words, capsys=capsys)
    assert code == 0 and "4 letters drawn." in said
    root = ET.parse(target).getroot()
    assert (root.get("width"), root.get("viewBox")) == ("50mm", "0 0 1000 600")
    assert root.find(SVG + "image").get("href") == "view.png"
    groups = root.findall(SVG + "g")
    # The surest letter lies on top. Latin look-alikes become Greek.
    assert [g.get("data-letter") for g in groups] == ["?", "Α", "?", "Ε"]
    assert [g.get("fill") for g in groups] == ["#4678dc", "#9b9b8c", "#f0be3c", "#dc3228"]
    assert groups[3].find(SVG + "title").text == "Ε 1.00, or Σ & <?>, round 2"
    assert [bool(g.get("stroke-dasharray")) for g in groups] == [False, False, False, True]
    lines = groups[1].findall(SVG + "polyline")
    assert lines[0].get("points") == "400,260 400,300 400,340"
    assert lines[0].get("data-widths") == "10 20 10" and len(lines) == 2
    assert len(groups[1].findall(SVG + "polygon")) == 2
    monkeypatch.setattr(sys, "argv", ["readings.py", "draw", str(source), str(tmp_path / "plain.svg")])
    runpy.run_path(str(ROOT / "scripts/readings.py"), run_name="__main__")
    assert ET.parse(tmp_path / "plain.svg").getroot().find(SVG + "image") is None
    for wrong in (target, ROOT / "examples/a.svg"):
        assert cli("draw", source, wrong, capsys=capsys)[0] == 1
    assert not (ROOT / "examples/a.svg").exists()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"size": [1000]}, "size of its picture"),
        ({"size": None}, "size of its picture"),
        ({"mm": 0}, "above 0"),
        ({"letters": [letter("Α", 200, 300, 1.2)]}, "confidence from 0 to 1"),
        ({"letters": [letter("Α", 200, 300, round=0)]}, "count rounds from 1"),
        ({"letters": [letter("Α", 200, 300, strokes=[[]])]}, "no strokes"),
        ({"letters": [letter("Α", 200, 300, strokes=[[[5, 5, 0]]])]}, "bad point"),
        ({"letters": [letter("Α", 200, 590)]}, "off the picture"),
        ({"letters": [letter("W", 200, 300)]}, "is no answer"),
    ],
)
def test_wrong_readings_are_refused(tmp_path, capsys, change, message):
    source = save(tmp_path / "a.json", **change)
    code, said = cli("draw", source, tmp_path / "a.svg", capsys=capsys)
    assert code == 1 and message in said and not (tmp_path / "a.svg").exists()


@pytest.fixture
def two(tmp_path):
    first = [
        letter("Α", 100, 100),
        letter("Ε", 300, 100),
        letter("Κ", 500, 100),
        letter("Ν", 700, 100),
        letter(None, 900, 100),
    ]
    second = [
        letter("Α", 104, 103),
        letter("Ε", 300, 110),
        letter("Χ", 510, 100),
        letter("Ο", 700, 300),
        letter("Π", 760, 100),  # 3 mm from Ν
        letter(None, 905, 100),
    ]
    return save(tmp_path / "a.json", first), save(tmp_path / "b.json", second, "B")


def test_two_readers_and_a_third(two, tmp_path, capsys):
    pack, key = tmp_path / "third", tmp_path / "key.json"
    code, said = cli("compare", *two, pack, key, "--seed", 3, capsys=capsys)
    assert code == 0 and "7 places: 2 agreed, 5 open." in said and "gets 7, 2 of them" in said
    asked = json.loads((pack / "places.json").read_text(encoding="utf-8"))
    record = json.loads(key.read_text(encoding="utf-8"))
    assert sorted(asked["places"]) == [f"{i:03}" for i in range(1, 8)]
    # The third reader learns places, and neither names nor who saw what.
    assert set(asked) == {"picture", "places"}
    assert all(len(at) == 2 for at in asked["places"].values())
    names = {tuple(p["at"]): {n: q and q[0] for n, q in p["readers"].items()} for p in record["places"]}
    assert names[(112.0, 101.5)] == {"A": "Α", "B": "Α"} and names[(515.0, 100.0)] == {"A": "Κ", "B": "Χ"}
    assert names[(710.0, 100.0)] == {"A": "Ν", "B": None}
    assert names[(710.0, 300.0)] == {"A": None, "B": "Ο"}

    answers = {(112.0, 101.5): "Α", (310.0, 105.0): "-", (515.0, 100.0): {"Κ": 70, "-": 30}}
    answers |= {(710.0, 100.0): "Ν", (710.0, 300.0): "Ω"}
    said_by_c = {n: answers.get(tuple(at), "-") for n, at in asked["places"].items()}
    third = tmp_path / "c.json"
    third.write_text(json.dumps({"reader": "C", "answers": said_by_c}), encoding="utf-8")
    table = tmp_path / "table.json"
    code, said = cli("settle", key, third, table, capsys=capsys)
    assert code == 0 and "7 places: 2 agreed, 2 settled by C, 3 open. Open places stay" in said
    assert "C named 1 of 2 letters on which the first two agree." in said
    rows = {tuple(r["at"]): r for r in json.loads(table.read_text(encoding="utf-8"))["places"]}
    assert len(rows) == 7
    assert (rows[(515.0, 100.0)]["letter"], rows[(515.0, 100.0)]["state"]) == ("Κ", "two of three")
    assert rows[(710.0, 100.0)]["names"] == {"A": "Ν", "B": None, "C": "Ν"}
    assert (rows[(310.0, 105.0)]["letter"], rows[(310.0, 105.0)]["state"]) == ("Ε", "agreed")
    # Nothing is dropped for want of agreement.
    assert (rows[(710.0, 300.0)]["letter"], rows[(710.0, 300.0)]["state"]) == (None, "open")
    assert rows[(710.0, 300.0)]["names"] == {"A": None, "B": "Ο", "C": "Ω"}
    assert rows[(912.5, 100.0)]["state"] == "open"

    for wrong, message in (
        ({"reader": "A", "answers": said_by_c}, "somebody else"),
        ({"reader": "C", "answers": {"001": "-"}}, "needs one answer for 002"),
    ):
        third.write_text(json.dumps(wrong), encoding="utf-8")
        code, said = cli("settle", key, third, tmp_path / "other.json", capsys=capsys)
        assert code == 1 and message in said


def test_agreed_letters_stay_out_when_nothing_is_open(tmp_path, capsys):
    one = save(tmp_path / "a.json", [letter("Α", 100, 100), letter("Β", 300, 100)], None)
    two = save(tmp_path / "b.json", [letter("Β", 300, 100), letter("Α", 100, 100)], None)
    code, said = cli("compare", one, two, tmp_path / "p", tmp_path / "k.json", capsys=capsys)
    assert code == 0 and "2 places: 2 agreed, 0 open." in said and "gets 0" in said
    third = tmp_path / "c.json"
    third.write_text('{"answers": {}}', encoding="utf-8")
    code, said = cli("settle", tmp_path / "k.json", third, tmp_path / "t.json", capsys=capsys)
    assert code == 0 and "2 places: 2 agreed, 0 settled by c, 0 open." in said


def test_readings_that_do_not_belong_together(two, tmp_path, capsys):
    first, second = two
    same = save(tmp_path / "same.json", [], "A")
    other = save(tmp_path / "other.json", [], "B", mm=0.06)
    new = tmp_path / "new", tmp_path / "new.json"
    (tmp_path / "old").mkdir()
    for words, message in (
        ((first, same, *new), "different names"),
        ((first, other, *new), "another size or scale"),
        ((first, second, new[0], new[0] / "key.json"), "outside the pack"),
        ((first, second, tmp_path / "old", new[1]), "new pack"),
        ((first, second, ROOT / "examples/third", new[1]), "outside this checkout"),
    ):
        code, said = cli("compare", *words, capsys=capsys)
        assert code == 1 and message in said
    assert not new[0].exists() and not new[1].exists()
