"""Unit tests for the year.month.revisionLetter Commitizen version scheme."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_MODULE_PATH = ROOT / "kit" / "cz_year_month_letter.py"
_SPEC = importlib.util.spec_from_file_location("cz_year_month_letter", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

YearMonthLetterScheme = _MOD.YearMonthLetterScheme
InvalidVersion = _MOD.InvalidVersion
_int_to_rev = _MOD._int_to_rev
_rev_to_int = _MOD._rev_to_int


def test_rev_bijection():
    assert _rev_to_int("a") == 1
    assert _rev_to_int("z") == 26
    assert _rev_to_int("aa") == 27
    assert _rev_to_int("az") == 52
    assert _rev_to_int("ba") == 53
    for n in (1, 2, 26, 27, 52, 53, 702, 703):
        assert _rev_to_int(_int_to_rev(n)) == n
    with pytest.raises(InvalidVersion):
        _rev_to_int("")
    with pytest.raises(InvalidVersion):
        _rev_to_int("A")
    with pytest.raises(ValueError):
        _int_to_rev(0)


def test_parse_properties_and_invalid():
    v = YearMonthLetterScheme("2027.01.a")
    assert str(v) == "2027.1.a"
    assert repr(v) == "YearMonthLetterScheme('2027.1.a')"
    assert v.scheme is YearMonthLetterScheme
    assert v.release == (2027, 1, 1)
    assert (v.major, v.minor, v.micro) == (2027, 1, 1)
    assert v.is_prerelease is False
    assert v.prerelease is None
    assert v.public == "2027.1.a"
    assert v.local is None

    v_prefixed = YearMonthLetterScheme("v2027.12.ab")
    assert str(v_prefixed) == "2027.12.ab"
    assert v_prefixed.release == (2027, 12, 28)

    for bad in ("", "0.1.0", "2027.0.a", "2027.13.a", "2027.1.A", "2027.1.1", "27.1.a"):
        with pytest.raises(InvalidVersion):
            YearMonthLetterScheme(bad)


def test_ordering_and_non_comparable():
    a = YearMonthLetterScheme("2027.1.a")
    b = YearMonthLetterScheme("2027.1.b")
    aa = YearMonthLetterScheme("2027.1.aa")
    nxt = YearMonthLetterScheme("2027.2.a")
    assert a == YearMonthLetterScheme("2027.01.a")
    assert a != b
    assert a < b < aa < nxt
    assert a <= b <= aa <= nxt
    assert nxt > aa > b > a
    assert nxt >= aa >= b >= a
    assert a.__eq__("2027.1.a") is NotImplemented
    assert a.__ne__("2027.1.a") is NotImplemented
    assert a.__lt__("2027.1.a") is NotImplemented
    assert a.__le__("2027.1.a") is NotImplemented
    assert a.__gt__("2027.1.a") is NotImplemented
    assert a.__ge__("2027.1.a") is NotImplemented


def test_bump_rollover_and_increment(monkeypatch):
    v = YearMonthLetterScheme("2027.1.z")
    monkeypatch.setenv("CZ_CALVER_DATE", "2027-01")
    assert str(v.bump("PATCH")) == "2027.1.aa"
    assert str(v.bump("MINOR")) == "2027.1.aa"
    assert str(v.bump("MAJOR")) == "2027.1.aa"

    monkeypatch.setenv("CZ_CALVER_DATE", "2026-12")
    assert str(v.bump("PATCH")) == "2027.1.aa"

    monkeypatch.setenv("CZ_CALVER_DATE", "2027.2")
    assert str(v.bump("PATCH")) == "2027.2.a"

    monkeypatch.setenv("CZ_CALVER_DATE", "bad-date")
    with pytest.raises(ValueError):
        v.bump()

    monkeypatch.delenv("CZ_CALVER_DATE", raising=False)
    bumped_live = v.bump()
    assert bumped_live > v


def test_parser_single_named_group():
    assert list(YearMonthLetterScheme.parser.groupindex.keys()) == ["version"]
