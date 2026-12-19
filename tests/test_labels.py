"""The cut <-> tags round trip, and the parts of the segmenter that need no model."""
import pytest

from tsegment.labels import LabelError, decode, encode
from tsegment.segmenter import _compact, _runs


@pytest.mark.parametrize("cut", [
    "བདེ་བ+འི་ ཆོས །",
    "ང་ ཚོ་ སློབ་གྲྭ+ར་ འགྲོ་ གི་ ཡིན །",
    "ཁོང་ ལ་ དེབ་ ༢༠ ཡོད་ རེད །",
    "༸ གོང་ས་ མཆོག་ གིས་ བཀའ་སློབ་ གནང་ སོང་ །",
])
def test_round_trip(cut):
    units, tags = encode(cut)
    assert decode(units, tags) == cut


def test_tags():
    units, tags = encode("བདེ་བ+འི་ ཆོས །")
    assert units == ["བདེ་", "བའི་", "ཆོས", "།"]
    assert tags == ["B", "I+P", "B", "B"]


def test_boundary_inside_a_syllable_is_refused():
    with pytest.raises(LabelError):
        encode("བ དེ་བ་")


def test_space_positions():
    text, after_space = _compact("འདུག གོམ་པ་")
    assert text == "འདུགགོམ་པ་"
    assert after_space == {4}


def test_latin_and_digit_runs_stay_whole():
    first, inside = _runs(list("WHO") + ["ལ་"] + list("10,000"))
    assert first == {0, 4}
    assert inside == {1, 2, 5, 6, 7, 8, 9}
