"""The custom word list, applied to cuts as the model would give them. No model needed."""
import pytest

from tsegment.labels import decode, encode
from tsegment.wordlist import WordList


def fix(cut, words, forced=()):
    units, tags = encode(cut)
    return decode(units, WordList(words).apply(units, tags, forced))


@pytest.mark.parametrize("model, words, expected", [
    # joins a broken word, with or without the final tsek in the list
    ("ང+ས་ ཡུ་ ཊུབ་ ལ་ བལྟས་པ་ ཡིན །", ["ཡུ་ཊུབ་"], "ང+ས་ ཡུ་ཊུབ་ ལ་ བལྟས་པ་ ཡིན །"),
    ("ཡུ་ ཊུབ །", ["ཡུ་ཊུབ"], "ཡུ་ཊུབ །"),
    # the longest listed word wins
    ("བཀྲ་ཤིས་ ལྷུན་ པོ་ ལ་", ["ལྷུན་པོ་", "བཀྲ་ཤིས་ལྷུན་པོ་"], "བཀྲ་ཤིས་ལྷུན་པོ་ ལ་"),
    # a fused particle is still split off
    ("མོ་ དིའི་ གཏམ་", ["མོ་དི་"], "མོ་དི+འི་ གཏམ་"),
    ("མོ་ དི+ས་ གསུངས་", ["མོ་དི་"], "མོ་དི+ས་ གསུངས་"),
    ("ནམ་ མཁ+འི་ མདོག་", ["ནམ་མཁའ་"], "ནམ་མཁ+འི་ མདོག་"),
    # ...but a suffix letter is not a particle
    ("ཡུ་ ཊུབས་ ལ་", ["ཡུ་ཊུབ་"], "ཡུ་ ཊུབས་ ལ་"),
    # a listed word that ends in ས is not split
    ("བཀྲ་ ཤི+ས་ ལགས་", ["བཀྲ་ཤིས་"], "བཀྲ་ཤིས་ ལགས་"),
    # one syllable: no particle guessing
    ("ལས་ བྱེད་", ["ལ་"], "ལས་ བྱེད་"),
    # takes back a syllable that the model gave to a neighbour
    ("ང་ཡུ་ ཊུབ་ལ་ ཡོད །", ["ཡུ་ཊུབ་"], "ང་ ཡུ་ཊུབ་ ལ་ ཡོད །"),
    # a longer word of the model is left alone
    ("བསྟན་འཛིན་རྒྱ་མཚོ་ ཕེབས་", ["བསྟན་འཛིན་"], "བསྟན་འཛིན་རྒྱ་མཚོ་ ཕེབས་"),
    # no match, and an empty list
    ("བདེ་བ+འི་ ཆོས །", ["ཡུ་ཊུབ་"], "བདེ་བ+འི་ ཆོས །"),
    ("བདེ་བ+འི་ ཆོས །", [], "བདེ་བ+འི་ ཆོས །"),
])
def test_apply(model, words, expected):
    assert fix(model, words) == expected


def test_not_across_a_space_in_the_text():
    assert fix("ཡུ་ ཊུབ་ ལ་", ["ཡུ་ཊུབ་"], forced={1}) == "ཡུ་ ཊུབ་ ལ་"


def test_unicode_forms_match():
    # གྷ as one code point in the text, as two in the list
    assert fix("མེ་ \u0F43་", ["མེ་\u0F42\u0FB7་"]) == "མེ་\u0F43་"


def test_bad_lists_are_refused():
    with pytest.raises(TypeError):
        WordList("ཡུ་ཊུབ་")
    with pytest.raises(ValueError):
        WordList(["ཡུ་ ཊུབ་"])


def test_from_file(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("\ufeff# names\nཡུ་ཊུབ་\n\nམོ་དི་\n", encoding="utf-8")
    assert len(WordList.from_file(path)) == 2
