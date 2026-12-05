from hypothesis import given, strategies as st

from voiceguard.normalize import (canon, digit_runs, luhn_check_digit, luhn_ok, normalize,
                                  verhoeff_check_digit, verhoeff_ok)


def test_digit_words_become_digits():
    assert canon(normalize("Four TWO four two")) == "4 2 4 2"


def test_unicode_digits_and_zero_width():
    assert normalize("４２４２") == "4242"                    # full-width
    assert normalize("४२४२") == "4242"                         # Devanagari
    assert normalize("٤٢٤٢") == "4242"                         # Arabic-Indic
    assert normalize("4\u200b2\u200c4\u200d2") == "4242"       # zero-width characters


def test_digit_runs_join_separators():
    runs = digit_runs("card 4242 4242-4242.4242 ok")
    assert runs[0][0] == "4242424242424242"


def test_runs_do_not_bridge_words():
    assert [r[0] for r in digit_runs("12 apples 34")] == ["12", "34"]


def test_luhn_vectors():
    assert luhn_ok("4111111111111111") and luhn_ok("79927398713")
    assert not luhn_ok("4111111111111112") and not luhn_ok("abc")


def test_verhoeff_vectors():
    assert verhoeff_check_digit("236") == "3"                  # classic published test vector
    assert verhoeff_ok("2363") and not verhoeff_ok("2364")


@given(st.text(alphabet="0123456789", min_size=1, max_size=18))
def test_check_digit_roundtrip(payload):
    assert luhn_ok(payload + luhn_check_digit(payload))
    assert verhoeff_ok(payload + verhoeff_check_digit(payload))
