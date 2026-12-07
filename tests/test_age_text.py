"""Test odmiany wieku w opisach dla lekarza.

Przypadki obejmują wyjątki polskiej odmiany: 2-4 lata, ale 12-14 lat, 22 lata, 112 lat, oraz wiek ułamkowy niemowląt.
Ten sam wiek z danych może być liczbą zmiennoprzecinkową (63.0), dlatego jest też taki przypadek.
"""

import pytest

from strokeml.explain import age_text, display_value


@pytest.mark.parametrize("age, text", [(1, "1 rok"), (2, "2 lata"), (5, "5 lat"), (12, "12 lat"), (14, "14 lat"),
                                       (22, "22 lata"), (63.0, "63 lata"), (67, "67 lat"), (72, "72 lata"),
                                       (112, "112 lat"), (0.5, "0,5 roku"), (1.32, "1,32 roku")])
def test_age_text(age, text):
    assert age_text(age) == text


# Opis wartości cechy dla lekarza korzysta z tej samej funkcji odmiany.
def test_display_value_uses_age_text():
    assert display_value("age", {"age": 63.0}) == "63 lata"
