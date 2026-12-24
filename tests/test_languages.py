"""One small corpus per official EU language, covering its known difficulties."""

import dataclasses

import pytest

import casewise
from tests import conftest


@dataclasses.dataclass(frozen=True)
class LanguageCase:
    """Training sentences and a new sentence to restore from lower case."""

    language: str
    corpus: tuple[str, ...]
    expected: str


CASES = [
    LanguageCase(
        "Bulgarian",
        ("тя живее в София", "той работи в Европа", "тя работи в София"),
        "той живее в София",
    ),
    LanguageCase(
        "Croatian",
        ("ona živi u Zagrebu", "on radi u Đakovu", "ona radi u Zagrebu"),
        "ona živi u Đakovu",
    ),
    LanguageCase(
        "Czech",
        ("ona bydlí v Praze", "on pracuje v Českém ráji", "on bydlí v Praze"),
        "ona pracuje v Českém ráji",
    ),
    LanguageCase(
        "Danish",
        ("hun bor i Århus", "han arbejder i København", "han bor i Århus"),
        "hun arbejder i København",
    ),
    LanguageCase(
        "Dutch",
        ("zij woont in IJsland", "hij zwemt in het IJsselmeer", "hij eet ijs"),
        "zij zwemt in het IJsselmeer",
    ),
    LanguageCase(
        "English",
        ("we visited New York", "we need a new car", "I think so", "so I need a car"),
        "so I think we visited New York",
    ),
    LanguageCase(
        "Estonian",
        ("ta elab Tallinnas", "ta töötab Õismäel", "ema elab Tallinnas"),
        "ema töötab Õismäel",
    ),
    LanguageCase(
        "Finnish",
        ("hän asuu Helsingissä", "äiti työskentelee Äänekoskella"),
        "äiti asuu Äänekoskella",
    ),
    LanguageCase(
        "French",
        ("elle aime l'Italie", "il vit en France", "il aime l'école"),
        "elle vit en Italie",
    ),
    LanguageCase(
        "German",
        ("wir essen im Haus", "das Essen ist gut", "die Straße ist gut"),
        "das Essen im Haus ist gut",
    ),
    LanguageCase(
        "Greek",
        ("εκείνος ζει στην Αθήνα", "αυτή ρωτά τον Γιώργο", "αυτή ζει στην Αθήνα"),
        "εκείνος ρωτά τον Γιώργο στην Αθήνα",
    ),
    LanguageCase(
        "Hungarian",
        ("ő Budapesten él", "az Őrségben dolgozik", "ő Budapesten dolgozik"),
        "az Őrségben él",
    ),
    LanguageCase(
        "Irish",
        ("muintir na hÉireann", "tá sé i mBaile Átha Cliath", "tá muintir ann"),
        "tá muintir na hÉireann i mBaile Átha Cliath",
    ),
    LanguageCase(
        "Italian",
        ("viviamo nell'Umbria", "lei ama l'Italia", "lei ama l'arte"),
        "lei ama l'Umbria",
    ),
    LanguageCase(
        "Latvian",
        ("viņa dzīvo Rīgā", "viņš strādā Ķegumā", "viņš dzīvo Rīgā"),
        "viņa strādā Ķegumā",
    ),
    LanguageCase(
        "Lithuanian",
        ("ji gyvena Vilniuje", "jis dirba Šiauliuose", "jis gyvena Vilniuje"),
        "ji dirba Šiauliuose",
    ),
    LanguageCase(
        "Maltese",
        ("hija tgħix il-Belt", "huwa jaħdem f'Għawdex", "huwa jara il-baħar"),
        "hija tgħix f'Għawdex",
    ),
    LanguageCase(
        "Polish",
        ("ona mieszka w Łodzi", "on pracuje w Warszawie", "on mieszka w Łodzi"),
        "ona pracuje w Łodzi",
    ),
    LanguageCase(
        "Portuguese",
        ("ela mora em Évora", "ele trabalha em Lisboa", "ele mora em Évora"),
        "ela trabalha em Évora",
    ),
    LanguageCase(
        "Romanian",
        ("ea locuiește în București", "el lucrează la Țăndărei"),
        "ea lucrează la Țăndărei",
    ),
    LanguageCase(
        "Slovak",
        ("ona býva v Bratislave", "on pracuje v Žiline", "on býva v Žiline"),
        "ona pracuje v Bratislave",
    ),
    LanguageCase(
        "Slovene",
        ("ona živi v Ljubljani", "on dela v Škofji Loki", "on živi v Ljubljani"),
        "ona dela v Škofji Loki",
    ),
    LanguageCase(
        "Spanish",
        ("ella vive en España", "él trabaja en Ávila", "él vive en España"),
        "ella trabaja en Ávila",
    ),
    LanguageCase(
        "Swedish",
        ("hon bor i Örebro", "han arbetar i Åre", "han bor i Örebro"),
        "hon arbetar i Åre",
    ),
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.language)
def test_language(train_model: conftest.TrainModel, case: LanguageCase) -> None:
    model = train_model(case.corpus * conftest.REPETITIONS)

    assert model.truecase(case.expected.lower()) == case.expected


UNKNOWN_WORD_CASES = [
    # Neither word is in its corpus: only the learned capital pattern can help.
    LanguageCase(
        "Dutch",
        (
            *("wij wonen in IJsland", "wij wonen in IJburg", "wij wonen in IJlst")
            * conftest.REPETITIONS,
            *(f"wij wonen in {city}" for city in ("Breda", "Delft", "Gouda", "Assen")),
        ),
        "wij wonen in IJmuiden",
    ),
    LanguageCase(
        "Irish",
        (
            *("muintir na hÉireann", "muintir na hÉigse", "muintir na hÉilbhéise")
            * conftest.REPETITIONS,
            *(f"muintir na {name}" for name in ("Gréige", "Breataine", "Spáinne")),
        ),
        "muintir na hÉigipte",
    ),
]


@pytest.mark.parametrize("case", UNKNOWN_WORD_CASES, ids=lambda case: case.language)
def test_capital_patterns_apply_to_unknown_words(
    train_model: conftest.TrainModel, case: LanguageCase
) -> None:
    model = train_model(case.corpus, casewise.TrainingConfig(min_pattern_words=3))

    assert model.truecase(case.expected.lower()) == case.expected
