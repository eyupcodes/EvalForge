import pytest

from evalforge import Case
from evalforge.judges import (
    ContainsAllJudge,
    ExactMatchJudge,
    NumericMatchJudge,
    RegexJudge,
    TokenF1Judge,
)
from evalforge.judges.deterministic import extract_numbers, normalize


def make_case(output: str, reference: str | None = "Paris") -> Case:
    return Case(id="c1", input="Capital of France?", output=output, reference=reference)


def test_normalize_strips_case_punctuation_and_spacing() -> None:
    assert normalize("  Hello,   WORLD! ") == "hello world"


def test_normalize_strips_unicode_punctuation() -> None:
    assert normalize("\u201cParis\u201d\u2026") == "paris"
    assert normalize("state\u2011of\u2013the\u2014art") == "stateoftheart"
    assert normalize("\u00bfD\u00f6nerci mi\u003f \u00ab\u0130stanbul\u00bb") == (
        "d\u00f6nerci mi istanbul"
    )


def test_normalize_unifies_unicode_forms_and_case_folds() -> None:
    assert normalize("Caf\u00e9") == normalize("Cafe\u0301")
    assert normalize("Stra\u00dfe") == normalize("STRASSE")
    assert normalize("\ufb01ne") == normalize("fine")
    assert normalize("\uff11\uff12\uff13") == "123"


def test_exact_match_accepts_decomposed_accents() -> None:
    case = Case(id="u", input="q", output="Cafe\u0301", reference="Caf\u00e9")
    assert ExactMatchJudge().judge(case).passed is True


def test_exact_match_ignores_unicode_quotes_and_ellipsis() -> None:
    verdict = ExactMatchJudge().judge(make_case("\u201cParis\u201d\u2026"))

    assert verdict.passed


def test_token_f1_treats_unicode_and_ascii_punctuation_alike() -> None:
    case = make_case(
        "\u2018the\u2019 capital is \u201cparis\u201d", "The capital is Paris"
    )

    assert TokenF1Judge().judge(case).score == 1.0


def test_exact_match_ignores_case_and_punctuation_by_default() -> None:
    verdict = ExactMatchJudge().judge(make_case("paris."))

    assert verdict.passed
    assert verdict.score == 1.0


def test_exact_match_strict_mode_is_case_sensitive() -> None:
    verdict = ExactMatchJudge(normalized=False).judge(make_case("paris"))

    assert not verdict.passed
    assert verdict.reason == "output differs"


def test_reference_judges_refuse_cases_without_reference() -> None:
    case = make_case("Paris", reference=None)

    with pytest.raises(ValueError, match="needs a reference"):
        ExactMatchJudge().judge(case)
    with pytest.raises(ValueError, match="needs a reference"):
        TokenF1Judge().judge(case)


def test_contains_all_scores_partial_coverage() -> None:
    judge = ContainsAllJudge(phrases=["Paris", "Seine"])

    verdict = judge.judge(make_case("Paris is the capital."))

    assert verdict.score == 0.5
    assert not verdict.passed
    assert "Seine" in verdict.reason


def test_contains_all_threshold_allows_partial_pass() -> None:
    judge = ContainsAllJudge(phrases=["Paris", "Seine"], threshold=0.5)

    assert judge.judge(make_case("Paris")).passed


def test_contains_all_requires_phrases() -> None:
    with pytest.raises(ValueError, match="at least one phrase"):
        ContainsAllJudge(phrases=[]).judge(make_case("Paris"))


@pytest.mark.parametrize("phrase", ["", "   ", "?!", "..."])
def test_contains_all_rejects_phrases_without_comparable_text(phrase: str) -> None:
    judge = ContainsAllJudge(phrases=["Paris", phrase])

    with pytest.raises(ValueError, match="after normalization"):
        judge.judge(make_case("Paris"))


def test_regex_judge_matches_case_insensitively() -> None:
    judge = RegexJudge(pattern=r"\bparis\b")

    assert judge.judge(make_case("It is PARIS.")).passed
    assert not judge.judge(make_case("It is Lyon.")).passed


def test_token_f1_gives_partial_credit() -> None:
    case = Case(
        id="c2",
        input="Who wrote it?",
        output="Victor Hugo wrote it",
        reference="Victor Hugo",
    )

    verdict = TokenF1Judge().judge(case)

    assert verdict.score == pytest.approx(0.6667, abs=1e-4)
    assert verdict.passed


@pytest.mark.parametrize(
    ("output", "reference"), [("!!", "!!"), (" ? ", "?"), ("...", " ... ")]
)
def test_token_f1_matches_identical_punctuation_only_texts(
    output: str, reference: str
) -> None:
    verdict = TokenF1Judge().judge(make_case(output, reference))

    assert verdict.score == 1.0
    assert verdict.passed


@pytest.mark.parametrize(
    ("output", "reference"), [("!!", "??"), ("", "."), ("!!", "Paris")]
)
def test_token_f1_still_fails_different_punctuation_only_texts(
    output: str, reference: str
) -> None:
    verdict = TokenF1Judge().judge(make_case(output, reference))

    assert verdict.score == 0.0
    assert not verdict.passed


def test_token_f1_is_zero_without_overlap() -> None:
    verdict = TokenF1Judge().judge(make_case("Berlin"))

    assert verdict.score == 0.0
    assert not verdict.passed


@pytest.mark.parametrize(
    ("output", "reference"),
    [
        ("Paris Paris", "Paris"),
        ("Paris", "Paris Paris"),
        ("Paris Paris Lyon", "Paris Lyon Lyon"),
    ],
)
def test_token_f1_counts_repeated_tokens(output: str, reference: str) -> None:
    verdict = TokenF1Judge().judge(make_case(output, reference))

    assert verdict.score == pytest.approx(0.6667, abs=1e-4)
    assert verdict.passed


@pytest.mark.parametrize(
    ("output", "reference"),
    [("", "Paris"), ("Paris", ""), ("", ""), (" !? ", " ... ")],
)
def test_token_f1_is_zero_for_empty_normalized_answers(
    output: str, reference: str
) -> None:
    verdict = TokenF1Judge().judge(make_case(output, reference))

    assert verdict.score == 0.0
    assert not verdict.passed


@pytest.mark.parametrize(("threshold", "passed"), [(2 / 3, True), (0.66668, False)])
def test_token_f1_compares_threshold_before_rounding(
    threshold: float, passed: bool
) -> None:
    verdict = TokenF1Judge(threshold=threshold).judge(make_case("Paris Paris"))

    assert verdict.score == 0.6667
    assert verdict.passed is passed


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan"), float("inf")])
def test_threshold_outside_unit_interval_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
        TokenF1Judge(threshold=bad)
    with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
        ContainsAllJudge(["x"], threshold=bad)


@pytest.mark.parametrize("edge", [0.0, 1.0])
def test_threshold_edges_are_accepted(edge: float) -> None:
    assert TokenF1Judge(threshold=edge).threshold == edge
    assert ContainsAllJudge(["x"], threshold=edge).threshold == edge


def test_normalize_keeps_a_decimal_point_between_digits() -> None:
    assert normalize("3.14") == "3.14"
    assert normalize("v1.2.3") == "v1.2.3"
    assert normalize("\uff13\uff0e\uff11\uff14") == "3.14"


def test_normalize_still_drops_other_punctuation_next_to_digits() -> None:
    assert normalize("1,000") == "1000"
    assert normalize("It costs 5.") == "it costs 5"
    assert normalize(".5") == "5"
    assert normalize("a.b") == "ab"


@pytest.mark.parametrize(("output", "reference"), [("314", "3.14"), ("15", "1.5")])
def test_exact_match_distinguishes_a_decimal_point(output: str, reference: str) -> None:
    case = make_case(output, reference)
    assert not ExactMatchJudge().judge(case).passed
    assert not TokenF1Judge().judge(case).passed


def test_exact_match_accepts_equal_decimals_with_surrounding_punctuation() -> None:
    assert (
        ExactMatchJudge()
        .judge(make_case("The answer is 3.14.", "the answer is 3.14"))
        .passed
    )


def test_normalize_folds_the_turkish_dotted_capital_i() -> None:
    assert normalize("İSTANBUL") == normalize("istanbul") == "istanbul"


def test_exact_match_ignores_the_turkish_dotted_capital_i() -> None:
    case = Case(id="c", input="q", output="İstanbul", reference="istanbul")
    assert ExactMatchJudge().judge(case).passed


def test_normalize_folds_the_turkish_dotless_i() -> None:
    assert normalize("ISPARTA") == normalize("ısparta") == "isparta"


def test_exact_match_and_token_f1_ignore_the_turkish_dotless_i() -> None:
    case = Case(id="c", input="q", output="ISPARTA gülü", reference="ısparta gülü")
    assert ExactMatchJudge().judge(case).passed
    assert TokenF1Judge().judge(case).score == 1.0


def test_contains_all_finds_a_phrase_written_with_the_dotless_i() -> None:
    case = Case(id="c", input="q", output="Isparta is known for roses")
    assert ContainsAllJudge(phrases=["ısparta"]).judge(case).passed


@pytest.mark.parametrize(
    ("output", "reference"),
    [("!!", "??"), ("", "."), (".", ""), ("...", "Paris")],
)
def test_exact_match_rejects_unrelated_punctuation_only_text(
    output: str, reference: str
) -> None:
    verdict = ExactMatchJudge().judge(make_case(output, reference))
    assert verdict.passed is False
    assert verdict.score == 0.0


def test_exact_match_accepts_identical_punctuation_only_text() -> None:
    assert ExactMatchJudge().judge(make_case("?!", "?!")).passed is True


def test_contains_all_matches_inside_a_longer_word_by_default():
    case = Case(id="a", input="q", output="I know")

    assert ContainsAllJudge(phrases=["no"]).judge(case).passed


def test_contains_all_whole_word_rejects_a_phrase_inside_a_longer_word():
    case = Case(id="a", input="q", output="I know")

    verdict = ContainsAllJudge(phrases=["no"], whole_word=True).judge(case)

    assert not verdict.passed
    assert verdict.reason == "missing: no"


def test_contains_all_whole_word_matches_whole_words_and_phrases():
    case = Case(id="a", input="q", output="No way, Victor Hugo wrote it.")
    judge = ContainsAllJudge(phrases=["no", "victor hugo", "it"], whole_word=True)

    assert judge.judge(case).passed


def test_contains_all_whole_word_does_not_match_across_word_edges():
    case = Case(id="a", input="q", output="Victor Hugos")

    assert (
        not ContainsAllJudge(phrases=["victor hugo"], whole_word=True)
        .judge(case)
        .passed
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("42", [42.0]),
        ("1,234.5 and 7", [1234.5, 7.0]),
        ("-3 and +4", [-3.0, 4.0]),
        ("\u22123", [-3.0]),
        ("2024-05", [2024.0, 5.0]),
        ("1e3 and 2.5E-1", [1000.0, 0.25]),
        ("1,5", [1.0, 5.0]),
        ("no digits here", []),
        ("abc123", []),
        ("The total is 42.", [42.0]),
        (".5", [0.5]),
        ("-.5 and 0.5", [-0.5, 0.5]),
        ("p = +.25.", [0.25]),
        ("wait...10 s", [10.0]),
        ("1...2", [1.0, 2.0]),
    ],
)
def test_extract_numbers_english_format(text: str, expected: list[float]) -> None:
    assert extract_numbers(text) == expected


def test_extract_numbers_decimal_comma_format() -> None:
    text = "toplam 1.234,5 TL, oran 3,14 ve 12"
    assert extract_numbers(text, decimal_comma=True) == [1234.5, 3.14, 12.0]


def test_extract_numbers_decimal_comma_keeps_a_leading_comma_fraction() -> None:
    assert extract_numbers("-,5 and 1.234,5", decimal_comma=True) == [-0.5, 1234.5]
    assert extract_numbers(",,5", decimal_comma=True) == [5.0]


def test_numeric_match_reads_a_leading_point_fraction() -> None:
    judge = NumericMatchJudge()
    case = Case(id="a", input="q", output="The probability is .5", reference="0.5")
    assert judge.judge(case).passed
    wrong = Case(id="b", input="q", output="The probability is .5", reference="5")
    assert not judge.judge(wrong).passed


def test_extract_numbers_ignores_numbers_too_large_for_a_float() -> None:
    assert extract_numbers("1e999 then 5") == [5.0]


def numeric_case(output: str, reference: str | None = "42") -> Case:
    return Case(id="n1", input="How many?", output=output, reference=reference)


def test_numeric_match_uses_the_last_number_of_the_output() -> None:
    verdict = NumericMatchJudge().judge(
        numeric_case("6 times 7: first 6, then 7, so the total is 42.")
    )
    assert verdict.passed and verdict.score == 1.0
    assert verdict.judge == "numeric_match"
    assert "42" in verdict.reason


def test_numeric_match_ignores_grouping_and_trailing_zeros() -> None:
    judge = NumericMatchJudge()
    assert judge.judge(numeric_case("1,234.0", "1234")).passed
    assert not judge.judge(numeric_case("1,235", "1234")).passed


def test_numeric_match_absolute_tolerance() -> None:
    judge = NumericMatchJudge(tolerance=0.01)
    assert judge.judge(numeric_case("3.141", "3.14")).passed
    assert not judge.judge(numeric_case("3.2", "3.14")).passed


def test_numeric_match_relative_tolerance() -> None:
    judge = NumericMatchJudge(rel_tolerance=0.05)
    assert judge.judge(numeric_case("1040", "1000")).passed
    assert not judge.judge(numeric_case("1060", "1000")).passed
    assert judge.judge(numeric_case("-1040", "-1000")).passed


def test_numeric_match_larger_of_both_tolerances_applies() -> None:
    judge = NumericMatchJudge(tolerance=100, rel_tolerance=0.001)
    assert judge.judge(numeric_case("1090", "1000")).passed


def test_numeric_match_turkish_format() -> None:
    judge = NumericMatchJudge(decimal_comma=True)
    assert judge.judge(numeric_case("Toplam 1.234,5 TL", "1234,5")).passed
    assert not judge.judge(numeric_case("Toplam 1.234,5 TL", "1234")).passed


def test_numeric_match_fails_when_the_output_has_no_number() -> None:
    verdict = NumericMatchJudge().judge(numeric_case("forty-two"))
    assert not verdict.passed and verdict.score == 0.0
    assert verdict.reason == "no number in output"


def test_numeric_match_needs_a_numeric_reference() -> None:
    with pytest.raises(ValueError, match="number in the reference.*'n1'"):
        NumericMatchJudge().judge(numeric_case("42", "forty-two"))
    with pytest.raises(ValueError, match="needs a reference"):
        NumericMatchJudge().judge(numeric_case("42", None))


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_numeric_match_rejects_invalid_tolerances(bad: float) -> None:
    with pytest.raises(ValueError, match="tolerance"):
        NumericMatchJudge(tolerance=bad)
    with pytest.raises(ValueError, match="rel_tolerance"):
        NumericMatchJudge(rel_tolerance=bad)


@pytest.mark.parametrize(
    ("output", "reference"),
    [
        ("12345678901234567891", "12345678901234567890"),
        ("9007199254740993", "9007199254740992"),
    ],
)
def test_numeric_match_keeps_large_integers_distinct(
    output: str, reference: str
) -> None:
    verdict = NumericMatchJudge().judge(
        Case(id="1", input="q", output=output, reference=reference)
    )

    assert not verdict.passed
    assert output in verdict.reason and reference in verdict.reason


def test_numeric_match_accepts_the_same_large_integer_and_a_tolerance() -> None:
    same = Case(
        id="1",
        input="q",
        output="id 12345678901234567890",
        reference="12,345,678,901,234,567,890",
    )
    near = Case(
        id="2",
        input="q",
        output="12345678901234567891",
        reference="12345678901234567890",
    )

    assert NumericMatchJudge().judge(same).passed
    assert NumericMatchJudge(tolerance=1).judge(near).passed


def test_extract_numbers_still_returns_floats() -> None:
    assert extract_numbers("12345678901234567891") == [1.2345678901234567e19]
