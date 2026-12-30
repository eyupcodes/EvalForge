"""Reference-based judges that need no model calls."""

from __future__ import annotations

import math
import re
import string
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from evalforge.judges.base import require_reference
from evalforge.models import Case, Verdict

_PUNCT = str.maketrans("", "", string.punctuation)
_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")
# A private-use character stands in for a decimal point while punctuation is stripped.
_POINT_MARK = "\ue000"


def check_threshold(threshold: float) -> None:
    """Raise ``ValueError`` unless ``threshold`` is a finite number in [0, 1].

    Scores are always in [0, 1], so any other threshold makes every case fail or
    every case pass.
    """
    if not 0.0 <= threshold <= 1.0:  # also false for NaN
        raise ValueError(f"threshold must be between 0 and 1, got {threshold!r}")


def normalize(text: str) -> str:
    """Apply NFKC and case folding, drop punctuation and collapse whitespace.

    NFKC makes composed and decomposed accents (and compatibility forms such as
    ligatures or full-width digits) equal; case folding maps ``\u00df`` to ``ss``
    and the Turkish ``\u0130``/``\u0131`` to ``i``, so words that differ only in
    ``\u0131`` versus ``i`` are no longer told apart.
    A ``.`` between two digits is kept (``3.14``, ``v1.2``), so it never collides
    with ``314`` or ``v12``.
    """
    folded = unicodedata.normalize(
        "NFKC", unicodedata.normalize("NFKC", text).casefold()
    )
    # casefold() turns the Turkish dotted capital "İ" into "i" + U+0307; drop the
    # stray dot so "İSTANBUL" equals "istanbul". The dotless "ı" (Turkish
    # lowercase of "I") is folded to "i" too, so "ısparta" equals "ISPARTA".
    folded = folded.replace("i\u0307", "i").replace("\u0131", "i")
    marked = _DECIMAL_POINT.sub(_POINT_MARK, folded)
    stripped = marked.translate(_PUNCT)
    kept = (ch for ch in stripped if not unicodedata.category(ch).startswith("P"))
    return " ".join("".join(kept).split()).replace(_POINT_MARK, ".")


@dataclass
class ExactMatchJudge:
    """Passes when output equals the reference after optional normalization."""

    normalized: bool = True
    name: str = "exact_match"

    def judge(self, case: Case) -> Verdict:
        reference = require_reference(case, self.name)
        output = case.output
        if self.normalized:
            normalized_output = normalize(output)
            normalized_reference = normalize(reference)
            if normalized_output and normalized_reference:
                output, reference = normalized_output, normalized_reference
            else:
                # Punctuation-only text normalizes to "", which would make any
                # two such texts (or "" and ".") equal; compare them as written.
                output, reference = output.strip(), reference.strip()
        hit = output == reference
        return Verdict(
            case_id=case.id,
            judge=self.name,
            score=1.0 if hit else 0.0,
            passed=hit,
            reason="output matches reference" if hit else "output differs",
        )


@dataclass
class ContainsAllJudge:
    """Scores the share of required phrases present in the output.

    By default a phrase counts when it appears anywhere in the normalized output,
    even inside a longer word (``no`` in ``know``). That keeps Turkish suffixes
    working (``istanbul`` in ``istanbulda``). With ``whole_word=True`` a phrase only
    counts when it matches whole words of the normalized output.
    """

    phrases: list[str]
    threshold: float = 1.0
    whole_word: bool = False
    name: str = "contains_all"

    def __post_init__(self) -> None:
        check_threshold(self.threshold)

    def judge(self, case: Case) -> Verdict:
        if not self.phrases:
            raise ValueError("ContainsAllJudge needs at least one phrase")
        # Punctuation-only phrases normalize to "", which every output "contains".
        empty = [p for p in self.phrases if not normalize(p)]
        if empty:
            raise ValueError(
                "ContainsAllJudge phrases must contain text after normalization, "
                f"got {empty!r}"
            )
        output = normalize(case.output)
        if self.whole_word:
            # normalize() leaves single spaces between words, so padding both
            # sides turns a substring test into a whole-word test.
            output = f" {output} "
            missing = [p for p in self.phrases if f" {normalize(p)} " not in output]
        else:
            missing = [p for p in self.phrases if normalize(p) not in output]
        score = 1 - len(missing) / len(self.phrases)
        return Verdict(
            case_id=case.id,
            judge=self.name,
            score=score,
            passed=score >= self.threshold,
            reason=f"missing: {', '.join(missing)}" if missing else "all present",
        )


@dataclass
class RegexJudge:
    """Passes when the output matches a regular expression."""

    pattern: str
    flags: int = re.IGNORECASE
    name: str = "regex"
    _compiled: re.Pattern[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._compiled = re.compile(self.pattern, self.flags)

    def judge(self, case: Case) -> Verdict:
        hit = self._compiled.search(case.output) is not None
        return Verdict(
            case_id=case.id,
            judge=self.name,
            score=1.0 if hit else 0.0,
            passed=hit,
            reason=f"pattern {'found' if hit else 'not found'}: {self.pattern}",
        )


@dataclass
class TokenF1Judge:
    """SQuAD-style token F1 between output and reference."""

    threshold: float = 0.5
    name: str = "token_f1"

    def __post_init__(self) -> None:
        check_threshold(self.threshold)

    def judge(self, case: Case) -> Verdict:
        reference = require_reference(case, self.name)
        predicted = normalize(case.output).split()
        gold = normalize(reference).split()
        if not predicted and not gold:
            # Nothing but punctuation on both sides: compare the texts as written,
            # like ExactMatchJudge, instead of scoring identical texts 0. Blank
            # answers stay at 0 (no overlap).
            predicted, gold = case.output.split(), reference.split()
        common = sum((Counter(predicted) & Counter(gold)).values())
        if common == 0:
            f1 = 0.0
        else:
            precision = common / len(predicted)
            recall = common / len(gold)
            f1 = 2 * precision * recall / (precision + recall)
        return Verdict(
            case_id=case.id,
            judge=self.name,
            score=round(f1, 4),
            passed=f1 >= self.threshold,
            reason=f"token F1 {f1:.2f} (threshold {self.threshold})",
        )


_EXPONENT = r"(?:[eE][-+]?\d+)?"
_NUMBER_EN = re.compile(
    rf"(?<!\w)[-\u2212+]?(?:\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|(?<![\w.])\.\d+){_EXPONENT}"
)
_NUMBER_TR = re.compile(
    rf"(?<!\w)[-\u2212+]?(?:\d{{1,3}}(?:\.\d{{3}})+(?:,\d+)?|\d+(?:,\d+)?|(?<![\w,]),\d+){_EXPONENT}"
)


def extract_numbers(text: str, *, decimal_comma: bool = False) -> list[float]:
    """Return the numbers in ``text`` in reading order.

    ``1,234.5`` is read as 1234.5, or ``1.234,5`` when ``decimal_comma`` is set
    (Turkish and most European formats). A leading ``-`` or ``+`` is a sign only
    when it does not follow a letter or digit, so ``2024-05`` is 2024 and 5. A number
    may start at the decimal mark: ``.5`` is 0.5 (``,5`` with ``decimal_comma``).
    """
    return [float(value) for value in _extract_decimals(text, decimal_comma)]


def _extract_decimals(text: str, decimal_comma: bool) -> list[Decimal]:
    """Like ``extract_numbers`` but exact, so large integers stay distinct."""
    pattern = _NUMBER_TR if decimal_comma else _NUMBER_EN
    numbers: list[Decimal] = []
    for token in pattern.findall(text):
        token = token.replace("\u2212", "-")
        if decimal_comma:
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
        value = Decimal(token)
        if math.isfinite(float(value)):
            numbers.append(value)
    return numbers


def _show(value: Decimal) -> str:
    """Whole numbers in full (``12345678901234567890``), others like ``%g``."""
    if value == value.to_integral_value():
        return str(int(value))
    return f"{float(value):g}"


def _check_tolerance(name: str, value: float) -> None:
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")


@dataclass
class NumericMatchJudge:
    """Passes when the last number in the output equals the reference number.

    The last number is the final answer of a reasoning trace ("... so the total
    is 42."). Two numbers match when they differ by at most ``tolerance`` or by
    at most ``rel_tolerance`` times the reference, whichever is larger.
    """

    tolerance: float = 0.0
    rel_tolerance: float = 0.0
    decimal_comma: bool = False
    name: str = "numeric_match"

    def __post_init__(self) -> None:
        _check_tolerance("tolerance", self.tolerance)
        _check_tolerance("rel_tolerance", self.rel_tolerance)

    def judge(self, case: Case) -> Verdict:
        reference = require_reference(case, self.name)
        expected = _extract_decimals(reference, self.decimal_comma)
        if not expected:
            raise ValueError(
                f"{self.name} needs a number in the reference (case {case.id!r})"
            )
        target = expected[-1]
        found = _extract_decimals(case.output, self.decimal_comma)
        if not found:
            return Verdict(
                case_id=case.id,
                judge=self.name,
                score=0.0,
                passed=False,
                reason="no number in output",
            )
        value = found[-1]
        allowed = max(
            Decimal(self.tolerance), Decimal(self.rel_tolerance) * abs(target)
        )
        hit = abs(value - target) <= allowed
        return Verdict(
            case_id=case.id,
            judge=self.name,
            score=1.0 if hit else 0.0,
            passed=hit,
            reason=f"output {_show(value)} {'matches' if hit else 'differs from'} "
            f"reference {_show(target)}",
        )
