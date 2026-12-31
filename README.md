# EvalForge

Evaluate LLM outputs with **deterministic checks** and **LLM-as-judge** scoring — and
measure how much you can trust the judge itself.

Most evaluation setups stop at "the judge gave it 8/10". EvalForge treats the judge as
another system under test: every judge produces structured verdicts, and those verdicts
can be compared against human labels before you rely on them.

## Status

Early development: the first milestone is implemented, and the API may still change
before a stable release. Available today:

- Deterministic judges: exact match, contains-all, regex, token F1, numeric match
- LLM-as-judge with a strict JSON verdict contract and any OpenAI-compatible endpoint
- Judge reliability: agreement with human labels (Cohen's kappa, accuracy)
- `evalforge` CLI over JSONL datasets (`run`, `agreement`)

## Deterministic judges

Reference-based judges run without model calls and return structured verdicts:

```python
from evalforge import Case
from evalforge.judges import ContainsAllJudge, TokenF1Judge

case = Case(
    id="q1",
    input="Who wrote Les Misérables?",
    output="It was written by Victor Hugo.",
    reference="Victor Hugo",
)

TokenF1Judge(threshold=0.5).judge(case)
# Verdict(case_id='q1', judge='token_f1', score=0.5, passed=True, ...)

ContainsAllJudge(phrases=["Victor Hugo"]).judge(case).passed  # True
```

| Judge | Passes when | Needs reference |
|---|---|---|
| `ExactMatchJudge` | output equals reference (normalized by default) | yes |
| `ContainsAllJudge` | share of required phrases ≥ threshold | no |
| `RegexJudge` | pattern found in output | no |
| `TokenF1Judge` | SQuAD-style token F1 ≥ threshold | yes |
| `NumericMatchJudge` | last number in output equals the reference number (optional tolerance) | yes |

Deterministic judges normalize text before comparing: Unicode form, case and punctuation
are ignored, except that a `.` between digits is kept, so `3.14` never matches `314`.
For numeric answers prefer `NumericMatchJudge`.

Judges that need a reference raise instead of scoring a case without one, so a missing
label can never turn into a silent zero.

## LLM-as-judge

`LLMJudge` sends a rubric, the question, optional context and reference, and the
response to any OpenAI-compatible endpoint, and accepts only a strict JSON verdict (bare, in a code fence, or as the one JSON
object in a reply that also contains prose):

```python
from evalforge.judges.llm import LLMJudge, OpenAICompatibleClient

client = OpenAICompatibleClient(model="gpt-4o-mini")  # reads OPENAI_API_KEY
judge = LLMJudge(client=client, rubric="Is the answer factually correct?")
verdict = judge.judge(case)
```

A reply that is not a JSON object with a numeric `score` in `[0, 1]` is retried
(`max_attempts`, default 2) and then raises `JudgeOutputError`. Unparseable judge
output is never counted as a low score. Any object with a
`complete(system, user) -> str` method can replace the HTTP client, which keeps tests
and local models simple.

## Judge reliability

Compare a judge's pass/fail verdicts with human labels before relying on it:

```python
from evalforge import agreement

report = agreement(verdicts, {"q1": True, "q2": False})
report.accuracy, report.kappa, report.confusion
report.precision, report.recall, report.f1, report.specificity
```

`kappa` is Cohen's kappa; it is `None` when chance agreement is total (for example
every label and verdict is "pass"), where kappa is undefined. Verdicts and labels must
cover exactly the same case ids, otherwise `ValueError` is raised.

`precision`, `recall` and `f1` treat "pass" as the positive class: precision is the share
of judge passes that humans also passed (low means a lenient judge), recall is the share
of human passes the judge found (low means a strict judge). Each is `None` when its
denominator is zero, for example precision for a judge that never passes.

`specificity` is the share of human fails the judge also failed (`tn / (tn + fp)`); low means
a lenient judge that lets bad answers through. It is `None` when the humans failed no case.

## Command line

Run a deterministic judge over a JSONL dataset (one `Case` per line) and compare the
verdicts with human labels (`evalforge --version` shows the installed release; `python -m evalforge` works too when the script is not on PATH):

```bash
evalforge run cases.jsonl --judge token_f1 --threshold 0.6 -o verdicts.jsonl
evalforge agreement verdicts.jsonl labels.jsonl
```

To try it without writing any data, use the files in [`examples/`](examples): ten cases and
human labels where a strict `token_f1` judge rejects short correct answers such as
"The capital of France is Paris." against the reference "Paris":

```bash
evalforge run examples/cases.jsonl --judge token_f1 --threshold 0.3 -o verdicts.jsonl
evalforge agreement verdicts.jsonl examples/labels.jsonl --show-disagreements
```

The judge passes 4 of 10 cases and agrees with the humans on 6 (precision 1.0, recall 0.5,
specificity 1.0, kappa 0.29), and `--show-disagreements` lists the four correct answers it failed.

`cases.jsonl` rows look like `{"id": "q1", "input": "...", "output": "...",
"reference": "..."}`; `labels.jsonl` rows look like
`{"case_id": "q1", "human_pass": true}`. `--judge` is one of `exact_match`,
`contains_all` (repeat `--phrase`), `regex` (`--pattern`), `token_f1` or `numeric_match`. Without
`-o`, verdicts go to stdout. Malformed input exits with status 1 and a message naming
the file and line.

The `regex` judge ignores case by default; add `--case-sensitive` to match the
pattern exactly as written (for example `^[A-Z]{3}-\d+$`).

`contains_all` finds a phrase anywhere in the normalized output, so `no` also matches
`know` (and `istanbul` matches the Turkish `İstanbul'da`, `isparta` matches `ISPARTA` and
`ısparta`: the dotless `ı` is read as `i`). Add `--whole-word`
(`ContainsAllJudge(..., whole_word=True)` in Python) to count a phrase only when it
matches whole words.

`numeric_match` compares the last number in the output (the final answer of a reasoning
trace) with the number in the reference, so `1,234.0` matches `1234` and "so the total is
42." matches `42`. By default the numbers must be equal; `--tolerance 0.01` allows an absolute
difference and `--rel-tolerance 0.05` a share of the reference (the larger allowance wins).
`--decimal-comma` reads Turkish and European formats (`1.234,5` is 1234.5). A number may start at the decimal mark (`.5` is 0.5). A reference
without a number stops the run with an error naming the case; an output without a number
fails with the reason `no number in output`. In Python:
`NumericMatchJudge(tolerance=0.01, rel_tolerance=0.0, decimal_comma=False)`.

Options that the chosen judge does not use (for example `--threshold` with `regex`,
`--pattern` with `token_f1`, or `--base-url` with anything but `llm`) are rejected with status 1 instead of being ignored.

`--judge llm` runs the LLM-as-judge over the same dataset. It needs `--rubric` and
`--model`, and talks to any OpenAI-compatible endpoint (`--base-url`, default
`https://api.openai.com/v1`) using the key in the environment variable named by
`--api-key-env` (default `OPENAI_API_KEY`); `--threshold` sets the pass score
(default 0.5):

```bash
evalforge run cases.jsonl --judge llm --model gpt-4o-mini \
  --rubric "Is the answer factually correct?" -o verdicts.jsonl
```

Whitespace around the key (such as the trailing newline or CRLF of a key copied from a file) is
stripped; a key that still contains whitespace or control characters stops the run with an error naming the variable instead of being retried.

`--max-attempts N` (default 2) sets how many times a malformed reply is retried per case before the run stops.

`--workers N` (default 1) judges up to N cases at once, which speeds up LLM runs; the verdicts are
written in input order, and a failure still keeps everything judged before the first failing case.

A missing key, an HTTP error or a reply that is not a valid verdict stops the run with
status 1 and a message naming the case.

If a judge fails partway through a run (an unparseable reply, an HTTP error), the verdicts for the
cases judged so far are still written to `--output` (or stdout) before the command exits with
status 1; the error message says how many cases were judged, so the file is known to be incomplete.

`evalforge run --min-pass-rate 0.8` writes the verdicts as usual, then exits with
status 1 if fewer than 80% of the cases passed, so a judge can gate a CI job directly.

`evalforge agreement` also takes `--json` (print the report as one JSON object, with
`"kappa": null` when undefined, likewise `precision`, `recall`, `f1` and `specificity`) and `--min-kappa 0.6`, which prints the report and then
exits with status 1 if kappa is below the threshold or undefined. Use it as a CI gate
before trusting a judge. `--min-accuracy 0.9` does the same for accuracy, which stays defined when kappa is not (for example when every case has the same label); both gates can be combined.

`--show-disagreements` lists the cases where the judge and the human label differ (case id, judge verdict, human label), sorted by id, so you can read the false positives and negatives directly; with `--json` they appear under `"disagreements"` (`null` when the flag is off). In Python: `agreement(verdicts, labels, disagreements=True).disagreements`.

`--bootstrap 1000` adds 95% bootstrap intervals for accuracy and kappa (cases are
resampled with replacement; `--seed` makes the result reproducible). On a small label
set the interval is often wide, which is the point: a kappa of 0.6 from 40 cases is weak
evidence, and `--min-kappa` should be set with that in mind. In Python:
`agreement(verdicts, labels, bootstrap=1000, seed=0).ci`. Resamples where kappa is
undefined are excluded from its interval, which is `null` if every resample was.

## Development

Requires Python 3.11+.

```bash
python -m venv .venv
.venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
ruff format --check . && ruff check . && mypy && pytest --cov
```

## License

MIT
