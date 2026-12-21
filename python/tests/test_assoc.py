import math

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from polars_corpus import (
    bic,
    chisq,
    crosstab,
    fisher,
    logdice,
    loglik,
    logratio,
    mi3,
    oddsratio,
    pctdiff,
    pmi,
    smp,
    tscore,
    welchs_t,
    zscore,
)
from polars_corpus.assoc import FREQS, MEASURES, welchs_t_from_stats


def _chisq_ref(f12: int, f1: int, f2: int, n: int, yates: bool = False) -> float:
    """Reference chi-squared from the generic sum-of-(O-E)^2/E formula."""
    obs = [f12, f1 - f12, f2 - f12, n - f1 - f2 + f12]
    exp = [
        f1 * f2 / n,
        f1 * (n - f2) / n,
        (n - f1) * f2 / n,
        (n - f1) * (n - f2) / n,
    ]
    c = 0.5 if yates else 0.0
    return sum((abs(o - e) - c) ** 2 / e for o, e in zip(obs, exp))


def test_crosstab_accepts_series() -> None:
    # crosstab evaluates its arguments against one frame, so a Series of
    # matching height is as good as a column name or an expression.
    df = pl.DataFrame({"x": ["A", "A", "B", "B", "C"], "y": [1, 2, 1, 2, 1]})
    series = pl.Series("x", df["x"].to_list())
    by_name = crosstab(df, "x", "y").sort("x", "y")
    by_series = crosstab(df, series, "y").sort("x", "y")
    assert_frame_equal(by_name, by_series)


@pytest.mark.parametrize("lazy", [False, True])
def test_crosstab_missing_columns(lazy: bool) -> None:
    # The missing column is reported up front, not out of a query plan, so a
    # LazyFrame raises at the call rather than at collect().
    df = pl.DataFrame({"a": ["A", "B"], "b": [1, 2]})
    with pytest.raises(ValueError, match="no column 'x'"):
        crosstab(df.lazy() if lazy else df, "x", "y")


@pytest.mark.parametrize("lazy", [False, True])
def test_crosstab_through_the_namespace(lazy: bool) -> None:
    # The .corpus namespace hands its arguments to crosstab unchanged, and is
    # the only caller that can get the count wrong.
    df = pl.DataFrame({"x": ["A", "A", "B", "B", "C"], "y": [1, 2, 1, 2, 1]})
    frame = df.lazy() if lazy else df

    result = frame.corpus.crosstab("x", "y")
    expected = crosstab(frame, "x", "y")
    if lazy:
        result, expected = result.collect(), expected.collect()

    assert_frame_equal(result.sort("x", "y"), expected.sort("x", "y"))


def test_crosstab_drops_null_values() -> None:
    df = pl.DataFrame({"x": ["A", "A", "B", None, "C"], "y": [1, None, 1, 2, 1]})

    result = crosstab(df, "x", "y")
    # Only the three complete pairs are counted, and against each other alone.
    assert sorted(result.select("x", "y").iter_rows()) == [("A", 1), ("B", 1), ("C", 1)]
    assert set(result["freqs"].struct.field("n")) == {3}


def test_crosstab_correct_counts() -> None:
    df = pl.DataFrame(
        {"x": ["A", "A", "B", "B", "C", "C", "C"], "y": [1, 2, 1, 2, 1, 1, 2]}
    )
    result = crosstab(df, "x", "y").with_columns(
        f12=pl.col("freqs").struct.field("f12")
    )
    counts = {(x, y): f12 for x, y, f12 in result.select("x", "y", "f12").iter_rows()}

    assert counts == {
        ("A", 1): 1,
        ("A", 2): 1,
        ("B", 1): 1,
        ("B", 2): 1,
        ("C", 1): 2,
        ("C", 2): 1,
    }


def test_crosstab_lazy_matches_eager() -> None:
    df = pl.DataFrame({"x": ["A", "A", "B", None, "C"], "y": [1, None, 1, 2, 1]})
    lazy = crosstab(df.lazy(), "x", "y")
    assert isinstance(lazy, pl.LazyFrame)
    assert_frame_equal(crosstab(df, "x", "y"), lazy.collect(), check_row_order=False)


@pytest.mark.parametrize(
    "alt,expected_pval",
    [("twosided", 0.02131164), ("less", 0.01065582), ("greater", 0.98934417)],
)
def test_t_test(alt: str, expected_pval: float) -> None:
    df = pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    result = df.select(welchs_t("x", "y", alt=alt)).unnest("t_test")

    assert result["t"].item() == pytest.approx(-3.6742346)
    assert result["p"].item() == pytest.approx(expected_pval)
    assert result["df"].item() == pytest.approx(4.0)
    # Hedges' g: Cohen's d of -3.0 (t * sqrt(1/n1 + 1/n2) with equal variances)
    # times the bias correction 1 - 3/(4*df - 1), the same for every alternative.
    assert result["g"].item() == pytest.approx(-2.4)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param({"x": [1], "y": [2]}, id="too-few-observations"),
        pytest.param({"x": [1, 1], "y": [2, 2]}, id="zero-variance"),
    ],
)
def test_t_test_undefined(data: dict) -> None:
    """Degenerate inputs yield nulls rather than raising."""
    result = pl.DataFrame(data).select(welchs_t("x", "y")).unnest("t_test")
    assert result.row(0) == (None, None, None, None)


def test_t_test_invalid_alternative() -> None:
    df = pl.DataFrame({"x": [1], "y": [2]})
    with pytest.raises(ValueError, match="Unknown alt 'xyz'"):
        df.select(welchs_t("x", "y", alt="xyz"))


# f12=6 is perfect independence; f12=20 is a known-value case; f12=0 is a zero cell.
CONTINGENCY = {
    "f12": [6, 20, 0],
    "f1": [12, 30, 10],
    "f2": [10, 25, 20],
    "n": [20, 50, 50],
}


def as_table(counts: dict, dtype: pl.DataType = pl.Int64) -> pl.DataFrame:
    """The counts as columns, and packed into the `freqs` struct the measures read."""
    return pl.DataFrame(counts).cast(dtype).with_columns(freqs=pl.struct(FREQS))


@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt32])
def test_loglik(dtype: pl.DataType) -> None:
    table = as_table(CONTINGENCY, dtype)
    result = table.with_columns(LL=loglik())

    assert all(math.isfinite(v) for v in result["LL"])
    # Perfect independence is exactly zero.
    assert result.filter(pl.col("f12") == 6)["LL"].item() == pytest.approx(
        0.0, abs=1e-10
    )

    # f12=20: o11=20, o12=10, o21=5, o22=15; e11=15, e12=15, e21=10, e22=10.
    expected = 2 * (
        20 * math.log(20 / 15)
        + 10 * math.log(10 / 15)
        + 5 * math.log(5 / 10)
        + 15 * math.log(15 / 10)
    )
    assert result.filter(pl.col("f12") == 20)["LL"].item() == pytest.approx(expected)


# The collocation measures, each beside the formula it is meant to compute.
COLLOCATION_MEASURES = {
    "mi3": (
        mi3(),
        lambda f12, f1, f2, n: math.log(f12**3 * n / (f1 * f2)),
    ),
    "logdice": (
        logdice(),
        lambda f12, f1, f2, n: 14 + math.log2(2 * f12 / (f1 + f2)),
    ),
    "tscore": (
        tscore(),
        lambda f12, f1, f2, n: (f12 - f1 * f2 / n) / math.sqrt(f12),
    ),
    "zscore": (
        zscore(),
        lambda f12, f1, f2, n: (f12 - f1 * f2 / n) / math.sqrt(f1 * f2 / n),
    ),
}


@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt32])
@pytest.mark.parametrize(
    "measure, reference", COLLOCATION_MEASURES.values(), ids=COLLOCATION_MEASURES
)
def test_collocation_measures(measure: pl.Expr, reference, dtype: pl.DataType) -> None:
    # f12=0 has no logarithm and no t-score, so leave it to the null tests.
    table = as_table(CONTINGENCY, dtype).filter(pl.col("f12") > 0)
    result = table.with_columns(value=measure)

    expected = [reference(*row) for row in table.select(FREQS).iter_rows()]
    assert result["value"].to_list() == pytest.approx(expected)


def test_mi3_sits_above_pmi() -> None:
    # MI3 is PMI plus 2 log f12, on the same natural-log scale.
    table = as_table(CONTINGENCY).filter(pl.col("f12") > 0)
    result = table.select(
        gap=mi3() - pmi(),
        expected=2 * pl.col("f12").log(),
    )
    assert result["gap"].to_list() == pytest.approx(result["expected"].to_list())


def test_logdice_tops_out_at_fourteen() -> None:
    # Every occurrence of each word is an occurrence of the pair.
    table = as_table({"f12": [8], "f1": [8], "f2": [8], "n": [100]})
    assert table.select(logdice()).item() == pytest.approx(14.0)


# The keyness measures read the margins as `crosstab(word, corpus_part)` lays
# them out: f2 is the size of the target corpus, so the reference corpus holds
# f1 - f12 occurrences of the word among its n - f2 tokens. A frequency of zero
# is replaced by the discount before the ratio is taken.
def _rel_freqs_ref(
    f12: int, f1: int, f2: int, n: int, discount: float = 0.5
) -> tuple[float, float]:
    """Relative frequency of the word in the target corpus and in the reference."""
    reference = f1 - f12
    return (
        (discount if f12 == 0 else f12) / f2,
        (discount if reference == 0 else reference) / (n - f2),
    )


def _oddsratio_ref(f12: int, f1: int, f2: int, n: int, discount: float = 0.5) -> float:
    """Reference odds ratio, with the discount standing in for an empty cell."""
    cells = (f12, f1 - f12, f2 - f12, n - f1 - f2 + f12)
    o11, o12, o21, o22 = (discount if cell == 0 else cell for cell in cells)
    return o11 * o22 / (o12 * o21)


def _logratio_ref(f12: int, f1: int, f2: int, n: int) -> float:
    target, reference = _rel_freqs_ref(f12, f1, f2, n)
    return math.log2(target / reference)


def _pctdiff_ref(f12: int, f1: int, f2: int, n: int) -> float:
    target, reference = _rel_freqs_ref(f12, f1, f2, n)
    return 100 * (target - reference) / reference


# The keyness effect sizes, each beside the formula it is meant to compute.
KEYNESS_MEASURES = {
    "logratio": (logratio(), _logratio_ref),
    "pctdiff": (pctdiff(), _pctdiff_ref),
    "oddsratio": (oddsratio(), _oddsratio_ref),
}


@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt32])
@pytest.mark.parametrize(
    "measure, reference", KEYNESS_MEASURES.values(), ids=KEYNESS_MEASURES
)
def test_keyness_measures(measure: pl.Expr, reference, dtype: pl.DataType) -> None:
    # f12=0 stays in: the discount is what these measures have instead of a
    # zero cell, so it is part of the formula rather than an edge case.
    table = as_table(CONTINGENCY, dtype)
    result = table.with_columns(value=measure)

    expected = [reference(*row) for row in table.select(FREQS).iter_rows()]
    assert result["value"].to_list() == pytest.approx(expected)


@pytest.mark.parametrize(
    "measure, at_independence",
    [(logratio, 0.0), (pctdiff, 0.0), (oddsratio, 1.0)],
    ids=["logratio", "pctdiff", "oddsratio"],
)
def test_keyness_measures_at_independence(measure, at_independence: float) -> None:
    # f12=6 of CONTINGENCY: the word is equally common in both corpora.
    table = as_table({"f12": [6], "f1": [12], "f2": [10], "n": [20]})
    value = table.select(measure()).item()
    assert value == pytest.approx(at_independence)


@pytest.mark.parametrize("measure", [logratio, pctdiff, oddsratio])
def test_discount_keeps_an_empty_reference_finite(measure) -> None:
    # A word every occurrence of which is in the target corpus: the reference
    # frequency is 0, which is a ratio only the discount can rescue.
    table = as_table({"f12": [3], "f1": [3], "f2": [9], "n": [16]})
    assert math.isfinite(table.select(measure()).item())
    assert math.isinf(table.select(measure(discount=0)).item())


def test_bic_penalizes_loglik_by_corpus_size() -> None:
    table = as_table(CONTINGENCY)
    result = table.select(
        got=bic(),
        # loglik carries the sign of the deviation and BIC does not, so the
        # penalty comes off its magnitude.
        expected=loglik().abs() - pl.col("n").log(),
    )
    assert result["got"].to_list() == pytest.approx(result["expected"].to_list())
    # f12=20: o11=20, o12=10, o21=5, o22=15, and n=50.
    expected = 2 * (
        20 * math.log(20 / 15)
        + 10 * math.log(10 / 15)
        + 5 * math.log(5 / 10)
        + 15 * math.log(15 / 10)
    ) - math.log(50)
    assert result["got"][1] == pytest.approx(expected)


def _fisher_ref(f12: int, f1: int, f2: int, n: int) -> float:
    """Signed -log10 of the one-tailed hypergeometric p, in exact integers."""
    attracted = f12 * n >= f1 * f2
    tail = (
        range(f12, min(f1, f2) + 1)
        if attracted
        else range(max(0, f1 + f2 - n), f12 + 1)
    )
    hits = sum(math.comb(f1, k) * math.comb(n - f1, f2 - k) for k in tail)
    strength = math.log10(math.comb(n, f2)) - math.log10(hits)
    return strength if attracted else -strength


@pytest.mark.parametrize(
    "counts",
    [
        pytest.param((6, 12, 10, 20), id="independent"),
        pytest.param((20, 30, 25, 50), id="attracted"),
        pytest.param((0, 10, 20, 50), id="repelled"),
        pytest.param((40, 1000, 500, 100_000), id="larger"),
        # p is far below the smallest float, as for a strongly attracted
        # collexeme in a large corpus.
        pytest.param((150, 200, 200, 10**7), id="p-underflows"),
    ],
)
def test_fisher(counts: tuple[int, ...]) -> None:
    table = as_table({name: [count] for name, count in zip(FREQS, counts)})
    assert table.select(fisher()).item() == pytest.approx(_fisher_ref(*counts))


def test_smp_compares_frequencies_per_million() -> None:
    # A 1M-word target against a 2M-word reference, so the raw counts and the
    # rates per million disagree. The word occurs 10 times per million in the
    # target and 20 in the reference: (10 + k) / (20 + k), with k=10.
    # A word missing from the reference is (5 + k) / (0 + k).
    table = as_table(
        {
            "f12": [10, 5],
            "f1": [50, 5],
            "f2": [1_000_000, 1_000_000],
            "n": [3_000_000, 3_000_000],
        }
    )
    result = table.select(smp(k=10))
    assert result["smp"].to_list() == pytest.approx([20 / 30, 15 / 10])


@pytest.mark.parametrize("k", [0, -1])
def test_smp_needs_a_positive_k(k: float) -> None:
    with pytest.raises(ValueError, match="k must be a positive number"):
        smp(k=k)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt32])
@pytest.mark.parametrize("yates", [False, True])
def test_chisq(yates: bool, dtype: pl.DataType) -> None:
    table = as_table(CONTINGENCY, dtype)
    result = table.with_columns(X2=chisq(yates=yates))

    expected = [
        _chisq_ref(row["f12"], row["f1"], row["f2"], row["n"], yates)
        for row in table.iter_rows(named=True)
    ]
    assert result["X2"].to_list() == pytest.approx(expected)

    # Perfect independence (f12=6) is exactly 0 without correction.
    if not yates:
        assert result.filter(pl.col("f12") == 6)["X2"].item() == pytest.approx(0.0)


# Every measure that ships, at its default settings.
ALL_MEASURES = {name: measure() for name, measure in MEASURES.items()} | {
    "smp": smp(k=1.0)
}


def test_measures_read_crosstab_output() -> None:
    """The measures take the `freqs` struct crosstab builds, and name their columns."""
    df = pl.DataFrame(
        {"x": ["A", "A", "B", "B", "C", "C", "C"], "y": [1, 2, 1, 2, 1, 1, 2]}
    )
    result = crosstab(df, "x", "y").with_columns(ALL_MEASURES.values())
    assert result.columns == ["x", "y", "freqs", *ALL_MEASURES]

    # Row C, y=1: f12=2, f1=3, f2=4, n=7
    row = result.filter((pl.col("x") == "C") & (pl.col("y") == 1))
    f12, f1, f2, n = 2, 3, 4, 7

    assert row["pmi"].item() == pytest.approx(math.log(f12 * n / (f1 * f2)))
    assert row["minsens"].item() == pytest.approx(min(f12 / f1, f12 / f2))
    assert row["chisq"].item() == pytest.approx(_chisq_ref(f12, f1, f2, n))
    for name, (_, reference) in (COLLOCATION_MEASURES | KEYNESS_MEASURES).items():
        assert row[name].item() == pytest.approx(reference(f12, f1, f2, n))
    # bic is the log-likelihood's magnitude, penalized by the corpus size.
    assert row["bic"].item() == pytest.approx(abs(row["loglik"].item()) - math.log(n))


def test_measures_read_the_struct_they_are_given() -> None:
    table = as_table(CONTINGENCY).rename({"freqs": "counts"})
    assert_frame_equal(table.select(pmi("counts")), as_table(CONTINGENCY).select(pmi()))


# A well-behaved table, which each test below spoils in one way.
MARGINS = {"f12": 10, "f1": 100, "f2": 50, "n": 1000}


@pytest.mark.parametrize("margin", FREQS)
@pytest.mark.parametrize("measure", ALL_MEASURES.values(), ids=ALL_MEASURES)
def test_measures_propagate_nulls(measure: pl.Expr, margin: str) -> None:
    """A null count makes the measure null, not a partial answer."""
    table = as_table({name: [count] for name, count in MARGINS.items()}).with_columns(
        freqs=pl.struct(FREQS).struct.with_fields(pl.lit(None).alias(margin))
    )
    assert table.select(measure).item() is None


@pytest.mark.parametrize(
    "counts",
    [
        pytest.param({"f12": 5, "f1": 2, "f2": 50, "n": 1000}, id="f12 > f1"),
        pytest.param({"f12": 5, "f1": 50, "f2": 2, "n": 1000}, id="f12 > f2"),
        pytest.param({"f12": 5, "f1": 50, "f2": 50, "n": 60}, id="f1 + f2 - f12 > n"),
    ],
)
@pytest.mark.parametrize("measure", ALL_MEASURES.values(), ids=ALL_MEASURES)
def test_impossible_table_gives_null(measure: pl.Expr, counts: dict) -> None:
    """A table with a negative cell, as overlapping windows produce, has no value."""
    table = as_table({name: [count] for name, count in counts.items()})
    assert table.select(measure).item() is None


def test_measures_survive_unsigned_margins() -> None:
    """Margins that subtract below zero must not wrap around, as unsigned ints do."""
    # A possible table, but n - f1 - f2 is negative before f12 is added back.
    counts = {"f12": [3], "f1": [6], "f2": [6], "n": [10]}
    measures = list(ALL_MEASURES.values())
    assert_frame_equal(
        as_table(counts, pl.UInt64).select(measures),
        as_table(counts).select(measures),
    )


@pytest.mark.parametrize(
    "x, y, expected",
    [
        # Nulls leave the sample rather than counting toward its size:
        # scipy.stats.ttest_ind([1, 2, 3], [2, 4, 4, 5], equal_var=False)
        pytest.param(
            [1.0, 2.0, 3.0, None],
            [2.0, 4.0, 4.0, 5.0],
            (-2.04939015319192, 0.09648399932832219, 4.932885906040268),
            id="nulls-left-out",
        ),
        # A constant sample still leaves a usable standard error:
        # scipy.stats.ttest_ind(x, [0] * 6, equal_var=False)
        pytest.param(
            [0.10, 0.15, 0.08, 0.20, 0.12, 0.09],
            [0.0] * 6,
            (6.7106553135176075, 0.001112578255151147, 5.0),
            id="constant-sample",
        ),
    ],
)
def test_t_test_edge_cases(x: list, y: list, expected: tuple) -> None:
    result = pl.DataFrame({"x": x, "y": y}).select(welchs_t("x", "y")).unnest("t_test")
    assert result.row(0)[:3] == pytest.approx(expected)


def test_t_test_from_stats_propagates_nulls() -> None:
    """A null in any statistic, sample size included, gives a null result."""
    stats = {"s1": 6.0, "ss1": 14.0, "n1": 3.0, "s2": 9.0, "ss2": 29.0, "n2": 3.0}
    # One row per statistic, holding a null there and sound values elsewhere.
    table = pl.DataFrame([stats | {name: None} for name in stats])
    result = table.select(welchs_t_from_stats(*stats)).unnest("t_test")
    assert result.null_count().row(0) == (len(stats),) * 4
