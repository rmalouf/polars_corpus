import math

import polars as pl
import pytest
from polars_corpus import collocates, collocations, search
from polars_corpus.collocations import NAMED

from .helpers import jaccard, named_by_alias

# Two files, with "fox" once in each. Positions:
#
#    0    1     2     3   4     5    6   7    8   9  | 10  11    12  13  14
#   the quick brown fox jumps over the lazy dog  .   | the quick red fox runs
#
# The match in f2 sits one token from the end, so a window of 2 reaches only
# one token to its right: any span that runs off a file is cut short there.
CORPUS = pl.DataFrame(
    {
        "token": "the quick brown fox jumps over the lazy dog . "
        "the quick red fox runs".split(),
        "lemma": "the quick brown fox jump over the lazy dog . "
        "the quick red fox run".split(),
        "pos": "DT JJ JJ NN VBZ IN DT JJ NN . DT JJ JJ NN VBZ".split(),
        "sentence": ["B"] + ["I"] * 9 + ["B"] + ["I"] * 4,
        "file_id": ["f1"] * 10 + ["f2"] * 5,
    }
)

FIELDS = [pl.col("freqs").struct.field(name) for name in ("f12", "f1", "f2", "n")]


def fox(**kwargs):
    return search(CORPUS, "fox", **kwargs)


def collocate_freqs(result: pl.DataFrame) -> dict[str, tuple[int, ...]]:
    """The result keyed by collocate, each holding (f12, f1, f2, n)."""
    return {
        row["collocate"]: tuple(row["freqs"].values())
        for row in result.iter_rows(named=True)
    }


def test_counts() -> None:
    result = collocations(fox(), "token", "freq", window=2, min_freq=1)
    freqs = collocate_freqs(result)

    # quick precedes both matches; the rest fall around one or the other.
    assert freqs["quick"] == (2, 2, 7, 15)
    assert freqs["brown"] == (1, 1, 7, 15)
    assert set(freqs) == {"quick", "brown", "jumps", "over", "red", "runs"}
    # f2 counts the context tokens there actually were: four around the first
    # match and three around the second, not 2 x 2 x 2.
    assert sum(f12 for f12, *_ in freqs.values()) == 7


@pytest.mark.parametrize("method", NAMED)
def test_method_columns(method: str) -> None:
    result = collocations(fox(), "token", method, window=2, min_freq=1)

    assert result.columns == ["collocate", "freqs", "range", method]
    expected = result.select(NAMED[method]).to_series()
    assert result[method].to_list() == pytest.approx(expected.to_list())


@pytest.mark.parametrize(
    "methods,columns",
    [
        (["logdice", "freq", "pmi"], ["logdice", "freq", "pmi"]),
        (["loglik", jaccard, "pmi"], ["loglik", "jaccard", "pmi"]),
        ([jaccard, "loglik"], ["jaccard", "loglik"]),
    ],
    ids=["built-in", "own among built-in", "own first"],
)
def test_methods_together(methods: list, columns: list[str]) -> None:
    result = collocations(fox(), "token", methods, window=2, min_freq=1)

    # Columns in the order asked for, ranked by the first of them.
    assert result.columns == ["collocate", "freqs", "range", *columns]
    ranked = result[columns[0]].to_list()
    assert ranked == sorted(ranked, reverse=True)


@pytest.mark.parametrize(
    "window,expected,f2",
    [
        (2, {"quick", "brown", "jumps", "over", "red", "runs"}, 7),
        ((2, 0), {"quick", "brown", "red"}, 4),
        ((0, 2), {"jumps", "over", "runs"}, 3),
        (1, {"brown", "jumps", "red", "runs"}, 4),
    ],
)
def test_window_shapes(window, expected: set[str], f2: int) -> None:
    result = collocations(fox(), "token", "freq", window=window, min_freq=1)
    freqs = collocate_freqs(result)

    assert set(freqs) == expected
    assert {f for _, _, f, _ in freqs.values()} == {f2}


def test_window_stops_at_file_boundary() -> None:
    # Five to the right of the second match would run into nothing, and five
    # to the left of the first would run off the front of the corpus.
    result = collocations(fox(), "token", "freq", window=5, min_freq=1)
    freqs = collocate_freqs(result)

    assert "." not in freqs  # in f1, but past the end of f2's window
    # "the" at 0 and 6 around the first match, at 10 around the second.
    assert freqs["the"] == (3, 3, 12, 15)


def test_chunk_column_spans_the_sentence() -> None:
    result = collocations(fox(), "token", "freq", chunk_column="sentence", min_freq=1)
    freqs = collocate_freqs(result)

    # Everything in each file but the matched token itself: 9 + 4 tokens.
    assert {f for _, _, f, _ in freqs.values()} == {13}
    assert freqs["."] == (1, 1, 13, 15)


def test_expr_reads_the_column_it_names() -> None:
    result = collocations(fox(), "pos", "freq", window=2, min_freq=1)
    freqs = collocate_freqs(result)

    # Colligation: four adjectives in the windows, out of five in the corpus.
    assert freqs["JJ"] == (4, 5, 7, 15)


def test_expr_may_be_a_struct() -> None:
    result = collocations(
        fox(), pl.struct("lemma", "pos"), "loglik", window=2, min_freq=1
    )
    collocates = {tuple(row.values()) for row in result["collocate"]}

    assert ("quick", "JJ") in collocates
    assert ("jump", "VBZ") in collocates  # the lemma, not the token "jumps"


# Only the adjectives count as the corpus, so n is the five of them.
ADJECTIVE = pl.when(pl.col("pos") == "JJ").then(pl.col("token"))


@pytest.mark.parametrize(
    "query,expr,expected",
    [
        pytest.param(
            "$adj: _JJ fox",
            "token",
            {"brown": (1, 1, 2, 15), "red": (1, 1, 2, 15)},
            id="one-token-slot",
        ),
        pytest.param("$adj: _JJ fox", "pos", {"JJ": (2, 5, 2, 15)}, id="by-tag"),
        pytest.param(
            "$adj: (_JJ _JJ) fox",
            "token",
            {"quick": (2, 2, 4, 15), "brown": (1, 1, 4, 15), "red": (1, 1, 4, 15)},
            id="two-token-slot",
        ),
        pytest.param(
            "$adj: _JJ fox",
            ADJECTIVE,
            {"brown": (1, 1, 2, 5), "red": (1, 1, 2, 5)},
            id="narrowed-corpus",
        ),
    ],
)
def test_slot_counts(query: str, expr, expected: dict) -> None:
    """The words the slot bound are counted, and nothing around the match."""
    results = search(CORPUS, query)
    ranked = collocations(results, expr, "freq", slot="adj", min_freq=1)
    counted = collocates(results, expr, slot="adj", min_freq=1)

    assert collocate_freqs(ranked) == expected
    assert collocate_freqs(counted) == expected


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"min_freq": 2}, {"quick"}),
        ({"min_freq": 1, "min_range": 2}, {"quick"}),
        (
            {"min_freq": 1, "min_range": 1},
            {"quick", "brown", "jumps", "over", "red", "runs"},
        ),
    ],
)
def test_thresholds(kwargs: dict, expected: set[str]) -> None:
    result = collocations(fox(), "token", "freq", window=2, **kwargs)
    assert set(result["collocate"]) == expected


def test_range_counts_files() -> None:
    result = collocations(fox(), "token", "freq", window=2, min_freq=1)
    ranges = dict(zip(result["collocate"], result["range"]))

    assert ranges["quick"] == 2  # once in each file
    assert ranges["brown"] == 1


@pytest.mark.parametrize(
    "query,kwargs",
    [("fox", {"window": 2}), ("$adj: _JJ fox", {"slot": "adj"})],
    ids=["window", "slot"],
)
def test_lazy_matches_eager(query: str, kwargs: dict) -> None:
    eager = collocations(search(CORPUS, query), "token", "loglik", min_freq=1, **kwargs)
    lazy = collocations(
        search(CORPUS.lazy(), query), "token", "loglik", min_freq=1, **kwargs
    )

    assert eager.sort("collocate").equals(lazy.sort("collocate"))


def test_no_file_ids_omits_range() -> None:
    result = collocations(
        fox(file_id_column=None), "token", "freq", window=2, min_freq=1
    )
    assert result.columns == ["collocate", "freqs", "freq"]


def test_measures_rank_differently() -> None:
    # The point of offering several: PMI likes the rare word, t-score the
    # frequent one. "sly" occurs once, next to a fox; "the" sits next to a fox
    # six times but is just as common away from one.
    corpus = pl.DataFrame(
        {"token": ("a sly fox . " + "the fox . " * 6 + "the dog . " * 6).split()}
    )
    result = collocations(
        search(corpus, "fox"), "token", ["pmi", "tscore"], window=1, min_freq=1
    )
    by_pmi = result.sort("pmi", descending=True)["collocate"].to_list()
    by_t = result.sort("tscore", descending=True)["collocate"].to_list()

    assert by_pmi.index("sly") < by_pmi.index("the")
    assert by_t.index("the") < by_t.index("sly")


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"method": "logdicey"}, "Did you mean 'logdice'"),
        ({"method": []}, "name at least one"),
        ({"window": 0}, "at least one token"),
        ({"window": (0, 0)}, "at least one token"),
        ({"window": (1, 2, 3)}, "got 3 numbers"),
        ({"window": -1}, "non-negative integer"),
        ({"window": 1.5}, "non-negative integer"),
        ({"expr": "nope"}, "no column 'nope'"),
        ({"min_freq": -1}, "min_freq must be"),
        ({"min_range": -1}, "min_range must be"),
        ({"slot": "adj"}, "bound no variables"),
    ],
)
def test_bad_arguments(kwargs: dict, message: str) -> None:
    args = {"expr": "token", "method": "loglik"} | kwargs
    with pytest.raises(ValueError, match=message):
        collocations(fox(), **args)


def test_impossible_collocate_comes_last() -> None:
    # "b" sits in the windows of both matches, so it is counted twice there but
    # occurs once in the corpus: a table no measure has a value for.
    corpus = pl.DataFrame({"token": "fox b fox c d e f".split()})
    result = collocations(
        search(corpus, "fox"), "token", "loglik", window=2, min_freq=1
    )

    assert result["collocate"].to_list()[-1] == "b"
    assert result["loglik"].to_list()[-1] is None
    assert result["loglik"].null_count() == 1


# --- Measures of the caller's own ---------------------------------------------


@pytest.mark.parametrize(
    "measure,column",
    [(jaccard, "jaccard"), (named_by_alias, "Jaccard")],
)
def test_own_measure_names_its_column(measure, column: str) -> None:
    """The function's name, or the alias it puts on what it returns."""
    result = collocations(fox(), "token", measure, window=2, min_freq=1)

    assert result.columns == ["collocate", "freqs", "range", column]
    expected = result.select(measure(*FIELDS)).to_series()
    assert result[column].to_list() == pytest.approx(expected.to_list())


@pytest.mark.parametrize(
    "measure,message",
    [
        (lambda f12, f1, f2, n: f12 / f1, "needs a name for the column"),
        (lambda f12, f1, f2, n: 3, "must return a polars expression"),
        (
            lambda f12, f1, f2, n: (f12 / f1).alias("range"),
            "would be called 'range'",
        ),
        (
            lambda f12, f1, f2, n: (f12 / f1).alias("loglik"),
            "would be called 'loglik'",
        ),
    ],
    ids=["unnamed", "not an expression", "reserved column", "clashes with builtin"],
)
def test_bad_own_measure(measure, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        collocations(fox(), "token", ["loglik", measure], window=2, min_freq=1)


def test_min_range_needs_file_ids() -> None:
    with pytest.raises(ValueError, match="no file ids"):
        collocations(fox(file_id_column=None), "token", "loglik", min_range=2)


@pytest.mark.parametrize(
    "results,message",
    [
        (None, "got None"),
        (CORPUS, "got DataFrame"),
        ("fox", "got str"),
    ],
)
def test_needs_search_results(results, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        collocations(results, "token", "loglik")


def test_matches_the_measure_computed_by_hand() -> None:
    # One value end to end, so the plumbing is pinned to a number and not
    # only to the measure it calls: "quick", f12=2, f1=2, f2=7, n=15.
    result = collocations(fox(), "token", "logdice", window=2, min_freq=2)

    assert result["logdice"].item() == pytest.approx(14 + math.log2(2 * 2 / (2 + 7)))
