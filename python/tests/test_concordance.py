"""Tests for concordancing: context windows, collocates, and result slicing."""

import polars as pl
import polars_corpus as plc
import pytest
from polars_corpus import Match, Span

from .helpers import corpus, search_results

# "the cat sat on the mat . the dog sat on the log ."
TOKENS = "the cat sat on the mat . the dog sat on the log ."


@pytest.fixture
def results():
    """The two "sat" matches, at positions 2 and 9."""
    df = corpus(token=TOKENS)
    return search_results(df, "sat", [Match(Span(2, 3), {}), Match(Span(9, 10), {})])


def test_lazy_corpus_rejected():
    """Every method here reads the corpus, so it is checked at construction."""
    df = corpus(token=TOKENS)
    with pytest.raises(ValueError, match="must be an eager polars DataFrame"):
        search_results(df.lazy(), "sat", [Match(Span(2, 3), {})])


class TestWindow:
    """The context a window asks for, and what the corpus can give it"""

    def test_context_columns(self, results):
        conc = results.concordance("token", window=2, as_str=False)

        assert conc.columns == [
            "token_left_context",
            "token",
            "token_right_context",
        ]
        assert conc["token_left_context"].to_list() == [
            ["the", "cat"],
            ["the", "dog"],
        ]
        assert conc["token"].to_list() == [["sat"], ["sat"]]
        assert conc["token_right_context"].to_list() == [["on", "the"], ["on", "the"]]

    @pytest.mark.parametrize("kwargs", [{}, {"window": 0}], ids=["default", "zero"])
    def test_no_context_by_default(self, results, kwargs):
        conc = results.concordance("token", **kwargs, as_str=False)

        assert conc.columns == ["token"]
        assert conc["token"].to_list() == [["sat"], ["sat"]]

    def test_window_truncated_at_the_corpus_edges(self):
        df = corpus(token="the cat sat")
        results = search_results(df, "", [Match(Span(0, 1), {}), Match(Span(2, 3), {})])
        conc = results.concordance("token", window=5, as_str=False)

        # Neither context is padded out to the five tokens asked for.
        assert conc["token_left_context"].to_list() == [[], ["the", "cat"]]
        assert conc["token_right_context"].to_list() == [["cat", "sat"], []]

    def test_context_runs_across_files_without_file_ids(self):
        """Results that know no file_id_column have no boundaries to stop at."""
        df = pl.DataFrame(
            {"token": ["a", "b", "c", "d"], "file_id": ["1", "1", "2", "2"]}
        )
        results = search_results(df, "", [Match(Span(2, 3), {})])
        conc = results.concordance("token", window=2, as_str=False)

        assert conc["token_left_context"].to_list() == [["a", "b"]]

    def test_context_stops_at_file_boundaries(self):
        """With a file_id_column, context is clipped to the match's file."""
        df = pl.DataFrame(
            {"token": ["a", "b", "c", "d", "e"], "file_id": ["1", "1", "2", "2", "1"]}
        )
        results = search_results(
            df, "", [Match(Span(2, 3), {})], file_id_column="file_id"
        )
        conc = results.concordance("token", window=2, as_str=False)

        # Neither into the file before nor into the (resumed id) file after.
        assert conc["token_left_context"].to_list() == [[]]
        assert conc["token_right_context"].to_list() == [["d"]]

    def test_chunk_context_stops_at_file_boundaries(self):
        """A chunk running on across a file boundary is clipped there too."""
        df = pl.DataFrame(
            {
                "token": ["a", "b", "c", "d"],
                "file_id": ["1", "1", "2", "2"],
                "chunks": ["B", "I", "I", "I"],
            }
        )
        results = search_results(
            df, "", [Match(Span(2, 3), {})], file_id_column="file_id"
        )
        conc = results.concordance("token", chunk_column="chunks", as_str=False)

        assert conc["token_left_context"].to_list() == [[]]
        assert conc["token_right_context"].to_list() == [["d"]]

    @pytest.mark.parametrize("window", [-1, 1.5, None, "2"])
    def test_bad_window(self, results, window):
        with pytest.raises(ValueError, match="window must be a non-negative integer"):
            results.concordance("token", window=window)

    def test_several_columns(self):
        df = corpus(token="the cat sat", pos="DT NN VB")
        results = search_results(df, "", [Match(Span(1, 2), {})])
        conc = results.concordance(["token", "pos"], window=1, as_str=False)

        assert conc.columns == [
            "token_left_context",
            "token",
            "token_right_context",
            "pos_left_context",
            "pos",
            "pos_right_context",
        ]
        assert conc["pos"].to_list() == [["NN"]]


class TestChunkColumn:
    """Context taken out to the chunk boundaries rather than a fixed window"""

    @pytest.fixture
    def chunked(self):
        # Two sentences: "the cat sat ." and "the dog sat ."
        df = corpus(token="the cat sat . the dog sat .", chunks="B I I I B I I I")
        return df

    def test_context_reaches_the_chunk_edges(self, chunked):
        results = search_results(chunked, "", [Match(Span(2, 3), {})])
        conc = results.concordance("token", chunk_column="chunks", as_str=False)

        assert conc["token_left_context"].to_list() == [["the", "cat"]]
        assert conc["token_right_context"].to_list() == [["."]]

    def test_context_stops_at_the_next_chunk(self, chunked):
        results = search_results(chunked, "", [Match(Span(6, 7), {})])
        conc = results.concordance("token", chunk_column="chunks", as_str=False)

        # The second sentence only, not back over the first.
        assert conc["token_left_context"].to_list() == [["the", "dog"]]

    def test_match_at_the_start_of_the_corpus(self, chunked):
        """A corpus-initial match has nothing to its left."""
        results = search_results(chunked, "", [Match(Span(0, 1), {})])
        conc = results.concordance("token", chunk_column="chunks", as_str=False)

        assert conc["token_left_context"].to_list() == [[]]
        assert conc["token_right_context"].to_list() == [["cat", "sat", "."]]

    def test_match_at_the_end_of_the_corpus(self, chunked):
        results = search_results(chunked, "", [Match(Span(7, 8), {})])
        conc = results.concordance("token", chunk_column="chunks", as_str=False)

        assert conc["token_right_context"].to_list() == [[]]

    def test_null_tag_ends_the_context(self):
        """A null is a chunk boundary, like any other tag that isn't "I"."""
        df = pl.DataFrame(
            {
                "token": ["a", "b", "c", "d", "e"],
                "chunks": ["B", None, "I", "I", "I"],
            }
        )
        results = search_results(df, "", [Match(Span(3, 4), {})])
        conc = results.concordance("token", chunk_column="chunks", as_str=False)

        assert conc["token_left_context"].to_list() == [["b", "c"]]

    @pytest.mark.parametrize(
        "dtype", [pl.String, pl.Categorical, pl.Enum(["B", "I"])], ids=str
    )
    def test_tag_dtypes(self, chunked, dtype):
        """A dictionary-encoded tag column holds the same tags."""
        df = chunked.with_columns(pl.col("chunks").cast(dtype))
        results = search_results(df, "", [Match(Span(2, 3), {})])
        conc = results.concordance("token", chunk_column="chunks", as_str=False)

        assert conc["token_left_context"].to_list() == [["the", "cat"]]

    def test_non_tag_column_rejected(self, chunked):
        df = chunked.with_columns(pl.Series("chunks", range(8)))
        results = search_results(df, "", [Match(Span(2, 3), {})])

        with pytest.raises(ValueError, match="chunk_column must hold the chunk tags"):
            results.concordance("token", chunk_column="chunks")

    def test_window_is_ignored(self, chunked):
        results = search_results(chunked, "", [Match(Span(2, 3), {})])
        conc = results.concordance(
            "token", chunk_column="chunks", window=1, as_str=False
        )

        assert conc["token_left_context"].to_list() == [["the", "cat"]]


class TestBindings:
    """The `$name:` bindings a query captured, as columns of their own"""

    @pytest.fixture
    def bound(self):
        """ "the big cat" and "the old dog", with the adjective and noun bound."""
        df = corpus(
            token="the big cat sat . the old dog sat .",
            pos="DT JJ NN VB . DT JJ NN VB .",
        )
        return plc.search_cqp(
            df, '[pos="DT"] $adj: [pos="JJ"] $noun: [pos="NN"]', file_id_column=None
        )

    def test_a_column_per_variable(self, bound):
        conc = bound.concordance("token", window=1, as_str=False)

        # The bound columns follow the match and its context, so the matched
        # column is still the first list column the widget finds.
        assert conc.columns == [
            "token_left_context",
            "token",
            "token_right_context",
            "token_adj",
            "token_noun",
        ]
        assert conc["token_adj"].to_list() == [["big"], ["old"]]
        assert conc["token_noun"].to_list() == [["cat"], ["dog"]]

    def test_variables_in_the_order_the_query_binds_them(self, bound):
        assert bound.variables == ["adj", "noun"]

    def test_every_expr_column_is_bound(self, bound):
        conc = bound.concordance(["token", "pos"], as_str=False)

        assert conc.columns == [
            "token",
            "token_adj",
            "token_noun",
            "pos",
            "pos_adj",
            "pos_noun",
        ]
        assert conc["pos_adj"].to_list() == [["JJ"], ["JJ"]]

    def test_bindings_reach_the_chunk_concordance(self, bound):
        df = bound._df.with_columns(chunks=pl.lit("I"))
        chunked = search_results(df, "", bound.matches, bound.variables)
        conc = chunked.concordance("token", chunk_column="chunks", as_str=False)

        assert conc["token_adj"].to_list() == [["big"], ["old"]]

    @pytest.mark.parametrize(
        "bindings,expected",
        [
            (True, ["token", "token_adj", "token_noun"]),
            (False, ["token"]),
            ("noun", ["token", "token_noun"]),
            (["noun", "adj"], ["token", "token_noun", "token_adj"]),
            (["noun", "noun"], ["token", "token_noun"]),
        ],
        ids=["all", "none", "one", "named-order", "repeat-dropped"],
    )
    def test_choosing_variables(self, bound, bindings, expected):
        assert bound.concordance("token", bindings=bindings).columns == expected

    def test_a_query_that_binds_nothing_adds_nothing(self, results):
        assert results.variables == []
        assert results.concordance("token", window=1).columns == [
            "token_left_context",
            "token",
            "token_right_context",
        ]

    def test_unbound_variable_is_null(self):
        """A branch of the query that never bound the name leaves a null."""
        df = corpus(token="the dog and the big cat", pos="DT NN CC DT JJ NN")
        results = plc.search_cqp(df, '[pos="DT"] ($mods: [pos="JJ"]+)? [pos="NN"]')
        conc = results.concordance("token", as_str=False)

        assert conc["token_mods"].to_list() == [None, ["big"]]

    def test_binding_that_matched_no_token_is_empty(self):
        """A zero-width binding is an empty list, as against an unbound null."""
        df = corpus(token="a b c")
        results = search_results(
            df, "", [Match(Span(0, 2), {"x": Span(0, 0)}), Match(Span(2, 3), {})]
        )

        assert results.concordance("token", as_str=False)["token_x"].to_list() == [
            [],
            None,
        ]

    @pytest.mark.parametrize(
        "method,args", [("head", (1,)), ("sample", (1,)), ("shuffle", ())]
    )
    def test_slicing_keeps_the_variables(self, bound, method, args):
        assert getattr(bound, method)(*args).variables == ["adj", "noun"]

    def test_unknown_variable(self, bound):
        with pytest.raises(ValueError, match="no variable 'nuon'.*Did you mean 'noun'"):
            bound.concordance("token", bindings="nuon")

    def test_no_variables_to_name(self, results):
        with pytest.raises(ValueError, match="bound no variables"):
            results.concordance("token", bindings="adj")

    def test_bad_bindings_type(self, bound):
        with pytest.raises(ValueError, match="bindings must be True, False"):
            bound.concordance("token", bindings=3)


class TestArgumentChecks:
    """A misspelled column is reported here, not out of a query plan"""

    def test_missing_expr_column(self, results):
        with pytest.raises(ValueError, match="the corpus has no column 'toekn'"):
            results.concordance("toekn", window=2)

    def test_missing_chunk_column(self, results):
        with pytest.raises(ValueError, match="no column 'chunkz'.*Use chunk_column="):
            results.concordance("token", chunk_column="chunkz")

    def test_missing_metadata_column(self, results):
        with pytest.raises(ValueError, match="no column 'flie_id'"):
            results.concordance("token", window=2, metadata="flie_id")


class TestDistribution:
    """Matches counted against the size of the part of the corpus they fall in"""

    @pytest.fixture
    def by_genre(self):
        """The two "sat" matches, in four files of three genres.

        Fiction is split over two files and holds one match, so its range is
        half its files. Academic holds no match at all, so it is the group
        that only a count over the corpus rather than over the matches finds.
        """
        df = corpus(token=f"{TOKENS} a quiet day").with_columns(
            file_id=pl.Series(["a"] * 4 + ["a2"] * 3 + ["b"] * 7 + ["c"] * 3),
            text_type=pl.Series(["fiction"] * 7 + ["news"] * 7 + ["academic"] * 3),
        )
        return search_results(
            df,
            "sat",
            [Match(Span(2, 3), {}), Match(Span(9, 10), {})],
            file_id_column="file_id",
        )

    @pytest.mark.parametrize(
        "by",
        [
            pytest.param("text_type", id="name"),
            pytest.param(["text_type"], id="list"),
            pytest.param(pl.col("text_type"), id="expr"),
        ],
    )
    def test_counts_per_group(self, by_genre, by):
        freqs = by_genre.distribution(by=by)

        assert freqs.columns == [
            "text_type",
            "freq",
            "tokens",
            "rate",
            "range",
            "range%",
        ]
        # "academic" is the file no match fell in.
        assert freqs["text_type"].to_list() == ["academic", "fiction", "news"]
        assert freqs["freq"].to_list() == [0, 1, 1]
        assert freqs["tokens"].to_list() == [3, 7, 7]
        assert freqs["range"].to_list() == [0, 1, 1]
        # Fiction's one match is in one of its two files.
        assert freqs["range%"].to_list() == pytest.approx([0.0, 50.0, 100.0])
        assert freqs["rate"].to_list() == pytest.approx([0.0, 1e6 / 7, 1e6 / 7])

    def test_whole_corpus_without_by(self, by_genre):
        freqs = by_genre.distribution()

        assert freqs.columns == ["freq", "tokens", "rate", "range", "range%"]
        assert freqs["freq"].to_list() == [2]
        assert freqs["tokens"].to_list() == [17]
        # Two of the corpus's four files hold a match.
        assert freqs["range"].to_list() == [2]
        assert freqs["range%"].to_list() == pytest.approx([50.0])
        assert freqs["rate"][0] == pytest.approx(2e6 / 17)

    @pytest.mark.parametrize("basis", [1, 100, 10_000, 1_000_000])
    def test_rate_scales_with_basis(self, by_genre, basis):
        freqs = by_genre.distribution(basis=basis)

        assert freqs["rate"][0] == pytest.approx(basis * 2 / 17)

    def test_several_keys(self, by_genre):
        freqs = by_genre.distribution(by=["text_type", "file_id"])

        assert freqs.columns[:2] == ["text_type", "file_id"]
        assert list(zip(freqs["text_type"], freqs["file_id"])) == [
            ("academic", "c"),
            ("fiction", "a"),
            ("fiction", "a2"),
            ("news", "b"),
        ]
        assert freqs["freq"].to_list() == [0, 1, 0, 1]
        assert freqs["tokens"].to_list() == [3, 4, 3, 7]

    def test_expression_key(self, by_genre):
        """A group the corpus computes rather than holds."""
        freqs = by_genre.distribution(
            by=(pl.col("text_type") == "fiction").alias("fiction")
        )

        assert freqs["fiction"].to_list() == [False, True]
        assert freqs["freq"].to_list() == [1, 1]
        assert freqs["tokens"].to_list() == [10, 7]

    def test_range_counts_files_not_matches(self):
        """Both matches in one file, so the range is 1 where the count is 2."""
        df = corpus(token=TOKENS).with_columns(file_id=pl.lit("a"))
        results = search_results(
            df,
            "sat",
            [Match(Span(2, 3), {}), Match(Span(9, 10), {})],
            file_id_column="file_id",
        )
        freqs = results.distribution(by="file_id")

        assert freqs["freq"].to_list() == [2]
        assert freqs["range"].to_list() == [1]
        assert freqs["range%"].to_list() == pytest.approx([100.0])

    def test_no_range_without_file_ids(self, results):
        assert results.distribution(by="token").columns == [
            "token",
            "freq",
            "tokens",
            "rate",
        ]

    def test_null_group_sorted_last(self):
        """Tokens a key says nothing about get a row, at the end."""
        df = corpus(token=TOKENS).with_columns(sex=pl.Series(["f"] * 7 + [None] * 7))
        results = search_results(
            df, "sat", [Match(Span(2, 3), {}), Match(Span(9, 10), {})]
        )
        freqs = results.distribution(by="sex")

        assert freqs["sex"].to_list() == ["f", None]
        assert freqs["freq"].to_list() == [1, 1]

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"basis": 0}, "basis must be a positive number"),
            ({"basis": -10}, "basis must be a positive number"),
            ({"by": "genre"}, "has no column 'genre'"),
            ({"by": 3}, "by must be a column name or a polars expression"),
        ],
    )
    def test_bad_arguments(self, by_genre, kwargs, message):
        with pytest.raises(ValueError, match=message):
            by_genre.distribution(**kwargs)


class TestCollocates:
    """Collocate frequencies, laid out the way the association measures read them"""

    def test_frequencies(self, results):
        colloc = results.collocates("token", window=2, min_freq=1).unnest("freqs")
        by_token = {
            row["collocate"]: row
            for row in colloc.sort("collocate").iter_rows(named=True)
        }

        # "the" is in the window of both matches, twice for each.
        assert by_token["the"]["f12"] == 4
        # f1 is the window positions the matches ask for: 2 matches * 2 * 2.
        assert by_token["the"]["f1"] == 8
        # f2 is the corpus frequency of the collocate, n the corpus size.
        assert by_token["the"]["f2"] == 4
        assert by_token["the"]["n"] == 14

    def test_min_freq(self, results):
        kept = results.collocates("token", window=2, min_freq=4)

        assert kept["collocate"].to_list() == ["the"]

    def test_min_freq_zero_keeps_everything(self, results):
        all_of_them = results.collocates("token", window=2, min_freq=0)

        assert set(all_of_them["collocate"]) == {"the", "cat", "dog", "on"}

    @pytest.mark.parametrize("min_freq", [-1, None, 1.5])
    def test_bad_min_freq(self, results, min_freq):
        with pytest.raises(ValueError, match="min_freq must be a non-negative integer"):
            results.collocates("token", min_freq=min_freq)

    @pytest.mark.parametrize("window", [0, (0, 0)])
    def test_window_reaches_nothing(self, results, window):
        with pytest.raises(ValueError, match="window must reach at least one token"):
            results.collocates("token", window=window)

    @pytest.mark.parametrize(
        "window,expected",
        [
            ((2, 0), {"the", "cat", "dog"}),  # what precedes "sat"
            ((0, 2), {"on", "the"}),  # and what follows it
            (1, {"cat", "dog", "on"}),
        ],
    )
    def test_uneven_window(self, results, window, expected):
        colloc = results.collocates("token", window=window, min_freq=0)

        assert set(colloc["collocate"]) == expected

    def test_chunk_column_spans_the_chunk(self):
        df = corpus(token="a b sat c . d sat e", chunks="B I I I I B I I")
        results = search_results(
            df, "sat", [Match(Span(2, 3), {}), Match(Span(6, 7), {})]
        )
        colloc = results.collocates("token", chunk_column="chunks", min_freq=0).unnest(
            "freqs"
        )

        # Everything in each chunk but the matched token: 4 + 2.
        assert set(colloc["collocate"]) == {"a", "b", "c", ".", "d", "e"}
        assert set(colloc["f1"]) == {6}

    def test_several_columns_rejected(self, results):
        with pytest.raises(ValueError, match="must name a single column"):
            results.collocates(["token", "pos"])

    def test_expression(self, results):
        colloc = results.collocates(
            pl.col("token").str.to_uppercase(), window=2, min_freq=1
        )

        assert "THE" in colloc["collocate"].to_list()

    def test_null_is_not_a_collocate(self):
        """Neither a null token nor the null an empty context explodes to."""
        df = pl.DataFrame({"token": ["cat", "the", None]})
        results = search_results(df, "", [Match(Span(0, 1), {})])
        colloc = results.collocates("token", window=2, min_freq=0)

        assert colloc["collocate"].to_list() == ["the"]


class TestKwic:
    """One position of a concordance line, read back as a string"""

    @pytest.fixture
    def conc(self, results):
        return results.concordance("token", window=2, as_str=False)

    @pytest.mark.parametrize(
        "text,number,expected",
        [
            ("L1", -1, ["cat", "dog"]),
            ("L2", -2, ["the", "the"]),
            ("R1", 1, ["on", "on"]),
            ("R2", 2, ["the", "the"]),
            ("node", 0, ["sat", "sat"]),
        ],
    )
    def test_position(self, conc, text, number, expected):
        """The CQP integer says the same thing as the name."""
        assert conc.select(plc.kwic(text)).to_series().to_list() == expected
        assert conc.select(plc.kwic(number)).to_series().to_list() == expected

    @pytest.mark.parametrize(
        "position,expected",
        [("l1", ["cat", "dog"]), ("r1", ["on", "on"]), ("NoDe", ["sat", "sat"])],
    )
    def test_case_is_ignored(self, conc, position, expected):
        assert conc.select(plc.kwic(position)).to_series().to_list() == expected

    def test_beyond_the_window_is_null(self, results):
        """The window took one word; the second is not there to read."""
        conc = results.concordance("token", window=1, as_str=False)

        assert conc.select(plc.kwic("L2")).to_series().to_list() == [None, None]

    def test_beyond_the_corpus_edge_is_null(self):
        df = corpus(token="the cat sat")
        edge = search_results(df, "", [Match(Span(0, 1), {})])
        conc = edge.concordance("token", window=2, as_str=False)

        assert conc.select(plc.kwic("L1"), plc.kwic("R1")).row(0) == (None, "cat")

    def test_node_joins_a_multi_token_match(self):
        df = corpus(token=TOKENS)
        two = search_results(df, "", [Match(Span(2, 4), {})])
        conc = two.concordance("token", window=1, as_str=False)

        assert conc.select(plc.kwic("node")).item() == "sat on"

    def test_column_names_the_trio_to_read(self):
        df = corpus(token="the cat sat", pos="DT NN VB")
        tagged = search_results(df, "", [Match(Span(2, 3), {})])
        conc = tagged.concordance(["token", "pos"], window=1, as_str=False)

        assert conc.select(plc.kwic("L1", column="pos")).item() == "NN"
        assert conc.select(plc.kwic("node", column="pos")).item() == "VB"

    @pytest.mark.parametrize(
        "position", ["L0", "R0", "X1", "", "L", "1", 1.5, None, ["L1"]]
    )
    def test_bad_position(self, position):
        with pytest.raises(ValueError, match="position must be 'L1', 'L2'"):
            plc.kwic(position)

    def test_zero_is_not_a_position(self):
        with pytest.raises(ValueError, match="Positions count from 1"):
            plc.kwic("L0")

    def test_sorting_by_position(self, conc):
        """What the whole thing is for: the classic KWIC sort."""
        assert conc.sort(plc.kwic("L1"))["token_left_context"].to_list() == [
            ["the", "cat"],
            ["the", "dog"],
        ]


class TestAsStr:
    """The list columns joined into one string apiece"""

    def test_strings_by_default(self, results):
        conc = results.concordance("token", window=2)

        assert conc.dtypes == [pl.String] * 3
        assert conc.equals(results.concordance("token", window=2, as_str=True))

    def test_match_and_context_are_joined(self, results):
        conc = results.concordance("token", window=2, as_str=True)

        assert conc.dtypes == [pl.String] * 3
        assert conc["token_left_context"].to_list() == ["the cat", "the dog"]
        assert conc["token"].to_list() == ["sat", "sat"]
        assert conc["token_right_context"].to_list() == ["on the", "on the"]

    def test_empty_context_joins_to_an_empty_string(self):
        df = corpus(token="the cat sat")
        edge = search_results(df, "", [Match(Span(0, 1), {})])
        conc = edge.concordance("token", window=2, as_str=True)

        assert conc["token_left_context"].item() == ""

    def test_bindings_are_joined(self):
        df = corpus(token="the big cat sat .", pos="DT JJ NN VB .")
        bound = plc.search_cqp(
            df, '[pos="DT"] $adj: [pos="JJ"] $noun: [pos="NN"]', file_id_column=None
        )
        conc = bound.concordance("token", as_str=True)

        assert conc["token"].to_list() == ["the big cat"]
        assert conc["token_adj"].to_list() == ["big"]

    def test_every_column_is_joined(self):
        df = corpus(token="the cat sat", pos="DT NN VB")
        tagged = search_results(df, "", [Match(Span(1, 2), {})])
        conc = tagged.concordance(["token", "pos"], window=1, as_str=True)

        assert set(conc.dtypes) == {pl.String}
        assert conc["pos_left_context"].item() == "DT"
        assert conc["pos_right_context"].item() == "VB"

    def test_metadata_is_untouched(self):
        df = pl.DataFrame({"token": ["a", "b", "c"], "file_id": ["d1", "d1", "d1"]})
        meta = search_results(df, "", [Match(Span(1, 2), {})])
        conc = meta.concordance("token", window=1, metadata="file_id", as_str=True)

        assert conc["file_id"].to_list() == ["d1"]

    def test_a_list_of_structs_is_left_alone(self):
        """A struct of token and tag has no sensible join, so it stays a list."""
        df = corpus(token="the cat sat", pos="DT NN VB")
        tagged = search_results(df, "", [Match(Span(1, 2), {})])
        conc = tagged.concordance(
            pl.struct("token", "pos").alias("tp"), window=1, as_str=True
        )

        assert conc["tp"].dtype == pl.List(
            pl.Struct({"token": pl.String, "pos": pl.String})
        )
        assert conc["tp"].to_list() == [[{"token": "cat", "pos": "NN"}]]

    def test_no_matches_keeps_the_string_columns(self, results):
        conc = results.head(0).concordance("token", window=2, as_str=True)

        assert conc.height == 0
        assert conc.dtypes == [pl.String] * 3


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("concordance", {"window": 2}),
        ("concordance", {"window": 2, "as_str": False}),
        ("collocates", {"window": 2, "min_freq": 1}),
    ],
    ids=["concordance", "concordance-lists", "collocates"],
)
def test_the_free_function_is_the_method(results, name, kwargs):
    """Each free function forwards to the method of the same name."""
    free = getattr(plc, name)(results, "token", **kwargs)
    method = getattr(results, name)(**{"expr": "token"} | kwargs)
    # collocates groups, and a group_by leaves its rows in no fixed order.
    if "collocate" in free.columns:
        free, method = free.sort("collocate"), method.sort("collocate")

    assert free.equals(method)


class TestSlicing:
    """head, tail, sample and shuffle agree on what they take and reject"""

    @pytest.fixture
    def ten(self):
        df = corpus(token=" ".join(f"t{i}" for i in range(10)))
        return search_results(df, "", [Match(Span(i, i + 1), {}) for i in range(10)])

    @pytest.mark.parametrize(
        "method,n,expected",
        [
            ("head", 3, [0, 1, 2]),
            ("head", 0, []),
            ("head", 99, list(range(10))),
            ("tail", 3, [7, 8, 9]),
            ("tail", 0, []),
            ("tail", 99, list(range(10))),
        ],
    )
    def test_slicing(self, ten, method, n, expected):
        sliced = getattr(ten, method)(n)

        assert [m.span.start for m in sliced.matches] == expected

    def test_len_counts_the_matches(self, ten):
        assert len(ten) == 10
        assert len(ten.head(3)) == 3

    @pytest.mark.parametrize("method", ["head", "tail", "sample"])
    def test_negative_n(self, ten, method):
        with pytest.raises(ValueError, match="must be a non-negative integer"):
            getattr(ten, method)(-1)

    def test_sample_more_than_there_are(self, ten):
        with pytest.raises(ValueError, match="cannot sample 11 of 10 matches"):
            ten.sample(11)

    @pytest.mark.parametrize("method", ["sample", "shuffle"])
    def test_seed_leaves_the_global_state_alone(self, ten, method):
        import random

        random.seed(0)
        before = random.random()
        random.seed(0)
        getattr(ten, method)(*([5] if method == "sample" else []), seed=42)

        assert random.random() == before

    def test_sample_is_reproducible(self, ten):
        assert [m.span.start for m in ten.sample(5, seed=42).matches] == [
            m.span.start for m in ten.sample(5, seed=42).matches
        ]

    def test_shuffle_keeps_every_match(self, ten):
        shuffled = ten.shuffle(seed=42)

        assert sorted(m.span.start for m in shuffled.matches) == list(range(10))
