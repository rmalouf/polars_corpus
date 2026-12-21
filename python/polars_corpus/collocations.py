from __future__ import annotations

from typing import Optional

import polars as pl

from ._typing import IntoExpr, Method
from .assoc import FREQS, MEASURES, _measure_exprs
from .search import LazySearchResults, SearchResults, _window_span
from .utils import _check_count, as_expr, check_expr, check_measures

__all__ = [
    "collocations",
]

# The measures collocations() offers by name: every built-in measure, and the
# raw frequency in the windows.
NAMED = {
    "freq": pl.col("freqs").struct.field("f12").alias("freq"),
    **{name: measure() for name, measure in MEASURES.items()},
}


def collocations(
    results: SearchResults | LazySearchResults,
    expr: IntoExpr,
    method: Method | list[Method],
    window: int | tuple[int, int] = 5,
    chunk_column: Optional[str] = None,
    slot: Optional[str] = None,
    min_freq: int = 5,
    min_range: int = 0,
) -> pl.DataFrame:
    """
    Rank the words that occur near a search's matches by strength of attraction.

    Counts the words in a window around every match, the way `collocates`
    does, and scores each one against how often it occurs in the corpus at
    large. Words that the node word attracts occur in the windows
    more often than their own corpus frequency would predict, and come out at
    the top.

    With a `slot`, the words counted are the ones a variable of the query
    bound rather than the ones around the match. That is simple collexeme
    analysis: the words a construction attracts into one of its slots, ranked
    against their frequency in the corpus at large.

    Parameters
    ----------
    results : SearchResults or LazySearchResults
        Results of [`search`][polars_corpus.matcher.search] or
        [`search_cqp`][polars_corpus.matcher.search_cqp].
    expr : IntoExpr
        Column name or expression identifying the collocates (e.g. token or
        lemma). It must produce a single column, though that column may be a
        struct: `pl.struct("lemma", "pos")` collocates on the pair.
    method : str | Expr | callable | list
        [Association measure](assoc.md) to rank the collocates by, or a list
        of them to compute together. A name gives the measure with its default
        settings, in a column of the same name:

        - 'bic' : Bayes factor BIC, log-likelihood penalized by corpus size
        - 'chisq' : Pearson's chi-squared (χ²)
        - 'fisher' : Fisher's exact test, the collostruction strength of
          collexeme analysis
        - 'freq' : raw frequency in the windows, no association measure
        - 'logdice' : log-Dice, comparable across corpora of different sizes
        - 'loglik' : Log-likelihood ratio (G²)
        - 'logratio' : Hardie's log ratio, the windows against the rest of
          the corpus
        - 'mi3' : MI3, which pulls the ranking back towards frequent words
        - 'minsens' : Minimum sensitivity
        - 'oddsratio' : Odds ratio
        - 'pctdiff' : %DIFF, the log ratio as a percentage
        - 'pmi' : Pointwise Mutual Information, which favors rare words
        - 'tscore' : t-score, which favors frequent words
        - 'zscore' : z-score

        A measure with settings of its own is passed as the expression its
        function returns, such as `plc.logratio(discount=0)`.

        `method` can also be a function of your own. It is given the four
        counts `f12`, `f1`, `f2` and `n` described under `Returns` as Polars
        expressions, and returns one expression.
    window : int or (int, int), default 5
        Words to take on each side of a match. A pair takes that many to the
        left and to the right, so `(0, 5)` collects only what follows a match
        and `(5, 0)` only what precedes it. At least one side must reach a
        token. Ignored when `chunk_column` or `slot` is given.
    chunk_column : str, optional
        Column of BIO tags, as `concordance` takes. If set, context windows
        won't span chunk boundaries. Pass a sentence tag column to keep
        collocates within the sentence. Ignored when `slot` is given.
    slot : str, optional
        A `$name:` variable of the query, as `results.variables` lists them.
        The words it bound are counted in place of the windows.
    min_freq : int, default 5
        Minimum number of times a word must occur in the windows to be
        reported.
    min_range : int, default 0
        Minimum number of distinct files a word must occur in as a collocate
        to be reported.

    Returns
    -------
    pl.DataFrame
        One row per collocate, sorted by the first measure asked for,
        strongest first:

        - `collocate` : the word, as `expr` reads it
        - `freqs` : struct with the four counts the measures are computed
          from, laid out as `crosstab` lays them out:

          - `f12` : times the word fell in a window, or filled the slot
          - `f1` : the word's frequency in the whole corpus
          - `f2` : number of window positions filled, or of tokens in the
            slot
          - `n` : number of tokens in the corpus, counting only those
            `expr` reads a value from

        - `range` : number of distinct files the word collocated in, present
          when the results carry file ids
        - one column per measure, in the order asked for, named as the
          measure is: `loglik`, `logdice`, `freq` and so on

        Rows the first measure gives no value for come last.

    Raises
    ------
    ValueError
        If `method` is not one of the measures listed above, an expression,
        a function, or a list of them; if `window` reaches no token on either side; if
        `slot` names a variable the query did not bind; if
        `min_freq` or `min_range` is negative; if `results` is None or is
        not what `search` or `search_cqp` returned; if `expr` does not
        resolve to a single column of the corpus; if a measure of your own
        returns something that is not an expression, has no name to give
        its column, or names a column the result already holds; or if
        `min_range` is asked for over results with no file id column.

    See Also
    --------
    [search][polars_corpus.matcher.search] : Find the matches to collocate around.
    [search_cqp][polars_corpus.matcher.search_cqp] : The same, from a CQP query.
    [SearchResults.collocates][polars_corpus.search.SearchResults.collocates] :
        The window counts on their own, unranked.
    [keywords][polars_corpus.keywords.keywords] :
        The same measures over two corpora rather than a window.

    Notes
    -----
    A word in the windows of two nearby matches is counted once for each, so
    overlapping windows count their shared words twice. A word's `f12` can
    therefore come out higher than its corpus frequency `f1`. Such a word
    gets null from every measure but 'freq', and is sorted last.

    The matched words themselves don't count as collocates of the match they
    belong to, but a second occurrence of the node word nearby does.

    A slot is counted token by token, so `f2` is the number of constructions
    only when the slot holds one word. Neither windows nor overlap come into
    it: each token fills a slot at most once, so `f12` never exceeds `f1`.

    The corpus a collexeme is measured against is every token `expr` reads a
    value from. Where only some tokens could fill the slot at all, such as
    the verbs for a verb slot, an expression that is null on the rest counts
    `f1` and `n` over those alone.

    Examples
    --------
    >>> import polars_corpus as plc
    >>> results = plc.search(corpus, "law")
    >>> plc.collocations(results, "token", "logdice", window=3)
    >>> # Several measures side by side, to see where they disagree:
    >>> plc.collocations(results, "lemma", ["pmi", "tscore", "logdice"])
    >>> # Colligation: the parts of speech a word keeps company with
    >>> plc.collocations(results, "pos", "loglik")
    >>> # Lemma and tag together, so "spend_VERB" is its own collocate:
    >>> plc.collocations(results, pl.struct("lemma", "pos"), "loglik")
    >>> # Only what follows the match, and only within its sentence:
    >>> plc.collocations(results, "lemma", "loglik", window=(0, 5))
    >>> plc.collocations(results, "lemma", "loglik", chunk_column="sentence_tag")
    >>> # Drop collocations that come from just a handful of texts:
    >>> plc.collocations(results, "lemma", "loglik", min_freq=10, min_range=5)
    >>> # How much more common each word is near the match than elsewhere:
    >>> plc.collocations(results, "lemma", ["logratio", "loglik"], min_freq=10)
    >>> # A measure of your own, ranked beside one that ships:
    >>> def jaccard(f12, f1, f2, n):
    ...     return f12 / (f1 + f2 - f12)
    >>> plc.collocations(results, "lemma", ["loglik", jaccard])

    Collexeme analysis, of the verbs the ditransitive attracts:

    >>> results = plc.search(corpus, "$verb: _VV* _PNP _AT0 _NN1")
    >>> plc.collocations(results, "lemma", ["fisher", "oddsratio"], slot="verb")
    >>> # Measured against the verbs of the corpus, not all its words:
    >>> verb = pl.when(pl.col("pos").str.starts_with("VV")).then(pl.col("lemma"))
    >>> plc.collocations(results, verb, "fisher", slot="verb", min_freq=1)

    References
    ----------
    - Stefanowitsch, A. and S. Th. Gries. 2003. Collostructions: Investigating
      the interaction of words and constructions. *International Journal of
      Corpus Linguistics* 8(2): 209-243.
    """
    methods = check_measures(method, tuple(NAMED))
    span = _window_span(window, chunk_column) if slot is None else None
    _check_count(min_freq, "min_freq", " Use min_freq=0 to keep them all.")
    _check_count(min_range, "min_range")

    if not isinstance(results, (SearchResults, LazySearchResults)):
        raise ValueError(
            "results must be the SearchResults returned by search() or search_cqp(), "
            f"got {type(results).__name__}"
        )

    term = as_expr(expr)
    lf = results._frame().lazy()
    term_name = check_expr(lf, term)

    file_id_column = results._file_id_column
    if min_range and file_id_column is None:
        raise ValueError(
            "min_range counts the files a collocation occurs in, but these "
            "results have no file ids to count."
        )

    columns = [
        pl.col("collocate"),
        pl.struct(pl.col(FREQS).cast(pl.UInt64)).alias("freqs"),
    ]
    if file_id_column is not None:
        columns.append(pl.col("range"))
    exprs = _measure_exprs(
        methods, NAMED, [column.meta.output_name() for column in columns]
    )

    result = results._collocate_counts(
        term, term_name, span, chunk_column, file_id_column, slot
    )
    if min_freq:
        result = result.filter(pl.col("f12") >= min_freq)
    if min_range:
        result = result.filter(pl.col("range") >= min_range)

    result = (
        result.select(columns)
        .with_columns(exprs)
        .sort(exprs[0].meta.output_name(), descending=True, nulls_last=True)
    )
    return result.collect(engine="streaming")
