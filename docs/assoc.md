# Association metrics

Every measure reads the four counts of a 2×2 table from a `freqs` struct, the
one that `crosstab`, `collocates`, `collocations` and `keywords` return, and
names its column after itself. Scoring a table is one call to `with_columns`:

```python
table = plc.crosstab(corpus, "lemma", "genre")
table.with_columns(plc.loglik(), plc.logratio()).sort("loglik", descending=True)
```

Counts held in four columns of their own go in as
`pl.struct(f12=..., f1=..., f2=..., n=...)`.

::: polars_corpus.assoc.bic
::: polars_corpus.assoc.chisq
::: polars_corpus.assoc.crosstab
::: polars_corpus.assoc.fisher
::: polars_corpus.assoc.logdice
::: polars_corpus.assoc.loglik
::: polars_corpus.assoc.logratio
::: polars_corpus.assoc.mi3
::: polars_corpus.assoc.minsens
::: polars_corpus.assoc.oddsratio
::: polars_corpus.assoc.pctdiff
::: polars_corpus.assoc.pmi
::: polars_corpus.assoc.smp
::: polars_corpus.assoc.tscore
::: polars_corpus.assoc.welchs_t
::: polars_corpus.assoc.welchs_t_from_stats
::: polars_corpus.assoc.zscore
