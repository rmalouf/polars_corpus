# Collocation

::: polars_corpus.collocations.collocations
---
::: polars_corpus.search.collocates

## Collostructional analysis

Collostructional analysis measures how strongly a construction attracts the
words that fill one of its slots. Bind the slot with a `$name:` variable in
the query. Each form of the analysis reduces to a 2×2 table, built by a call
that returns a `freqs` struct and scored with any
[association measure](assoc.md). `fisher` is the measure the literature uses.

**Simple collexeme analysis** ranks the words in a slot against their
frequency in the corpus. Pass the variable to `collocations` as its `slot`:

```python
results = plc.search(corpus, "$verb: _VV* _PNP _AT0 _NN1")
plc.collocations(results, "lemma", ["fisher", "oddsratio"], slot="verb", min_freq=1)
```

**Distinctive collexeme analysis** compares the words in a slot across two
constructions. A concordance has one row per match, with each variable's
words in a column of their own (`lemma_verb` here). Pass the two
concordances to `keywords` as target and reference:

```python
ditransitive = plc.search(corpus, "$verb: _VV* _PNP _AT0 _NN1").concordance("lemma")
dative = plc.search(corpus, "$verb: _VV* _AT0 _NN1 to").concordance("lemma")
plc.keywords(ditransitive, dative, "lemma_verb", "fisher")
```

The verbs at the top prefer the ditransitive. Swap the two concordances to
get the verbs that prefer the prepositional dative.

For more than two constructions, label each concordance and `crosstab` the
words against the labels. Each verb is scored against each construction it
occurs in, compared with all the others together. The positive scores put
each verb under the construction it prefers:

```python
concs = {"ditransitive": ditransitive, "dative": dative}
labelled = pl.concat(
    conc.select("lemma_verb", cx=pl.lit(name)) for name, conc in concs.items()
)
plc.crosstab(labelled, "lemma_verb", "cx").with_columns(plc.fisher()).filter(
    pl.col("fisher") > 0
)
```

**Co-varying collexeme analysis** measures how strongly the words in two
slots of the same construction attract each other. `crosstab` the two
variables' columns of the concordance:

```python
results = plc.search(corpus, "$verb: _VV* _PNP into $ving: _VVG")
plc.crosstab(results.concordance("lemma"), "lemma_verb", "lemma_ving").with_columns(
    plc.fisher()
)
```
