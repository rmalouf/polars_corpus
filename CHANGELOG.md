# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `collocations` and `collocates` take a `slot`, the name of a `$name:`
  variable of the query, and count the words it bound in place of a window:
  simple collexeme analysis. Distinctive and co-varying collexeme analysis are
  `keywords` and `crosstab` over concordances; the collocation page shows how.
- `fisher`, Fisher's exact test as signed collostruction strength
  (-log10 of the one-tailed p), finite even where p underflows. `keywords` and
  `collocations` offer it by name.
- `read_text_corpus`, `scan_text_corpus`, `read_wlp_corpus` and
  `scan_wlp_corpus` accept a single path as well as an iterable of paths.

### Changed

- The association measures read the `freqs` struct that `crosstab`,
  `collocates`, `collocations` and `keywords` return, from a column named
  `freqs` by default, and name their column after themselves:
  `table.with_columns(plc.loglik(), plc.logratio())`. Settings are keyword
  arguments: `plc.chisq(yates=True)`, `plc.logratio(discount=0)`,
  `plc.smp(k=100)`. Counts held in four columns of their own go in as
  `pl.struct(f12=..., f1=..., f2=..., n=...)`.
- Each measure has one name, shared by its function, its `method` string and
  its column: `method="ll"` is now `"loglik"`, and the columns `LogLik`,
  `LogDice`, `PMI`, `%DIFF` and so on are now `loglik`, `logdice`, `pmi`,
  `pctdiff`.
- `keywords` and `collocations` take a measure expression as a `method`, such
  as `plc.smp(k=100)`, and `keywords` takes a list of methods.
- `collocates` and `collocations` swap `f1` and `f2`: `f1` is the collocate's
  corpus frequency and `f2` the number of window positions, the layout of
  `keywords` and of `crosstab(word, part)`. `collocations` now offers `bic`,
  `logratio`, `pctdiff` and `oddsratio`, with the windows as the target corpus.
- A table with a negative cell gives null from every measure, and `keywords`
  and `collocations` sort null scores last.
- Python 3.15 requires Polars 2.0 or later, as Polars 1.x does not work there.

### Removed

- The `.corpus` measure methods on expressions: `pl.col("freqs").corpus.loglik()`
  is now `plc.loglik()`.
- `keywords(k=...)`: pass `method=plc.smp(k=...)` instead.
- Support for free-threaded Python. Importing the package there turns the GIL
  back on.

### Fixed

- `smp` compares frequencies per million words, as Kilgarriff defines it, not
  raw counts, which were only right for two corpora of the same size.
- A collocate counted in more windows than it occurs in the corpus, as
  overlapping windows around a frequent node word allow, no longer gets a NaN
  `loglik` that sorts to the top of the ranking.

## [0.2.1] - 2026-11-28

### Added

- `from_spacy` converts spaCy `Doc`s into a dataframe
- Python 3.15 and free-threaded Python are supported.

### Changed

- For `concordance`, `as_str=True` is the default
- `keywords` no longer requires a corpus with file ids unless they are
  necessary for the metric (e.g., `ttest`)  or `min_target_range` is set.
- Alternatives spanning a whole simple query need no parentheses:
  `red fox|blue whale` is the same as `(red fox|blue whale)`.
- Polars >=2.0 is now supported

## [0.2.0] - 2026-09-29

Initial public release.

[Unreleased]: https://github.com/rmalouf/polars_corpus/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/rmalouf/polars_corpus/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/rmalouf/polars_corpus/releases/tag/v0.2.0
