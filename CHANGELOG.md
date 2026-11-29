# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
