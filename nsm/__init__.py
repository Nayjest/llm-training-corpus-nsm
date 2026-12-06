"""nsm — a metalanguage corpus without an LLM.

Two parts that do not mix:

* `core` — language-neutral scenes (`story`) and their realization in a
  language (`realize`) from `langs/<code>/*.yaml`. Works for all languages.
* `lexicon` — a layered Ukrainian dictionary: primes, molecules, classes,
  all word forms (`words.yaml`) and a closure check. Ukrainian only.

Entry point: `python -m nsm`.
"""
