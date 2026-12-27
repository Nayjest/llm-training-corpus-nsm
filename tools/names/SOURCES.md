# Names and surnames: sources

| language | first names | surnames | case forms |
|---|---|---|---|
| en | US Census 1990, `dist.male.first`, `dist.female.first` (public domain) | US Census 2010 surnames (public domain) | none needed; possessive `'s` |
| es | INE, `nombres_por_edad_media.xlsx`: names of at least 20 residents, 1 Jan 2025 (reuse with attribution) | INE, `apellidos_frecuencia.xls`: first surnames of at least 20 residents | none needed; `a` before the dative |
| pl | PESEL register, first names of living people, 2020 (dane.gov.pl, free reuse) | PESEL register, men's and women's surnames, 2026 | SGJP 2026-11-16 (2-clause BSD) |
| uk | Ukrainian Wikipedia's lists of men's and women's names; Wikidata people of Ukraine and the Ukrainian SSR; for a name neither has, the Ukrainian label of a Wikidata given name of its gender (CC0) | Wikidata (CC0) | VESUM / dict_uk 6.8.6 (data CC BY-NC-SA 4.0) |

Spelling:
- The English census writes upper case with no apostrophes. A surname
  is made title case, Mc as McX. One that could be O'X, MacX or a
  particle before another surname (OBRIEN, MACDONALD, DELEON) is left
  out. So is a first name the census wrote short or misspelt: one
  letter short of a name 20 times as frequent, or that name with two
  letters swapped (BARBAR, JOESPH), and its abbreviations (ROBT, CHAS).
- INE writes upper case with no accents. A Spanish name or surname is
  kept only if Spanish Wiktionary (CC BY-SA) has exactly one spelling
  for it.

Left out everywhere: any name whose form is a word the corpus writes
in lower case, names under three letters, and vulgar words. Pairs where
one name's form is another's nominative (Jan → Jana, Олександр →
Олександра) are kept and listed in `clashes`.

## German and French (de, fr)

`nsm/langs/de` and `nsm/langs/fr` `first_names.yaml` and `surnames.yaml`
were written by hand from common knowledge of the names, not exported
from a public list, so they carry no frequencies and have no row in the
table above.

| language | men's names | women's names | surnames |
|---|---|---|---|
| de | 820 | 820 | 6,000 |
| fr | 820 | 820 | 6,000 |

They follow the filters of `export.py` (no hyphenated names, none under
three letters, none that is an ordinary word of the language), applied
with a hand-written list of ordinary words and checked against the
language's own files. Surname particles written apart («Le Gall», «Da
Silva») are left out. Where more names were written down than the lists
hold, those that also occur in the en, es or pl lists were taken first.
Single spellings have not been checked against a source; an export from
public lists can replace these files later.

## Rebuilding

The scripts are a one-off step, not part of generation: they need the
downloaded sources in a folder of their own (`<web dir>`, with `en/`,
`es/`, `pl/`, `uk/`), and `names_en_es.py` and `names_pl.py` read the
spreadsheets with `openpyxl` and `xlrd`. Run each with `python -I`.

```
python -I tools/names/wikt_fetch.py <web dir>/wikt
python -I tools/names/names_en_es.py <web dir>
python -I tools/names/names_pl.py <web dir> .
python -I tools/names/names_uk.py <web dir> .
python -I tools/names/names_final.py <web dir> .
python -I tools/names/export.py <web dir>/final .
```

`export.py` also reads `uk_given_m.csv`, `uk_given_f.csv` and
`uk_given_u.csv` from the final dir: the Ukrainian labels (`l`) of the
Wikidata items that are a male (Q12308941), female (Q11879590) or
unisex (Q3409032) given name, each one SPARQL query:
`SELECT ?l WHERE { ?g wdt:P31 wd:Q12308941 . ?g rdfs:label ?l . FILTER(LANG(?l) = "uk") }`.

`names_final.py` writes `<web dir>/final/<lang>.json`, and `export.py`
writes `nsm/langs/<lang>/first_names.yaml` and `surnames.yaml` from it.
