# Coverage review

The [Spanish and Ukrainian readings](READINGS.md) for dataset 0.31.0
add ten works in twelve files. The collection with both supplements
contains 340 training files.

The [constitutional supplement](CONSTITUTIONS.md) in dataset 0.29.0
brings the training collection to 328 files and 20,588,993 words.
It adds three study editions and 27 reference links. The original
coverage review and its counts are preserved below.

## Base collection

This review started with 374 documents representing 255 works, including editions held for research. The [evidence table](quality/evidence.tsv) records two passages per topic. Character offsets start at zero in the UTF-8 decoded text. They are pointers for inspection. Mentions do not measure competence or imply comprehensive coverage.

The initial review added 12 books or chapter selections and one historical forecasting case, totalling 534,489 words. The subsequent [revision](REVISIONS.md) added 151 texts and separated the collection into five manifests. This table counts each work once within a row. A work can have both archival and active editions. The numbers in the totals count it only once.

| Scope | Works or cases | Language pairs | Documents | Ukrainian | Words |
|---|---:|---:|---:|---:|---:|
| Training | 215 | 230 | 252 | 33 | 18,989,854 |
| Evaluation only | 11 | 12 | 12 | 2 | 294,023 |
| Historical | 70 | 78 | 85 | 57 | 10,131,686 |
| Extended | 48 | 61 | 93 | 3 | 15,252,383 |
| Study | 12 | 12 | 12 | 3 | 531,318 |
| All texts in the PR | 341 | 387 | 454 | 98 | 45,199,264 |
| Catalog only | 68 | 77 | 84 | 19 | 8,715,389 |
| Total surveyed | 409 | 464 | 538 | 117 | 53,914,653 |

See the [catalog](quality/catalog.tsv) for individual editions. The [training](quality/training.jsonl) and [evaluation](quality/held.jsonl) manifests have disjoint work identifiers. Study, historical and extended texts are excluded from both. The catalog-only files remain local. The forecast sequence counts once. Selections are identified by their completeness field.

## What was already covered

| Topic | Prior evidence | What changed and what is missing |
|---|---|---|
| 1. Social understanding | Substantial. Wrench covers apologies and listening. Menla Jyab supplies dialogue with stage directions. | Fogel shows how tone affects a dispute in writing. More contemporary Ukrainian humor and spontaneous conversational repair are needed. |
| 2. Working together | Partial. Negotiation in Wrench and competing housing interests in the Chokolivka study. | Fogel covers consensus, criticism and contributor disputes. Wilson covers giving feedback. Long exchanges ending in a verified solution remain scarce. |
| 3. Decisions under uncertainty | Strong theory in Kahneman and Minto. Few time-stamped predictions paired with an outcome. | The NHC case preserves dated discussions of Hurricane Ian followed by the retrospective assessment. One storm cannot measure calibration across events. |
| 4. Care and emotional experience | Wartime letters convey grief and displacement. Very little on everyday care. | Mary L. Day Arms on blindness, British Columbia teaching cases on dementia and Lowey on conversations near the end of life. These are historical accounts and teaching materials. |
| 5. Practical and spatial skills | Substantial. Handwork in Wood explains tool maintenance. Shelters, Shacks and Shanties covers roof framing. | Both are in the default collection. The remaining gap is modern diagnosis of failed repairs with diagrams. No additional historical manual was needed. |
| 6. Contemporary Ukraine | Partial. A Kyiv neighborhood study and 38 published wartime letters. | Four sections of a 2024 Ukrainian monograph address displaced Ukrainians, language and integration. The selection omits personal contact details and family case descriptions. More regional oral histories are needed. |
| 7. Perspectives beyond Europe | Major Asian classics and Tibetan comedy. Limited everyday experience in first-person accounts. | Added Plaatje, Zitkala-Ša, Seacole and Mansilla. Mansilla writes as an Argentine officer visiting Ranquel communities. His perspective is that of an outsider. |
| 8. Learning and childhood | Substantial pedagogical theory and observation in Rusova and Dewey. | Zitkala-Ša describes school from a child's perspective. Wilson addresses misconceptions and feedback, primarily in adult education. |
| 9. Digital culture | Media literacy in Lewis, mediated relationships in Wrench, older network fiction in Doctorow. | Daly and contributors cover memes, networked privacy, communities and Indigenous languages. The words alone cannot convey every visual joke. |
| 10. Scientific practice | Experimental reasoning in Bernard and anomalies in Kuhn. | Lakens examines preregistration, bias and conflicting replications. More paired publications and corrections would help. |

## Source and use notes

The [attribution table](quality/attribution.tsv) covers all five manifests. Each entry identifies the source, edition or selection, rights basis and changes. Original orthography, dialect, dialogue, period viewpoints and substantive mathematical notation are retained. The source date and perspective matter when interpreting historical material.

The reading list gives priority to complementary kinds of reasoning and firsthand experience. It does not award quality scores or infer that the model learned a skill. The new [reading check](quality/reading.jsonl) is separate from the training corpus and uses excerpts of held works.
