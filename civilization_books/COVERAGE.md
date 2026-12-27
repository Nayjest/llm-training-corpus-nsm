# Coverage review

This review started with 374 documents representing 255 works, including editions held for research. The [evidence table](quality/evidence.tsv) records two passages per topic. Character offsets start at zero in the UTF-8 decoded text. They are pointers for inspection. Mentions do not measure competence or imply comprehensive coverage.

The review added 12 books or chapter selections and one historical forecasting case, totalling 534,489 words. The [reading guide](READING.md) links to the selections. The [catalog](quality/catalog.tsv) distinguishes three sets.

| Set | Works | Work and language pairs | Files | Ukrainian files |
|---|---:|---:|---:|---:|
| Default training | 188 | 227 | 291 | 72 |
| Additional study material | 12 | 12 | 12 | 3 |
| Catalog only | 68 | 77 | 84 | 19 |
| Total surveyed | 268 | 316 | 387 | 94 |

The repository includes 303 texts. The default [training manifest](quality/training.jsonl) gained 121 documents. The separate [study manifest](quality/study.jsonl) contains noncommercial or share-alike editions. The loader excludes them from both training configs. The catalog also records local editions held for review because of licensing, editorial provenance, formulas or other quality constraints. Multiple volumes, editions or languages of one work share a work identifier. Chapter selections count once per book. The sequence of five NHC discussions and the subsequent critique counts as one documentary case. It can be excluded using the completeness field.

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

The [attribution table](quality/attribution.tsv) covers both manifests. Each entry identifies the source, edition or selection, rights basis and changes. Original orthography, dialect, dialogue, period viewpoints and substantive mathematical notation are retained. The source date and perspective matter when interpreting historical material.

The reading list gives priority to complementary kinds of reasoning and firsthand experience. It does not award quality scores or infer that the model learned a skill. No synthetic passages, training runs or new reading answers are included in this review.
