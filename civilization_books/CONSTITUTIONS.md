# Constitutions and constitutional acts

Dataset 0.29.0 adds 76 training texts from 54 countries to the 252
[base editions](quality/training.jsonl). These represent 62 instruments,
65 original or co-original texts and 11 translations. Three further
translations are for study only. The catalog links to 27 more translations
without redistributing them.

| Language | Original or co-original | Translations in training | Study only | Links only |
|---|---:|---:|---:|---:|
| de | 5 | 2 | 1 | 1 |
| en | 21 | 6 | 1 | 3 |
| es | 20 | 2 | 0 | 2 |
| fr | 17 | 1 | 1 | 3 |
| pl | 1 | 0 | 0 | 16 |
| uk | 1 | 0 | 0 | 2 |

## Selection and scope

The selection covers Ukraine and Poland, German-speaking jurisdictions,
France and other French-speaking countries in Europe, Africa and the
Caribbean, Spain, Spanish-speaking Latin America and Equatorial Guinea.
The English texts include the US, the UK, Ireland, Canada, Australia,
New Zealand, India, the Philippines, Jamaica and several African countries.
It is a selection of national instruments in the six training languages.
Some countries have additional official versions in other languages.

Each entry names the edition used. These are language samples, including
historical versions. They may omit schedules, amendment histories or
other material specified below. They should not be used to establish the
current law. Translation dates can differ from the source language edition.
For example, the English version of Ukraine's Constitution predates the
latest change to Article 80 in the included Ukrainian text. The texts are
not aligned sentence pairs.

The [UK Parliament](https://www.parliament.uk/about/how/sovereignty/)
explains the uncodified UK constitution. The selection includes eight
statutes in their published English form. The New Zealand and Austrian
entries each cover one principal constitutional act. The two Canadian acts
have separate work IDs. For the 1867 Act, French is marked as a translation.
The 1982 Act has two original texts.

## Release and verification

[Dataset metadata](../datasets/stats.json) pins the SHA-256 of
[constitutions.jsonl](quality/constitutions.jsonl). Standard book runs read
the base index followed by that supplement. The run records the hash of
the concatenated indexes and their individual hashes. A release or saved
book configuration without a supplement reads only its original index.
A custom training index retains its own selection. The generated splits,
held-out books and evaluation questions are unchanged.

Each text has a unique document ID. Language versions of an instrument
share a book ID. The sampler counts the whole supplement as one group
per language, subject to the existing 5% default cap on that language's
book budget and the minimum of one complete chunk for tiny budgets.
This does not increase the requested book share of the training mix.
The [sampling offsets](SAMPLING.md) allow spot checks against each file.

The [catalog](quality/catalog.tsv) maps IDs to local paths and the
[attribution table](quality/attribution.tsv) identifies the publishers,
translators and processing notes. The training and study manifests list
the SHA-256 of each downloaded source in order and the SHA-256 of the
cleaned UTF-8 file. For the US Constitution the combined source hash
covers the [original](https://www.archives.gov/founding-docs/constitution-transcript),
[Bill of Rights](https://www.archives.gov/founding-docs/bill-of-rights-transcript)
and [later amendments](https://www.archives.gov/founding-docs/amendments-11-27)
in that order. Extraction removed site navigation and page furniture,
separated parallel columns and normalized whitespace. Source spelling,
historical orthography, visible amendment markers and some footnote
references remain.

## Attribution and reuse

Keep the source credits with the files. The collection uses the
[US Copyright Office Compendium, §313.6(C)(2)](https://www.copyright.gov/comp3/chap300/ch300-copyrightable-authorship.pdf#page=37)
as the US basis for enacted texts and translations attributed to government
bodies in their official duties. This assessment excludes third-party
commentary. Local rights and restrictions may differ. The publishing
institution is credited where the edition gives no individual translator.
See the [Conseil constitutionnel notice](https://www.conseil-constitutionnel.fr/mentions-legales)
for the French editions.

UK material contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
Australian material © Commonwealth of Australia, from the
[Federal Register of Legislation](https://www.legislation.gov.au/terms-of-use),
is converted to plain text under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The three translations of the Spanish Constitution © Agencia Estatal
Boletín Oficial del Estado are distributed for noncommercial study under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
They are format conversions of section 2 of the respective BOE volumes.
They appear only in the [study index](quality/study.jsonl). The links-only
entries below cover restricted, incomplete or unverified editions.
For example, the [German translation notice](https://www.gesetze-im-internet.de/Teilliste_translations.html)
restricts use to private purposes. Neither study nor catalog-only entries supply training
passages.

## Editions in the collection

The title opens the local plain text. The language code opens the source.

| Country | Title | Language | Use | Edition and scope |
|---|---|---|---|---|
| Argentina | [Constitución de la Nación Argentina](clean/es/constitution-ar-es.txt) | [es](https://servicios.infoleg.gob.ar/infolegInternet/anexos/0-4999/804/norma.htm) | original | Reform of 1994 as published by Law 24.430. |
| Australia | [Commonwealth of Australia Constitution Act](clean/en/constitution-au-en.txt) | [en](https://www.legislation.gov.au/C2004Q00685/2013-01-01/2013-01-01/text/original/pdf) | original | Compilation 6. Covering clauses, Constitution and schedule. |
| Austria | [Bundes-Verfassungsgesetz](clean/de/constitution-at-de.txt) | [de](https://www.ris.bka.gv.at/Dokumente/Erv/ERV_1930_1/ERV_1930_1.html) | original | B-VG, republication of 1930 through BGBl. I 41/2026. Principal constitutional act and annex, German column. |
| Austria | [Federal Constitutional Act](clean/en/constitution-at-en.txt) | [en](https://www.ris.bka.gv.at/Dokumente/Erv/ERV_1930_1/ERV_1930_1.html) | translation | B-VG through BGBl. I 41/2026. English column of the bilingual RIS edition. |
| Belgium | [Die belgische Verfassung](clean/de/constitution-be-de.txt) | [de](https://www.dekamer.be/pdf_sections/publications/constitution/2026-0486_-_sjd_verfassung_de_202607_webversie_drukversie.pdf) | original | July 2026, SJD 0486. German constitutional text. |
| Belgium | [La Constitution belge](clean/fr/constitution-be-fr.txt) | [fr](https://www.dekamer.be/kvvcr/pdf_sections/publications/constitution/2026-0485_-_sjd_constitution_fr_202607_webversie_drukversie.pdf) | original | July 2026, SJD 0485. Coordinated text, Articles 1–198 and transitional provisions. |
| Belgium | [The Belgian Constitution](clean/en/constitution-be-en.txt) | [en](https://www.dekamer.be/kvvcr/pdf_sections/publications/constitution/2026-0487_-_sjd_grondwet_en_202607_webversie_drukversie.pdf) | translation | July 2026, SJD 0487. English translation of the coordinated text. |
| Benin | [Constitution du 11 décembre 1990](clean/fr/constitution-bj-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/bj1990.htm) | original | Text dated 11 December 1990. |
| Bolivia | [Constitución Política del Estado](clean/es/constitution-bo-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Bolivia/bolivia09.html) | original | 2009 text. |
| Burkina Faso | [Constitution du Burkina Faso](clean/fr/constitution-bf-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/bf1991.htm) | original | Fourth Republic. Historical edition. |
| Cameroon | [Constitution de la République du Cameroun](clean/fr/constitution-cm-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/cm1996.htm) | original | Version of 18 January 1996. |
| Canada | [Constitution Act, 1867](clean/en/constitution-ca-en-1867.txt) | [en](https://www.canada.ca/content/dam/ocmj-cjmc/files/Constitution%20Act%201867.pdf) | original | 1 January 2024 consolidation, English column. Includes schedules. |
| Canada | [Loi constitutionnelle de 1867](clean/fr/constitution-ca-fr-1867.txt) | [fr](https://www.canada.ca/content/dam/ocmj-cjmc/files/Constitution%20Act%201867.pdf) | translation | 1 January 2024 consolidation, French translation. Includes schedules. |
| Canada | [Constitution Act, 1982](clean/en/constitution-ca-en-1982.txt) | [en](https://www.canada.ca/content/dam/ocmj-cjmc/files/Constitution%20Act%201867.pdf) | original | 1 January 2024 consolidation, English column. Canada Act and Constitution Act through section 61, excluding the separate amendment table. |
| Canada | [Loi constitutionnelle de 1982](clean/fr/constitution-ca-fr-1982.txt) | [fr](https://www.canada.ca/content/dam/ocmj-cjmc/files/Constitution%20Act%201867.pdf) | original | 1 January 2024 consolidation, French column. Canada Act and Constitution Act through section 61, excluding the separate amendment table. |
| Chile | [Constitución Política de la República de Chile](clean/es/constitution-cl-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Chile/chile05.html) | original | Reforms through 2005. From Article 1 through transitional provisions. |
| Colombia | [Constitución Política de Colombia](clean/es/constitution-co-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Colombia/col91.html) | original | Reforms through 2005. |
| Costa Rica | [Constitución Política de la República de Costa Rica](clean/es/constitution-cr-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Costa/costa2.html) | original | Reforms through 2003. |
| Cuba | [Constitución de la República de Cuba](clean/es/constitution-cu-es.txt) | [es](https://www.cibercuba.com/sites/default/files/pdf/constitucion-cuba-2019.pdf) | original | 2019 text. Articles 1–229 and final provisions. |
| Côte d’Ivoire | [Constitution de la République de Côte d’Ivoire](clean/fr/constitution-ci-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/ci2016.htm) | original | Third Republic. Text of 8 November 2016. |
| Democratic Republic of the Congo | [Constitution de la République démocratique du Congo](clean/fr/constitution-cd-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/cd2006.htm) | original | 18 February 2006. Preamble through Article 229. |
| Dominican Republic | [Constitución de la República Dominicana](clean/es/constitution-do-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/DomRep/vigente.html) | original | 2010 text. |
| Ecuador | [Constitución de la República del Ecuador](clean/es/constitution-ec-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Ecuador/ecuador08.html) | original | 2008 text and transitional regime. |
| El Salvador | [Constitución de la República de El Salvador](clean/es/constitution-sv-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/ElSal/constitucion2003.pdf) | original | 2003 edition. Preamble through Article 274. |
| Equatorial Guinea | [Ley Fundamental de Guinea Ecuatorial](clean/es/constitution-gq-es.txt) | [es](https://boe.gob.gq/files/LEY%20FUNDAMENTAL.pdf) | original | Revised text of 16 February 2012, Articles 1–134. |
| France | [Constitution du 4 octobre 1958](clean/fr/constitution-fr-fr.txt) | [fr](https://www.conseil-constitutionnel.fr/le-bloc-de-constitutionnalite/texte-integral-de-la-constitution-du-4-octobre-1958-en-vigueur) | original | Text following the revision of 8 March 2024. |
| France | [Verfassung vom 4. Oktober 1958](clean/de/constitution-fr-de.txt) | [de](https://www.conseil-constitutionnel.fr/de/verfassung-vom-4-oktober-1958) | translation | Revision of 8 March 2024. The French text governs. |
| France | [Constitution of 4 October 1958](clean/en/constitution-fr-en.txt) | [en](https://www.conseil-constitutionnel.fr/en/constitution-of-4-october-1958) | translation | English rendition published by the Constitutional Council. The French text governs. |
| France | [Constitución de 4 de octubre de 1958](clean/es/constitution-fr-es.txt) | [es](https://www.conseil-constitutionnel.fr/es/constitucion-de-4-de-octubre-de-1958) | translation | Revision of 8 March 2024. The French text governs. |
| Germany | [Grundgesetz für die Bundesrepublik Deutschland](clean/de/constitution-de-de.txt) | [de](https://www.gesetze-im-internet.de/gg/BJNR000010949.html) | original | Through 22 March 2025. Enacting formula through Article 146, excluding the separate reunification annex. |
| Ghana | [Constitution of the Republic of Ghana](clean/en/constitution-gh-en.txt) | [en](https://audit.gov.gh/files/publications/The_1992_Constitution_of_the_Republic_of_Ghana635603143.pdf) | original | 1992 text, including schedules and oaths. |
| Guatemala | [Constitución Política de la República de Guatemala](clean/es/constitution-gt-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Guate/guate93.html) | original | Reforms through 1993. |
| Haiti | [Constitution de la République d’Haïti](clean/fr/constitution-ht-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/ht1987.htm) | original | Constitution of 1987, historical text. |
| Honduras | [Constitución Política de la República de Honduras](clean/es/constitution-hn-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Honduras/hond05.html) | original | 2005 edition. |
| India | [The Constitution of India](clean/en/constitution-in-en.txt) | [en](https://aphc.gov.in/docs/6_20241130055804.pdf) | original | 1 May 2024. Preamble and main text through Article 395, without schedules or appendices. |
| Ireland | [Constitution of Ireland](clean/en/constitution-ie-en.txt) | [en](https://www.irishstatutebook.ie/eli/cons/en/html) | original | January 2020. Enrolled English text, Articles 1–50 with spent transitional provisions omitted by the source. |
| Jamaica | [The Jamaica (Constitution) Order in Council 1962](clean/en/constitution-jm-en.txt) | [en](https://pdba.georgetown.edu/Constitutions/Jamaica/jam62.html) | original | Reforms through 1999, order and constitution. |
| Kenya | [Constitution of Kenya](clean/en/constitution-ke-en.txt) | [en](https://parliament.go.ke/sites/default/files/2025-04/The_Constitution_of_Kenya_2010.pdf) | original | 2010 text, including schedules. Subsidiary legislation excluded. |
| Liechtenstein | [Verfassung des Fürstentums Liechtenstein](clean/de/constitution-li-de.txt) | [de](https://www.gesetze.li/konso/pdf/1921015000?version=45) | original | 1 January 2026, version 45. Main text through Article 115. |
| Liechtenstein | [Constitution of the Principality of Liechtenstein](clean/en/constitution-li-en.txt) | [en](https://www.regierung.li/files/attachments/101en.pdf) | translation | Translation dated 3 February 2026 of the text in force on 1 January 2026. Main text through Article 115. For information only. |
| Luxembourg | [Constitution du Grand-Duché de Luxembourg](clean/fr/constitution-lu-fr.txt) | [fr](https://www.chd.lu/sites/default/files/2023-04/Constitution_en%203%20langues.pdf) | original | Revised Constitution, April 2023 brochure. Articles 1–132. |
| Luxembourg | [Verfassung des Großherzogtums Luxemburg](clean/de/constitution-lu-de.txt) | [de](https://www.chd.lu/sites/default/files/2023-04/Constitution_en%203%20langues.pdf) | translation | April 2023 brochure. Informational translation. Only the French text is authoritative. |
| Madagascar | [Constitution de la IVe République de Madagascar](clean/fr/constitution-mg-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/mg2010.htm) | original | Text of 11 December 2010. |
| Mexico | [Constitución Política de los Estados Unidos Mexicanos](clean/es/constitution-mx-es.txt) | [es](https://www.diputados.gob.mx/LeyesBiblio/pdf/CPEUM.pdf) | original | 7 October 2026. Articles 1–136 and original transitional provisions, before the register of amending decrees. |
| Monaco | [Constitution du 17 décembre 1962 de la Principauté](clean/fr/constitution-mc-fr.txt) | [fr](https://legimonaco.mc/constitution/index.html) | original | Revision of 6 April 2002. Preamble and Articles 1–97. |
| New Zealand | [Constitution Act 1986](clean/en/constitution-nz-en.txt) | [en](https://en.wikisource.org/wiki/Constitution_Act_1986) | original | Constitution Act with amendments through 2005. One of several constitutional instruments. |
| Nicaragua | [Constitución Política de la República de Nicaragua](clean/es/constitution-ni-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Nica/nica05.html) | original | Reforms through 2005. |
| Niger | [Constitution de la VIIe République du Niger](clean/fr/constitution-ne-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/ne2010.htm) | original | Text of 25 November 2010. Historical constitution. |
| Nigeria | [Constitution of the Federal Republic of Nigeria](clean/en/constitution-ng-en.txt) | [en](https://justice.gov.ng/wp-content/uploads/2020/09/Nigerian-Constitution.pdf) | original | Including the first three alterations. Pages 1–160, before separate amending laws. The source misnumbers section 281 as 285. |
| Panama | [Constitución Política de la República de Panamá](clean/es/constitution-pa-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Panama/vigente.pdf) | original | National Assembly edition through 2004. From the preamble through Article 328. |
| Paraguay | [Constitución de la República del Paraguay](clean/es/constitution-py-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Paraguay/para1992.html) | original | 1992 text. |
| Peru | [Constitución Política del Perú](clean/es/constitution-pe-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Peru/per93reforms05.html) | original | Reforms through 2005. |
| Philippines | [Constitution of the Republic of the Philippines](clean/en/constitution-ph-en.txt) | [en](https://lawphil.net/consti/cons1987.html) | original | 1987 English text. Preamble through Article XVIII. |
| Poland | [Konstytucja Rzeczypospolitej Polskiej](clean/pl/constitution-pl-pl.txt) | [pl](https://isap.sejm.gov.pl/isap.nsf/download.xsp/WDU19970780483/U/D19970483Lj.pdf) | original | Consolidation dated 7 January 2015. Articles 1–243. |
| Republic of the Congo | [Constitution de la République du Congo](clean/fr/constitution-cg-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/cg2015.htm) | original | 25 October 2015, revision of 7 January 2022. |
| Senegal | [Constitution de la République du Sénégal](clean/fr/constitution-sn-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/sn2001.htm) | original | Text of 22 January 2001. |
| South Africa | [Constitution of the Republic of South Africa](clean/en/constitution-za-en.txt) | [en](https://www.justice.gov.za/constitution/SAConstitution-web-eng.pdf) | original | Preamble through Schedule 7. Illustrations and index excluded. |
| Spain | [Constitución Española](clean/es/constitution-es-es.txt) | [es](https://www.boe.es/buscar/act.php?id=BOE-A-1978-31229) | original | Consolidated text of 20 May 2026. Articles 1–169 and final provisions. |
| Spain | [Die Spanische Verfassung](study/de/constitution-es-de.txt) | [de](https://www.boe.es/biblioteca_juridica/codigos/pdf/157_Constitucion_Espanola_________________Die_Spanische_Verfassung_.pdf) | study only | BOE-A-1978-31229-DE, section 2 of code 157, 20 May 2026. |
| Spain | [The Spanish Constitution](study/en/constitution-es-en.txt) | [en](https://www.boe.es/biblioteca_juridica/codigos/pdf/158_Constitucion_Espanola_________________The_Spanish_Constitution_.pdf) | study only | BOE-A-1978-31229-EN, section 2 of code 158, 20 May 2026. |
| Spain | [La Constitution Espagnole](study/fr/constitution-es-fr.txt) | [fr](https://www.boe.es/biblioteca_juridica/codigos/pdf/160_Constitucion_Espanola_________________La_Constitution_Espagnole.pdf) | study only | BOE-A-1978-31229-FR, section 2 of code 160, 20 May 2026. |
| Switzerland | [Bundesverfassung der Schweizerischen Eidgenossenschaft](clean/de/constitution-ch-de.txt) | [de](https://www.fedlex.admin.ch/filestore/fedlex.data.admin.ch/eli/cc/1999/404/20240101/de/html/fedlex-data-admin-ch-eli-cc-1999-404-20240101-de-html.html) | original | 1 January 2024. Preamble through Article 197. |
| Switzerland | [Constitution fédérale de la Confédération suisse](clean/fr/constitution-ch-fr.txt) | [fr](https://www.fedlex.admin.ch/filestore/fedlex.data.admin.ch/eli/cc/1999/404/20240101/fr/html/fedlex-data-admin-ch-eli-cc-1999-404-20240101-fr-html.html) | original | 1 January 2024. Preamble through Article 197. |
| Switzerland | [Federal Constitution of the Swiss Confederation](clean/en/constitution-ch-en.txt) | [en](https://www.fedlex.admin.ch/filestore/fedlex.data.admin.ch/eli/cc/1999/404/20240101/en/html/fedlex-data-admin-ch-eli-cc-1999-404-20240101-en-html.html) | translation | 1 January 2024. Informational English version without legal force. |
| Togo | [Constitution de la IVe République togolaise](clean/fr/constitution-tg-fr.txt) | [fr](https://mjp.univ-perp.fr/constit/tg1992.htm) | original | 14 October 1992. Historical constitution. |
| Ukraine | [Конституція України](clean/uk/constitution-ua-uk.txt) | [uk](https://ccu.gov.ua/sites/default/files/konstytuciya_ukrayiny_0.pdf) | original | Through Law 27-IX, effective January 2020. Chapter VII was removed. |
| Ukraine | [Constitution of Ukraine](clean/en/constitution-ua-en.txt) | [en](https://ccu.gov.ua/sites/default/files/constitution_2019_eng.pdf) | translation | English text through Law 2680-VIII of February 2019. The later change to Article 80 is absent. |
| United Kingdom | [Bill of Rights \[1688\]](clean/en/constitution-gb-en-bill.txt) | [en](https://www.legislation.gov.uk/aep/WillandMarSess2/1/2/data.xml) | original | Revised statutory text. Historical spelling retained. |
| United Kingdom | [Magna Carta (1297)](clean/en/constitution-gb-en-charter.txt) | [en](https://www.legislation.gov.uk/aep/Edw1cc1929/25/9/data.xml) | original | Surviving English statutory text, including repeal markers. |
| United Kingdom | [Human Rights Act 1998](clean/en/constitution-gb-en-human.txt) | [en](https://www.legislation.gov.uk/ukpga/1998/42/data.xml) | original | Revised statutory text with schedules. |
| United Kingdom | [Parliament Act 1911](clean/en/constitution-gb-en-parliament.txt) | [en](https://www.legislation.gov.uk/ukpga/Geo5/1-2/13/data.xml) | original | Revised statutory text. |
| United Kingdom | [Parliament Act 1949](clean/en/constitution-gb-en-parliament1949.txt) | [en](https://www.legislation.gov.uk/ukpga/Geo6/12-13-14/103/data.xml) | original | Revised statutory text. |
| United Kingdom | [Constitutional Reform Act 2005](clean/en/constitution-gb-en-reform.txt) | [en](https://www.legislation.gov.uk/ukpga/2005/4/data.xml) | original | Main text through section 149. Schedules omitted. |
| United Kingdom | [Act of Settlement (1700)](clean/en/constitution-gb-en-settlement.txt) | [en](https://www.legislation.gov.uk/aep/Will3/12-13/2/data.xml) | original | Revised statutory text. |
| United Kingdom | [Union with Scotland Act 1706](clean/en/constitution-gb-en-union.txt) | [en](https://www.legislation.gov.uk/aep/Ann/6/11/data.xml) | original | Revised statutory text. |
| United States | [Constitution of the United States](clean/en/constitution-us-en.txt) | [en](https://www.archives.gov/founding-docs/constitution-transcript) | original | Preamble, Articles I–VII, signatures and all 27 ratified amendments. |
| United States | [La Constitución de los Estados Unidos de América](clean/es/constitution-us-es.txt) | [es](https://www.archives.gov/espanol/constitucion) | translation | Includes Amendments I–XXVII. Some source spelling errors survive, especially in the last amendment. |
| Uruguay | [Constitución de la República Oriental del Uruguay](clean/es/constitution-uy-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Uruguay/uruguay04.html) | original | Reforms through 2004. |
| Venezuela | [Constitución de la República Bolivariana de Venezuela](clean/es/constitution-ve-es.txt) | [es](https://pdba.georgetown.edu/Constitutions/Venezuela/ven1999.html) | original | 30 December 1999 text. |

## Translations linked for reference

| Country | Language and source | Edition or restriction |
|---|---|---|
| Argentina | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2025/05/Konstytucja_Argentyny_wyd2025.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Australia | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2024/02/Konstytucja_Australii.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Austria | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2015/05/Austria_pol010811.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Belgium | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2023/02/Konstytucja_Belgii_2022.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Canada | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2024/10/Kanada_1998_ZW.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| France | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2015/10/Francja_pol_010711.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Germany | [en](https://www.gesetze-im-internet.de/englisch_gg/englisch_gg.html) | Gesetze im Internet, personal use restriction. |
| Germany | [es](https://www.btg-bestellservice.de/pdf/80206000.pdf) | Bundestag edition. Translation rights reserved. |
| Germany | [fr](https://www.btg-bestellservice.de/pdf/80202000.pdf) | Bundestag edition. Translation rights reserved. |
| Germany | [pl](https://www.bundestag.de/resource/blob/638146/ley.pdf) | Bundestag edition. Translation rights reserved. |
| Germany | [uk](https://www.bundestag.de/resource/blob/1033364/grundgesetz_uk.pdf) | Bundestag, Ukrainian translation by Juri Silvestrow. |
| India | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2021/03/Konstytucja-Indii.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Ireland | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2015/11/Irlandia_pol_010711.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Liechtenstein | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2016/01/Liechtenstein_pol_010712.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Luxembourg | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2016/01/Luksemburg_pol_010711.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Mexico | [en](https://www.te.gob.mx/sites/default/files/consultas/2012/04/political_constitution_v2_pdf_20009.pdf) | Tribunal Electoral. Conflicting 2013 and 2016 revision dates. Translation provenance uncertain. |
| Poland | [de](https://www.sejm.gov.pl/prawo/konst/niemiecki/niem.htm) | Sejm. Translation rights reserved. |
| Poland | [en](https://www.sejm.gov.pl/prawo/konst/angielski/konse.htm) | Sejm. Translation rights reserved. |
| Poland | [fr](https://www.sejm.gov.pl/prawo/konst/francuski/fran.htm) | Sejm. Translation rights reserved. |
| Spain | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2015/10/Hiszpania_pol_300612.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Switzerland | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2024/10/Szwajcaria_2000_ZW.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| Ukraine | [es](https://es.wikisource.org/wiki/Constituci%C3%B3n_de_Ucrania_(1996)) | Spanish Wikisource. Incomplete text. |
| Ukraine | [fr](https://mjp.univ-perp.fr/constit/ua1996.htm) | Digithèque MJP. Historical version with machine-assisted translation. |
| Ukraine | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2026/03/Konstytucja_Ukrainy_wyd.2026.pdf) | Biblioteka Sejmowa, 2026 edition. Translation rights reserved. |
| United Kingdom | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2024/11/WB_2010_ZW.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| United States | [pl](https://biblioteka.sejm.gov.pl/wp-content/uploads/2024/10/USA_2002_ZW.pdf) | Biblioteka Sejmowa. Translation rights reserved. |
| United States | [uk](https://uk.wikisource.org/w/index.php?title=Конституція_США&oldid=697997) | Ukrainian Wikisource, revision 697997. Underlying translation rights unverified. |
