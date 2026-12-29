# Packed dialogue counts

Release 0.31.1, seed 0, 3,072 batches of 32 rows. 10,221,086 supervised tokens across the whole chat phase. Fresh dialogues occupy 35,695/98,304 rows (36.31%) and 3,362,266 targets (32.90%), including 1,092,835 on the indexed moves. The older insertion stream adds 384 records separately.

138,240 unique training prompts, 91,510 distinct scene keys globally. 30,720 held pairs. The order test crosses question order with transfer direction in 3,072 scenes.

The sampler rejected 41,887 draws for split or scene constraints, 26,536 for duplication and 9,097 for held release content. 0 exceeded context. Checked 698,482 distinct release request lines.

68,439 indexed requests contain at most three words. 24,984 dialogues have five or more user turns.

| Language | Records | All assistant targets | Indexed targets |
|---|---:|---:|---:|
| de | 23,040 | 557,298 | 179,494 |
| en | 23,040 | 530,665 | 173,131 |
| es | 23,040 | 560,414 | 184,442 |
| fr | 23,040 | 560,569 | 181,645 |
| pl | 23,040 | 578,742 | 188,707 |
| uk | 23,040 | 574,578 | 185,416 |

## Complete dialogues

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| switch | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| reverse | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| more | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| correct | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| translate | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| what_if | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| clarify | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| time | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| recall | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |

## All assistant targets including end markers

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 71880 | 71333 | 70932 | 72267 | 75073 | 72307 |
| switch | 24333 | 24363 | 24474 | 24767 | 24780 | 24627 |
| reverse | 95303 | 84747 | 93890 | 95685 | 97842 | 97221 |
| more | 56569 | 54931 | 59278 | 56283 | 60441 | 61520 |
| correct | 30836 | 30208 | 29692 | 30902 | 30167 | 30896 |
| translate | 103352 | 97373 | 104422 | 101577 | 105062 | 104992 |
| what_if | 31477 | 31228 | 30779 | 31926 | 31721 | 32099 |
| clarify | 46068 | 42604 | 50618 | 48449 | 51406 | 48929 |
| time | 31976 | 31273 | 31071 | 32345 | 31780 | 31937 |
| recall | 65504 | 62605 | 65258 | 66368 | 70470 | 70050 |

## Targets on the indexed reply only

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 20669 | 20598 | 20618 | 21012 | 21451 | 20896 |
| switch | 8767 | 8818 | 8825 | 8810 | 8834 | 8803 |
| reverse | 35286 | 30850 | 34547 | 35459 | 35759 | 35232 |
| more | 17948 | 17332 | 18480 | 17121 | 18693 | 18958 |
| correct | 8781 | 8797 | 8831 | 8790 | 8923 | 8836 |
| translate | 31472 | 34351 | 32125 | 31348 | 31794 | 32069 |
| what_if | 8542 | 8510 | 8536 | 8528 | 8524 | 8569 |
| clarify | 25439 | 22033 | 29938 | 27652 | 30873 | 28208 |
| time | 8588 | 8565 | 8592 | 8593 | 8576 | 8583 |
| recall | 14002 | 13277 | 13950 | 14332 | 15280 | 15262 |

## Canonical scene keys

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 2227 | 2234 | 2242 | 2232 | 2230 | 2236 |
| switch | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| reverse | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| more | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| correct | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| translate | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| what_if | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| clarify | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| time | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |
| recall | 2304 | 2304 | 2304 | 2304 | 2304 | 2304 |

## Normalized user dialogue forms

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 2197 | 2188 | 2187 | 2162 | 2202 | 2193 |
| switch | 1779 | 1750 | 1771 | 1749 | 1776 | 1818 |
| reverse | 1890 | 1824 | 1864 | 1837 | 1880 | 1878 |
| more | 2044 | 2022 | 2074 | 2066 | 2079 | 2080 |
| correct | 1840 | 1849 | 1834 | 1817 | 1756 | 1836 |
| translate | 2231 | 2180 | 2224 | 2208 | 2192 | 2206 |
| what_if | 2239 | 2253 | 2252 | 2251 | 2264 | 2271 |
| clarify | 1875 | 1880 | 1850 | 1858 | 1867 | 1870 |
| time | 2229 | 2232 | 2231 | 2235 | 2268 | 2259 |
| recall | 2304 | 2303 | 2304 | 2302 | 2303 | 2303 |

## Normalized indexed user forms

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 15 | 15 | 15 | 15 | 15 | 15 |
| switch | 23 | 23 | 23 | 23 | 23 | 23 |
| reverse | 16 | 16 | 16 | 15 | 16 | 16 |
| more | 23 | 21 | 22 | 22 | 22 | 23 |
| correct | 17 | 17 | 17 | 17 | 17 | 17 |
| translate | 16 | 16 | 16 | 16 | 16 | 16 |
| what_if | 15 | 15 | 15 | 15 | 15 | 15 |
| clarify | 15 | 15 | 15 | 15 | 15 | 15 |
| time | 10 | 10 | 10 | 10 | 10 | 10 |
| recall | 17 | 17 | 17 | 17 | 17 | 17 |

## Distinct verbatim indexed replies

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 1786 | 1817 | 1811 | 1824 | 1814 | 1740 |
| switch | 138 | 138 | 139 | 140 | 139 | 140 |
| reverse | 1412 | 1275 | 1400 | 1386 | 1404 | 1382 |
| more | 1152 | 1128 | 1152 | 1074 | 1111 | 1103 |
| correct | 140 | 138 | 137 | 137 | 140 | 138 |
| translate | 1628 | 1579 | 1604 | 1627 | 1617 | 1636 |
| what_if | 85 | 87 | 82 | 87 | 86 | 88 |
| clarify | 880 | 866 | 878 | 826 | 807 | 872 |
| time | 82 | 82 | 79 | 78 | 83 | 79 |
| recall | 830 | 748 | 804 | 819 | 846 | 816 |

## Indexed requests up to three words

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 1526 | 1383 | 1079 | 1674 | 1820 | 1546 |
| switch | 1061 | 1151 | 966 | 1629 | 1511 | 1770 |
| reverse | 998 | 1058 | 860 | 839 | 1222 | 1215 |
| more | 1095 | 1085 | 1320 | 968 | 1297 | 1584 |
| correct | 801 | 709 | 938 | 817 | 1233 | 1237 |
| translate | 748 | 875 | 709 | 709 | 872 | 1280 |
| what_if | 252 | 268 | 273 | 256 | 234 | 378 |
| clarify | 1410 | 1392 | 1453 | 1897 | 1912 | 1977 |
| time | 912 | 1154 | 1662 | 1374 | 1874 | 1620 |
| recall | 771 | 1165 | 812 | 835 | 1477 | 1496 |
