# Packed dialogue counts

Release 0.31.1, seed 0, 3,072 batches of 32 rows. 10,206,882 supervised tokens across the whole chat phase. Fresh dialogues occupy 36,109/98,304 rows (36.73%) and 3,394,174 targets (33.25%), including 1,087,269 on the indexed moves. The older insertion stream adds 384 records separately.

138,240 unique training prompts, 70,157 distinct scene keys globally. 30,720 held pairs. The order test crosses question order with transfer direction in 3,072 scenes.

The sampler rejected 42,052 draws for split or scene constraints, 37,881 for duplication and 9,137 for held release content. 0 exceeded context. Checked 698,482 distinct release request lines.

67,169 indexed requests contain at most three words. 26,587 dialogues have five or more user turns.

| Language | Records | All assistant targets | Indexed targets |
|---|---:|---:|---:|
| de | 23,040 | 564,040 | 180,430 |
| en | 23,040 | 537,639 | 173,604 |
| es | 23,040 | 563,698 | 181,012 |
| fr | 23,040 | 566,542 | 182,672 |
| pl | 23,040 | 582,644 | 185,695 |
| uk | 23,040 | 579,611 | 183,856 |

## Pronouns immediately after a total

| Language | Answer directly | Ask which person | Asked after turn 2 | Resolved by name alone |
|---|---:|---:|---:|---:|
| de | 763 | 800 | 406 | 617 |
| en | 762 | 813 | 400 | 624 |
| es | 713 | 827 | 413 | 616 |
| fr | 769 | 867 | 404 | 660 |
| pl | 497 | 578 | 302 | 448 |
| uk | 765 | 803 | 365 | 592 |

## Numeric families shared across languages

Training and both probes have no family in common. Transfer triples include the substituted amount in hypothetical requests. Series use the step and starting residue.

| Family | Training | Probes combined |
|---|---:|---:|
| transfer | 7820 | 1773 |
| series | 97 | 23 |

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
| continue | 71853 | 71078 | 71091 | 71726 | 74834 | 72220 |
| switch | 24116 | 23938 | 24121 | 23998 | 24275 | 24144 |
| reverse | 95303 | 84747 | 93890 | 95685 | 97842 | 97221 |
| more | 56569 | 54931 | 59278 | 56283 | 60441 | 61520 |
| correct | 30949 | 30726 | 29969 | 31505 | 30650 | 31048 |
| translate | 103352 | 97373 | 104422 | 101577 | 105062 | 104992 |
| what_if | 32158 | 32137 | 32012 | 32543 | 32270 | 33016 |
| clarify | 51142 | 47378 | 51176 | 53070 | 53055 | 51654 |
| time | 32405 | 32141 | 31756 | 32952 | 32831 | 32661 |
| recall | 66193 | 63190 | 65983 | 67203 | 71384 | 71135 |

## Targets on the indexed reply only

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 20688 | 20706 | 20637 | 20993 | 21237 | 20921 |
| switch | 8925 | 8977 | 9002 | 8946 | 8963 | 8971 |
| reverse | 35286 | 30850 | 34547 | 35459 | 35759 | 35232 |
| more | 17948 | 17332 | 18480 | 17121 | 18693 | 18958 |
| correct | 8942 | 8977 | 8984 | 8973 | 9056 | 8967 |
| translate | 31472 | 34351 | 32125 | 31348 | 31794 | 32069 |
| what_if | 8835 | 8838 | 8814 | 8819 | 8801 | 8796 |
| clarify | 25391 | 21392 | 25480 | 27636 | 27180 | 25636 |
| time | 8856 | 8831 | 8830 | 8870 | 8858 | 8852 |
| recall | 14087 | 13350 | 14113 | 14507 | 15354 | 15454 |

## Canonical scene keys

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 2227 | 2234 | 2246 | 2234 | 2231 | 2236 |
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
| continue | 2138 | 2119 | 2119 | 2092 | 2159 | 2147 |
| switch | 1646 | 1579 | 1633 | 1573 | 1673 | 1699 |
| reverse | 1890 | 1824 | 1864 | 1837 | 1880 | 1878 |
| more | 2044 | 2022 | 2074 | 2066 | 2079 | 2080 |
| correct | 1798 | 1829 | 1805 | 1775 | 1738 | 1816 |
| translate | 2231 | 2180 | 2224 | 2208 | 2192 | 2206 |
| what_if | 2229 | 2231 | 2214 | 2232 | 2244 | 2270 |
| clarify | 2239 | 2238 | 2236 | 2220 | 2238 | 2228 |
| time | 2189 | 2201 | 2197 | 2172 | 2249 | 2239 |
| recall | 2304 | 2302 | 2304 | 2303 | 2303 | 2303 |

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
| continue | 1777 | 1827 | 1811 | 1833 | 1807 | 1731 |
| switch | 143 | 142 | 142 | 141 | 143 | 141 |
| reverse | 1412 | 1275 | 1400 | 1386 | 1404 | 1382 |
| more | 1152 | 1128 | 1152 | 1074 | 1111 | 1103 |
| correct | 140 | 142 | 141 | 141 | 138 | 139 |
| translate | 1628 | 1579 | 1604 | 1627 | 1617 | 1636 |
| what_if | 90 | 89 | 92 | 85 | 88 | 89 |
| clarify | 598 | 600 | 588 | 590 | 573 | 583 |
| time | 84 | 89 | 80 | 86 | 86 | 88 |
| recall | 846 | 762 | 827 | 842 | 869 | 846 |

## Indexed requests up to three words

| Operation | de | en | es | fr | pl | uk |
|---|---:|---:|---:|---:|---:|---:|
| continue | 1545 | 1378 | 1082 | 1667 | 1828 | 1559 |
| switch | 1091 | 1143 | 995 | 1713 | 1602 | 1768 |
| reverse | 998 | 1058 | 860 | 839 | 1222 | 1215 |
| more | 1095 | 1085 | 1320 | 968 | 1297 | 1584 |
| correct | 787 | 710 | 930 | 820 | 1241 | 1237 |
| translate | 748 | 875 | 709 | 709 | 872 | 1280 |
| what_if | 264 | 242 | 247 | 286 | 252 | 353 |
| clarify | 1249 | 1203 | 1406 | 1504 | 1505 | 1645 |
| time | 901 | 1189 | 1601 | 1401 | 1850 | 1628 |
| recall | 791 | 1178 | 809 | 823 | 1498 | 1514 |
