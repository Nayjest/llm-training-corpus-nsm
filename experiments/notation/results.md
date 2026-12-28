# Notation transfer: results

Written by `python -m experiments.notation.analyze` from `results/`. Exact match of the whole answer at the last step, in percent: the mean of the seeds, their range in brackets.

## 1. Which form carries a problem from digits to words (Ukrainian)

### held out, in words

| arm | seeds | `add_small` | `sub_small` | `mul_table` | `add_100` |
|---|---:|---:|---:|---:|---:|
| words | 2 | 43.2 (38–48) | 35.5 (32–39) | 0.0 (0–0) | 79.7 (76–83) |
| bridge | 2 | 82.1 (79–85) | 91.2 (89–94) | 5.5 (4–7) | 83.6 (81–86) |
| via | 2 | 96.1 (95–97) | 88.2 (83–93) | 15.7 (14–17) | 90.7 (89–93) |

### shown in words

| arm | seeds | `add_small` | `sub_small` | `mul_table` | `add_100` |
|---|---:|---:|---:|---:|---:|
| words | 2 | 99.9 (100–100) | 80.4 (80–81) | 98.8 (98–100) | 85.9 (83–89) |
| bridge | 2 | 99.2 (98–100) | 94.5 (94–95) | 97.6 (96–99) | 88.0 (87–89) |
| via | 2 | 99.3 (99–100) | 92.0 (87–97) | 99.4 (99–100) | 91.8 (89–94) |

### held out, via digits

| arm | seeds | `add_small` | `sub_small` | `mul_table` | `add_100` |
|---|---:|---:|---:|---:|---:|
| words | 2 | 0.0 (0–0) | 0.0 (0–0) | 0.0 (0–0) | 0.0 (0–0) |
| bridge | 2 | 0.0 (0–0) | 0.0 (0–0) | 0.0 (0–0) | 0.0 (0–0) |
| via | 2 | 98.9 (98–100) | 94.4 (94–95) | 65.8 (53–79) | 94.4 (94–95) |

### held out, in digits

| arm | seeds | `add_small` | `sub_small` | `mul_table` | `add_100` |
|---|---:|---:|---:|---:|---:|
| words | 2 | 99.2 (98–100) | 97.7 (96–99) | 100.0 (100–100) | 91.9 (90–94) |
| bridge | 2 | 99.9 (100–100) | 99.4 (99–100) | 100.0 (100–100) | 90.7 (90–92) |
| via | 2 | 99.7 (99–100) | 99.3 (99–100) | 100.0 (100–100) | 97.2 (97–97) |

## 2. Dropping the `via` line, products of 2 to 12 (uk)

### held out, in words

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 2 | 88.7 (79–99) | 12.1 (9–15) |
| via | 2 | 86.9 (87–87) | 9.2 (9–9) |
| drop | 2 | 87.7 (84–91) | 9.2 (9–9) |

### shown in words

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 2 | 100.0 (100–100) | 100.0 (100–100) |
| via | 2 | 99.5 (99–100) | 100.0 (100–100) |
| drop | 2 | 100.0 (100–100) | 100.0 (100–100) |

### held out, via digits

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 2 | 0.0 (0–0) | 0.0 (0–0) |
| via | 2 | 95.5 (94–97) | 42.7 (37–49) |
| drop | 2 | 0.0 (0–0) | 0.0 (0–0) |

### held out, in digits

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 2 | 100.0 (100–100) | 100.0 (100–100) |
| via | 2 | 100.0 (100–100) | 100.0 (100–100) |
| drop | 2 | 100.0 (100–100) | 100.0 (100–100) |

## 2. Dropping the `via` line, products of 2 to 12 (en)

### held out, in words

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 2 | 96.3 (95–97) | 16.9 (4–30) |
| via | 2 | 89.5 (84–95) | 9.2 (9–9) |
| drop | 2 | 91.6 (88–96) | 19.5 (9–30) |

### shown in words

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 2 | 100.0 (100–100) | 100.0 (100–100) |
| via | 2 | 99.9 (100–100) | 99.9 (100–100) |
| drop | 2 | 97.8 (96–100) | 100.0 (100–100) |

### held out, via digits

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 2 | 0.0 (0–0) | 0.0 (0–0) |
| via | 2 | 96.6 (96–97) | 48.1 (43–53) |
| drop | 2 | 0.0 (0–0) | 0.0 (0–0) |

### held out, in digits

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 2 | 100.0 (100–100) | 100.0 (100–100) |
| via | 2 | 100.0 (100–100) | 100.0 (100–100) |
| drop | 2 | 100.0 (100–100) | 100.0 (100–100) |

## 3. The second test at eight times the size: 8 layers × 256, 6.4M (uk)

### held out, in words

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 1 | 97.9 | 17.4 |
| via | 1 | 90.2 | 2.5 |
| drop | 1 | 94.0 | 8.6 |

### shown in words

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 1 | 100.0 | 100.0 |
| via | 1 | 100.0 | 100.0 |
| drop | 1 | 100.0 | 100.0 |

### held out, via digits

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 1 | 0.0 | 0.0 |
| via | 1 | 89.6 | 13.5 |
| drop | 1 | 0.0 | 0.0 |

### held out, in digits

| arm | seeds | `add_small` | `mul_table` |
|---|---:|---:|---:|
| bridge | 1 | 100.0 | 100.0 |
| via | 1 | 100.0 | 98.6 |
| drop | 1 | 100.0 | 100.0 |
