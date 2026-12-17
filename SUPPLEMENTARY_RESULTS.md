# Supplementary results

Full tables moved out of the paper to save space. The paper's primary metric
is duplicate-aware Recall@1 (top-1 text equals gold text), computed from the
top-1 row for every system. Sections S1, S2 and S3 below keep the rank-based
Recall@1 originally logged (credits exact score ties) and are comparable only
within each table. Correction F1 uses a validation-selected threshold.
Paired numbers come from `code/paired_analysis.py`
(`runs/paired_analysis.json`).

## S1. Architecture development, poi_library (1,656 records, 249 test queries)

No-instruction variant.

| Approach | Recall@1 | Correction F1 | Best variant |
|---|---|---|---|
| TF-IDF (char 3-5 n-gram) | 97.99 | 99.20 | n/a |
| SCRUB v1 (4L/128d, single-kernel char-CNN) | 74.30 | 86.01 | Terse Noise (F1 only) |
| SCRUB v2 (6L/256d, multi-kernel char-CNN) | 79.12 | 89.37 | Terse Noise (Recall@1 and F1) |

On russia_065, tuning batch size and early stopping raised SCRUB v2's
no-instruction Recall@1 from 53.27 to 60.80; SCRUB v3 reached 62.20 under the
same budget.

## S2. Fixed-string seven-variant instruction sweep, russia_065 (1,500 test queries)

| Variant | v3 from scratch: Recall@1 | Corr. F1 | Pretrained: Recall@1 | Corr. F1 |
|---|---|---|---|---|
| No Instruction | 60.47 | 87.63 | 81.80 | 96.13 |
| Generic Retrieval | 63.87 | 88.67 | 82.00 | 95.63 |
| Generic Noisy | 62.80 | 88.69 | 81.73 | 95.86 |
| Terse Noise | 63.67 | 89.14 | 80.33 | 95.50 |
| Specific Noise | 61.00 | 88.30 | 81.07 | 95.38 |
| Domain-Grounded Noise | 61.47 | 88.53 | 80.00 | 94.78 |
| Verbose Noise | 62.20 | 87.57 | 49.53 | 75.88 |

The highest Recall@1 in each column is a test-selected maximum; the paper uses
the No Instruction row as the primary comparison.

## S3. Paired intervals for Record-Specific vs. No Instruction (SCRUB v3, russia_065)

Wald interval for the paired difference in Recall@1 from the discordant
counts `b` (only Record-Specific correct) and `c` (only No Instruction
correct) over `n = 1500` queries:
`d = (b - c) / n`, half-width `1.96 * sqrt(b + c - (b - c)^2 / n) / n`.
McNemar uses the continuity-corrected `chi2 = (|b - c| - 1)^2 / (b + c)`.

| Seed | correct (Specific / None) | b / c | d (points) | 95% interval | chi2 | p |
|---|---|---|---|---|---|---|
| 42 | 967 / 961 | 133 / 127 | +0.40 | [-1.71, +2.51] | 0.096 | 0.756 |
| 123 | 969 / 966 | 128 / 125 | +0.20 | [-1.88, +2.28] | 0.016 | 0.900 |

## S4. Overlap of the Record-Shuffled control with the true labels

`code/shuffle_overlap.py` compares each test row's corruption-type set with
the set of the row whose instruction it receives (russia_065, 1,500 test rows).

| Seed | identical set | partial overlap | disjoint |
|---|---|---|---|
| 42 | 12.3% | 87.3% | 0.4% |
| 123 | 12.2% | 87.8% | 0.0% |

## S5. Strict row-index Recall@1 (top-1 row must be the gold row), russia_065

Same runs and test queries as the paper's Table 5. Paired lead of the
pretrained encoder over TF-IDF, with 95% Wald intervals (all McNemar p < 0.001).

| Protocol | TF-IDF | Frozen | SCRUB v3 | Pretrained | Pretrained - TF-IDF |
|---|---|---|---|---|---|
| random, seed 42 | 66.87 | 45.13 | 61.00 | 74.60 | +7.73 [+5.50, +9.97] |
| random, seed 123 | 69.00 | 44.80 | 61.27 | 73.73 | +4.73 [+2.42, +7.05] |
| grouped, seed 42 | 68.33 | 44.93 | 58.20 | 74.53 | +6.20 [+3.79, +8.61] |
| grouped, seed 123 | 67.91 | 43.76 | 60.64 | 73.52 | +5.60 [+3.20, +8.01] |

## S6. Record-specific family, duplicate-aware paired differences (random split)

Difference in duplicate-aware Recall@1 (points), 95% interval, McNemar p.

| Comparison | seed 42 | seed 123 |
|---|---|---|
| Generic Retrieval - None | -0.53 [-2.25, +1.18], p=0.59 | +0.07 [-1.63, +1.77], p=1.00 |
| Record-Specific - None | -0.33 [-2.11, +1.44], p=0.77 | -0.20 [-1.92, +1.52], p=0.88 |
| Record-Shuffled - None | -0.20 [-1.96, +1.56], p=0.88 | -1.20 [-2.89, +0.49], p=0.19 |
| Record-Nonsense - None | +0.87 [-0.96, +2.69], p=0.39 | +0.40 [-1.25, +2.05], p=0.69 |
| Record-Shuffled - Record-Specific | +0.13 [-1.71, +1.97], p=0.94 | -1.00 [-2.80, +0.80], p=0.31 |
| Record-Nonsense - Record-Specific | +1.20 [-0.66, +3.06], p=0.23 | +0.60 [-1.03, +2.23], p=0.52 |

## S7. Matched initialization pair and frozen baseline (random split, seed 42)

| Comparison | duplicate-aware difference (points) | 95% interval | p |
|---|---|---|---|
| Pretrained matched (batch 4) - random-init matched | +12.87 | [+10.46, +15.27] | <0.001 |
| Pretrained matched (batch 4) - TF-IDF | +7.13 | [+4.79, +9.48] | <0.001 |
| Pretrained (batch 8) - frozen DistilBERT | +35.40 | [+32.72, +38.08] | <0.001 |

Split leakage (`code/check_split.py`): random split, test rows whose clean text
is in train = 333 (seed 42), 326 (seed 123); grouped split = 0 for both seeds.
Seeds give different test sets (206 of 1,500 test queries coincide).

## S8. Instruction texts (full) and per-type clauses

Word counts use `tokenizer.split_words`. Fixed strings are in
`code/instructions.py` (`INSTRUCTION_BANK`): none (0), generic_retrieval (10),
generic_noisy (15), noise_terse (15), noise_specific (49), noise_domain (82),
noise_verbose (128), record_nonsense (49). Record-Specific / Record-Shuffled
(39-96 words, mean 53.5 over the 10,000 russia_065 records) use the template
"Represent this corrupted address record for retrieving its clean canonical
version. In this record specifically: <clauses joined by '; '>. Ignore these
artifacts and represent only the underlying real-world location:" with one
clause per labelled type (`NOISE_TYPE_PHRASES`): emptied, value error, case,
whitespace, punctuation, code substitution, abbreviation, token drop.

Share of the 10,000 russia_065 records carrying each type: emptied 99.5%,
value error 65.7%, token drop 29.0%, case 23.1%, abbreviation 19.5%, code
substitution 11.4%, punctuation 3.2%, whitespace 2.3% (mean 2.54 types per
record).

## S9. Per-record instructions on the pretrained encoder (random split, seeds 42 and 123)

Runs `pre_perrecord_s{42,123}/{record_specific,record_shuffled,record_nonsense}`
(batch 8, lr 2e-5, early stopping patience 10 evals every 200 steps, min_delta
0.001; same settings as the no-instruction pretrained runs
`ablation_russia_065_pretrained/none` (seed 42) and
`ablation_russia_065_pretrained_full7/none` (seed 123)). The seed-42
Record-Specific run stopped on a GPU out-of-memory error ~3 evaluations before
early stopping; its best-validation checkpoint (val R@1 78.4%) was evaluated.
The other five runs were resumed from checkpoints after GPU faults (at most 200
steps repeated, early-stopping count restored) and all ended by early stopping.

| Condition | Dup-aware R@1 (42 / 123) | Strict R@1 (42 / 123) | Corr. F1 (42 / 123) |
|---|---|---|---|
| None | 87.13 / 89.40 | 74.60 / 73.73 | 95.29 / 96.13 |
| Record-Nonsense | 88.00 / 87.33 | 74.47 / 73.27 | 95.52 / 95.25 |
| Record-Shuffled | 85.53 / 86.00 | 72.60 / 72.27 | 94.17 / 94.46 |
| Record-Specific | 86.33 / 87.27 | 73.20 / 73.20 | 94.94 / 94.96 |

Paired differences (McNemar with continuity correction, Wald 95% interval),
duplicate-aware; Holm over these ten comparisons:

| Comparison | Seed 42 | Seed 123 |
|---|---|---|
| Specific - None | -0.80 [-2.03, +0.43], p = 0.24 (Holm 0.85) | -2.13 [-3.35, -0.91], p = 0.001 (Holm 0.008) |
| Shuffled - None | -1.60 [-2.99, -0.21], p = 0.031 (Holm 0.19) | -3.40 [-4.77, -2.03], p < 0.001 (Holm < 0.001) |
| Nonsense - None | +0.87 [-0.39, +2.13], p = 0.21 (Holm 0.85) | -2.07 [-3.18, -0.96], p < 0.001 (Holm 0.004) |
| Specific - Shuffled | +0.80 [-0.54, +2.14], p = 0.29 (Holm 0.85) | +1.27 [-0.07, +2.60], p = 0.079 (Holm 0.39) |
| Specific - Nonsense | -1.67 [-3.00, -0.33], p = 0.019 (Holm 0.13) | -0.07 [-1.18, +1.05], p = 1.00 (Holm 1.00) |

Strict scoring, vs None: Specific -1.40 (p = 0.16) / -0.53 (p = 0.62);
Shuffled -2.00 (p = 0.045) / -1.47 (p = 0.16); Nonsense -0.13 (p = 0.94) /
-0.47 (p = 0.67).

Record-Specific is never above No Instruction or the length-matched
Record-Nonsense control; on seed 123 every per-record prefix costs 2.1 to 3.4
duplicate-aware points (0.5 to 1.5 strict, not significant).
