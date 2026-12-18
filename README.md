**Silent Failures**  
by Anuj Gupta

# KitNET trains on one row more than the window you ask for

Two rows decide whether the published detector looks like a working detector or like noise. Neither the paper nor the released code pins which two.

KitNET is the core of Kitsune, from Mirsky, Doitshman, Elovici and Shabtai, NDSS 2018 (doi:10.14722/ndss.2018.23204, arXiv:1802.09089). The code is ymirsky/Kitsune-py. The paper says every algorithm was trained on the first million packets of each capture and then executed on the remainder, and Table III gives the split per capture. The data is the nine-capture Kitsune set released with it.

## The training stop is one row late

One comparison decides when training ends:

```python
# KitNET/KitNET.py, KitNET.process
if self.n_trained > self.FM_grace_period + self.AD_grace_period:
    return self.execute(x)
else:
    self.train(x)
```

`n_trained` starts at zero and counts rows. With a grace split of 5,000 + 95,000, rows train while `n_trained` runs from 0 to 100,000, which is 100,001 rows. Ask for a 100,000-row window and the model is trained on 100,001. It is `>` where `>=` would train exactly the window.

The paper gives a count of packets, not a rule for the last row. The shipped loop resolves that only for the way you happen to feed it the file, and nothing in the repository records which resolution the published numbers used.

## Two rows, same data

The measurement uses active_wiretap, 115 features, grace 5,000 + 95,000, and the same 70,000 scored rows: file rows 1,230,001 to 1,300,000, all benign under the shipped labels. The only difference is where the last two training rows come from.

| | pinned: file rows 1 to 100,001 | unpinned: file rows 1 to 99,999, then 999,999 and 1,000,000 |
| --- | --- | --- |
| benign median score | 0.4745 | 0.0310 |
| share of those rows above the fixed threshold 0.09561 | 94.66% | 0.20% |
| block AUC | 0.282 | 0.711 |

15.3 times on the median. 0.20% against 94.66% on how often benign packets cross the threshold. 0.711 against 0.282 on ranking. Same data, same model code, same scored rows.

Why two rows are enough: each autoencoder normalises every feature by the running minimum and maximum it has seen in training, then moves its weights by gradient descent on that normalised input. A row whose values sit outside the range learned so far normalises to a large number and moves the weights hard. Which rows land in the last two training slots moves the numbers more than the length of the training window does.

The two runs differ in two row indices, and every run of the audit prints the first and last row that trained, so a reader can see which variant produced which column.

Which variant you get depends on how the file is fed. A single contiguous pass puts the rows that follow the window into those slots. A windowed read that skips from the training prefix to a scored block fills them with the block's first rows. Both are ordinary ways to drive the same loop, and on the same packets they disagree by a factor of 15.

Both variants train on 100,001 rows, against the paper's 1,000,000. Whether two rows move a model trained on a million the same way was not measured.

## Three pre-registered thresholds, and none that both holds a rate and detects

Each scheme was written down with its parameters fixed before it was run, on 17 December 2026 at 12:10 and 15:05 IST. No parameter was changed after the numbers were seen. The scored block is the same for all three: 300,000 packets before the onset of the attack and 150,000 after it, contiguous. The model is identical in all three columns. Only the way the threshold is set differs. Every scheme targets a 1 percent false-positive rate.

Each cell below is benign false-positive rate / detection rate on that block.

| capture | fixed, from 50,000 rows | causal rolling 99th percentile | static, from 100,000 benign rows | block AUC |
| --- | --- | --- | --- | --- |
| active_wiretap | 92.37% / 100.00% | 0.86% / 3.97% | excluded by the pre-registration | 0.282 |
| arp_mitm | 98.56% / 99.93% | 4.24% / 2.65% | 92.85% / 99.90% | 0.766 |
| fuzzing | 99.78% / 100.00% | 1.56% / 1.15% | excluded by the pre-registration | 0.302 |
| os_scan | 17.27% / 100.00% | 6.67% / 23.27% | 16.31% / 99.85% | 0.914 |
| ssdp_flood | 91.78% / 100.00% | 1.53% / 63.67% | 41.85% / 100.00% | 1.000 |
| ssl_renegotiation | withdrawn | withdrawn | withdrawn | 0.932 |
| syn_dos | 90.48% / 100.00% | 3.52% / 7.03% | 59.01% / 100.00% | 0.705 |
| video_injection | 99.72% / 100.00% | 0.97% / 2.60% | not measured | 0.494 |

The three schemes, plainly:

- Fixed. A threshold set from 50,000 rows and then held fires on 17.27% to 99.78% of benign packets later in the same capture.
- Static. A threshold set once from 100,000 clean benign rows and then held fires on 16.31% to 92.85% of them. That is the operating point the paper's own protocol implies, and it does not fix the problem either.
- Rolling. A causal 99th percentile of the last 20,000 scores, recomputed every 500 rows, with no labels and no future packets, holds the benign rate at 0.86% to 6.67% on all eight captures. Detection at that rate is 1.15% to 63.67%, and five of the seven captures that keep their numbers sit under 10%.

The cause is the same in every column. Benign traffic scores higher later in a capture than it did during the benign run. On arp_mitm the median goes from 0.10 in the benign run to 0.68 in the block, a factor of 6.8, and no cut set from the first number holds the rate in the second. Across the eight captures, benign traffic in the evaluation window scores 3.0 to 13.1 times above the calibration median.

There is no operating point in between that gives both. At a held 1 percent false-positive rate the detection is 2.65% on arp_mitm, 23.27% on os_scan, 63.67% on ssdp_flood, 7.03% on syn_dos. At a detection rate above 99 percent the false-positive rate is 16.31% to 92.85%. A detector that alerts on 92.85 percent of benign traffic detects everything by construction.

ssdp_flood is the exception and stays the exception. It is the one capture where the score separates the attack cleanly (block AUC 1.000) and the only one where a held rate and a useful detection coexist, at 1.53% false positives and 63.67% detection with the rolling threshold.

## ssl_renegotiation: the threshold numbers are withdrawn

The middle of that capture's score distribution is ordinary: the block's median score at 5, 50 and 95 percent of its length is 0.165, 0.152 and 0.156. But the rolling threshold on the same capture ends the block at 1.455e12. A threshold that large with a median that ordinary means a handful of rows carry astronomically large scores, because KitNET normalises by the range it saw in training and any packet outside that range is scored on an unbounded scale.

The 1.42 percent that the rolling method reports there is a rate against a number in the trillions, set by a few extreme rows. It is not a comparable operating point, so ssl_renegotiation's threshold numbers are withdrawn from every claim about operating points above and are not counted in the ranges. Its block AUC of 0.932 stands, because ranking does not depend on the scale.

## What this does not establish

- mirai is not measured. Its file in the archive has 764,137 rows and every row has 116 columns where the other eight have 115, and its labels file yields no benign and no malicious rows under the parser that works for the other eight. It is reported as not measured, not forced.
- video_injection is not measured under the static threshold. That run was cut before it finished. It is measured under the other two, at 99.72% false positives and 100% detection fixed, and 0.97% and 2.60% rolling, with a block AUC of 0.494.
- The active_wiretap AUC gap is unexplained. The paper's Figure 9 puts Wiretap at about 0.88 for m=10 and 0.90 for m=1. Our closest replication of the stated protocol, training on the first 1,000,000 packets and executing on the rest, gives 0.35, and the contemporaneous block gives 0.28 to 0.34. We do not know why. Candidates that were not tested: their C++ implementation, their exact grace split, and the population their AUC draws benign instances from. The paper does not state that population, and no released code computes AUC, so this work makes no claim that their number is wrong. It says what was measured, on which protocol, and where the two differ.
- The operating-point results are measured on a model trained on 100,001 rows, not on the paper's 1,000,000. On active_wiretap the benign drift that breaks the fixed thresholds largely disappears at the paper's training length: the benign score medians of the three late blocks become 0.165, 0.173 and 0.178, a ratio of 1.03 against 11.0 at the short window, and the attack's contemporaneous AUC moves from 0.3558 to 0.2854. All three operating points at that training length were not measured, and the threshold failure may not appear there.
- The feature count is not the one the paper describes. The paper counts 115 features and the shipped extractor emits 100. The audit ran both: restoring the missing block changes AUC by a mean absolute 0.013 with no consistent sign, and on os_scan and ssdp_flood the two agree to six decimal places. The mismatch is already public as issue 12.
- The detector scores the archive's 115-column CSV, not raw packets. A live interface needs the paper's packet-to-feature step, which was not rebuilt here, so the one-command claim stops at a capture in this format.
- The score scale is unbounded and not comparable across captures. The rolling threshold ends the ssl_renegotiation block at 1.455e12 and the active_wiretap block at 0.4394. An alert means the score is high for its own capture, nothing more.
- The labels are not a step function. After the first malicious row there are 978,689 rows in this capture and 55,473 of them are labelled benign, so detection is measured over labelled attack packets, not over everything after the onset. The scored block is 307,318 benign rows and 142,682 attack rows.
- The static threshold column was measured in one pass on 17 December 2026 and was not re-run for this write-up. Every other number in the table was re-measured against the shipped scripts on the same day.
- Below 100,000 training rows the model is unusable, because some features never vary and the normalisation ranges collapse. Measured on this archive: scores reach 1e46 at 3,000 training rows and 2e19 at 12,000, both with zero usable alerts. The shipped detector refuses to go below 100,000 for that reason.

## What a reimplementation should pin

If you build this detector, write these down and put them next to every number you publish:

1. The rows that train the model, as row indices of the file, not as a count.
2. The grace split, FM and AD separately, because the row at which the feature map is instantiated depends on it.
3. The feature count, 100 as the code emits or 115 as the paper describes, and the window the normalisation ranges are learned from.
4. The population the AUC draws its benign instances from, per capture. On this data the same attack packets score between 0.29 and 0.95 depending only on which benign block they are compared against.
5. The training length, since drift and the threshold behaviour both move with it.

The boundary itself is a two-line change, and it takes both lines:

```python
# 1. KitNET.process: make the stop explicit.
if self.n_trained >= self.FM_grace_period + self.AD_grace_period:   # was >
    return self.execute(x)

# 2. the driver: stop feeding extra rows into training.
--warm 0        # was --warm 2 in kitsune_detect.py, WARM 0 instead of WARM 2 in audit3.py
```

Changing only one of them moves the boundary by one row in the other direction. After both, exactly `FM_grace_period + AD_grace_period` rows train and the first scored row is the next one in the file. Print the training row count and the first and last training row index on every run, so a reader can see the boundary instead of inferring it.

## Reproduce

```bash
# 1. The comparison, without any data.
curl -sL https://raw.githubusercontent.com/ymirsky/Kitsune-py/master/KitNET/KitNET.py \
  | grep -n "n_trained >"

# 2. The two-row measurement. One capture is enough.
#    active_wiretap's CSV and labels from the UCI release (dataset 516) in a directory DIR.
python3 audit3.py --dir DIR --only active_wiretap              # pinned: file rows 1 to 100,001
sed 's/i>=train+WARM/i>=train-1/' audit3.py > audit3_unpinned.py
python3 audit3_unpinned.py --dir DIR --only active_wiretap     # unpinned: 1 to 99,999, then 999,999 and 1,000,000
# each prints train_rows (first, last, count), the benign median and false-positive
# rate on the 70,000-row window, and the block AUC

# 3. The fixed and rolling columns for any capture.
python3 audit3.py --dir DIR --only arp_mitm

# 4. The static threshold column.
python3 static.py arp_mitm os_scan ssdp_flood syn_dos

# 5. The detector on one capture, from row 100,000 for 12,000 rows.
python3 kitsune_detect.py --csv DIR/active_wiretap_dataset.csv.gz --start 100000 --max-rows 112000
```

Needs Python 3, numpy, and scipy for the audit script. No GPU, no network, no accounts. One capture is enough for the boundary measurement. The full three-table run needs all eight and takes hours on one core.

## Upstream state

- Issue 12, open since 6 January 2021: the code's feature count does not match the paper's.
- Issue 17, open since 9 December 2021: a reader reports that the clean period is not the first million packets, and puts SSDP's change at about 2,621,185 packets, against 2,613,443 in the shipped labels.
- Issue 39, open since 2 June 2026: mirai in the UCI release is much smaller than the paper's setup.
- No report in the repository's issue list addresses the training boundary. The closest, issue 24, asks whether the model keeps training, not which row it stops on.
- The comparison in `process` is still `>` in master.

Checked 17 December 2026.
