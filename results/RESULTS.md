# Results — controlled comparison of spatial information for SAR flood mapping

Produced from scratch on 1 November 2026 by the code in this folder: data
downloaded by `get_sen1floods11.py`, elevation built by `get_dem.py`, methods in
`floodmap/`, run by `step1`–`step9`. Three seeds (0, 1, 2) for every method. All CSVs are in
`results/combined/` (seed-combined), `results/seed<s>/` (per seed) and
`results/baselines/` (baselines and U-Net, sections 7–8).

> **Read sections 9-12 first.** They change the conclusions of sections 1-8. The
> classifiers are trained class-balanced and over-predict water, so at threshold
> 0.5 anything that removes water raises IoU. Sections 1-8 compare spatial models at
> threshold 0.5. A tuned threshold alone (U1t, 0.579) beats U5 (0.546), so U5 is
> not the best method. The fair comparison, with the threshold tuned for every
> method, is section 11.

## Setup

| Item | Value |
|---|---|
| Data | Sen1Floods11 hand-labelled: 446 chips, 11 events; 440 chips have usable pixels (Ghana ×5 and Paraguay ×1 are empty) |
| Elevation | Copernicus GLO-30, bilinear onto each chip's 10 m grid; all 446 chips fully covered |
| Valid pixel | labelled, with finite VV, VH and elevation |
| Classifier | HistGradientBoosting (defaults), ≤ 12,000 pixels per training chip, classes weighted equally |
| Protocol | Leave-one-event-out over all 11 events |
| Tuning | One strength parameter per spatial model, tuned in each fold by **inner leave-one-event-out over the 10 training events** (each training event labelled by a classifier that saw neither it nor the test event). β ∈ {0.25 … 32} for MRF, λ ∈ {0.5 … 64} for the contour tree |
| Metric | Water-class IoU, pooled over each held-out event's pixels, averaged over the 11 events with equal weight. AW = all valid pixels; FW = excluding JRC permanent water |

| Method | Classifier input | Spatial model |
|---|---|---|
| M1 | VV, VH | none |
| M2 | VV, VH | MRF (Potts, 4-neighbour), ICM |
| M3 | VV, VH, relative elevation | none |
| M4 | VV, VH, relative elevation | MRF, ICM |
| M5 | VV, VH | Hidden Markov contour tree on GLO-30, exact max-sum |

## 1. Headline (mean IoU over 11 held-out events)

| Method | All water | Flood water | Seed range (AW) |
|---|---|---|---|
| M1 | 0.445 | 0.358 | 0.444–0.445 |
| M2 | 0.470 | 0.381 | 0.469–0.470 |
| M3 | 0.476 | 0.391 | 0.476–0.476 |
| M4 | 0.492 | 0.406 | 0.492–0.492 |
| M5 | **0.515** | **0.408** | 0.515–0.516 |

Seeds change these means by at most 0.0006. Differences between methods are
not sampling noise; whether they generalise across events is section 2.

## 2. Paired comparisons (event IoUs averaged over seeds)

| Comparison | Isolates | Wins / 11 | Mean ΔIoU (AW) | Wilcoxon p |
|---|---|---|---|---|
| M2 vs M1 | neighbour smoothing | 11 | +0.025 | 0.001 |
| M3 vs M1 | elevation as a feature | 9 | +0.031 | 0.123 |
| M4 vs M3 | smoothing on top of elevation | 11 | +0.016 | 0.001 |
| M5 vs M2 | flow structure vs smoothing | **6** | +0.046 | **0.206** |
| M5 vs M1 | contour tree vs baseline | 9 | +0.071 | 0.010 |

Smoothing helps every event. The contour tree's average lead over smoothing is
real but **not consistent across events**: it wins 6 of 11.

## 3. The relief dependence

**Across events.** Gain M5 − M2 vs the event's median chip relief: Spearman
ρ = 0.84, p = 0.001 (identical in all three seeds).

| Event | Median relief (m) | M2 | M5 | M5 − M2 |
|---|---|---|---|---|
| Somalia | 3.9 | 0.131 | 0.114 | −0.017 |
| Pakistan | 4.5 | 0.159 | 0.155 | −0.004 |
| Bolivia | 5.9 | 0.704 | 0.682 | −0.022 |
| Paraguay | 11.3 | 0.438 | 0.447 | +0.010 |
| India | 14.5 | 0.528 | 0.503 | −0.025 |
| Mekong | 23.2 | 0.810 | 0.809 | −0.001 |
| Ghana | 24.8 | 0.509 | 0.551 | +0.042 |
| Sri-Lanka | 31.9 | 0.548 | 0.665 | +0.117 |
| USA | 39.4 | 0.187 | 0.362 | +0.175 |
| Nigeria | 51.0 | 0.670 | 0.722 | +0.052 |
| Spain | 55.3 | 0.481 | 0.658 | +0.177 |

**By chip relief** (440 chips, counts pooled over seeds, 95% chip-bootstrap CI):

| Relief (m) | Chips | M5 − M2 | 95% CI |
|---|---|---|---|
| 0–2 | 19 | −0.023 | [−0.082, 0.027] |
| 2–3 | 14 | −0.015 | [−0.050, 0.029] |
| 3–4 | 14 | −0.008 | [−0.048, 0.034] |
| 4–5 | 9 | −0.070 | [−0.132, 0.014] |
| 5–7 | 20 | +0.036 | [−0.017, 0.093] |
| 7–10 | 43 | −0.005 | [−0.039, 0.032] |
| 10–15 | 34 | +0.001 | [−0.036, 0.048] |
| 15–25 | 66 | +0.091 | [0.040, 0.145] |
| 25–50 | 115 | +0.127 | [0.079, 0.181] |
| ≥ 50 | 106 | +0.144 | [0.089, 0.200] |

Below 5 m the contour tree is worse in every bin, but each bin's interval
includes zero. Between 5 and 15 m the two are level. Above 15 m the contour
tree is clearly better. **The transition is a zone from about 5 to 15 m, not a
sharp threshold.**

**Inside single events** (chips < 5 m vs ≥ 5 m of the same flood, seed 0):

| Event | Flat chips | Steep chips | M5 − M2 flat | M5 − M2 steep |
|---|---|---|---|---|
| Bolivia | 3 | 12 | −0.048 | +0.000 |
| Pakistan | 16 | 12 | −0.023 | +0.007 |
| Paraguay | 15 | 51 | −0.090 | +0.074 |
| Somalia | 14 | 12 | −0.016 | −0.012 |
| Spain | 4 | 26 | +0.012 | +0.202 |

In every event with both kinds of chips, the steep chips favour the contour tree
more than the flat chips of the same flood. The effect is not just a
difference between events.

**Controlling for confounders.** Per-chip gain M5 − M2 regressed on
log₁₀(relief), water fraction and permanent-water fraction, with event as a
random intercept (or as fixed effects):

| Term | Coefficient | p |
|---|---|---|
| log₁₀ relief | +0.040 per decade | < 0.001 (all seeds, both models) |
| water fraction | +0.009 to +0.021 | 0.55–0.79 |
| permanent-water fraction | +0.07 to +0.09 | 0.12–0.20 |

Relief remains significant after water fraction, permanent-water fraction and
event identity are held fixed; those covariates do not explain the gain.

## 4. Relief gate (M5 where chip relief ≥ τ, M2 elsewhere)

| Variant | Mean IoU (11 events) |
|---|---|
| M2 | 0.470 |
| M5 | 0.515 |
| Gate, τ learned leave-one-event-out | 0.523 (τ = 5.0 m in 10 of 11 folds, 4.75 m in 1) |
| Gate, τ = 4 m fixed a priori (GLO-30 LE90 accuracy) | 0.521 |

The gate recovers the flat events where the contour tree loses (Pakistan
0.155 → 0.173, Paraguay 0.447 → 0.482, Somalia 0.114 → 0.125) at no cost on
steep events. Its mean gain over M5 (+0.007) is below one IoU point.

## 5. Spatial premise

Moran's I of the M1 error map (8 neighbours, 999 permutations) is positive and
significant (p ≤ 0.05) on **all 440** usable chips; mean I per event 0.36–0.65.

## 6. Notes for the methods section

- **Tuning stability.** MRF chose β = 8 in most folds. The contour tree's λ
  varied between 2 and 64, but validation IoU is flat from λ = 8 upward
  (differences ≤ 0.001), so the choice barely matters except for USA (λ = 2).
- **Fairness of the M5 vs M2 comparison.** Both models take the same evidence
  (classifier log-odds) and have exactly one tuned parameter; the class prior
  is fixed at 0.5, matching the class-balanced classifier.
- **Correctness checks** (`tests/test_spatial.py`): contour-tree max-sum equals
  brute force on 300 random terrains including tied elevations; the join tree
  has one top node and every node one child; ICM never raises the MRF energy.
- **Earlier design, superseded.** A first pass tuned on two randomly drawn
  training events per fold. The tuned λ then swung with the draw (1–32) and M5
  scored 0.507; inner leave-one-event-out replaced it.
- **Elevation and split experiments.** FABDEM swap, synthetic DEM noise and
  official-split numbers are in sections 9, 10 and 12.

## 7. Baselines (step 6, three seeds)

| Baseline | What it is |
|---|---|
| OTSU | No training: per chip, Otsu's threshold on VH (dB); water below it |
| OTSU+HAND | OTSU with pixels more than 15 m above the nearest drainage set dry (the operational exclusion mask) |
| M1+HAND, M2+HAND | M1 and M2 (with its tuned β) under the same 15 m HAND mask |
| M3-HAND | M3 with HAND as the third feature in place of relative elevation |

HAND is ASF's Global 30 m HAND, derived from GLO-30, resampled like the DEM.

| Method | All water | Flood water |
|---|---|---|
| OTSU | 0.224 | 0.177 |
| OTSU+HAND | 0.239 | 0.189 |
| M1 | 0.445 | 0.358 |
| M1+HAND | 0.454 | 0.366 |
| M3-HAND | 0.461 | 0.374 |
| M2 | 0.470 | 0.381 |
| M3 | 0.476 | 0.391 |
| M2+HAND | 0.477 | 0.388 |
| M5 | 0.515 | 0.408 |

| Comparison | Wins / 11 | Mean ΔIoU | Wilcoxon p |
|---|---|---|---|
| M1 vs OTSU | 11 | +0.220 | 0.001 |
| M2+HAND vs M2 | 10 | +0.008 | 0.002 |
| M3 vs M3-HAND | 7 | +0.015 | 0.320 |
| M5 vs M2+HAND | 5 | +0.038 | 0.365 |

The trained classifier beats the untrained threshold on every event. The HAND
mask helps almost every event, but only by under one IoU point. Relative
elevation is at least as useful a feature as HAND. Against the strongest
operational-style baseline (smoothing plus HAND mask), the contour tree keeps
its average lead but again wins only about half the events, the steep ones.

## 8. U-Net classifier (steps 7–8, three seeds)

U1 is a 4-level U-Net (base width 32) on standardised VV, VH and a valid-pixel
flag. It is trained for a fixed 3,000 steps of 16 random 256 × 256 crops
(flips, rotations, AdamW, one-cycle schedule, bf16) with class-balanced BCE,
so its probability plugs into the same MRF (U2) and contour tree (U5). Tuning is
the same inner leave-one-event-out, using 55 pair U-Nets trained on 9 events.
That is 66 U-Nets per seed and 198 in all, about 5 minutes each on an
RTX PRO 2000 laptop GPU.

Event IoUs averaged over the three seeds:

| Event | Median relief (m) | M2 | M5 | U1 | U2 | U5 | U5 − U2 |
|---|---|---|---|---|---|---|---|
| Somalia | 3.9 | 0.131 | 0.114 | 0.234 | 0.234 | 0.241 | +0.007 |
| Pakistan | 4.5 | 0.159 | 0.155 | 0.193 | 0.193 | 0.219 | +0.026 |
| Bolivia | 5.9 | 0.704 | 0.682 | 0.653 | 0.654 | 0.668 | +0.014 |
| Paraguay | 11.3 | 0.438 | 0.447 | 0.454 | 0.454 | 0.480 | +0.026 |
| India | 14.5 | 0.528 | 0.503 | 0.457 | 0.457 | 0.478 | +0.021 |
| Mekong | 23.2 | 0.810 | 0.809 | 0.739 | 0.739 | 0.747 | +0.008 |
| Ghana | 24.8 | 0.509 | 0.551 | 0.639 | 0.639 | 0.621 | −0.018 |
| Sri-Lanka | 31.9 | 0.548 | 0.665 | 0.552 | 0.552 | 0.585 | +0.033 |
| USA | 39.4 | 0.187 | 0.362 | 0.445 | 0.446 | 0.505 | +0.059 |
| Nigeria | 51.0 | 0.670 | 0.722 | 0.814 | 0.814 | 0.798 | −0.016 |
| Spain | 55.3 | 0.481 | 0.658 | 0.616 | 0.617 | 0.660 | +0.043 |
| **Mean** | | 0.470 | 0.515 | 0.527 | 0.527 | **0.546** | +0.018 |

Flood water only: U1 0.445, U2 0.446, U5 0.459.

| Seed | U1 | U2 | U5 | U5 − U2 | Wins / 11 | Wilcoxon p |
|---|---|---|---|---|---|---|
| 0 | 0.526 | 0.526 | 0.544 | +0.019 | 9 | 0.054 |
| 1 | 0.525 | 0.526 | 0.543 | +0.017 | 9 | 0.067 |
| 2 | 0.530 | 0.530 | 0.549 | +0.019 | 9 | 0.010 |

Seed changes the mean by ≤ 0.005, but single events move by up to 0.04 (USA U1
0.412–0.473), much more than gradient boosting (≤ 0.0006).

| Comparison (seed-averaged) | Wins / 11 | Mean ΔIoU | Wilcoxon p |
|---|---|---|---|
| U1 vs M1 (U-Net vs boosting) | 8 | +0.082 | 0.067 |
| U2 vs U1 (smoothing on U-Net) | 10 | +0.000 | 0.005 |
| U5 vs U2 (contour tree vs smoothing) | 9 | +0.018 | 0.032 |
| U5 vs M5 | 7 | +0.030 | 0.240 |
| Gate U2/U5 (τ = 4 m) vs U5 | 4 | −0.000 | 0.938 |

**Smoothing does nothing for the U-Net.** Its output is already spatially
coherent: U2 equals U1 to three decimals in every seed (consistent, so
"significant", but +0.0003). β was mostly 2.

**The contour tree helps the U-Net consistently but modestly.** U5 beats U2 on
the same 9 of 11 events in every seed (+0.018, p = 0.032 seed-averaged); it
loses on Ghana and Nigeria, two steep events where the U-Net is already strong
(0.64, 0.81). λ was 1 or 2 in every fold, a weaker constraint than with
boosting.

**Relief dependence with the U-Net: weak.**

| Relief (m) | Chips | M5 − M2 | U5 − U2 | U5 − U2 95% CI |
|---|---|---|---|---|
| 0–2 | 19 | −0.023 | +0.005 | [−0.017, 0.027] |
| 2–3 | 14 | −0.015 | +0.010 | [−0.013, 0.040] |
| 3–4 | 14 | −0.008 | +0.014 | [−0.013, 0.057] |
| 4–5 | 9 | −0.070 | −0.013 | [−0.037, 0.029] |
| 5–7 | 20 | +0.036 | +0.022 | [0.001, 0.053] |
| 7–10 | 43 | −0.005 | +0.019 | [0.010, 0.031] |
| 10–15 | 34 | +0.001 | +0.008 | [−0.008, 0.030] |
| 15–25 | 66 | +0.091 | +0.023 | [0.007, 0.041] |
| 25–50 | 115 | +0.127 | +0.046 | [0.033, 0.059] |
| ≥ 50 | 106 | +0.144 | +0.071 | [0.044, 0.097] |

- **Flat chips (< 5 m): no loss.** With the U-Net the contour tree is neutral,
  where with boosting it leaned negative. The relief gate adds nothing (0.545 vs
  0.546; learned τ 1–4.75 m, median 1.5 m).
- **Pooled over chips, the gain is largest on the steepest ground.** Above
  25 m it is +0.05 to +0.07 with intervals clear of zero; below 5 m it is near
  zero. That is half the boosting gain on steep ground.
- **Within events: same direction.** Steep chips gain more than flat chips of
  the same flood in all 5 events with both (e.g. Paraguay −0.003 flat vs +0.050
  steep; Pakistan −0.005 vs +0.023).
- **Per-chip regression: not significant.** log₁₀ relief +0.006 per decade,
  p = 0.19 (seed-pooled counts; per seed +0.011 / +0.005 / +0.005, p = 0.04 /
  0.32 / 0.41). Boosting: +0.040, p < 0.001 in every seed. The seed-0
  significance did not replicate.
- **Across events: no correlation.** Spearman ρ = 0.27, p = 0.42 (boosting:
  0.84, p = 0.001).

**Reading.** With a strong classifier, the terrain constraint gives a small,
consistent gain (+0.018, 9 of 11 events in every seed) and never hurts on flat
ground, so no gate is needed. The gain is concentrated on the steepest ground
when pixels are pooled, and steep chips beat flat chips within every event.
But relief no longer predicts the per-chip or per-event gain significantly.
The strong relief dependence, and the flat-terrain penalty that motivates the
4 m gate, are properties of the weaker classifier: a better classifier leaves
less for the terrain to fix, and in flat areas it makes few errors the terrain
could worsen.

Figure: `results/baselines/fig_relief_gain_both_classifiers.png` (gain by
relief bin, both classifiers, three seeds, 95% chip-bootstrap CIs).

## 9. Elevation data (steps 12-13, three seeds, threshold 0.5)

M5 and U5 rerun on another elevation surface, with the strength retuned by the
same inner leave-one-event-out. Classifiers use radar only, so M2 and U2 stay the
same. Running step 3's M5 through the new code reproduced its counts exactly.

| Surface | M5 | M5 - M2 | Wins / 11 | p | U5 | U5 - U2 | Wins / 11 | p |
|---|---|---|---|---|---|---|---|---|
| GLO-30 | 0.515 | +0.046 | 6 | 0.206 | 0.546 | +0.018 | 9 | 0.032 |
| FABDEM | 0.514 | +0.044 | 7 | 0.147 | 0.547 | +0.019 | 10 | 0.007 |
| + 1 m noise, fine / broad | 0.501 / 0.502 | +0.031 / +0.033 | 8 / 8 | 0.083 / 0.123 | 0.542 / 0.543 | +0.014 / +0.016 | 9 / 9 | 0.005 / 0.010 |
| + 2 m | 0.484 / 0.477 | +0.014 / +0.008 | 8 / 7 | 0.278 / 0.465 | 0.539 / 0.540 | +0.011 / +0.013 | 9 / 9 | 0.032 / 0.032 |
| + 4 m | 0.477 / 0.486 | +0.007 / +0.016 | 7 / 7 | 0.206 / 0.083 | 0.536 / 0.538 | +0.009 / +0.011 | 8 / 8 | 0.067 / 0.042 |
| + 8 m | 0.481 / 0.484 | +0.011 / +0.014 | 7 / 7 | 0.147 / 0.123 | 0.535 / 0.537 | +0.007 / +0.010 | 7 / 8 | 0.102 / 0.083 |
| Random surface, no terrain, fine / broad | 0.478 / 0.481 | +0.008 / +0.011 | | | 0.535 / 0.537 | +0.008 / +0.010 | | |

Noise is Gaussian, added to GLO-30, correlated over about 30 m (fine) or about
300-500 m (broad); the fields are fixed per seed and chip. FABDEM V1-2 (Hawker et
al. 2022, CC BY-NC-SA 4.0) was complete on all valid pixels and differs from GLO-30
by a median 0.15-1.1 m per event.

- **FABDEM changes nothing measurable** (M5 -0.002, p = 0.90; U5 +0.001, p = 0.77).
- **The terrain signal is fragile.** At 8 m of noise the scores equal the random
  surface, so that floor is not terrain. Against that floor, 2 m of noise removes
  most of M5's terrain gain (0.515 to about 0.48) and over half of U5's.
- **These runs use threshold 0.5.** Their gains include the over-prediction
  effect of section 10. They were not repeated with a tuned threshold.

Figure: `results/dem/fig_gain_vs_dem_noise.png`.

## 10. Controls with no terrain (step 14, three seeds)

| Method | Precision | Recall | IoU AW | IoU FW |
|---|---|---|---|---|
| M1 | 0.521 | 0.771 | 0.445 | 0.358 |
| M1t (tuned threshold, median 0.70) | 0.631 | 0.673 | 0.478 | 0.376 |
| U1 | 0.563 | 0.875 | 0.527 | 0.445 |
| U1t (tuned threshold, median 0.75) | 0.706 | 0.749 | 0.579 | 0.486 |
| U5 (threshold 0.5) | 0.596 | 0.846 | 0.546 | 0.459 |

- U1t beats U1 by +0.053 (8 of 11, p = 0.024) and beats U5 by +0.034 (U5 wins 2 of
  11, p = 0.042).
- On a random surface the contour tree still gains at threshold 0.5 (U5 +0.008 to
  +0.010 over U1; M5 +0.033 to +0.037 over M1, 11 of 11). So part of the sections 1-8
  gain is not terrain.
- Real elevation still beats a random surface at threshold 0.5: U5 by +0.008 to
  +0.011 (9-10 of 11, p <= 0.010), from about 0 below 5 m of relief to +0.042 at
  50 m and above.

## 11. Fair comparison: threshold tuned for every method (step 15, three seeds)

The log-odds are shifted by logit(t), which equals threshold t for a classifier
alone. t and the spatial strength are tuned jointly by inner leave-one-event-out.
Precision and recall here average counts over seeds, so U1t differs from section 10
by 0.002.

| Method | Precision | Recall | IoU AW | IoU FW |
|---|---|---|---|---|
| M1t | 0.631 | 0.673 | 0.478 | 0.376 |
| M2t (+ MRF) | 0.657 | 0.674 | 0.494 | 0.388 |
| M5t, random surface | 0.679 | 0.647 | 0.496 | 0.382 |
| M5t (+ contour tree, GLO-30) | 0.715 | 0.658 | 0.535 | 0.416 |
| U1t | 0.704 | 0.749 | 0.579 | 0.486 |
| U2t (+ MRF) | 0.705 | 0.749 | 0.580 | 0.486 |
| U5t, random surface | 0.705 | 0.734 | 0.571 | 0.472 |
| **U5t (+ contour tree, GLO-30)** | 0.718 | 0.751 | **0.590** | **0.492** |

| Comparison | Wins / 11 | Mean dIoU | Wilcoxon p | Relief rho (p) |
|---|---|---|---|---|
| M5t vs M2t | 8 | +0.041 | **0.024** | 0.66 (0.029) |
| M5t vs M1t | 10 | +0.058 | 0.003 | 0.66 (0.029) |
| M5t vs random surface | 9 | +0.039 | 0.010 | 0.53 (0.096) |
| U5t vs U2t | 7 | +0.011 | **0.083** | -0.04 (0.92) |
| U5t vs U1t | 7 | +0.011 | 0.083 | -0.10 (0.77) |
| U5t vs random surface | 10 | +0.019 | 0.002 | 0.08 (0.81) |
| Random surface vs U1t | 3 | -0.008 | 0.032 | |
| U5t vs M5t | 9 | +0.055 | 0.042 | |

Gain by chip relief (counts pooled over seeds, 95% chip-bootstrap CI):

| Relief (m) | Chips | M5t - M2t | U5t - U2t |
|---|---|---|---|
| 0-5 | 56 | +0.011 [-0.023, 0.043] | +0.006 [-0.002, 0.016] |
| 5-15 | 97 | +0.010 [-0.005, 0.025] | -0.000 [-0.006, 0.006] |
| 15-25 | 66 | +0.066 [0.030, 0.104] | +0.005 [-0.005, 0.016] |
| 25-50 | 115 | +0.135 [0.103, 0.168] | +0.020 [0.010, 0.032] |
| >= 50 | 106 | +0.115 [0.072, 0.154] | +0.031 [0.013, 0.049] |

**Reading.**

- **The threshold is the largest single gain:** +0.053 for the U-Net, +0.033 for
  boosting, with no terrain.
- **With boosting, terrain clearly helps.** M5t beats M2t by +0.041, now significant
  across events. The gain sits above about 15 m of relief.
- **With the U-Net, terrain helps only on steep ground.** U5t is the highest score on
  unseen floods (0.590), but its +0.011 lead is not significant across events
  (7 of 11, p = 0.083). Above 25 m of relief the pooled gain is +0.02 to +0.03 with
  intervals clear of zero; below 25 m it is about zero.
- **What remains comes from terrain.** With a tuned threshold the random surface no
  longer helps (-0.008 against U1t), while real elevation beats it on 10 of 11 events.
- **Smoothing remains useless for the U-Net** (+0.000).
- Dozens of comparisons are reported across this file with no multiple-testing
  correction, so p values near 0.03 are weak evidence.

## 12. The dataset's official split (steps 11, 14, 15; three seeds)

Train 252 chips, tune on valid 89, score test 90 (same 10 floods as train) and
Bolivia 15 (an unseen flood). IoU pooled over each set's pixels.

| Method | Test | Bolivia | | Method | Test | Bolivia |
|---|---|---|---|---|---|---|
| M1 | 0.460 | 0.683 | | U1 | 0.586 | 0.609 |
| M2 | 0.490 | 0.704 | | U2 | 0.587 | 0.611 |
| M5 | 0.561 | 0.682 | | U5 | 0.620 | 0.644 |
| M1t | 0.555 | 0.595 | | U1t | 0.669 | 0.563 |
| M2t | 0.574 | 0.611 | | U2t | 0.669 | 0.564 |
| M5t | 0.586 | 0.695 | | U5t | 0.671 | 0.604 |

OTSU: test 0.230, Bolivia 0.388. Other per-split tables are in `results/official/`.

- **At threshold 0.5** the contour tree gains over the MRF on test: M5 +0.071, 95%
  CI [0.029, 0.118], 7 of 10 events, p = 0.105; U5 +0.034 [0.015, 0.057], 7 of 10,
  p = 0.037.
- **With tuned thresholds** the U-Net gain nearly vanishes on test (U5t +0.002 over
  U2t), while boosting keeps +0.012. No significance test was run on these two.
- **On unseen Bolivia** the terrain models lead (U5t +0.040, M5t +0.084), but that
  is one flood, and the tuned thresholds hurt there: U1t is below U1. A threshold
  tuned on seen floods does not transfer cleanly to an unseen one.
- **Seen floods score higher:** U1t 0.669 on test against 0.579 across held-out
  floods. Official-split numbers are therefore optimistic for a new disaster.
