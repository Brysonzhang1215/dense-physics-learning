# A · Unseen positions on familiar objects · 30→50

[Study](../../GRASP.md) · [Low change](#low-change) · [Typical change](#typical-change) · [High change](#high-change) · [Trajectory CSV](../trajectories.csv)

Each column shows a seed 42 forecast for the same trial, zero-based window start and taxel. The baseline uses tactile history alone. Context adds object properties and the initial grasp pose. The multi-scale loss penalizes errors in predicted changes over 1, 5 and 10 frames. The final column uses both.

The vertical line marks the last of 30 observations. Each row shares a scale in raw sensor counts. The gray dashed line repeats the last reading. Panel RMSE measures error over the next 50 frames for the displayed axis. The [original examples](../../video_results/examples.json) were selected by observed motion before scoring.

## Low change

**A01 · Bare wood · XY (55, 30) · 125° · Taxel 5**

![A01 · Bare wood · XY (55, 30) · 125° · Taxel 5 · All four forecasts](A01.png)

**A02 · Baking paper on wood · XY (145, 20) · 90° · Taxel 10**

![A02 · Baking paper on wood · XY (145, 20) · 90° · Taxel 10 · All four forecasts](A02.png)

**A03 · Bare wood · XY (90, 30) · 90° · Taxel 11**

![A03 · Bare wood · XY (90, 30) · 90° · Taxel 11 · All four forecasts](A03.png)

**A04 · Baking paper on wood · XY (30, 0) · 90° · Taxel 13**

![A04 · Baking paper on wood · XY (30, 0) · 90° · Taxel 13 · All four forecasts](A04.png)

## Typical change

**A05 · Bare wood · XY (100, 0) · 125° · Taxel 7**

![A05 · Bare wood · XY (100, 0) · 125° · Taxel 7 · All four forecasts](A05.png)

**A06 · Pringles can · XY (225, 45) · 90° · Taxel 24**

![A06 · Pringles can · XY (225, 45) · 90° · Taxel 24 · All four forecasts](A06.png)

**A07 · Baking paper on wood · XY (50, 5) · 90° · Taxel 1**

![A07 · Baking paper on wood · XY (50, 5) · 90° · Taxel 1 · All four forecasts](A07.png)

**A08 · Pringles can · XY (240, 45) · 90° · Taxel 18**

![A08 · Pringles can · XY (240, 45) · 90° · Taxel 18 · All four forecasts](A08.png)

## High change

**A09 · Bare wood · XY (150, 30) · 90° · Taxel 12**

![A09 · Bare wood · XY (150, 30) · 90° · Taxel 12 · All four forecasts](A09.png)

**A10 · Coke can · XY (90, 15) · 90° · Taxel 18**

![A10 · Coke can · XY (90, 15) · 90° · Taxel 18 · All four forecasts](A10.png)

**A11 · Baking paper on wood · XY (75, 30) · 90° · Taxel 17**

![A11 · Baking paper on wood · XY (75, 30) · 90° · Taxel 17 · All four forecasts](A11.png)

**A12 · Brush · XY (135, 15) · 90° · Taxel 6**

![A12 · Brush · XY (135, 15) · 90° · Taxel 6 · All four forecasts](A12.png)
