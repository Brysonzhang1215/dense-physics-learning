# A · Unseen positions on familiar objects · 30→50

[Overview](../../TRANSFER.md) · [Low change](#low-change) · [Typical change](#typical-change) · [High change](#high-change) · [Sensor readings](../trajectories.csv)

The blue line is the new Channel Transformer. Both models use seed 42. Each plot starts with 30 observed frames, followed by the same 50 true readings and three forecasts. The shaded region is the forecast interval. Each axis has its own scale in sensor counts. The 12 examples were fixed in the [original study](../../video_results/examples.json) using observed change alone.

Across all 44,246 windows and three seeds the new model reduced MSE by **34.4%** against T1 + T3. It improved on 314 of 340 grasps after averaging seeds. Brush was the exception at the object level, where its MSE was 50.3% higher.

## Low change

**A01 · Bare wood · XY (55, 30) · 125° · Taxel 5**

![A01 · Bare wood · XY (55, 30) · 125° · Taxel 5](A01.png)

**A02 · Baking paper on wood · XY (145, 20) · 90° · Taxel 10**

![A02 · Baking paper on wood · XY (145, 20) · 90° · Taxel 10](A02.png)

**A03 · Bare wood · XY (90, 30) · 90° · Taxel 11**

![A03 · Bare wood · XY (90, 30) · 90° · Taxel 11](A03.png)

**A04 · Baking paper on wood · XY (30, 0) · 90° · Taxel 13**

![A04 · Baking paper on wood · XY (30, 0) · 90° · Taxel 13](A04.png)

## Typical change

**A05 · Bare wood · XY (100, 0) · 125° · Taxel 7**

![A05 · Bare wood · XY (100, 0) · 125° · Taxel 7](A05.png)

**A06 · Pringles can · XY (225, 45) · 90° · Taxel 24**

![A06 · Pringles can · XY (225, 45) · 90° · Taxel 24](A06.png)

**A07 · Baking paper on wood · XY (50, 5) · 90° · Taxel 1**

![A07 · Baking paper on wood · XY (50, 5) · 90° · Taxel 1](A07.png)

**A08 · Pringles can · XY (240, 45) · 90° · Taxel 18**

![A08 · Pringles can · XY (240, 45) · 90° · Taxel 18](A08.png)

## High change

**A09 · Bare wood · XY (150, 30) · 90° · Taxel 12**

![A09 · Bare wood · XY (150, 30) · 90° · Taxel 12](A09.png)

The new model follows some of the early motion in Y but drifts downward in X and Z. Repeating the last reading is closer to the end of both of those axes.

**A10 · Coke can · XY (90, 15) · 90° · Taxel 18**

![A10 · Coke can · XY (90, 15) · 90° · Taxel 18](A10.png)

**A11 · Baking paper on wood · XY (75, 30) · 90° · Taxel 17**

![A11 · Baking paper on wood · XY (75, 30) · 90° · Taxel 17](A11.png)

**A12 · Brush · XY (135, 15) · 90° · Taxel 6**

![A12 · Brush · XY (135, 15) · 90° · Taxel 6](A12.png)

The new model ends 91 counts below the measured Z value. T1 + T3 ends 2,313 counts below it. Both underestimate X and Y.
