# B · Unseen duct tape at familiar poses · 30→50

[Overview](../../TRANSFER.md) · [Low change](#low-change) · [Typical change](#typical-change) · [High change](#high-change) · [Sensor readings](../trajectories.csv)

The blue line is the new Channel Transformer. Both models use seed 42. Each plot starts with 30 observed frames, followed by the same 50 true readings and three forecasts. The shaded region is the forecast interval. Each axis has its own scale in sensor counts. The 12 examples were fixed in the [original study](../../video_results/examples.json) using observed change alone.

Across all 50,827 windows and three seeds the new model reduced MSE by **18.0%** against T1 + T3. It improved on 380 of 390 grasps after averaging seeds. All tape was excluded from fitting. Both position and angle occurred on the training wood surfaces.

## Low change

**B01 · Duct tape on wood · XY (120, 15) · 55° · Taxel 15**

![B01 · Duct tape on wood · XY (120, 15) · 55° · Taxel 15](B01.png)

**B02 · Duct tape on wood · XY (140, 10) · 90° · Taxel 3**

![B02 · Duct tape on wood · XY (140, 10) · 90° · Taxel 3](B02.png)

**B03 · Duct tape on wood · XY (65, 10) · 90° · Taxel 8**

![B03 · Duct tape on wood · XY (65, 10) · 90° · Taxel 8](B03.png)

**B04 · Duct tape on wood · XY (85, 25) · 90° · Taxel 4**

![B04 · Duct tape on wood · XY (85, 25) · 90° · Taxel 4](B04.png)

Both models track the fall in Z. The Channel Transformer follows the rise in Y more closely toward the end of this window.

## Typical change

**B05 · Duct tape on wood · XY (45, 0) · 90° · Taxel 7**

![B05 · Duct tape on wood · XY (45, 0) · 90° · Taxel 7](B05.png)

**B06 · Duct tape on wood · XY (15, 30) · 90° · Taxel 11**

![B06 · Duct tape on wood · XY (15, 30) · 90° · Taxel 11](B06.png)

**B07 · Duct tape on wood · XY (100, 20) · 90° · Taxel 16**

![B07 · Duct tape on wood · XY (100, 20) · 90° · Taxel 16](B07.png)

**B08 · Duct tape on wood · XY (60, 0) · 90° · Taxel 13**

![B08 · Duct tape on wood · XY (60, 0) · 90° · Taxel 13](B08.png)

## High change

**B09 · Duct tape on wood · XY (90, 0) · 90° · Taxel 7**

![B09 · Duct tape on wood · XY (90, 0) · 90° · Taxel 7](B09.png)

Neither model captures the full oscillation in X. Persistence has the smallest combined error in raw counts across this taxel’s three axes for this window.

**B10 · Duct tape on wood · XY (120, 30) · 90° · Taxel 17**

![B10 · Duct tape on wood · XY (120, 30) · 90° · Taxel 17](B10.png)

**B11 · Duct tape on wood · XY (40, 10) · 90° · Taxel 20**

![B11 · Duct tape on wood · XY (40, 10) · 90° · Taxel 20](B11.png)

**B12 · Duct tape on wood · XY (15, 15) · 90° · Taxel 9**

![B12 · Duct tape on wood · XY (15, 15) · 90° · Taxel 9](B12.png)
