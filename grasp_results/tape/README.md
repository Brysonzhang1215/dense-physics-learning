# B · Unseen duct tape at familiar poses · 30→50

[Study](../../GRASP.md) · [Low change](#low-change) · [Typical change](#typical-change) · [High change](#high-change) · [Trajectory CSV](../trajectories.csv)

Each column shows a seed 42 forecast for the same trial, zero-based window start and taxel. The baseline uses tactile history alone. Context adds object properties and the initial grasp pose. The multi-scale loss penalizes errors in predicted changes over 1, 5 and 10 frames. The final column uses both.

The vertical line marks the last of 30 observations. Each row shares a scale in raw sensor counts. The gray dashed line repeats the last reading. Panel RMSE measures error over the next 50 frames for the displayed axis. The [original examples](../../video_results/examples.json) were selected by observed motion before scoring.

## Low change

**B01 · Duct tape on wood · XY (120, 15) · 55° · Taxel 15**

![B01 · Duct tape on wood · XY (120, 15) · 55° · Taxel 15 · All four forecasts](B01.png)

**B02 · Duct tape on wood · XY (140, 10) · 90° · Taxel 3**

![B02 · Duct tape on wood · XY (140, 10) · 90° · Taxel 3 · All four forecasts](B02.png)

**B03 · Duct tape on wood · XY (65, 10) · 90° · Taxel 8**

![B03 · Duct tape on wood · XY (65, 10) · 90° · Taxel 8 · All four forecasts](B03.png)

**B04 · Duct tape on wood · XY (85, 25) · 90° · Taxel 4**

![B04 · Duct tape on wood · XY (85, 25) · 90° · Taxel 4 · All four forecasts](B04.png)

## Typical change

**B05 · Duct tape on wood · XY (45, 0) · 90° · Taxel 7**

![B05 · Duct tape on wood · XY (45, 0) · 90° · Taxel 7 · All four forecasts](B05.png)

**B06 · Duct tape on wood · XY (15, 30) · 90° · Taxel 11**

![B06 · Duct tape on wood · XY (15, 30) · 90° · Taxel 11 · All four forecasts](B06.png)

**B07 · Duct tape on wood · XY (100, 20) · 90° · Taxel 16**

![B07 · Duct tape on wood · XY (100, 20) · 90° · Taxel 16 · All four forecasts](B07.png)

**B08 · Duct tape on wood · XY (60, 0) · 90° · Taxel 13**

![B08 · Duct tape on wood · XY (60, 0) · 90° · Taxel 13 · All four forecasts](B08.png)

## High change

**B09 · Duct tape on wood · XY (90, 0) · 90° · Taxel 7**

![B09 · Duct tape on wood · XY (90, 0) · 90° · Taxel 7 · All four forecasts](B09.png)

**B10 · Duct tape on wood · XY (120, 30) · 90° · Taxel 17**

![B10 · Duct tape on wood · XY (120, 30) · 90° · Taxel 17 · All four forecasts](B10.png)

**B11 · Duct tape on wood · XY (40, 10) · 90° · Taxel 20**

![B11 · Duct tape on wood · XY (40, 10) · 90° · Taxel 20 · All four forecasts](B11.png)

**B12 · Duct tape on wood · XY (15, 15) · 90° · Taxel 9**

![B12 · Duct tape on wood · XY (15, 15) · 90° · Taxel 9 · All four forecasts](B12.png)
