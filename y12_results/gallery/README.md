# 20M Transformers with and without sensor 12 Y

[Training](#training) · [Validation](#validation) · [New positions](#new-positions) · [Unseen tape](#unseen-tape)

Each graph compares both validation-selected seed 42 models on one sensor. The original model uses all 72 inputs. The retrained model uses 71. Both scores cover all 50 forecast frames on the same axes, using each channel’s training standard deviation. At sensor 12 only X and Z count. Bold marks the lower mean squared error.

The 72 windows, sensors and input motion labels are fixed from the [original gallery](../../twenty_results/gallery/README.md). Win counts describe these examples only.

[Window definitions](examples.json) · [Scores](metrics.csv) · [Trajectories](trajectories.csv)

## Training

12 windows · Original 20M won **5** · Without 12Y won **7**

| Window | Object | Motion | Sensor | Axes | Original 20M | Without 12Y |
|---|---|---|---:|---|---:|---:|
| [T01](training/T01.png) | Bare wood | low | 9 | XYZ | **4.163e-05** | 0.00011619 |
| [T02](training/T02.png) | Baking paper on wood | typical | 9 | XYZ | 0.00441 | **0.0029175** |
| [T03](training/T03.png) | Coke can | high | 6 | XYZ | 0.21785 | **0.092004** |
| [T04](training/T04.png) | Brush | low | 8 | XYZ | 0.000856 | **9.9768e-05** |
| [T05](training/T05.png) | Pringles can | low | 16 | XYZ | 0.00021435 | **0.00010107** |
| [T06](training/T06.png) | Brush | low | 10 | XYZ | **0.0042023** | 0.0053451 |
| [T07](training/T07.png) | Pringles can | typical | 4 | XYZ | 0.0016658 | **0.0014218** |
| [T08](training/T08.png) | Coke can | typical | 19 | XYZ | 0.016981 | **0.013742** |
| [T09](training/T09.png) | Bare wood | typical | 12 | XZ | **0.00026446** | 0.0011663 |
| [T10](training/T10.png) | Baking paper on wood | high | 7 | XYZ | **0.013549** | 0.014269 |
| [T11](training/T11.png) | Bare wood | high | 17 | XYZ | **0.012236** | 0.013145 |
| [T12](training/T12.png) | Coke can | high | 14 | XYZ | 0.012683 | **0.0051229** |

## Validation

12 windows · Original 20M won **4** · Without 12Y won **8**

| Window | Object | Motion | Sensor | Axes | Original 20M | Without 12Y |
|---|---|---|---:|---|---:|---:|
| [V01](validation/V01.png) | Pringles can | low | 10 | XYZ | **0.0046069** | 0.0047188 |
| [V02](validation/V02.png) | Brush | typical | 23 | XYZ | **0.0017556** | 0.0021595 |
| [V03](validation/V03.png) | Pringles can | high | 12 | XZ | 0.038717 | **0.027413** |
| [V04](validation/V04.png) | Coke can | low | 14 | XYZ | **0.0042189** | 0.010258 |
| [V05](validation/V05.png) | Pringles can | low | 10 | XYZ | 0.0048377 | **0.0023025** |
| [V06](validation/V06.png) | Baking paper on wood | low | 15 | XYZ | 0.0064343 | **0.0017463** |
| [V07](validation/V07.png) | Bare wood | typical | 13 | XYZ | 0.0015435 | **0.001269** |
| [V08](validation/V08.png) | Brush | typical | 22 | XYZ | 0.0014793 | **0.00056814** |
| [V09](validation/V09.png) | Brush | typical | 20 | XYZ | 0.012769 | **0.0069461** |
| [V10](validation/V10.png) | Coke can | high | 9 | XYZ | **0.026356** | 0.041346 |
| [V11](validation/V11.png) | Bare wood | high | 15 | XYZ | 0.025654 | **0.0076955** |
| [V12](validation/V12.png) | Pringles can | high | 12 | XZ | 5.1482 | **3.4929** |

## New positions

24 windows · Original 20M won **5** · Without 12Y won **19**

| Window | Object | Motion | Sensor | Axes | Original 20M | Without 12Y |
|---|---|---|---:|---|---:|---:|
| [A01](positions/A01.png) | Bare wood | low | 5 | XYZ | 0.0016485 | **0.0016088** |
| [A02](positions/A02.png) | Baking paper on wood | low | 10 | XYZ | 0.016915 | **0.011157** |
| [A03](positions/A03.png) | Bare wood | low | 11 | XYZ | 0.0004608 | **0.00010013** |
| [A04](positions/A04.png) | Baking paper on wood | low | 13 | XYZ | 0.00013267 | **5.7951e-05** |
| [A05](positions/A05.png) | Bare wood | typical | 7 | XYZ | **0.0020624** | 0.0029875 |
| [A06](positions/A06.png) | Pringles can | typical | 24 | XYZ | **0.017366** | 0.041661 |
| [A07](positions/A07.png) | Baking paper on wood | typical | 1 | XYZ | 0.0044541 | **0.0040395** |
| [A08](positions/A08.png) | Pringles can | typical | 18 | XYZ | 9.5476 | **3.3623** |
| [A09](positions/A09.png) | Bare wood | high | 12 | XZ | **8.8002e-05** | 0.00084472 |
| [A10](positions/A10.png) | Coke can | high | 18 | XYZ | **11.967** | 17.021 |
| [A11](positions/A11.png) | Baking paper on wood | high | 17 | XYZ | 0.0096032 | **0.0068902** |
| [A12](positions/A12.png) | Brush | high | 6 | XYZ | 0.59884 | **0.12653** |
| [A13](positions/A13.png) | Bare wood | low | 7 | XYZ | 0.00019832 | **0.0001776** |
| [A14](positions/A14.png) | Baking paper on wood | low | 12 | XZ | 0.0016708 | **0.00038555** |
| [A15](positions/A15.png) | Brush | low | 6 | XYZ | 0.017079 | **0.0071657** |
| [A16](positions/A16.png) | Coke can | low | 24 | XYZ | 0.038325 | **0.013154** |
| [A17](positions/A17.png) | Pringles can | typical | 24 | XYZ | 0.085132 | **0.041721** |
| [A18](positions/A18.png) | Pringles can | typical | 18 | XYZ | **2.8494** | 7.129 |
| [A19](positions/A19.png) | Bare wood | typical | 14 | XYZ | 0.0030808 | **0.002885** |
| [A20](positions/A20.png) | Baking paper on wood | typical | 17 | XYZ | 0.042776 | **0.015542** |
| [A21](positions/A21.png) | Baking paper on wood | high | 13 | XYZ | 0.025458 | **0.016482** |
| [A22](positions/A22.png) | Bare wood | high | 5 | XYZ | 0.006074 | **0.005319** |
| [A23](positions/A23.png) | Baking paper on wood | high | 11 | XYZ | 2.2539 | **0.87435** |
| [A24](positions/A24.png) | Bare wood | high | 12 | XZ | 0.075071 | **0.059108** |

## Unseen tape

24 windows · Original 20M won **7** · Without 12Y won **17**

| Window | Object | Motion | Sensor | Axes | Original 20M | Without 12Y |
|---|---|---|---:|---|---:|---:|
| [B01](tape/B01.png) | Duct tape on wood | low | 15 | XYZ | 0.0058957 | **0.0053352** |
| [B02](tape/B02.png) | Duct tape on wood | low | 3 | XYZ | 0.12571 | **0.10452** |
| [B03](tape/B03.png) | Duct tape on wood | low | 8 | XYZ | 0.0076613 | **0.00087488** |
| [B04](tape/B04.png) | Duct tape on wood | low | 4 | XYZ | 0.00069864 | **0.00029431** |
| [B05](tape/B05.png) | Duct tape on wood | typical | 7 | XYZ | **0.00015134** | 0.00036899 |
| [B06](tape/B06.png) | Duct tape on wood | typical | 11 | XYZ | 0.0029513 | **0.0014203** |
| [B07](tape/B07.png) | Duct tape on wood | typical | 16 | XYZ | 0.0035087 | **0.0030398** |
| [B08](tape/B08.png) | Duct tape on wood | typical | 13 | XYZ | 0.017273 | **0.0097845** |
| [B09](tape/B09.png) | Duct tape on wood | high | 7 | XYZ | 0.011297 | **0.010233** |
| [B10](tape/B10.png) | Duct tape on wood | high | 17 | XYZ | **0.035317** | 0.044484 |
| [B11](tape/B11.png) | Duct tape on wood | high | 20 | XYZ | 0.017573 | **0.011477** |
| [B12](tape/B12.png) | Duct tape on wood | high | 9 | XYZ | 0.0060216 | **0.0059286** |
| [B13](tape/B13.png) | Duct tape on wood | low | 23 | XYZ | **0.0011168** | 0.0083697 |
| [B14](tape/B14.png) | Duct tape on wood | low | 12 | XZ | 6.9091e-05 | **5.4033e-05** |
| [B15](tape/B15.png) | Duct tape on wood | low | 9 | XYZ | **0.00023809** | 0.00027282 |
| [B16](tape/B16.png) | Duct tape on wood | low | 17 | XYZ | 0.0089872 | **0.0037121** |
| [B17](tape/B17.png) | Duct tape on wood | typical | 21 | XYZ | **0.0050533** | 0.0060367 |
| [B18](tape/B18.png) | Duct tape on wood | typical | 15 | XYZ | **0.0021595** | 0.0046265 |
| [B19](tape/B19.png) | Duct tape on wood | typical | 23 | XYZ | 0.11494 | **0.050499** |
| [B20](tape/B20.png) | Duct tape on wood | typical | 13 | XYZ | **0.00023218** | 0.00042078 |
| [B21](tape/B21.png) | Duct tape on wood | high | 19 | XYZ | 0.0073202 | **0.0072961** |
| [B22](tape/B22.png) | Duct tape on wood | high | 11 | XYZ | 0.012542 | **0.0083536** |
| [B23](tape/B23.png) | Duct tape on wood | high | 4 | XYZ | 0.020203 | **0.013537** |
| [B24](tape/B24.png) | Duct tape on wood | high | 17 | XYZ | 0.015134 | **0.015132** |
