# 1M and 5M Transformers · 72 matched forecasts

[Training](#training) · [Validation](#validation) · [New positions](#new-positions) · [Unseen tape](#unseen-tape)

Open a window to see both seed-42 forecasts against the measured XYZ readings. MSE averages 150 squared errors across 50 frames and three axes of one taxel. Each axis uses its training standard deviation. Bold marks the lower error. These examples illustrate individual forecasts and cover only a subset of the test sets.

A01–A12 and B01–B12 are the 24 original windows. T01–T03 and V01–V03 retain the earlier training and validation examples. The additional 42 windows come from different trials. Motion ranks use only the 30 observations, measured by RMS change over the 72 standardized channels. Within two percentile points of the 5th, 50th and 95th percentiles for each split, selection favors less represented XY positions, objects and sensors, then proximity to the target rank. Each new example shows the sensor with the largest observed XYZ change energy.

[Window definitions](examples.json) · [Scores](metrics.csv) · [Trajectories](trajectories.csv)

## Training

5M had lower MSE on **6 of 12** windows.

| Window | Object | Motion | Taxel | 1M | 5M |
|---|---|---|---:|---:|---:|
| [T01](training/T01.png) | Bare wood | low | 9 | 3.7006e-05 | **3.5453e-05** |
| [T02](training/T02.png) | Baking paper on wood | typical | 9 | 0.0033996 | **0.0030258** |
| [T03](training/T03.png) | Coke can | high | 6 | **0.045016** | 0.055996 |
| [T04](training/T04.png) | Brush | low | 8 | 0.00019181 | **0.00012515** |
| [T05](training/T05.png) | Pringles can | low | 16 | **4.0524e-05** | 5.6665e-05 |
| [T06](training/T06.png) | Brush | low | 10 | **0.0055094** | 0.0059418 |
| [T07](training/T07.png) | Pringles can | typical | 4 | 0.0012034 | **0.0011403** |
| [T08](training/T08.png) | Coke can | typical | 19 | 0.021836 | **0.017733** |
| [T09](training/T09.png) | Bare wood | typical | 12 | **0.0047926** | 0.0049902 |
| [T10](training/T10.png) | Baking paper on wood | high | 7 | **0.014654** | 0.015386 |
| [T11](training/T11.png) | Bare wood | high | 17 | **0.008263** | 0.010998 |
| [T12](training/T12.png) | Coke can | high | 14 | 0.012591 | **0.0068789** |

## Validation

5M had lower MSE on **7 of 12** windows.

| Window | Object | Motion | Taxel | 1M | 5M |
|---|---|---|---:|---:|---:|
| [V01](validation/V01.png) | Pringles can | low | 10 | **0.0055079** | 0.0076729 |
| [V02](validation/V02.png) | Brush | typical | 23 | 0.0029461 | **0.0016737** |
| [V03](validation/V03.png) | Pringles can | high | 12 | **0.26659** | 0.27885 |
| [V04](validation/V04.png) | Coke can | low | 14 | 0.0045292 | **0.0044716** |
| [V05](validation/V05.png) | Pringles can | low | 10 | **0.0043866** | 0.0067398 |
| [V06](validation/V06.png) | Baking paper on wood | low | 15 | 0.0052777 | **0.0042457** |
| [V07](validation/V07.png) | Bare wood | typical | 13 | 0.0012498 | **0.0010623** |
| [V08](validation/V08.png) | Brush | typical | 22 | **0.00015804** | 0.00064646 |
| [V09](validation/V09.png) | Brush | typical | 20 | 0.0065763 | **0.0030067** |
| [V10](validation/V10.png) | Coke can | high | 9 | **0.0093438** | 0.014806 |
| [V11](validation/V11.png) | Bare wood | high | 15 | 0.0083107 | **0.0050371** |
| [V12](validation/V12.png) | Pringles can | high | 12 | 40.49 | **21.429** |

## New positions

5M had lower MSE on **10 of 24** windows.

| Window | Object | Motion | Taxel | 1M | 5M |
|---|---|---|---:|---:|---:|
| [A01](positions/A01.png) | Bare wood | low | 5 | 0.00070901 | **0.00036073** |
| [A02](positions/A02.png) | Baking paper on wood | low | 10 | **0.0090926** | 0.016862 |
| [A03](positions/A03.png) | Bare wood | low | 11 | **0.00010399** | 0.0001755 |
| [A04](positions/A04.png) | Baking paper on wood | low | 13 | 0.00015059 | **6.6209e-05** |
| [A05](positions/A05.png) | Bare wood | typical | 7 | 0.0017993 | **0.0012192** |
| [A06](positions/A06.png) | Pringles can | typical | 24 | **0.035465** | 0.044121 |
| [A07](positions/A07.png) | Baking paper on wood | typical | 1 | **0.0039646** | 0.0040077 |
| [A08](positions/A08.png) | Pringles can | typical | 18 | **4.2059** | 30.003 |
| [A09](positions/A09.png) | Bare wood | high | 12 | 0.081345 | **0.057917** |
| [A10](positions/A10.png) | Coke can | high | 18 | **28.068** | 40.396 |
| [A11](positions/A11.png) | Baking paper on wood | high | 17 | **0.0053864** | 0.006288 |
| [A12](positions/A12.png) | Brush | high | 6 | **0.447** | 0.64118 |
| [A13](positions/A13.png) | Bare wood | low | 7 | **0.00013356** | 0.00018268 |
| [A14](positions/A14.png) | Baking paper on wood | low | 12 | **0.0021321** | 0.026094 |
| [A15](positions/A15.png) | Brush | low | 6 | 0.0064008 | **0.005631** |
| [A16](positions/A16.png) | Coke can | low | 24 | **0.012742** | 0.084422 |
| [A17](positions/A17.png) | Pringles can | typical | 24 | **0.019047** | 0.020823 |
| [A18](positions/A18.png) | Pringles can | typical | 18 | **2.1482** | 5.9161 |
| [A19](positions/A19.png) | Bare wood | typical | 14 | 0.003127 | **0.0030559** |
| [A20](positions/A20.png) | Baking paper on wood | typical | 17 | 0.021562 | **0.010611** |
| [A21](positions/A21.png) | Baking paper on wood | high | 13 | 0.016128 | **0.015941** |
| [A22](positions/A22.png) | Bare wood | high | 5 | 0.0078675 | **0.0035835** |
| [A23](positions/A23.png) | Baking paper on wood | high | 11 | 0.4627 | **0.26051** |
| [A24](positions/A24.png) | Bare wood | high | 12 | **0.10514** | 0.62048 |

## Unseen tape

5M had lower MSE on **16 of 24** windows.

| Window | Object | Motion | Taxel | 1M | 5M |
|---|---|---|---:|---:|---:|
| [B01](tape/B01.png) | Duct tape on wood | low | 15 | **0.0025019** | 0.0026524 |
| [B02](tape/B02.png) | Duct tape on wood | low | 3 | **0.13457** | 0.18108 |
| [B03](tape/B03.png) | Duct tape on wood | low | 8 | 0.0020445 | **0.0010822** |
| [B04](tape/B04.png) | Duct tape on wood | low | 4 | 9.0089e-05 | **5.7891e-05** |
| [B05](tape/B05.png) | Duct tape on wood | typical | 7 | 8.9472e-05 | **8.5904e-05** |
| [B06](tape/B06.png) | Duct tape on wood | typical | 11 | 0.001289 | **0.001257** |
| [B07](tape/B07.png) | Duct tape on wood | typical | 16 | **0.003061** | 0.0030942 |
| [B08](tape/B08.png) | Duct tape on wood | typical | 13 | 0.010025 | **0.0093518** |
| [B09](tape/B09.png) | Duct tape on wood | high | 7 | 0.010695 | **0.0093655** |
| [B10](tape/B10.png) | Duct tape on wood | high | 17 | **0.042319** | 0.044777 |
| [B11](tape/B11.png) | Duct tape on wood | high | 20 | 0.018324 | **0.01824** |
| [B12](tape/B12.png) | Duct tape on wood | high | 9 | **0.0068149** | 0.0096713 |
| [B13](tape/B13.png) | Duct tape on wood | low | 23 | 0.0051441 | **0.0010787** |
| [B14](tape/B14.png) | Duct tape on wood | low | 12 | 0.00011722 | **0.00010767** |
| [B15](tape/B15.png) | Duct tape on wood | low | 9 | 0.00037647 | **0.00026475** |
| [B16](tape/B16.png) | Duct tape on wood | low | 17 | **0.0059863** | 0.030061 |
| [B17](tape/B17.png) | Duct tape on wood | typical | 21 | 0.0064898 | **0.0059903** |
| [B18](tape/B18.png) | Duct tape on wood | typical | 15 | 0.0081884 | **0.0024979** |
| [B19](tape/B19.png) | Duct tape on wood | typical | 23 | 0.080575 | **0.038186** |
| [B20](tape/B20.png) | Duct tape on wood | typical | 13 | **0.0001808** | 0.00021581 |
| [B21](tape/B21.png) | Duct tape on wood | high | 19 | 0.01273 | **0.0083265** |
| [B22](tape/B22.png) | Duct tape on wood | high | 11 | 0.0088915 | **0.0084988** |
| [B23](tape/B23.png) | Duct tape on wood | high | 4 | **0.016145** | 0.017074 |
| [B24](tape/B24.png) | Duct tape on wood | high | 17 | 0.017272 | **0.016058** |
