# 1M, 5M and 20M Transformers · 72 matched forecasts

[Training](#training) · [Validation](#validation) · [New positions](#new-positions) · [Unseen tape](#unseen-tape)

Open any ID to see the measured XYZ readings and three seed-42 forecasts. Each model uses its validation-selected checkpoint. Bold marks the lowest standardized MSE over 50 frames and the three axes of one taxel. Each axis uses its training standard deviation.

All windows, positions and sensors match the [earlier gallery](../../five_results/gallery/README.md). These are individual examples. Their win counts cover only the displayed windows.

[Window definitions](examples.json) · [Scores](metrics.csv) · [Trajectories](trajectories.csv)

## Training

12 windows · 1M won **4** · 5M won **5** · 20M won **3**

| Window | Object | Motion | Taxel | 1M | 5M | 20M |
|---|---|---|---:|---:|---:|---:|
| [T01](training/T01.png) | Bare wood | low | 9 | 3.7006e-05 | **3.5453e-05** | 4.163e-05 |
| [T02](training/T02.png) | Baking paper on wood | typical | 9 | 0.0033996 | **0.0030258** | 0.00441 |
| [T03](training/T03.png) | Coke can | high | 6 | **0.045016** | 0.055996 | 0.21785 |
| [T04](training/T04.png) | Brush | low | 8 | 0.00019181 | **0.00012515** | 0.000856 |
| [T05](training/T05.png) | Pringles can | low | 16 | **4.0524e-05** | 5.6665e-05 | 0.00021435 |
| [T06](training/T06.png) | Brush | low | 10 | 0.0055094 | 0.0059418 | **0.0042023** |
| [T07](training/T07.png) | Pringles can | typical | 4 | 0.0012034 | **0.0011403** | 0.0016658 |
| [T08](training/T08.png) | Coke can | typical | 19 | 0.021836 | 0.017733 | **0.016981** |
| [T09](training/T09.png) | Bare wood | typical | 12 | **0.0047926** | 0.0049902 | 0.0051338 |
| [T10](training/T10.png) | Baking paper on wood | high | 7 | 0.014654 | 0.015386 | **0.013549** |
| [T11](training/T11.png) | Bare wood | high | 17 | **0.008263** | 0.010998 | 0.012236 |
| [T12](training/T12.png) | Coke can | high | 14 | 0.012591 | **0.0068789** | 0.012683 |

## Validation

12 windows · 1M won **3** · 5M won **6** · 20M won **3**

| Window | Object | Motion | Taxel | 1M | 5M | 20M |
|---|---|---|---:|---:|---:|---:|
| [V01](validation/V01.png) | Pringles can | low | 10 | 0.0055079 | 0.0076729 | **0.0046069** |
| [V02](validation/V02.png) | Brush | typical | 23 | 0.0029461 | **0.0016737** | 0.0017556 |
| [V03](validation/V03.png) | Pringles can | high | 12 | 0.26659 | 0.27885 | **0.17693** |
| [V04](validation/V04.png) | Coke can | low | 14 | 0.0045292 | 0.0044716 | **0.0042189** |
| [V05](validation/V05.png) | Pringles can | low | 10 | **0.0043866** | 0.0067398 | 0.0048377 |
| [V06](validation/V06.png) | Baking paper on wood | low | 15 | 0.0052777 | **0.0042457** | 0.0064343 |
| [V07](validation/V07.png) | Bare wood | typical | 13 | 0.0012498 | **0.0010623** | 0.0015435 |
| [V08](validation/V08.png) | Brush | typical | 22 | **0.00015804** | 0.00064646 | 0.0014793 |
| [V09](validation/V09.png) | Brush | typical | 20 | 0.0065763 | **0.0030067** | 0.012769 |
| [V10](validation/V10.png) | Coke can | high | 9 | **0.0093438** | 0.014806 | 0.026356 |
| [V11](validation/V11.png) | Bare wood | high | 15 | 0.0083107 | **0.0050371** | 0.025654 |
| [V12](validation/V12.png) | Pringles can | high | 12 | 40.49 | **21.429** | 40.225 |

## New positions

24 windows · 1M won **11** · 5M won **10** · 20M won **3**

| Window | Object | Motion | Taxel | 1M | 5M | 20M |
|---|---|---|---:|---:|---:|---:|
| [A01](positions/A01.png) | Bare wood | low | 5 | 0.00070901 | **0.00036073** | 0.0016485 |
| [A02](positions/A02.png) | Baking paper on wood | low | 10 | **0.0090926** | 0.016862 | 0.016915 |
| [A03](positions/A03.png) | Bare wood | low | 11 | **0.00010399** | 0.0001755 | 0.0004608 |
| [A04](positions/A04.png) | Baking paper on wood | low | 13 | 0.00015059 | **6.6209e-05** | 0.00013267 |
| [A05](positions/A05.png) | Bare wood | typical | 7 | 0.0017993 | **0.0012192** | 0.0020624 |
| [A06](positions/A06.png) | Pringles can | typical | 24 | 0.035465 | 0.044121 | **0.017366** |
| [A07](positions/A07.png) | Baking paper on wood | typical | 1 | **0.0039646** | 0.0040077 | 0.0044541 |
| [A08](positions/A08.png) | Pringles can | typical | 18 | **4.2059** | 30.003 | 9.5476 |
| [A09](positions/A09.png) | Bare wood | high | 12 | 0.081345 | **0.057917** | 0.070627 |
| [A10](positions/A10.png) | Coke can | high | 18 | 28.068 | 40.396 | **11.967** |
| [A11](positions/A11.png) | Baking paper on wood | high | 17 | **0.0053864** | 0.006288 | 0.0096032 |
| [A12](positions/A12.png) | Brush | high | 6 | **0.447** | 0.64118 | 0.59884 |
| [A13](positions/A13.png) | Bare wood | low | 7 | **0.00013356** | 0.00018268 | 0.00019832 |
| [A14](positions/A14.png) | Baking paper on wood | low | 12 | 0.0021321 | 0.026094 | **0.0014497** |
| [A15](positions/A15.png) | Brush | low | 6 | 0.0064008 | **0.005631** | 0.017079 |
| [A16](positions/A16.png) | Coke can | low | 24 | **0.012742** | 0.084422 | 0.038325 |
| [A17](positions/A17.png) | Pringles can | typical | 24 | **0.019047** | 0.020823 | 0.085132 |
| [A18](positions/A18.png) | Pringles can | typical | 18 | **2.1482** | 5.9161 | 2.8494 |
| [A19](positions/A19.png) | Bare wood | typical | 14 | 0.003127 | **0.0030559** | 0.0030808 |
| [A20](positions/A20.png) | Baking paper on wood | typical | 17 | 0.021562 | **0.010611** | 0.042776 |
| [A21](positions/A21.png) | Baking paper on wood | high | 13 | 0.016128 | **0.015941** | 0.025458 |
| [A22](positions/A22.png) | Bare wood | high | 5 | 0.0078675 | **0.0035835** | 0.006074 |
| [A23](positions/A23.png) | Baking paper on wood | high | 11 | 0.4627 | **0.26051** | 2.2539 |
| [A24](positions/A24.png) | Bare wood | high | 12 | **0.10514** | 0.62048 | 0.21439 |

## Unseen tape

24 windows · 1M won **5** · 5M won **10** · 20M won **9**

| Window | Object | Motion | Taxel | 1M | 5M | 20M |
|---|---|---|---:|---:|---:|---:|
| [B01](tape/B01.png) | Duct tape on wood | low | 15 | **0.0025019** | 0.0026524 | 0.0058957 |
| [B02](tape/B02.png) | Duct tape on wood | low | 3 | 0.13457 | 0.18108 | **0.12571** |
| [B03](tape/B03.png) | Duct tape on wood | low | 8 | 0.0020445 | **0.0010822** | 0.0076613 |
| [B04](tape/B04.png) | Duct tape on wood | low | 4 | 9.0089e-05 | **5.7891e-05** | 0.00069864 |
| [B05](tape/B05.png) | Duct tape on wood | typical | 7 | 8.9472e-05 | **8.5904e-05** | 0.00015134 |
| [B06](tape/B06.png) | Duct tape on wood | typical | 11 | 0.001289 | **0.001257** | 0.0029513 |
| [B07](tape/B07.png) | Duct tape on wood | typical | 16 | **0.003061** | 0.0030942 | 0.0035087 |
| [B08](tape/B08.png) | Duct tape on wood | typical | 13 | 0.010025 | **0.0093518** | 0.017273 |
| [B09](tape/B09.png) | Duct tape on wood | high | 7 | 0.010695 | **0.0093655** | 0.011297 |
| [B10](tape/B10.png) | Duct tape on wood | high | 17 | 0.042319 | 0.044777 | **0.035317** |
| [B11](tape/B11.png) | Duct tape on wood | high | 20 | 0.018324 | 0.01824 | **0.017573** |
| [B12](tape/B12.png) | Duct tape on wood | high | 9 | 0.0068149 | 0.0096713 | **0.0060216** |
| [B13](tape/B13.png) | Duct tape on wood | low | 23 | 0.0051441 | **0.0010787** | 0.0011168 |
| [B14](tape/B14.png) | Duct tape on wood | low | 12 | 0.00011722 | **0.00010767** | 0.00016186 |
| [B15](tape/B15.png) | Duct tape on wood | low | 9 | 0.00037647 | 0.00026475 | **0.00023809** |
| [B16](tape/B16.png) | Duct tape on wood | low | 17 | **0.0059863** | 0.030061 | 0.0089872 |
| [B17](tape/B17.png) | Duct tape on wood | typical | 21 | 0.0064898 | 0.0059903 | **0.0050533** |
| [B18](tape/B18.png) | Duct tape on wood | typical | 15 | 0.0081884 | 0.0024979 | **0.0021595** |
| [B19](tape/B19.png) | Duct tape on wood | typical | 23 | 0.080575 | **0.038186** | 0.11494 |
| [B20](tape/B20.png) | Duct tape on wood | typical | 13 | **0.0001808** | 0.00021581 | 0.00023218 |
| [B21](tape/B21.png) | Duct tape on wood | high | 19 | 0.01273 | 0.0083265 | **0.0073202** |
| [B22](tape/B22.png) | Duct tape on wood | high | 11 | 0.0088915 | **0.0084988** | 0.012542 |
| [B23](tape/B23.png) | Duct tape on wood | high | 4 | **0.016145** | 0.017074 | 0.020203 |
| [B24](tape/B24.png) | Duct tape on wood | high | 17 | 0.017272 | 0.016058 | **0.015134** |
