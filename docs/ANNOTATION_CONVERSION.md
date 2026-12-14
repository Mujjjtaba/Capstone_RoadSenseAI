# Annotation Conversion (Pascal VOC XML to YOLO)

## 1. Coordinate Mathematics
Original RDD2022 annotations use Pascal VOC XML pixel coordinates $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$ with image dimensions $(W, H)$.

YOLO requires normalised centre-based coordinates $(x_c, y_c, w, h) \in [0, 1]^4$:

$$x_c = \frac{(x_{\min} + x_{\max}) / 2}{W}, \quad y_c = \frac{(y_{\min} + y_{\max}) / 2}{H}$$

$$w = \frac{x_{\max} - x_{\min}}{W}, \quad h = \frac{y_{\max} - y_{\min}}{H}$$

## 2. Class Mapping
| Original XML `<name>` | Meaning | YOLO Class ID |
|---|---|---:|
| `D00` | Longitudinal crack | `0` |
| `D10` | Transverse crack | `1` |
| `D20` | Alligator crack | `2` |
| `D40` | Pothole | `3` |

## 3. Empty Negative Labels
Each of the **11,724** empty road images has a corresponding empty `.txt` label file. In YOLO training, an empty `.txt` file explicitly marks an image as a negative background sample (distinct from a missing label file).
