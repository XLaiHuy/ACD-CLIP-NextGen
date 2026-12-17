# VisA source diagnostic | synthetic anomalies only
All 1,200 real anomalies were used in training. Selected 32 unseen normal files per class by path hash, excluding exact training duplicates by SHA-256. In each class 16 distinct files receive synthetic perturbations (line or ellipse, brightness or shifted texture), and 16 remain clean. The mask is the insertion footprint. Texture replacement can be inconspicuous and insertions may fall on background. No claim of real-defect validation.
E20 core, BF16, TF32 off. No retraining. Macro by class, full-resolution AP and PRO at FPR ≤ 0.30 with the repository PRO implementation. Hits are totals over 192 masks. Lost/gained are relative to A. Stability is sign agreement with A on 100,000 sampled cross-image pixel pairs per class, excluding ties in A. Uniform sampling favors background pairs. Fixed blend averages probabilities. Bounded uses ε=0.5, τ=0.1, stage probabilities decoded independently. Detection always uses 0.5 CLS + 0.5 max(A).

## arch3
Fixed image AUROC / AP 77.214 / 79.611 for every method.

|Method|AP|PRO|Hits|Lost|Gained|Stable %|
|---|---|---|---|---|---|---|
|A|22.803|74.677|89|0|0|100.000|
|R|22.482|72.536|77|16|4|83.095|
|blend|22.812|74.563|88|1|0|94.857|
|bounded|22.836|74.601|90|1|2|97.957|
|agreement|22.758|74.600|89|0|0|97.953|

Paired bootstrap over 12 classes (10,000 draws). These descriptive intervals omit seed and synthetic-generator uncertainty.

- bounded vs A, AP +0.034 pp [-0.107, +0.195], wins 4/12
- bounded vs A, PRO -0.075 pp [-0.144, -0.014], wins 4/12
- bounded vs blend, AP +0.024 pp [-0.023, +0.085], wins 5/12
- bounded vs blend, PRO +0.038 pp [-0.081, +0.165], wins 6/12
- agreement vs A, AP -0.044 pp [-0.079, -0.006], wins 2/12
- agreement vs A, PRO -0.076 pp [-0.140, -0.018], wins 2/12
- agreement vs blend, AP -0.054 pp [-0.181, +0.054], wins 7/12
- agreement vs blend, PRO +0.038 pp [-0.084, +0.168], wins 6/12

## arch1
Fixed image AUROC / AP 79.297 / 81.377 for every method.

|Method|AP|PRO|Hits|Lost|Gained|Stable %|
|---|---|---|---|---|---|---|
|A|23.155|73.886|85|0|0|100.000|
|R|23.609|64.230|62|27|4|78.188|
|blend|23.347|72.775|88|2|5|96.821|
|bounded|23.176|73.766|86|0|1|99.858|
|agreement|23.102|73.774|85|0|0|99.842|

Paired bootstrap over 12 classes (10,000 draws). These descriptive intervals omit seed and synthetic-generator uncertainty.

- bounded vs A, AP +0.021 pp [-0.093, +0.154], wins 7/12
- bounded vs A, PRO -0.120 pp [-0.316, -0.009], wins 2/12
- bounded vs blend, AP -0.171 pp [-0.521, +0.122], wins 7/12
- bounded vs blend, PRO +0.991 pp [+0.428, +1.663], wins 12/12
- agreement vs A, AP -0.053 pp [-0.142, +0.002], wins 4/12
- agreement vs A, PRO -0.112 pp [-0.303, -0.003], wins 5/12
- agreement vs blend, AP -0.245 pp [-0.692, +0.097], wins 7/12
- agreement vs blend, PRO +0.999 pp [+0.434, +1.670], wins 12/12
