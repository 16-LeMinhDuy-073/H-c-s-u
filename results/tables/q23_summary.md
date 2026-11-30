# Kết quả Q2 / Q3 / Ablation (tự sinh bởi analysis/q23_analysis.py)

## Q2 - Negative sampling (50k bước, d=100)

| Mô hình | Biến thể | k | Test MRR | head | tail | giờ train |
|---|---|---:|---:|---:|---:|---:|
| RotatE | Bernoulli, adv=0 | 128 | 0.275 | 0.021 | 0.529 | 0.22 |
| RotatE | shared negatives | 128 | 0.290 | 0.019 | 0.561 | 0.16 |
| RotatE | type-constrained | 128 | 0.266 | 0.019 | 0.513 | 0.22 |
| RotatE | uniform, adv=0 | 128 | 0.267 | 0.021 | 0.512 | 0.23 |
| RotatE | uniform, adv=0.5 | 128 | 0.273 | 0.022 | 0.524 | 0.23 |
| RotatE | uniform, adv=1 | 16 | 0.286 | 0.021 | 0.550 | 0.09 |
| RotatE | uniform, adv=1 | 64 | 0.281 | 0.022 | 0.541 | 0.13 |
| RotatE | uniform, adv=1 | 128 | 0.279 | 0.022 | 0.535 | 0.23 |
| RotatE | uniform, adv=1 | 256 | 0.275 | 0.022 | 0.529 | 0.42 |
| TransE | Bernoulli, adv=0 | 128 | 0.328 | 0.022 | 0.634 | 0.16 |
| TransE | shared negatives | 128 | 0.346 | 0.029 | 0.663 | 0.09 |
| TransE | type-constrained | 128 | 0.053 | 0.021 | 0.086 | 0.16 |
| TransE | uniform, adv=0 | 128 | 0.186 | 0.025 | 0.347 | 0.16 |
| TransE | uniform, adv=0.5 | 128 | 0.305 | 0.043 | 0.567 | 0.17 |
| TransE | uniform, adv=1 | 16 | 0.322 | 0.040 | 0.604 | 0.07 |
| TransE | uniform, adv=1 | 64 | 0.334 | 0.042 | 0.627 | 0.12 |
| TransE | uniform, adv=1 | 128 | 0.343 | 0.043 | 0.643 | 0.17 |
| TransE | uniform, adv=1 | 256 | 0.351 | 0.046 | 0.657 | 0.30 |

Bernoulli so với uniform (adv=0), theo loại quan hệ (MRR head / tail):

- TransE 1-1: head 0.105 → 0.095, tail 0.096 → 0.083
- TransE 1-N: head 0.080 → 0.082, tail 0.055 → 0.046
- TransE N-1: head 0.015 → 0.013, tail 0.394 → 0.731
- TransE N-N: head 0.066 → 0.054, tail 0.113 → 0.157
- RotatE 1-1: head 0.051 → 0.051, tail 0.043 → 0.042
- RotatE 1-N: head 0.065 → 0.066, tail 0.036 → 0.036
- RotatE N-1: head 0.018 → 0.018, tail 0.593 → 0.613
- RotatE N-N: head 0.034 → 0.033, tail 0.119 → 0.122

## Q3 - Số chiều embedding (50k bước)

| Mô hình | d | Test MRR | Hits@10 | phút | tham số (GB) | probe−valid |
|---|---:|---:|---:|---:|---:|---:|
| PairRE | 32 | 0.416 | 0.489 | 6 | 0.30 | +0.049 |
| PairRE | 64 | 0.444 | 0.518 | 11 | 0.60 | +0.099 |
| PairRE | 100 | 0.456 | 0.531 | 16 | 0.93 | +0.124 |
| PairRE | 200 | 0.470 | 0.549 | 30 | 1.86 | +0.168 |
| RotatE | 32 | 0.094 | 0.244 | 5 | 0.30 | +0.025 |
| RotatE | 64 | 0.230 | 0.344 | 9 | 0.60 | +0.073 |
| RotatE | 100 | 0.279 | 0.385 | 14 | 0.93 | +0.095 |
| RotatE | 200 | 0.308 | 0.396 | 20 | 1.86 | +0.122 |
| TransE | 32 | 0.179 | 0.334 | 4 | 0.30 | +0.072 |
| TransE | 64 | 0.264 | 0.369 | 7 | 0.60 | +0.114 |
| TransE | 100 | 0.343 | 0.423 | 10 | 0.93 | +0.188 |
| TransE | 200 | 0.419 | 0.484 | 19 | 1.86 | +0.234 |

- TransE: 32→64: +0.085, 64→100: +0.079, 100→200: +0.077
- RotatE: 32→64: +0.136, 64→100: +0.049, 100→200: +0.030
- PairRE: 32→64: +0.028, 64→100: +0.012, 100→200: +0.014

## Ablation (d=100, 50k bước; A0 = cấu hình đầy đủ)

| Mô hình | Biến thể | Test MRR | Δ vs A0 | 95% CI | head | tail |
|---|---|---:|---:|---|---:|---:|
| RotatE | A0 (đầy đủ) | 0.279 | +0.000 |  | 0.022 | 0.535 |
| RotatE | chỉ corrupt tail | 0.283 | +0.004 | [+0.004, +0.004] | 0.022 | 0.544 |
| RotatE | bỏ self-adversarial (adv=0) | 0.267 | -0.012 | [-0.012, -0.012] | 0.021 | 0.512 |
| RotatE | mô-đun r tự do (bỏ ràng buộc = 1) | 0.306 | +0.028 | [+0.027, +0.028] | 0.014 | 0.599 |
| RotatE | margin loss (thay logsigmoid) | 0.194 | -0.084 | [-0.085, -0.084] | 0.018 | 0.370 |
| RotatE | bỏ subsampling weight | 0.293 | +0.015 | [+0.014, +0.015] | 0.023 | 0.563 |
| PairRE | A0 (đầy đủ) | 0.456 | +0.000 |  | 0.096 | 0.816 |
| PairRE | chỉ corrupt tail | 0.441 | -0.015 | [-0.016, -0.015] | 0.036 | 0.846 |
| PairRE | bỏ self-adversarial (adv=0) | 0.452 | -0.004 | [-0.004, -0.004] | 0.096 | 0.808 |
| PairRE | margin loss (thay logsigmoid) | 0.450 | -0.006 | [-0.006, -0.005] | 0.083 | 0.818 |
| PairRE | bỏ chuẩn hoá h,t | 0.433 | -0.023 | [-0.023, -0.022] | 0.070 | 0.797 |
| PairRE | bỏ subsampling weight | 0.494 | +0.038 | [+0.038, +0.039] | 0.153 | 0.836 |
| PairRE | r_H = r_T (một vector) | 0.364 | -0.092 | [-0.092, -0.091] | 0.103 | 0.625 |

