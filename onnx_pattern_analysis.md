# ONNX Pattern Analysis — Pre-Solved Models

**Competitors analyzed:** 7
**Total models:** 2648
**Date:** 2026-06-28

## Global Overview

### All Op Types (across all models)

| Op Type | Total Count |
|---------|-------------|
| `Mul` | 46,894 |
| `Cast` | 30,176 |
| `Constant` | 23,628 |
| `Slice` | 23,621 |
| `And` | 15,000 |
| `Sub` | 14,810 |
| `Add` | 14,793 |
| `Pad` | 11,622 |
| `ReduceSum` | 11,020 |
| `Greater` | 10,719 |
| `Equal` | 10,338 |
| `Gather` | 10,036 |
| `Conv` | 8,583 |
| `Less` | 8,568 |
| `Reshape` | 7,790 |
| `ReduceMax` | 7,506 |
| `Max` | 6,865 |
| `Where` | 6,363 |
| `Unsqueeze` | 5,156 |
| `Sum` | 3,571 |
| `Concat` | 2,948 |
| `Or` | 2,602 |
| `MaxPool` | 2,581 |
| `ArgMax` | 2,475 |
| `ReduceMin` | 2,397 |
| `Abs` | 2,218 |
| `MatMul` | 1,935 |
| `ScatterElements` | 1,632 |
| `Not` | 1,615 |
| `Relu` | 1,206 |
| `Min` | 1,134 |
| `Squeeze` | 1,037 |
| `GreaterOrEqual` | 1,008 |
| `Expand` | 948 |
| `ConvTranspose` | 940 |
| `Clip` | 914 |
| `CumSum` | 676 |
| `LessOrEqual` | 632 |
| `Transpose` | 596 |
| `Div` | 570 |
| `Compress` | 556 |
| `GlobalMaxPool` | 442 |
| `Identity` | 421 |
| `Tile` | 374 |
| `ScatterND` | 292 |
| `OneHot` | 272 |
| `GatherElements` | 227 |
| `Floor` | 213 |
| `Mod` | 201 |
| `Neg` | 159 |
| `GatherND` | 154 |
| `Einsum` | 102 |
| `AveragePool` | 80 |
| `TopK` | 58 |
| `Resize` | 47 |
| `Split` | 43 |
| `QLinearMatMul` | 42 |
| `Flatten` | 39 |
| `ConstantOfShape` | 36 |
| `GridSample` | 24 |
| `ArgMin` | 24 |
| `Sign` | 23 |
| `Xor` | 17 |
| `Pow` | 11 |
| `ReduceMean` | 8 |
| `GlobalAveragePool` | 6 |
| `Sqrt` | 5 |
| `Gemm` | 2 |
| `Col2Im` | 1 |

### Top 30 — 3-Op Sequences (Global)

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Constant → Constant → Constant` | 13,133 |
| 2 | `And → Cast → Mul` | 4,974 |
| 3 | `Slice → Slice → Slice` | 4,599 |
| 4 | `Mul → Mul → Mul` | 4,452 |
| 5 | `Cast → Mul → And` | 3,795 |
| 6 | `Mul → And → Cast` | 3,773 |
| 7 | `Slice → Pad → Slice` | 3,540 |
| 8 | `Unsqueeze → Unsqueeze → Unsqueeze` | 3,283 |
| 9 | `Pad → Slice → Pad` | 3,161 |
| 10 | `Constant → Constant → Slice` | 3,136 |
| 11 | `Add → Add → Add` | 2,754 |
| 12 | `Pad → Slice → Max` | 2,604 |
| 13 | `Max → Pad → Slice` | 2,304 |
| 14 | `Slice → Max → Pad` | 2,236 |
| 15 | `Equal → Cast → Mul` | 1,864 |
| 16 | `Constant → Slice → Constant` | 1,861 |
| 17 | `Less → Cast → Mul` | 1,852 |
| 18 | `Pad → Slice → Mul` | 1,739 |
| 19 | `Sub → Abs → Less` | 1,693 |
| 20 | `Equal → Cast → Gather` | 1,631 |
| 21 | `Mul → Add → Add` | 1,630 |
| 22 | `Mul → Equal → Cast` | 1,598 |
| 23 | `ScatterElements → Equal → Cast` | 1,570 |
| 24 | `Mul → ScatterElements → Equal` | 1,569 |
| 25 | `Greater → Cast → Mul` | 1,560 |
| 26 | `Mul → ReduceSum → Mul` | 1,552 |
| 27 | `Cast → Mul → Mul` | 1,551 |
| 28 | `ReduceMin → Mul → Mul` | 1,530 |
| 29 | `Cast → Gather → ReduceMin` | 1,506 |
| 30 | `Gather → ReduceMin → Mul` | 1,506 |

### Top 20 — 4-Op Sequences (Global)

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Constant → Constant → Constant → Constant` | 10,557 |
| 2 | `Slice → Slice → Slice → Slice` | 3,892 |
| 3 | `Mul → And → Cast → Mul` | 3,773 |
| 4 | `Cast → Mul → And → Cast` | 3,764 |
| 5 | `And → Cast → Mul → And` | 3,760 |
| 6 | `Unsqueeze → Unsqueeze → Unsqueeze → Unsqueeze` | 3,157 |
| 7 | `Pad → Slice → Pad → Slice` | 3,028 |
| 8 | `Mul → Mul → Mul → Mul` | 2,880 |
| 9 | `Constant → Constant → Constant → Slice` | 2,280 |
| 10 | `Pad → Slice → Max → Pad` | 2,233 |
| 11 | `Slice → Max → Pad → Slice` | 2,233 |
| 12 | `Slice → Pad → Slice → Pad` | 2,199 |
| 13 | `Add → Add → Add → Add` | 2,170 |
| 14 | `Max → Pad → Slice → Max` | 2,003 |
| 15 | `Constant → Constant → Slice → Constant` | 1,837 |
| 16 | `Mul → ScatterElements → Equal → Cast` | 1,569 |
| 17 | `Equal → Cast → Gather → ReduceMin` | 1,506 |
| 18 | `Cast → Gather → ReduceMin → Mul` | 1,506 |
| 19 | `Gather → ReduceMin → Mul → Mul` | 1,506 |
| 20 | `ReduceMin → Mul → Mul → ScatterElements` | 1,506 |

### Top 15 — 5-Op Sequences (Global)

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Constant → Constant → Constant → Constant → Constant` | 8,453 |
| 2 | `Cast → Mul → And → Cast → Mul` | 3,764 |
| 3 | `And → Cast → Mul → And → Cast` | 3,760 |
| 4 | `Mul → And → Cast → Mul → And` | 3,746 |
| 5 | `Slice → Slice → Slice → Slice → Slice` | 3,595 |
| 6 | `Unsqueeze → Unsqueeze → Unsqueeze → Unsqueeze → Unsqueeze` | 3,091 |
| 7 | `Pad → Slice → Max → Pad → Slice` | 2,233 |
| 8 | `Slice → Pad → Slice → Pad → Slice` | 2,076 |
| 9 | `Mul → Mul → Mul → Mul → Mul` | 2,042 |
| 10 | `Pad → Slice → Pad → Slice → Pad` | 2,030 |
| 11 | `Slice → Max → Pad → Slice → Max` | 2,000 |
| 12 | `Constant → Constant → Constant → Constant → Slice` | 1,886 |
| 13 | `Add → Add → Add → Add → Add` | 1,885 |
| 14 | `Max → Pad → Slice → Max → Pad` | 1,869 |
| 15 | `Constant → Constant → Constant → Slice → Constant` | 1,728 |

---

## Per-Competitor Breakdown

### afr1ste

- **Models solved:** 401
- **Errors:** 0
- **Unique op types:** 55
- **Avg nodes/model:** 156.1
- **Avg params/model:** 695
- **Avg model size:** 33.4 KB
- **Opsets used:** domain=ai.onnx:v10, domain=ai.onnx:v11, domain=ai.onnx:v12, domain=ai.onnx:v13, domain=ai.onnx:v16, domain=ai.onnx:v17

**Op type distribution:**

| Op | Count |
|-----|-------|
| `Constant` | 10,290 |
| `Mul` | 9,327 |
| `Slice` | 5,921 |
| `Cast` | 4,961 |
| `Add` | 3,209 |
| `Equal` | 2,303 |
| `Pad` | 2,241 |
| `Conv` | 2,204 |
| `ReduceSum` | 2,133 |
| `Greater` | 1,877 |
| `Sub` | 1,791 |
| `Gather` | 1,753 |
| `And` | 1,683 |
| `Unsqueeze` | 1,679 |
| `Reshape` | 1,482 |
| `ReduceMax` | 1,397 |
| `Less` | 1,210 |
| `Max` | 1,190 |
| `ReduceMin` | 884 |
| `ScatterElements` | 791 |
| `Concat` | 438 |
| `Or` | 398 |
| `MaxPool` | 397 |
| `Sum` | 356 |
| `ArgMax` | 350 |
| `Not` | 300 |
| `Compress` | 293 |
| `MatMul` | 207 |
| `Relu` | 194 |
| `Identity` | 164 |
| `Where` | 158 |
| `Abs` | 137 |
| `Squeeze` | 131 |
| `ConvTranspose` | 119 |
| `Min` | 116 |
| `GatherND` | 91 |
| `Transpose` | 83 |
| `Clip` | 81 |
| `CumSum` | 72 |
| `Div` | 37 |
| `Neg` | 34 |
| `Tile` | 22 |
| `Mod` | 18 |
| `OneHot` | 18 |
| `Floor` | 15 |
| `GreaterOrEqual` | 9 |
| `Resize` | 8 |
| `Flatten` | 8 |
| `Split` | 6 |
| `ConstantOfShape` | 4 |
| `ReduceMean` | 2 |
| `TopK` | 2 |
| `AveragePool` | 2 |
| `Sign` | 1 |
| `Expand` | 1 |

**Top 10 — 3-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Constant → Constant → Constant` | 6,043 |
| 2 | `Slice → Slice → Slice` | 1,668 |
| 3 | `Unsqueeze → Unsqueeze → Unsqueeze` | 1,444 |
| 4 | `Constant → Constant → Slice` | 1,265 |
| 5 | `Add → Add → Add` | 952 |
| 6 | `Mul → Mul → Mul` | 923 |
| 7 | `Constant → Slice → Constant` | 860 |
| 8 | `Equal → Cast → Gather` | 791 |
| 9 | `Mul → ScatterElements → Equal` | 784 |
| 10 | `ScatterElements → Equal → Cast` | 784 |

**Top 10 — 4-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Constant → Constant → Constant → Constant` | 4,978 |
| 2 | `Slice → Slice → Slice → Slice` | 1,596 |
| 3 | `Unsqueeze → Unsqueeze → Unsqueeze → Unsqueeze` | 1,438 |
| 4 | `Constant → Constant → Constant → Slice` | 960 |
| 5 | `Constant → Constant → Slice → Constant` | 854 |
| 6 | `Add → Add → Add → Add` | 846 |
| 7 | `Mul → ScatterElements → Equal → Cast` | 784 |
| 8 | `Equal → Cast → Gather → ReduceMin` | 753 |
| 9 | `Cast → Gather → ReduceMin → Mul` | 753 |
| 10 | `Gather → ReduceMin → Mul → Mul` | 753 |

**Top 10 — 5-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Constant → Constant → Constant → Constant → Constant` | 3,990 |
| 2 | `Slice → Slice → Slice → Slice → Slice` | 1,548 |
| 3 | `Unsqueeze → Unsqueeze → Unsqueeze → Unsqueeze → Unsqueeze` | 1,433 |
| 4 | `Constant → Constant → Constant → Constant → Slice` | 889 |
| 5 | `Constant → Constant → Constant → Slice → Constant` | 822 |
| 6 | `Add → Add → Add → Add → Add` | 776 |
| 7 | `Equal → Cast → Gather → ReduceMin → Mul` | 753 |
| 8 | `Cast → Gather → ReduceMin → Mul → Mul` | 753 |
| 9 | `Gather → ReduceMin → Mul → Mul → ScatterElements` | 753 |
| 10 | `ReduceMin → Mul → Mul → ScatterElements → Equal` | 751 |


### biohack44

- **Models solved:** 400
- **Errors:** 0
- **Unique op types:** 66
- **Avg nodes/model:** 171.9
- **Avg params/model:** 3,453
- **Avg model size:** 28.1 KB
- **Opsets used:** domain=ai.onnx:v10, domain=ai.onnx:v11, domain=ai.onnx:v12, domain=ai.onnx:v13, domain=ai.onnx:v14, domain=ai.onnx:v16, domain=ai.onnx:v17, domain=ai.onnx:v18, domain=ai.onnx:v9

**Op type distribution:**

| Op | Count |
|-----|-------|
| `Mul` | 12,024 |
| `Cast` | 9,480 |
| `And` | 6,058 |
| `Sub` | 4,783 |
| `Add` | 3,140 |
| `Less` | 2,980 |
| `Slice` | 2,833 |
| `Greater` | 2,752 |
| `ReduceSum` | 2,733 |
| `Reshape` | 2,282 |
| `Conv` | 1,878 |
| `Gather` | 1,680 |
| `Abs` | 1,607 |
| `Where` | 1,476 |
| `Pad` | 1,111 |
| `MatMul` | 1,103 |
| `Sum` | 957 |
| `ReduceMax` | 940 |
| `Equal` | 902 |
| `Unsqueeze` | 896 |
| `Expand` | 792 |
| `Concat` | 590 |
| `Max` | 531 |
| `Constant` | 466 |
| `Or` | 461 |
| `GreaterOrEqual` | 427 |
| `ArgMax` | 416 |
| `GlobalMaxPool` | 401 |
| `Clip` | 382 |
| `MaxPool` | 371 |
| `ConvTranspose` | 246 |
| `ScatterND` | 218 |
| `CumSum` | 207 |
| `Transpose` | 200 |
| `GatherElements` | 188 |
| `Not` | 174 |
| `Squeeze` | 170 |
| `LessOrEqual` | 164 |
| `Relu` | 133 |
| `ReduceMin` | 118 |
| `Min` | 110 |
| `OneHot` | 97 |
| `Div` | 55 |
| `Einsum` | 54 |
| `Floor` | 22 |
| `Mod` | 21 |
| `AveragePool` | 17 |
| `QLinearMatMul` | 16 |
| `Neg` | 14 |
| `GatherND` | 13 |
| `Identity` | 11 |
| `Tile` | 9 |
| `GridSample` | 9 |
| `Split` | 8 |
| `ScatterElements` | 7 |
| `Xor` | 7 |
| `TopK` | 6 |
| `Pow` | 6 |
| `ArgMin` | 6 |
| `GlobalAveragePool` | 6 |
| `Sign` | 5 |
| `Resize` | 3 |
| `Sqrt` | 2 |
| `Flatten` | 2 |
| `ConstantOfShape` | 2 |
| `Col2Im` | 1 |

**Top 10 — 3-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `And → Cast → Mul` | 3,831 |
| 2 | `Cast → Mul → And` | 3,735 |
| 3 | `Mul → And → Cast` | 3,735 |
| 4 | `Sub → Abs → Less` | 1,373 |
| 5 | `Greater → Cast → Mul` | 599 |
| 6 | `Abs → Less → Cast` | 576 |
| 7 | `Mul → ReduceSum → Mul` | 524 |
| 8 | `Less → Cast → Mul` | 518 |
| 9 | `Mul → Mul → Mul` | 472 |
| 10 | `ReduceSum → Mul → ReduceSum` | 436 |

**Top 10 — 4-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `And → Cast → Mul → And` | 3,735 |
| 2 | `Cast → Mul → And → Cast` | 3,735 |
| 3 | `Mul → And → Cast → Mul` | 3,735 |
| 4 | `Sub → Abs → Less → Cast` | 574 |
| 5 | `Mul → ReduceSum → Mul → ReduceSum` | 418 |
| 6 | `Less → Sub → Abs → Less` | 392 |
| 7 | `Sub → Abs → Less → And` | 392 |
| 8 | `Sub → Abs → Less → Sub` | 391 |
| 9 | `Abs → Less → Sub → Abs` | 390 |
| 10 | `Conv → GlobalMaxPool → Sub → Abs` | 387 |

**Top 10 — 5-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `And → Cast → Mul → And → Cast` | 3,735 |
| 2 | `Cast → Mul → And → Cast → Mul` | 3,735 |
| 3 | `Mul → And → Cast → Mul → And` | 3,726 |
| 4 | `Sub → Abs → Less → Sub → Abs` | 390 |
| 5 | `Abs → Less → Sub → Abs → Less` | 390 |
| 6 | `Less → Sub → Abs → Less → And` | 390 |
| 7 | `Conv → GlobalMaxPool → Sub → Abs → Less` | 387 |
| 8 | `GlobalMaxPool → Sub → Abs → Less → Sub` | 387 |
| 9 | `Sub → Abs → Less → And → Conv` | 386 |
| 10 | `Abs → Less → And → Conv → GlobalMaxPool` | 386 |


### konbu17

- **Models solved:** 401
- **Errors:** 0
- **Unique op types:** 55
- **Avg nodes/model:** 151.9
- **Avg params/model:** 697
- **Avg model size:** 32.8 KB
- **Opsets used:** domain=ai.onnx:v10, domain=ai.onnx:v11, domain=ai.onnx:v12, domain=ai.onnx:v13, domain=ai.onnx:v16, domain=ai.onnx:v17, domain=ai.onnx:v9

**Op type distribution:**

| Op | Count |
|-----|-------|
| `Constant` | 9,971 |
| `Mul` | 9,017 |
| `Slice` | 5,433 |
| `Cast` | 5,277 |
| `Add` | 2,876 |
| `Equal` | 2,618 |
| `Conv` | 2,233 |
| `Pad` | 1,817 |
| `Greater` | 1,813 |
| `Sub` | 1,802 |
| `Gather` | 1,764 |
| `ReduceSum` | 1,704 |
| `And` | 1,683 |
| `Unsqueeze` | 1,651 |
| `Reshape` | 1,484 |
| `ReduceMax` | 1,440 |
| `Max` | 1,249 |
| `Less` | 1,228 |
| `ReduceMin` | 884 |
| `ScatterElements` | 791 |
| `Concat` | 437 |
| `Or` | 399 |
| `MaxPool` | 390 |
| `ArgMax` | 355 |
| `Sum` | 355 |
| `Not` | 300 |
| `Compress` | 263 |
| `MatMul` | 207 |
| `Relu` | 195 |
| `Identity` | 164 |
| `Where` | 159 |
| `Abs` | 137 |
| `Min` | 134 |
| `Squeeze` | 131 |
| `ConvTranspose` | 119 |
| `Transpose` | 83 |
| `Clip` | 81 |
| `CumSum` | 72 |
| `Div` | 37 |
| `Neg` | 34 |
| `Tile` | 22 |
| `Mod` | 18 |
| `OneHot` | 18 |
| `Floor` | 15 |
| `GatherND` | 10 |
| `GreaterOrEqual` | 9 |
| `Resize` | 8 |
| `Flatten` | 8 |
| `Split` | 6 |
| `ConstantOfShape` | 4 |
| `ReduceMean` | 2 |
| `TopK` | 2 |
| `AveragePool` | 2 |
| `Sign` | 1 |
| `Expand` | 1 |

**Top 10 — 3-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Constant → Constant → Constant` | 5,989 |
| 2 | `Slice → Slice → Slice` | 1,639 |
| 3 | `Unsqueeze → Unsqueeze → Unsqueeze` | 1,444 |
| 4 | `Constant → Constant → Slice` | 1,228 |
| 5 | `Mul → Mul → Mul` | 931 |
| 6 | `Constant → Slice → Constant` | 849 |
| 7 | `Equal → Cast → Gather` | 791 |
| 8 | `Mul → ScatterElements → Equal` | 784 |
| 9 | `ScatterElements → Equal → Cast` | 784 |
| 10 | `ReduceMin → Mul → Mul` | 756 |

**Top 10 — 4-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Constant → Constant → Constant → Constant` | 4,966 |
| 2 | `Slice → Slice → Slice → Slice` | 1,568 |
| 3 | `Unsqueeze → Unsqueeze → Unsqueeze → Unsqueeze` | 1,438 |
| 4 | `Constant → Constant → Constant → Slice` | 916 |
| 5 | `Constant → Constant → Slice → Constant` | 842 |
| 6 | `Mul → ScatterElements → Equal → Cast` | 784 |
| 7 | `Equal → Cast → Gather → ReduceMin` | 753 |
| 8 | `Cast → Gather → ReduceMin → Mul` | 753 |
| 9 | `Gather → ReduceMin → Mul → Mul` | 753 |
| 10 | `ReduceMin → Mul → Mul → ScatterElements` | 753 |

**Top 10 — 5-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Constant → Constant → Constant → Constant → Constant` | 4,000 |
| 2 | `Slice → Slice → Slice → Slice → Slice` | 1,522 |
| 3 | `Unsqueeze → Unsqueeze → Unsqueeze → Unsqueeze → Unsqueeze` | 1,433 |
| 4 | `Constant → Constant → Constant → Constant → Slice` | 865 |
| 5 | `Constant → Constant → Constant → Slice → Constant` | 803 |
| 6 | `Equal → Cast → Gather → ReduceMin → Mul` | 753 |
| 7 | `Cast → Gather → ReduceMin → Mul → Mul` | 753 |
| 8 | `Gather → ReduceMin → Mul → Mul → ScatterElements` | 753 |
| 9 | `ReduceMin → Mul → Mul → ScatterElements → Equal` | 751 |
| 10 | `Mul → Mul → ScatterElements → Equal → Cast` | 751 |


### massimiliano

- **Models solved:** 400
- **Errors:** 0
- **Unique op types:** 58
- **Avg nodes/model:** 68.2
- **Avg params/model:** 483
- **Avg model size:** 6.0 KB
- **Opsets used:** domain=ai.onnx:v10, domain=ai.onnx:v11, domain=ai.onnx:v12, domain=ai.onnx:v13, domain=ai.onnx:v14, domain=ai.onnx:v16, domain=ai.onnx:v17, domain=ai.onnx:v18, domain=ai.onnx:v20, domain=ai.onnx:v9

**Op type distribution:**

| Op | Count |
|-----|-------|
| `Cast` | 3,175 |
| `Mul` | 2,490 |
| `And` | 2,477 |
| `Where` | 1,688 |
| `Sub` | 1,461 |
| `Add` | 1,225 |
| `Gather` | 1,202 |
| `Slice` | 1,197 |
| `Greater` | 1,193 |
| `Equal` | 1,139 |
| `ReduceSum` | 878 |
| `ReduceMax` | 770 |
| `Reshape` | 681 |
| `Pad` | 597 |
| `Less` | 573 |
| `Sum` | 519 |
| `Conv` | 518 |
| `ArgMax` | 496 |
| `Or` | 469 |
| `Max` | 457 |
| `Concat` | 421 |
| `Min` | 417 |
| `GreaterOrEqual` | 415 |
| `LessOrEqual` | 396 |
| `Not` | 330 |
| `MaxPool` | 290 |
| `Squeeze` | 243 |
| `Unsqueeze` | 198 |
| `ReduceMin` | 191 |
| `Div` | 143 |
| `ConvTranspose` | 124 |
| `CumSum` | 106 |
| `Clip` | 103 |
| `Mod` | 96 |
| `Floor` | 75 |
| `Abs` | 64 |
| `Relu` | 60 |
| `ScatterND` | 49 |
| `OneHot` | 47 |
| `MatMul` | 44 |
| `Transpose` | 42 |
| `TopK` | 32 |
| `Expand` | 27 |
| `Neg` | 24 |
| `GatherElements` | 22 |
| `AveragePool` | 19 |
| `GlobalMaxPool` | 17 |
| `Tile` | 14 |
| `GatherND` | 14 |
| `Sign` | 11 |
| `ArgMin` | 8 |
| `Split` | 8 |
| `GridSample` | 6 |
| `Xor` | 4 |
| `Resize` | 3 |
| `ScatterElements` | 3 |
| `Sqrt` | 1 |
| `Flatten` | 1 |

**Top 10 — 3-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `And → And → And` | 395 |
| 2 | `Mul → Mul → Mul` | 332 |
| 3 | `Where → Where → Where` | 289 |
| 4 | `GreaterOrEqual → LessOrEqual → And` | 268 |
| 5 | `Gather → Gather → Gather` | 218 |
| 6 | `LessOrEqual → And → And` | 180 |
| 7 | `Cast → Cast → Cast` | 165 |
| 8 | `And → And → Cast` | 149 |
| 9 | `Add → Cast → Gather` | 134 |
| 10 | `Cast → Mul → Mul` | 126 |

**Top 10 — 4-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Mul → Mul → Mul → Mul` | 233 |
| 2 | `And → And → And → And` | 215 |
| 3 | `Where → Where → Where → Where` | 178 |
| 4 | `Gather → Gather → Gather → Gather` | 169 |
| 5 | `GreaterOrEqual → LessOrEqual → And → And` | 151 |
| 6 | `Add → GreaterOrEqual → LessOrEqual → And` | 96 |
| 7 | `Max → Min → Mul → Add` | 95 |
| 8 | `Min → Mul → Add → Cast` | 95 |
| 9 | `Add → Cast → Gather → Equal` | 93 |
| 10 | `And → GreaterOrEqual → LessOrEqual → And` | 92 |

**Top 10 — 5-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Mul → Mul → Mul → Mul → Mul` | 177 |
| 2 | `Gather → Gather → Gather → Gather → Gather` | 129 |
| 3 | `And → And → And → And → And` | 120 |
| 4 | `Where → Where → Where → Where → Where` | 111 |
| 5 | `Max → Min → Mul → Add → Cast` | 95 |
| 6 | `And → GreaterOrEqual → LessOrEqual → And → And` | 92 |
| 7 | `Add → Cast → Gather → Equal → And` | 90 |
| 8 | `GreaterOrEqual → LessOrEqual → And → GreaterOrEqual → LessOrEqual` | 88 |
| 9 | `LessOrEqual → And → GreaterOrEqual → LessOrEqual → And` | 88 |
| 10 | `GreaterOrEqual → LessOrEqual → And → And → Max` | 79 |


### needless090

- **Models solved:** 252
- **Errors:** 0
- **Unique op types:** 46
- **Avg nodes/model:** 103.1
- **Avg params/model:** 3,030
- **Avg model size:** 20.0 KB
- **Opsets used:** domain=ai.onnx:v10, domain=ai.onnx:v12, domain=ai.onnx:v13, domain=ai.onnx:v17

**Op type distribution:**

| Op | Count |
|-----|-------|
| `Slice` | 4,501 |
| `Mul` | 4,223 |
| `Pad` | 3,896 |
| `Max` | 2,488 |
| `Constant` | 1,532 |
| `Cast` | 1,417 |
| `Add` | 1,388 |
| `Sub` | 1,154 |
| `ReduceMax` | 1,016 |
| `ReduceSum` | 931 |
| `Equal` | 838 |
| `MaxPool` | 341 |
| `Greater` | 316 |
| `Less` | 282 |
| `Gather` | 277 |
| `Reshape` | 250 |
| `Relu` | 234 |
| `Concat` | 148 |
| `And` | 110 |
| `Conv` | 90 |
| `ArgMax` | 88 |
| `Where` | 63 |
| `Min` | 57 |
| `ReduceMin` | 46 |
| `Abs` | 41 |
| `Unsqueeze` | 29 |
| `Clip` | 25 |
| `Not` | 25 |
| `MatMul` | 25 |
| `Transpose` | 21 |
| `Div` | 17 |
| `Sum` | 17 |
| `Neg` | 12 |
| `Squeeze` | 12 |
| `Identity` | 10 |
| `Mod` | 9 |
| `CumSum` | 9 |
| `OneHot` | 9 |
| `Floor` | 7 |
| `Resize` | 6 |
| `Or` | 6 |
| `ArgMin` | 5 |
| `Split` | 2 |
| `ReduceMean` | 2 |
| `Tile` | 2 |
| `TopK` | 1 |

**Top 10 — 3-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Pad → Slice → Max` | 1,695 |
| 2 | `Max → Pad → Slice` | 1,502 |
| 3 | `Slice → Max → Pad` | 1,431 |
| 4 | `Slice → Pad → Slice` | 1,407 |
| 5 | `Pad → Slice → Pad` | 1,357 |
| 6 | `Mul → Mul → Mul` | 600 |
| 7 | `Constant → Constant → Constant` | 572 |
| 8 | `Add → Add → Add` | 564 |
| 9 | `Mul → Pad → Slice` | 526 |
| 10 | `Mul → ReduceSum → Max` | 504 |

**Top 10 — 4-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Pad → Slice → Max → Pad` | 1,431 |
| 2 | `Slice → Max → Pad → Slice` | 1,431 |
| 3 | `Pad → Slice → Pad → Slice` | 1,353 |
| 4 | `Max → Pad → Slice → Max` | 1,305 |
| 5 | `Slice → Pad → Slice → Pad` | 928 |
| 6 | `Add → Add → Add → Add` | 478 |
| 7 | `Mul → ReduceSum → Max → Mul` | 441 |
| 8 | `ReduceSum → Max → Mul → ReduceSum` | 441 |
| 9 | `Max → Mul → ReduceSum → Max` | 441 |
| 10 | `Slice → Pad → Slice → Max` | 356 |

**Top 10 — 5-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Pad → Slice → Max → Pad → Slice` | 1,431 |
| 2 | `Slice → Max → Pad → Slice → Max` | 1,302 |
| 3 | `Max → Pad → Slice → Max → Pad` | 1,214 |
| 4 | `Slice → Pad → Slice → Pad → Slice` | 926 |
| 5 | `Pad → Slice → Pad → Slice → Pad` | 898 |
| 6 | `Mul → ReduceSum → Max → Mul → ReduceSum` | 441 |
| 7 | `ReduceSum → Max → Mul → ReduceSum → Max` | 441 |
| 8 | `Add → Add → Add → Add → Add` | 419 |
| 9 | `Max → Mul → ReduceSum → Max → Mul` | 378 |
| 10 | `Pad → Slice → Pad → Slice → Max` | 335 |


### octaviograu

- **Models solved:** 400
- **Errors:** 0
- **Unique op types:** 63
- **Avg nodes/model:** 87.3
- **Avg params/model:** 1,342
- **Avg model size:** 12.9 KB
- **Opsets used:** domain=ai.onnx:v10, domain=ai.onnx:v11, domain=ai.onnx:v12, domain=ai.onnx:v13, domain=ai.onnx:v14, domain=ai.onnx:v16, domain=ai.onnx:v17, domain=ai.onnx:v18, domain=ai.onnx:v9

**Op type distribution:**

| Op | Count |
|-----|-------|
| `Mul` | 3,454 |
| `And` | 2,680 |
| `Where` | 2,670 |
| `Cast` | 2,641 |
| `Greater` | 1,891 |
| `Sub` | 1,836 |
| `Slice` | 1,835 |
| `Gather` | 1,660 |
| `Equal` | 1,525 |
| `Add` | 1,459 |
| `ReduceSum` | 1,402 |
| `Less` | 1,014 |
| `ReduceMax` | 1,005 |
| `Reshape` | 994 |
| `Conv` | 921 |
| `Sum` | 843 |
| `Pad` | 810 |
| `Or` | 809 |
| `Max` | 474 |
| `Concat` | 456 |
| `MaxPool` | 398 |
| `Not` | 394 |
| `ArgMax` | 389 |
| `Unsqueeze` | 363 |
| `Tile` | 299 |
| `ReduceMin` | 233 |
| `Clip` | 213 |
| `ConvTranspose` | 209 |
| `Div` | 206 |
| `Squeeze` | 184 |
| `MatMul` | 181 |
| `Min` | 171 |
| `GreaterOrEqual` | 148 |
| `Abs` | 142 |
| `Expand` | 127 |
| `CumSum` | 124 |
| `Relu` | 108 |
| `Transpose` | 100 |
| `LessOrEqual` | 72 |
| `Floor` | 62 |
| `OneHot` | 53 |
| `Einsum` | 48 |
| `Neg` | 28 |
| `ScatterElements` | 28 |
| `Mod` | 28 |
| `QLinearMatMul` | 26 |
| `ScatterND` | 25 |
| `Constant` | 24 |
| `GlobalMaxPool` | 24 |
| `AveragePool` | 23 |
| `ConstantOfShape` | 21 |
| `GatherElements` | 17 |
| `GatherND` | 14 |
| `TopK` | 12 |
| `Resize` | 11 |
| `GridSample` | 9 |
| `Xor` | 6 |
| `Sign` | 5 |
| `Split` | 5 |
| `Pow` | 5 |
| `ArgMin` | 5 |
| `Sqrt` | 2 |
| `Flatten` | 2 |

**Top 10 — 3-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Slice → Slice → Slice` | 484 |
| 2 | `Where → Where → Where` | 386 |
| 3 | `Or → Or → Or` | 336 |
| 4 | `Mul → Mul → Mul` | 335 |
| 5 | `And → And → And` | 220 |
| 6 | `Equal → And → Equal` | 189 |
| 7 | `And → Equal → And` | 178 |
| 8 | `Gather → Gather → Gather` | 171 |
| 9 | `Slice → Pad → Slice` | 167 |
| 10 | `Max → Max → Max` | 167 |

**Top 10 — 4-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Slice → Slice → Slice → Slice` | 363 |
| 2 | `Where → Where → Where → Where` | 260 |
| 3 | `Or → Or → Or → Or` | 238 |
| 4 | `Mul → Mul → Mul → Mul` | 200 |
| 5 | `Equal → And → Equal → And` | 166 |
| 6 | `Max → Max → Max → Max` | 131 |
| 7 | `Slice → Pad → Slice → Pad` | 130 |
| 8 | `And → And → Add → Add` | 124 |
| 9 | `And → Equal → And → Equal` | 121 |
| 10 | `And → Add → Add → Where` | 120 |

**Top 10 — 5-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Slice → Slice → Slice → Slice → Slice` | 276 |
| 2 | `Where → Where → Where → Where → Where` | 180 |
| 3 | `Or → Or → Or → Or → Or` | 150 |
| 4 | `Mul → Mul → Mul → Mul → Mul` | 133 |
| 5 | `Equal → And → Equal → And → Equal` | 120 |
| 6 | `And → And → Add → Add → Where` | 120 |
| 7 | `And → Add → Add → Where → And` | 120 |
| 8 | `Add → Add → Where → And → And` | 120 |
| 9 | `Add → Where → And → And → Add` | 120 |
| 10 | `And → Equal → And → Equal → And` | 112 |


### thisray

- **Models solved:** 394
- **Errors:** 0
- **Unique op types:** 52
- **Avg nodes/model:** 77.5
- **Avg params/model:** 3,874
- **Avg model size:** 17.4 KB
- **Opsets used:** domain=ai.onnx:v10, domain=ai.onnx:v11, domain=ai.onnx:v12, domain=ai.onnx:v13, domain=ai.onnx:v17

**Op type distribution:**

| Op | Count |
|-----|-------|
| `Mul` | 6,359 |
| `Cast` | 3,225 |
| `Sub` | 1,983 |
| `Slice` | 1,901 |
| `Gather` | 1,700 |
| `Add` | 1,496 |
| `Constant` | 1,345 |
| `Less` | 1,281 |
| `ReduceSum` | 1,239 |
| `Pad` | 1,150 |
| `Equal` | 1,013 |
| `ReduceMax` | 938 |
| `Greater` | 877 |
| `Conv` | 739 |
| `Reshape` | 617 |
| `Sum` | 524 |
| `Max` | 476 |
| `Concat` | 458 |
| `MaxPool` | 394 |
| `ArgMax` | 381 |
| `Unsqueeze` | 340 |
| `And` | 309 |
| `Relu` | 282 |
| `MatMul` | 168 |
| `Squeeze` | 166 |
| `Where` | 149 |
| `Min` | 129 |
| `ConvTranspose` | 123 |
| `Not` | 92 |
| `Abs` | 90 |
| `CumSum` | 86 |
| `Div` | 75 |
| `Identity` | 72 |
| `Transpose` | 67 |
| `Or` | 60 |
| `ReduceMin` | 41 |
| `OneHot` | 30 |
| `Clip` | 29 |
| `Flatten` | 18 |
| `Floor` | 17 |
| `AveragePool` | 17 |
| `Neg` | 13 |
| `GatherND` | 12 |
| `ScatterElements` | 12 |
| `Mod` | 11 |
| `Resize` | 8 |
| `Split` | 8 |
| `Tile` | 6 |
| `ConstantOfShape` | 5 |
| `TopK` | 3 |
| `ReduceMean` | 2 |
| `Gemm` | 2 |

**Top 10 — 3-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Mul → Mul → Mul` | 859 |
| 2 | `Equal → Cast → Mul` | 692 |
| 3 | `Mul → Equal → Cast` | 638 |
| 4 | `Cast → Mul → Equal` | 524 |
| 5 | `Constant → Constant → Constant` | 520 |
| 6 | `Less → Cast → Mul` | 442 |
| 7 | `Cast → Mul → Mul` | 400 |
| 8 | `Mul → Less → Cast` | 387 |
| 9 | `Slice → Pad → Slice` | 380 |
| 10 | `Pad → Slice → Pad` | 376 |

**Top 10 — 4-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Mul → Equal → Cast → Mul` | 598 |
| 2 | `Mul → Mul → Mul → Mul` | 592 |
| 3 | `Cast → Mul → Equal → Cast` | 514 |
| 4 | `Equal → Cast → Mul → Equal` | 484 |
| 5 | `Pad → Slice → Pad → Slice` | 360 |
| 6 | `Constant → Constant → Constant → Constant` | 288 |
| 7 | `Slice → Pad → Slice → Pad` | 255 |
| 8 | `Sub → Mul → Less → Cast` | 247 |
| 9 | `Add → Add → Add → Add` | 223 |
| 10 | `Mul → Less → Cast → Mul` | 204 |

**Top 10 — 5-op sequences:**

| Rank | Sequence | Count |
|------|----------|-------|
| 1 | `Equal → Cast → Mul → Equal → Cast` | 484 |
| 2 | `Cast → Mul → Equal → Cast → Mul` | 477 |
| 3 | `Mul → Equal → Cast → Mul → Equal` | 456 |
| 4 | `Mul → Mul → Mul → Mul → Mul` | 423 |
| 5 | `Slice → Pad → Slice → Pad → Slice` | 239 |
| 6 | `Pad → Slice → Pad → Slice → Pad` | 236 |
| 7 | `Constant → Constant → Constant → Constant → Constant` | 216 |
| 8 | `Pad → Slice → Max → Pad → Slice` | 170 |
| 9 | `Add → Add → Add → Add → Add` | 165 |
| 10 | `Slice → Max → Pad → Slice → Max` | 152 |


---

## Cross-Competitor Pattern Analysis

### Op Presence Matrix

| Op | afr1ste | biohack44 | konbu17 | massimiliano | needless090 | octaviograu | thisray |
|---|---|---|---|---|---|---|---|
| `Abs` | ✓ (137) | ✓ (1,607) | ✓ (137) | ✓ (64) | ✓ (41) | ✓ (142) | ✓ (90) |
| `Add` | ✓ (3,209) | ✓ (3,140) | ✓ (2,876) | ✓ (1,225) | ✓ (1,388) | ✓ (1,459) | ✓ (1,496) |
| `And` | ✓ (1,683) | ✓ (6,058) | ✓ (1,683) | ✓ (2,477) | ✓ (110) | ✓ (2,680) | ✓ (309) |
| `ArgMax` | ✓ (350) | ✓ (416) | ✓ (355) | ✓ (496) | ✓ (88) | ✓ (389) | ✓ (381) |
| `ArgMin` | — | ✓ (6) | — | ✓ (8) | ✓ (5) | ✓ (5) | — |
| `AveragePool` | ✓ (2) | ✓ (17) | ✓ (2) | ✓ (19) | — | ✓ (23) | ✓ (17) |
| `Cast` | ✓ (4,961) | ✓ (9,480) | ✓ (5,277) | ✓ (3,175) | ✓ (1,417) | ✓ (2,641) | ✓ (3,225) |
| `Clip` | ✓ (81) | ✓ (382) | ✓ (81) | ✓ (103) | ✓ (25) | ✓ (213) | ✓ (29) |
| `Col2Im` | — | ✓ (1) | — | — | — | — | — |
| `Compress` | ✓ (293) | — | ✓ (263) | — | — | — | — |
| `Concat` | ✓ (438) | ✓ (590) | ✓ (437) | ✓ (421) | ✓ (148) | ✓ (456) | ✓ (458) |
| `Constant` | ✓ (10,290) | ✓ (466) | ✓ (9,971) | — | ✓ (1,532) | ✓ (24) | ✓ (1,345) |
| `ConstantOfShape` | ✓ (4) | ✓ (2) | ✓ (4) | — | — | ✓ (21) | ✓ (5) |
| `Conv` | ✓ (2,204) | ✓ (1,878) | ✓ (2,233) | ✓ (518) | ✓ (90) | ✓ (921) | ✓ (739) |
| `ConvTranspose` | ✓ (119) | ✓ (246) | ✓ (119) | ✓ (124) | — | ✓ (209) | ✓ (123) |
| `CumSum` | ✓ (72) | ✓ (207) | ✓ (72) | ✓ (106) | ✓ (9) | ✓ (124) | ✓ (86) |
| `Div` | ✓ (37) | ✓ (55) | ✓ (37) | ✓ (143) | ✓ (17) | ✓ (206) | ✓ (75) |
| `Einsum` | — | ✓ (54) | — | — | — | ✓ (48) | — |
| `Equal` | ✓ (2,303) | ✓ (902) | ✓ (2,618) | ✓ (1,139) | ✓ (838) | ✓ (1,525) | ✓ (1,013) |
| `Expand` | ✓ (1) | ✓ (792) | ✓ (1) | ✓ (27) | — | ✓ (127) | — |
| `Flatten` | ✓ (8) | ✓ (2) | ✓ (8) | ✓ (1) | — | ✓ (2) | ✓ (18) |
| `Floor` | ✓ (15) | ✓ (22) | ✓ (15) | ✓ (75) | ✓ (7) | ✓ (62) | ✓ (17) |
| `Gather` | ✓ (1,753) | ✓ (1,680) | ✓ (1,764) | ✓ (1,202) | ✓ (277) | ✓ (1,660) | ✓ (1,700) |
| `GatherElements` | — | ✓ (188) | — | ✓ (22) | — | ✓ (17) | — |
| `GatherND` | ✓ (91) | ✓ (13) | ✓ (10) | ✓ (14) | — | ✓ (14) | ✓ (12) |
| `Gemm` | — | — | — | — | — | — | ✓ (2) |
| `GlobalAveragePool` | — | ✓ (6) | — | — | — | — | — |
| `GlobalMaxPool` | — | ✓ (401) | — | ✓ (17) | — | ✓ (24) | — |
| `Greater` | ✓ (1,877) | ✓ (2,752) | ✓ (1,813) | ✓ (1,193) | ✓ (316) | ✓ (1,891) | ✓ (877) |
| `GreaterOrEqual` | ✓ (9) | ✓ (427) | ✓ (9) | ✓ (415) | — | ✓ (148) | — |
| `GridSample` | — | ✓ (9) | — | ✓ (6) | — | ✓ (9) | — |
| `Identity` | ✓ (164) | ✓ (11) | ✓ (164) | — | ✓ (10) | — | ✓ (72) |
| `Less` | ✓ (1,210) | ✓ (2,980) | ✓ (1,228) | ✓ (573) | ✓ (282) | ✓ (1,014) | ✓ (1,281) |
| `LessOrEqual` | — | ✓ (164) | — | ✓ (396) | — | ✓ (72) | — |
| `MatMul` | ✓ (207) | ✓ (1,103) | ✓ (207) | ✓ (44) | ✓ (25) | ✓ (181) | ✓ (168) |
| `Max` | ✓ (1,190) | ✓ (531) | ✓ (1,249) | ✓ (457) | ✓ (2,488) | ✓ (474) | ✓ (476) |
| `MaxPool` | ✓ (397) | ✓ (371) | ✓ (390) | ✓ (290) | ✓ (341) | ✓ (398) | ✓ (394) |
| `Min` | ✓ (116) | ✓ (110) | ✓ (134) | ✓ (417) | ✓ (57) | ✓ (171) | ✓ (129) |
| `Mod` | ✓ (18) | ✓ (21) | ✓ (18) | ✓ (96) | ✓ (9) | ✓ (28) | ✓ (11) |
| `Mul` | ✓ (9,327) | ✓ (12,024) | ✓ (9,017) | ✓ (2,490) | ✓ (4,223) | ✓ (3,454) | ✓ (6,359) |
| `Neg` | ✓ (34) | ✓ (14) | ✓ (34) | ✓ (24) | ✓ (12) | ✓ (28) | ✓ (13) |
| `Not` | ✓ (300) | ✓ (174) | ✓ (300) | ✓ (330) | ✓ (25) | ✓ (394) | ✓ (92) |
| `OneHot` | ✓ (18) | ✓ (97) | ✓ (18) | ✓ (47) | ✓ (9) | ✓ (53) | ✓ (30) |
| `Or` | ✓ (398) | ✓ (461) | ✓ (399) | ✓ (469) | ✓ (6) | ✓ (809) | ✓ (60) |
| `Pad` | ✓ (2,241) | ✓ (1,111) | ✓ (1,817) | ✓ (597) | ✓ (3,896) | ✓ (810) | ✓ (1,150) |
| `Pow` | — | ✓ (6) | — | — | — | ✓ (5) | — |
| `QLinearMatMul` | — | ✓ (16) | — | — | — | ✓ (26) | — |
| `ReduceMax` | ✓ (1,397) | ✓ (940) | ✓ (1,440) | ✓ (770) | ✓ (1,016) | ✓ (1,005) | ✓ (938) |
| `ReduceMean` | ✓ (2) | — | ✓ (2) | — | ✓ (2) | — | ✓ (2) |
| `ReduceMin` | ✓ (884) | ✓ (118) | ✓ (884) | ✓ (191) | ✓ (46) | ✓ (233) | ✓ (41) |
| `ReduceSum` | ✓ (2,133) | ✓ (2,733) | ✓ (1,704) | ✓ (878) | ✓ (931) | ✓ (1,402) | ✓ (1,239) |
| `Relu` | ✓ (194) | ✓ (133) | ✓ (195) | ✓ (60) | ✓ (234) | ✓ (108) | ✓ (282) |
| `Reshape` | ✓ (1,482) | ✓ (2,282) | ✓ (1,484) | ✓ (681) | ✓ (250) | ✓ (994) | ✓ (617) |
| `Resize` | ✓ (8) | ✓ (3) | ✓ (8) | ✓ (3) | ✓ (6) | ✓ (11) | ✓ (8) |
| `ScatterElements` | ✓ (791) | ✓ (7) | ✓ (791) | ✓ (3) | — | ✓ (28) | ✓ (12) |
| `ScatterND` | — | ✓ (218) | — | ✓ (49) | — | ✓ (25) | — |
| `Sign` | ✓ (1) | ✓ (5) | ✓ (1) | ✓ (11) | — | ✓ (5) | — |
| `Slice` | ✓ (5,921) | ✓ (2,833) | ✓ (5,433) | ✓ (1,197) | ✓ (4,501) | ✓ (1,835) | ✓ (1,901) |
| `Split` | ✓ (6) | ✓ (8) | ✓ (6) | ✓ (8) | ✓ (2) | ✓ (5) | ✓ (8) |
| `Sqrt` | — | ✓ (2) | — | ✓ (1) | — | ✓ (2) | — |
| `Squeeze` | ✓ (131) | ✓ (170) | ✓ (131) | ✓ (243) | ✓ (12) | ✓ (184) | ✓ (166) |
| `Sub` | ✓ (1,791) | ✓ (4,783) | ✓ (1,802) | ✓ (1,461) | ✓ (1,154) | ✓ (1,836) | ✓ (1,983) |
| `Sum` | ✓ (356) | ✓ (957) | ✓ (355) | ✓ (519) | ✓ (17) | ✓ (843) | ✓ (524) |
| `Tile` | ✓ (22) | ✓ (9) | ✓ (22) | ✓ (14) | ✓ (2) | ✓ (299) | ✓ (6) |
| `TopK` | ✓ (2) | ✓ (6) | ✓ (2) | ✓ (32) | ✓ (1) | ✓ (12) | ✓ (3) |
| `Transpose` | ✓ (83) | ✓ (200) | ✓ (83) | ✓ (42) | ✓ (21) | ✓ (100) | ✓ (67) |
| `Unsqueeze` | ✓ (1,679) | ✓ (896) | ✓ (1,651) | ✓ (198) | ✓ (29) | ✓ (363) | ✓ (340) |
| `Where` | ✓ (158) | ✓ (1,476) | ✓ (159) | ✓ (1,688) | ✓ (63) | ✓ (2,670) | ✓ (149) |
| `Xor` | — | ✓ (7) | — | ✓ (4) | — | ✓ (6) | — |

### Building Blocks — Ops That Solve the Most Tasks

An op is considered a 'building block' if it appears in the solution for
many different tasks. Below we count in how many *distinct tasks* each op appears:

| Op | Tasks using it | Competitors using it |
|---|----------------|---------------------|
| `Mul` | 1924 | 7 |
| `Sub` | 1789 | 7 |
| `Slice` | 1788 | 7 |
| `Cast` | 1737 | 7 |
| `ReduceSum` | 1682 | 7 |
| `Pad` | 1553 | 7 |
| `Greater` | 1509 | 7 |
| `Concat` | 1293 | 7 |
| `ReduceMax` | 1290 | 7 |
| `Add` | 1202 | 7 |
| `Reshape` | 1125 | 7 |
| `Conv` | 1031 | 7 |
| `Gather` | 946 | 7 |
| `Less` | 791 | 7 |
| `Where` | 737 | 7 |
| `Equal` | 710 | 7 |
| `Constant` | 701 | 6 |
| `And` | 695 | 7 |
| `Sum` | 677 | 7 |
| `ArgMax` | 544 | 7 |
| `Compress` | 535 | 2 |
| `Max` | 407 | 7 |
| `Not` | 340 | 7 |
| `Or` | 286 | 7 |
| `Unsqueeze` | 272 | 7 |
| `MaxPool` | 260 | 7 |
| `Relu` | 253 | 7 |
| `MatMul` | 214 | 7 |
| `Squeeze` | 206 | 7 |
| `Div` | 194 | 7 |
| `ReduceMin` | 183 | 7 |
| `Abs` | 177 | 7 |
| `Transpose` | 172 | 7 |
| `CumSum` | 138 | 7 |
| `Min` | 136 | 7 |
| `Clip` | 127 | 7 |
| `OneHot` | 126 | 7 |
| `ConvTranspose` | 111 | 6 |
| `Floor` | 85 | 7 |
| `Mod` | 78 | 7 |
| `Neg` | 76 | 7 |
| `LessOrEqual` | 67 | 3 |
| `Identity` | 61 | 5 |
| `GreaterOrEqual` | 61 | 5 |
| `Tile` | 57 | 7 |
| `Resize` | 40 | 7 |
| `TopK` | 40 | 7 |
| `Expand` | 40 | 5 |
| `Flatten` | 35 | 6 |
| `Split` | 34 | 7 |
| `ScatterElements` | 31 | 6 |
| `ScatterND` | 31 | 3 |
| `GatherElements` | 26 | 3 |
| `GridSample` | 24 | 3 |
| `GatherND` | 18 | 6 |
| `ConstantOfShape` | 18 | 5 |
| `Sign` | 16 | 5 |
| `Xor` | 14 | 3 |
| `ArgMin` | 14 | 4 |
| `AveragePool` | 13 | 6 |
| `Sqrt` | 5 | 3 |
| `QLinearMatMul` | 5 | 2 |
| `ReduceMean` | 4 | 4 |
| `Einsum` | 4 | 2 |
| `GlobalMaxPool` | 4 | 3 |
| `Pow` | 3 | 2 |
| `Col2Im` | 1 | 1 |
| `GlobalAveragePool` | 1 | 1 |
| `Gemm` | 1 | 1 |

### Model Size Comparison

| Competitor | Avg Size (KB) | Min (KB) | Max (KB) | Total (MB) |
|-----------|--------------|----------|----------|-----------|
| afr1ste | 33.4 | — | — | 13.1 |
| biohack44 | 28.1 | — | — | 11.0 |
| konbu17 | 32.8 | — | — | 12.9 |
| massimiliano | 6.0 | — | — | 2.4 |
| needless090 | 20.0 | — | — | 4.9 |
| octaviograu | 12.9 | — | — | 5.0 |
| thisray | 17.4 | — | — | 6.7 |

*Note: Min/max sizes require a second pass; shown as — for now.*

---

## Detailed Statistics (Second Pass)

### Model Size Distribution

| Competitor | Min (KB) | Median (KB) | Max (KB) | Avg (KB) | Total (MB) |
|-----------|----------|-------------|----------|----------|-----------|
| afr1ste | 0.2 | 5.5 | 905.7 | 33.4 | 13.1 |
| biohack44 | 0.2 | 3.8 | 1263.7 | 28.1 | 11.0 |
| konbu17 | 0.2 | 5.4 | 905.7 | 32.8 | 12.9 |
| massimiliano | 0.2 | 3.3 | 220.6 | 6.0 | 2.4 |
| needless090 | 0.1 | 4.8 | 1033.3 | 20.0 | 4.9 |
| octaviograu | 0.2 | 4.3 | 319.8 | 12.9 | 5.0 |
| thisray | 0.1 | 3.9 | 1033.3 | 17.4 | 6.7 |

### Node Count Distribution

| Competitor | Min | Median | Max | Avg |
|-----------|-----|--------|-----|-----|
| afr1ste | 1 | 50 | 3848 | 156.1 |
| biohack44 | 1 | 33 | 14744 | 171.9 |
| konbu17 | 1 | 49 | 3848 | 151.9 |
| massimiliano | 1 | 28 | 1973 | 68.2 |
| needless090 | 1 | 39 | 1869 | 103.1 |
| octaviograu | 1 | 31 | 2428 | 87.3 |
| thisray | 1 | 36 | 1522 | 77.5 |

### Parameter Count Distribution

| Competitor | Min | Median | Max | Avg |
|-----------|-----|--------|-----|-----|
| afr1ste | 0 | 2 | 28,282 | 678 |
| biohack44 | 0 | 170 | 229,498 | 3,420 |
| konbu17 | 0 | 2 | 28,282 | 679 |
| massimiliano | 0 | 103 | 13,735 | 471 |
| needless090 | 0 | 130 | 261,000 | 3,015 |
| octaviograu | 0 | 159 | 144,766 | 1,326 |
| thisray | 0 | 152 | 261,000 | 3,854 |

---

## Motif Analysis (Non-Constant Op Patterns)

Stripping leading `Constant` nodes to find the actual computational motifs.

### Top 20 — First 3 Non-Constant Ops

| Rank | Motif | Tasks Using | Competitors |
|------|-------|-------------|-------------|
| 1 | `('ReduceSum', 'Greater', 'Reshape')` | 462 | 2 |
| 2 | `('Slice', 'Slice', 'Slice')` | 137 | 7 |
| 3 | `('Slice', 'Cast', 'Slice')` | 125 | 3 |
| 4 | `('ReduceSum', 'Greater', 'Cast')` | 48 | 7 |
| 5 | `('Slice', 'Cast', 'ReduceSum')` | 48 | 3 |
| 6 | `('Slice', 'Cast', 'Conv')` | 42 | 5 |
| 7 | `('Gather', 'Gather', 'Gather')` | 37 | 6 |
| 8 | `('Conv', 'Relu', 'Conv')` | 35 | 4 |
| 9 | `('Slice', 'Slice', 'ReduceMax')` | 35 | 7 |
| 10 | `('Cast', 'Slice', 'Slice')` | 33 | 5 |
| 11 | `('Slice', 'ReduceSum', 'Greater')` | 32 | 6 |
| 12 | `('Slice', 'ReduceMax', 'ReduceMax')` | 31 | 6 |
| 13 | `('Slice', 'Slice', 'Cast')` | 30 | 3 |
| 14 | `('Slice', 'Slice', 'ReduceSum')` | 30 | 5 |
| 15 | `('Slice', 'Reshape', 'Cast')` | 29 | 3 |
| 16 | `('Slice', 'ReduceSum', 'ReduceSum')` | 26 | 5 |
| 17 | `('Conv', 'ReduceMax', 'Mul')` | 24 | 3 |
| 18 | `('Cast', 'Gather', 'Gather')` | 21 | 3 |
| 19 | `('Cast', 'Slice', 'Cast')` | 21 | 3 |
| 20 | `('Slice', 'ReduceSum', 'ReduceMax')` | 20 | 5 |

### Top 20 — First 4 Non-Constant Ops

| Rank | Motif | Tasks Using | Competitors |
|------|-------|-------------|-------------|
| 1 | `('ReduceSum', 'Greater', 'Reshape', 'Compress')` | 462 | 2 |
| 2 | `('Slice', 'Cast', 'Slice', 'Cast')` | 94 | 3 |
| 3 | `('Slice', 'Slice', 'Slice', 'Slice')` | 61 | 7 |
| 4 | `('ReduceSum', 'Greater', 'Cast', 'ReduceMax')` | 34 | 5 |
| 5 | `('Conv', 'Relu', 'Conv', 'ReduceMax')` | 20 | 4 |
| 6 | `('Slice', 'Slice', 'ReduceMax', 'ReduceMax')` | 20 | 7 |
| 7 | `('Gather', 'Gather', 'Gather', 'Gather')` | 19 | 3 |
| 8 | `('Slice', 'ReduceSum', 'Greater', 'Cast')` | 18 | 6 |
| 9 | `('Slice', 'Slice', 'Cast', 'Cast')` | 18 | 2 |
| 10 | `('Cast', 'Gather', 'Gather', 'Gather')` | 16 | 3 |
| 11 | `('Slice', 'Cast', 'Conv', 'Conv')` | 15 | 3 |
| 12 | `('Slice', 'Cast', 'Slice', 'Slice')` | 15 | 3 |
| 13 | `('Cast', 'Slice', 'Cast', 'ReduceMax')` | 15 | 3 |
| 14 | `('Slice', 'Slice', 'Slice', 'Sub')` | 15 | 2 |
| 15 | `('Slice', 'Reshape', 'Cast', 'Slice')` | 14 | 2 |
| 16 | `('Slice', 'Conv', 'Greater', 'Cast')` | 14 | 6 |
| 17 | `('Slice', 'ReduceMax', 'ReduceMax', 'ReduceMax')` | 13 | 5 |
| 18 | `('Slice', 'ReduceMax', 'ReduceMax', 'Reshape')` | 13 | 4 |
| 19 | `('Slice', 'Reshape', 'Cast', 'Not')` | 12 | 2 |
| 20 | `('Conv', 'Conv', 'Greater', 'Cast')` | 12 | 3 |

---

## Task Complexity Distribution

| Node Count Range | Models | % of Total |
|-----------------|--------|-----------|
| 1-10 | 397 | 15.0% |
| 11-25 | 597 | 22.5% |
| 26-50 | 619 | 23.4% |
| 51-100 | 486 | 18.4% |
| 101-200 | 256 | 9.7% |
| 201-500 | 189 | 7.1% |
| 500+ | 104 | 3.9% |

### Top 15 — Most Complex Tasks (by node count)

| Rank | Competitor | Task | Nodes |
|------|-----------|------|-------|
| 1 | biohack44 | task153.onnx | 14744 |
| 2 | biohack44 | task366.onnx | 12512 |
| 3 | biohack44 | task209.onnx | 4286 |
| 4 | afr1ste | task153.onnx | 3848 |
| 5 | konbu17 | task153.onnx | 3848 |
| 6 | afr1ste | task363.onnx | 3002 |
| 7 | konbu17 | task363.onnx | 3002 |
| 8 | biohack44 | task319.onnx | 2709 |
| 9 | afr1ste | task366.onnx | 2597 |
| 10 | konbu17 | task366.onnx | 2597 |
| 11 | afr1ste | task089.onnx | 2495 |
| 12 | afr1ste | task233.onnx | 2445 |
| 13 | konbu17 | task233.onnx | 2445 |
| 14 | octaviograu | submission/task233.onnx | 2428 |
| 15 | afr1ste | task076.onnx | 2413 |

### Top 15 — Simplest Tasks (by node count)

| Rank | Competitor | Task | Nodes |
|------|-----------|------|-------|
| 1 | afr1ste | task053.onnx | 1 |
| 2 | afr1ste | task385.onnx | 1 |
| 3 | biohack44 | task015.onnx | 1 |
| 4 | biohack44 | task016.onnx | 1 |
| 5 | biohack44 | task053.onnx | 1 |
| 6 | biohack44 | task073.onnx | 1 |
| 7 | biohack44 | task083.onnx | 1 |
| 8 | biohack44 | task095.onnx | 1 |
| 9 | biohack44 | task098.onnx | 1 |
| 10 | biohack44 | task099.onnx | 1 |
| 11 | biohack44 | task108.onnx | 1 |
| 12 | biohack44 | task113.onnx | 1 |
| 13 | biohack44 | task116.onnx | 1 |
| 14 | biohack44 | task120.onnx | 1 |
| 15 | biohack44 | task122.onnx | 1 |
