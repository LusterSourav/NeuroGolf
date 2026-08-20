# Pre-Solved ONNX Models: Op Pattern Analysis

## Overview

Analyzed ONNX models from 7 competitors across 401 ARC tasks. All models share
identical I/O: `[1, 10, 30, 30]` (batch x channels x height x width) representing
10 color-channel 30x30 grids.

| Competitor | Models | Avg Size | Unique Ops |
|------------|--------|----------|------------|
| afr1ste | 401 | 33.4 KB | 55 |
| biohack44 | 400 | 16.0 KB | ~50 |
| konbu17 | 401 | 33.4 KB | 55 |
| needless090 | 252 | varies | ~50 |
| massimiliano | 400 | 6.9 KB | ~50 |
| octaviograu | 400 | 15.7 KB | ~50 |
| thisray | 394 | 17.4 KB | 52 |

**Note:** afr1ste and konbu17 appear to produce identical models (same op
counts, same file sizes). needless090 and thisray also share many identical
signatures. This suggests 3-4 independent solver approaches, not 7.

---

## 1. Global Op Frequency (All Competitors Combined)

| Op | Count | Role in ARC |
|----|-------|-------------|
| **Mul** | 46,894 | Color remapping, masking, scaling |
| **Cast** | 30,176 | Type promotion (int->float, bool->int) |
| **Constant** | 23,628 | Baked-in constants from training |
| **Slice** | 23,621 | Grid sub-region extraction |
| **And** | 15,000 | Boolean logic for mask composition |
| **Sub** | 14,810 | Pixel difference, coordinate math |
| **Add** | 14,793 | Offset, accumulation |
| **Pad** | 11,622 | Boundary handling (always constant mode) |
| **ReduceSum** | 11,020 | Counting, aggregation across axes |
| **Greater** | 10,719 | Threshold comparisons |
| **Equal** | 10,338 | Color identity checks |
| **Gather** | 10,036 | Indexing along axes (axis=2,3 most common) |
| **Conv** | 8,583 | Pattern matching via learned kernels |
| **Less** | 8,568 | Threshold comparisons |
| **Reshape** | 7,790 | Tensor dimension changes |
| **ReduceMax** | 7,506 | Find max per row/col/region |
| **Max** | 6,865 | Element-wise maximum |
| **Where** | 6,363 | Conditional selection (ternary) |
| **Unsqueeze** | 5,156 | Dimension expansion for broadcasting |
| **Sum** | 3,571 | Element-wise addition |
| **Concat** | 2,948 | Tensor concatenation |
| **Or** | 2,602 | Boolean mask union |
| **MaxPool** | 2,581 | Local max (neighborhood operations) |
| **ArgMax** | 2,475 | Find position of max value |
| **ReduceMin** | 2,397 | Find min per region |
| **Abs** | 2,218 | Absolute difference |
| **MatMul** | 1,935 | Linear transforms, rotation matrices |
| **ScatterElements** | 1,632 | Write-back to grid positions |
| **Not** | 1,615 | Boolean negation |
| **Relu** | 1,206 | Activation (in Conv networks) |

---

## 2. Common Op Sequences/Patterns

### Top Bigrams (2-op patterns)
| Pattern | Count | Interpretation |
|---------|-------|----------------|
| `Constant -> Constant` | 16,791 | Baked-in parameter sequences |
| `Cast -> Mul` | 11,417 | Type promotion then color remap |
| `Mul -> Mul` | 11,296 | Chained color transformations |
| `Pad -> Slice` | 8,529 | Pad-then-extract (border handling) |
| `And -> Cast` | 6,729 | Mask composition then convert |
| `Slice -> Slice` | 6,039 | Nested sub-grid extraction |
| `Add -> Add` | 5,222 | Coordinate offset chaining |
| `Mul -> ReduceSum` | 5,170 | Weighted count (masked sum) |
| `Equal -> Cast` | 5,041 | Color check then boolean->int |
| `Sub -> Mul` | 4,906 | Difference then scale |

### Top Trigrams (3-op patterns)
| Pattern | Count | Interpretation |
|---------|-------|----------------|
| `Constant -> Constant -> Constant` | ~10,000 | Multi-parameter sequences |
| `Slice -> Slice -> Slice` | ~3,000 | Deep sub-grid extraction |
| `Equal -> Cast -> Mul` | ~3,000 | Color check + remap pattern |
| `Mul -> Equal -> Cast` | ~2,500 | Remap + check pattern |
| `Slice -> Pad -> Slice` | ~2,000 | Border-aware extraction |

---

## 3. How Specific Operations Are Handled

### Color Remapping

The dominant pattern is `Mul`-based remapping:

1. **One-hot encoding**: Input `[1,10,30,30]` is treated as 10 one-hot channels.
   Each channel represents one color.

2. **Equality check**: `Equal` compares each channel against a target color value,
   producing a boolean mask.

3. **Cast + Mul**: Boolean mask is cast to float, then `Mul` with the new color
   value. Multiple `Mul` chains apply remapping for each color.

4. **ReduceSum**: Aggregates across color channels to produce the final remapped
   grid.

Key op sequence: `Equal -> Cast -> Mul -> Mul -> ... -> ReduceSum`

The `ScatterElements` op (with `reduction='add'`) is used by afr1ste/konbu17
for direct pixel write-back during remapping.

### Spatial Transformations

**Transpose** (rotation/flip):
- `perm: [0, 1, 3, 2]` = horizontal flip (swap H,W)
- `perm: [0, 1, 2, 4, 3, 5]` = used in 6D reshape patterns
- Most common: axis swap for 90-degree rotations

**MatMul** (rotation matrices):
- Used with rotation matrix constants for arbitrary-angle rotations
- Typically: `MatMul -> Transpose -> MatMul` chain for rotation composition

**Gather** (coordinate indexing):
- `Gather(axis=2)` and `Gather(axis=3)` = extract rows/columns
- Used for reading specific pixel positions

**CumSum** (cumulative patterns):
- Used by massimiliano for flood-fill/connected-component patterns
- `CumSum(reverse=0)` and `CumSum(reverse=1)` for bidirectional scans

### Pattern Completion/Filling

**Conv** (pattern matching):
- `kernel_shape: [3,3]` with `pads: [1,1,1,1]` = 3x3 pattern detection
- `kernel_shape: [1,1]` = per-pixel transform
- `kernel_shape: [5,5]`, `[6,6]` = larger neighborhood patterns
- `group=9` = depthwise convolution (per-channel independent processing)
- `kernel_shape: [30,30]` with full padding = global pattern (whole-grid match)

**MaxPool** (neighborhood operations):
- `kernel_shape: [3,1]` with vertical padding = column-wise local max
- `kernel_shape: [1,3]` with horizontal padding = row-wise local max
- Used for dilation/erosion-style morphological operations

**Pad** (border extension):
- Always `mode='constant'` (zero padding)
- Used before Slice for border-aware extraction
- `pads: [1,1,1,1]` for 1-pixel border

### Object Manipulation

**ScatterND** (write-back):
- `reduction='add'` = accumulate values at positions
- No reduction = direct write
- Used for placing objects at calculated positions

**Tile** (repetition):
- Tiles extracted patterns across the grid
- Used for tiling small patterns to fill larger areas

**Resize** (scaling):
- `mode='nearest'` with `nearest_mode='floor'`
- `coordinate_transformation_mode='asymmetric'`
- Used for upscaling/downscaling patterns

### Grid-Based Operations

**ReduceSum on axes [2,3]**: Sum over spatial dimensions (count non-zero per channel)
**ReduceSum on axes [0,1,2,3]**: Global sum (total count)
**ReduceMax on axes [2]**: Row-wise max
**ReduceMax on axes [3]**: Column-wise max
**ArgMax**: Find position of maximum along an axis

---

## 4. Conv Kernel Analysis

| Kernel Size | Count | Use Case |
|-------------|-------|----------|
| 1x1 | 540 | Per-pixel channel transform |
| 3x3 | 421 | Local pattern detection |
| 5x5 | 328 | Medium neighborhood |
| 4x4 | 281 | Even-sized patterns |
| 6x6 | 184 | Larger neighborhood |
| 2x2 | 140 | Small block patterns |
| 30x30 | 26 | Whole-grid global match |

Most convolutions use `pads: [1,1,1,1]` (same padding) or `pads: [0,0,0,0]` (valid).

---

## 5. Transpose Patterns

| Perm | Count | Meaning |
|------|-------|---------|
| `[0,1,3,2]` | 101 | Horizontal flip (swap W,H) |
| `[0,1,2,4,3,5]` | 80 | 6D swap (reshape intermediate) |
| `[1,0]` | 14 | 2D transpose |
| `[0,2,1]` | 9 | Channel swap |

---

## 6. Model Size Distribution

| Competitor | Avg | Min | Max | Notes |
|------------|-----|-----|-----|-------|
| massimiliano | 6.9 KB | 0.2 KB | 55.4 KB | Most compact |
| biohack44 | 16.0 KB | 0.4 KB | 286.8 KB | |
| octaviograu | 15.7 KB | 0.4 KB | 294.7 KB | |
| afr1ste | 33.4 KB | 1.0 KB | 163.4 KB | |
| konbu17 | 33.4 KB | 1.0 KB | 163.4 KB | Identical to afr1ste |
| needless090 | varies | 0.4 KB | 1033 KB | Largest models |
| thisray | 31.3 KB | 0.4 KB | 1033 KB | Shares with needless090 |

---

## 7. Solver Families (Identified Approaches)

### Family A: "Conv-ReduceSum" (afr1ste, konbu17)
- **Pattern**: `ReduceSum -> Greater -> Reshape -> Compress -> ... -> Conv`
- **Strategy**: Use Conv with baked-in weights as pattern matchers
- **Size**: Medium (15-35 KB avg)
- **Unique ops**: `Compress`, `ScatterElements`

### Family B: "Slice-Conv" (biohack44, octaviograu)
- **Pattern**: `Slice -> Cast -> Conv -> Conv -> ...`
- **Strategy**: Slice grid regions, apply Conv chains
- **Size**: Small-medium (15-16 KB avg)
- **Unique ops**: Direct slicing without Compress preamble

### Family C: "MaxPool-Morphology" (needless090, thisray)
- **Pattern**: `Constant -> Slice -> ... -> MaxPool -> MaxPool -> ...`
- **Strategy**: Morphological operations via MaxPool + Mul chains
- **Size**: Bimodal (very small or very large, up to 1MB)
- **Unique ops**: Heavy MaxPool usage for dilation/erosion

### Family D: "GatherND-MatMul" (biohack44/task009, octaviograu/task009)
- **Pattern**: `GatherND -> Reshape -> MatMul -> ... -> ConvTranspose`
- **Strategy**: Index-based gathering with matrix transforms
- **Size**: ~30 KB
- **Unique ops**: `GatherND`, `ConvTranspose` with `group=9`

### Family E: "ArgMax-OneHot" (biohack44/task007, massimiliano/task007)
- **Pattern**: `Slice -> ArgMax -> Reshape -> Concat -> ... -> OneHot`
- **Strategy**: Find dominant color, create one-hot mask, tile
- **Size**: Small (~1.5 KB)
- **Unique ops**: `OneHot`, `Tile`

---

## 8. Key Observations for Solver Design

1. **All solutions are deterministic**: No randomness, no learning at inference.
   Every op is either a fixed transformation or a data-dependent branch.

2. **Color = channel index**: The 10-channel encoding means color N is channel N.
   Most solutions extract/compare per-channel.

3. **Boolean ops dominate**: `And`, `Or`, `Not`, `Equal`, `Greater`, `Less`,
   `Cast(bool->float)`, `Where` form the core logic for conditional coloring.

4. **Conv is pattern matching, not learning**: Conv kernels are baked constants
   that detect specific spatial patterns (3x3, 5x5, etc.).

5. **Pad-Slice is the standard border pattern**: Pad with zeros, then Slice to
   extract neighborhoods with boundary handling.

6. **ReduceSum over channels** counts how many color conditions are met.
   `ReduceSum(axis=1)` = per-pixel color count.

7. **ArgMax finds dominant color**: `ArgMax(axis=1)` on the 10-channel tensor
   gives the color index at each pixel.

8. **Gather(axis=2/3)** extracts rows or columns for row/column-wise operations.

9. **The simplest tasks** (task000, task015, task016) have near-identical
   solutions across all competitors, suggesting these are "base patterns."

10. **Complex tasks diverge wildly**: task001, task002, task009 etc. show 4-6
    completely different approaches, suggesting these require creative problem
    decomposition that different solvers handle differently.
