# Flood Fill Task Analysis — NeuroGolf 2026

## Summary

61 tasks classified as `flood_fill` (or `flood_fill_color`), representing ~15% of all 400 tasks. These break into **6 distinct sub-types** based on the actual fill operation.

---

## Sub-Types Found

### 1. Grid Section Partition Fill (16 tasks)
**Tasks:** 55, 63, 80, 151, 212, 286, 299, 303, 306, 358, 215, 243, 265, 278, 302, 336

**Pattern:** Grid lines (color 8) partition the grid into rectangular cells. Each cell is filled with a specific color based on its position relative to the grid lines.

**Example (Task 55):** Input has 8-color grid lines forming a 3x3-ish structure. Output fills each enclosed rectangular region with a different color (2, 4, 6, 3, 1) depending on position.

**Sub-variants:**
- **Bounded region fill**: Fill all zeros inside a closed boundary (Tasks 63, 80, 162)
- **Position-based fill**: Color depends on row/column position within the grid (Tasks 55, 151, 306)

**ONNX ops needed:**
- `Equal` + `Where` to detect grid lines (color 8)
- `Conv2d` with horizontal/vertical kernels to detect line segments
- `ConnectedComponents` (custom op) to find enclosed regions
- `ScatterND` or `Where` to assign fill color per region

---

### 2. Seed-Based Pattern Fill (14 tasks)
**Tasks:** 2, 15, 47, 171, 200, 232, 246, 256, 323, 328, 335, 345, 273, 27

**Pattern:** Isolated seed pixels trigger specific fill patterns around them. The fill pattern depends on the seed's color.

**Example (Task 15):**
- Seed color 2 → place color 4 at 4 diagonal neighbors
- Seed color 1 → place color 7 at 4 adjacent neighbors (cross)
- Seed color 6 → place color 7 at adjacent neighbors
- Seed color 8 → no fill

**Example (Task 47):**
- Seed color 8 → fill entire row and column with 8, intersection gets color 2
- Seed color 7 → fill entire row and column with 7, intersection gets color 2

**Sub-variants:**
- **Cross fill**: Fill row + column from seed (Tasks 47, 60, 90)
- **Diagonal fill**: Fill diagonals from seed (Task 323)
- **Neighbor pattern**: Fill specific neighbor positions (Tasks 2, 15, 105)
- **Border/frame fill**: Draw border around grid from seed (Task 171)
- **Directional fill**: Fill in L-shapes or specific directions (Tasks 246, 200)

**ONNX ops needed:**
- `NonZero` to find seed positions
- `Equal` to match seed colors
- `Pad` + `Slice` to access neighbor positions
- `Where` + `ScatterND` to place fill colors
- `Gather` to select pattern based on seed color

---

### 3. Connected Component Fill (8 tasks)
**Tasks:** 27, 63, 137, 162, 331, 341, 119, 126

**Pattern:** Flood-fill from seed pixels through connected zeros using 4-connectivity. All reachable zeros get filled with a single color.

**Example (Task 137):** Input has 3 seed pixels (color 8). Output fills all connected zeros with color 8 using BFS from seeds.

**Example (Task 27):** Input has objects (color 1). Output fills adjacent zeros with color 2, but only the region connected to the bottom-left of each object.

**ONNX ops needed:**
- `NonZero` for seed detection
- `Equal` + `And` for connectivity mask
- **Iterative dilation** (Loop + Conv2d with 3x3 kernel + clip): dilate mask by 1 pixel per iteration until stable
- `Where` to apply fill color to final mask
- This is the hardest to express in pure ONNX — iterative loop needed

---

### 4. Column/Row Linear Fill (10 tasks)
**Tasks:** 60, 90, 113, 148, 176, 268, 288, 322, 343, 348, 350, 352

**Pattern:** Two colored pixels on the same row/column. Fill the space between them with a color (often the average or a midpoint marker).

**Example (Task 60):** Two pixels on same row (colors 1 and 2). Output fills between them: left half gets color 1, right half gets color 2, midpoint gets color 5.

**Example (Task 90):** Fill contiguous zeros between two non-zero values along a row with color 6.

**Sub-variants:**
- **Midpoint fill**: Fill between two pixels, midpoint gets special color (Task 60)
- **Gap fill**: Fill zeros between any two non-zero pixels (Tasks 90, 113)
- **Directional extend**: Extend a single pixel's color in a direction (Tasks 148, 176, 343, 348, 350, 352)

**ONNX ops needed:**
- `NonZero` to find pixel positions
- `ArgMin`/`ArgMax` or `Sort` to find left/right or top/bottom bounds
- `Range` + `ScatterND` to fill between bounds
- `Where` for conditional fill

---

### 5. Object Projection Fill (5 tasks)
**Tasks:** 126, 145, 27, 157, 166

**Pattern:** Objects in the input project features (shadows, extensions) in a specific direction. The fill color often matches the projecting object.

**Example (Task 126):** Each object projects downward: a color-4 pixel appears at the bottom row directly below the object's horizontal center.

**Example (Task 145):** Grid regions are filled with the color of their left-border grid cell. Corner cells get color 8.

**ONNX ops needed:**
- `NonZero` to find object pixels
- `ReduceMax`/`ReduceMin` per column to find object bounds
- `Gather` + `ScatterND` to project fill color
- `Where` for conditional placement

---

### 6. Enclosed Region Fill (8 tasks)
**Tasks:** 2, 105, 162, 157, 197, 219, 230, 341

**Pattern:** Find regions completely enclosed by non-zero pixels. Fill enclosed zeros with a specific color (often alternating).

**Example (Task 2):** Color-3 pixels form boundaries. Enclosed zero regions get filled with color 4.

**Example (Task 105):** Alternating enclosed regions get filled with color 2, creating a checkerboard-like pattern.

**ONNX ops needed:**
- `Conv2d` to detect boundary pixels
- **Connected components** to identify enclosed regions
- Region labeling + position-based color assignment
- `Where` to apply fill

---

## Sub-Type Count

| Sub-Type | Count | % of Flood Fill |
|----------|-------|----------------|
| Grid Section Partition Fill | 16 | 26% |
| Seed-Based Pattern Fill | 14 | 23% |
| Column/Row Linear Fill | 10 | 16% |
| Enclosed Region Fill | 8 | 13% |
| Connected Component Fill | 8 | 13% |
| Object Projection Fill | 5 | 8% |
| **Total** | **61** | **100%** |

---

## Representative Examples Per Sub-Type

### Grid Section Partition Fill
- **Task 55** (18x19): 3x3 grid, 5 fill colors by position
- **Task 151** (4x4): Small grid, simple partition
- **Task 306** (19x19): Large grid, positional fill

### Seed-Based Pattern Fill
- **Task 15** (9x9): Color-dependent neighbor patterns
- **Task 47** (9x9): Cross fill from seeds
- **Task 200** (10x10): Directional column fill from single seed
- **Task 323** (13x13): Diagonal X pattern from seed

### Column/Row Linear Fill
- **Task 60** (5x11): Midpoint marker between two pixels
- **Task 90** (3x30): Fill zeros between non-zero pixels
- **Task 348** (5x7): Directional column fill

### Enclosed Region Fill
- **Task 2** (6x6): Enclosed by color 3, filled with 4
- **Task 105** (9x13): Alternating checkerboard fill
- **Task 162** (20x20): Bounded regions filled with 1

### Connected Component Fill
- **Task 137** (23x23): BFS fill from 3 seeds
- **Task 27** (10x10): Adjacent region fill
- **Task 126** (8x8): Object-bottom projection

### Object Projection Fill
- **Task 126** (8x8): Project to bottom row
- **Task 145** (18x13): Project left-border color into region

---

## Suggested ONNX Op Patterns

### Pattern A: Grid Detection + Region Fill (for Grid Section Partition)
```
Equal(grid, 8) → grid_mask
Conv2d(grid_mask, horizontal_kernel) → h_lines
Conv2d(grid_mask, vertical_kernel) → v_lines
ConnectedComponents(h_lines | v_lines) → region_labels
Where(region_labels == target_label, fill_color, original)
```

### Pattern B: Seed Detection + Neighbor Fill (for Seed-Based Pattern)
```
NonZero(seed_mask) → seed_positions
Gather(seed_colors, seed_positions) → colors
For each color in unique(colors):
  Equal(seed, color) → mask
  Dilate(mask, kernel) → neighbor_mask
  Where(neighbor_mask, pattern_color[color], result)
```

### Pattern C: Iterative BFS (for Connected Component Fill)
```
seed_mask = Equal(grid, seed_color)
For i in range(max_dim):
  dilated = Conv2d(seed_mask, 3x3_ones) > 0
  connected = dilated & Equal(grid, 0)
  seed_mask = seed_mask | connected
Where(seed_mask, fill_color, grid)
```
**Note:** Requires ONNX Loop op for iteration.

### Pattern D: Bounds Detection + Linear Fill (for Column/Row Fill)
```
non_zero = Where(grid > 0)
left = ArgMax(non_zero, axis=1)
right = ArgMax(Reverse(non_zero), axis=1)
For each row: fill grid[row, left:right] with fill_color
```

### Pattern E: Directional Projection (for Object Projection)
```
col_max = ReduceMax(Where(grid > 0, row_indices, 0), axis=0)
For each object column:
  project(grid[:, col], fill_color, start=row_max[col])
```

---

## Key Observations

1. **No standard BFS flood fill exists in ONNX.** The iterative connected-component fill (Pattern C) is the hardest — requires Loop op or fixed-iteration unrolling.

2. **Most tasks can be decomposed into:** detect seeds → compute neighbor/region masks → assign colors. This is a scatter/gather pattern, not a traditional flood fill.

3. **Color assignment is often position-dependent**, not just connectivity-dependent. Many tasks need row/column index information alongside connectivity.

4. **Grid detection is a recurring primitive.** Color 8 serves as a "wall" in ~20 tasks. A dedicated grid-line detector would help.

5. **The midpoint/gap-fill pattern (tasks 60, 90) is essentially a 1D scan**, not a 2D flood fill. Simpler to implement.

6. **Task 171 (border fill) is trivial** — just set edge pixels to 8, keep interior as-is. This is a slice + assign, not a flood fill at all.
