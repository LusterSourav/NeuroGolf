# Pattern Complete & Dilate Task Analysis

## Summary

| Category | Count | Grid sizes | Key trait |
|----------|-------|------------|-----------|
| pattern_complete | 53 | 2×2 to 30×30 | Sparse input → filled output |
| dilate | 35 | 3×3 to 29×29 | Objects grow borders/fill regions |

---

## Pattern Complete (53 tasks)

### Sub-type breakdown

#### 1. Tile/Repeat Pattern (~20 tasks)
**Tasks:** 3, 7, 13, 17, 33, 54, 66, 112, 165, 206, 217, 224, 225, 237, 240, 280, 281, 284, 285, 314

**What's happening:** Input has a small repeating unit (tile) placed along a diagonal, edge, or scattered positions. Output fills the entire grid by tiling that unit. The tile is a fixed-size block repeated with periodicity.

**Examples:**
- Task 7: 7×7 grid with non-zero values along the anti-diagonal → output is a repeating 3-color tile tiled across the whole 7×7
- Task 13: Single row pattern repeated horizontally across a 25-wide row
- Task 17: 21×21 grid with partial pattern → output fills with the repeating block

**ONNX approach:**
- Detect tile period via cross-correlation or FFT-based autocorrelation
- Extract the tile from the dense region, then `Tile` op to replicate
- Alternative: use `Gather` + `Reshape` to extract and broadcast the tile

#### 2. Diagonal Propagation (~8 tasks)
**Tasks:** 24, 34, 41, 42, 43, 45, 141, 248

**What's happening:** A single seed pixel or small group propagates along a diagonal line. The output draws the anti-diagonal (or a shifted diagonal) through the seed's position.

**Examples:**
- Task 24: Single colored pixels → each pixel extends a full row of its color
- Task 34: Small cluster → creates a diagonal band sweeping from top-right to bottom-left
- Task 141: Single pixel at (3,3) → creates an X pattern emanating from that point
- Task 248: Single pixel at bottom-left → creates a diagonal stripe bouncing back and forth

**ONNX approach:**
- Use `ScatterND` to place seed values at computed diagonal coordinates
- Or: build an index tensor via `Where` + `CumSum` to compute diagonal positions
- Key op: coordinate math with `Arange` + `Reshape` + broadcasting

#### 3. Fill/Expand from Seed (~15 tasks)
**Tasks:** 9, 20, 37, 50, 51, 82, 89, 92, 99, 101, 117, 132, 133, 136, 168, 173, 181, 190, 191, 282, 333, 356, 361, 378, 382

**What's happening:** Sparse seed pixels are expanded into full rectangular regions, lines, or grid-aligned blocks. Each seed's color fills a rectangular area around it, often growing to a specific size or until hitting grid boundaries.

**Examples:**
- Task 89: Cluster of 3 pixels → expands to a rectangular block with the same relative color pattern
- Task 132: Single pixel → expands to a 5×5 rectangle
- Task 282: Scattered seeds → each gets surrounded by a 3×3 diamond/cross pattern of different colors

**ONNX approach:**
- Detect non-zero positions with `NonZero`
- For each seed, compute bounding box via `Min`/`Max` on row/col indices
- Fill using `ScatterND` or boolean mask broadcasting
- Alternative: dilate each seed to a fixed-size block using conv-like ops

#### 4. Symmetric/Mirror Completion (~5 tasks)
**Tasks:** 7, 17, 54, 66, 285

**What's happening:** Input has pattern in one quadrant/section; output mirrors it to create full symmetry (bilateral or rotational).

**Examples:**
- Task 7: Values along anti-diagonal → output is tile-pattern with reflective symmetry
- Task 54: Partial pattern in one corner → complete grid with mirror symmetry

**ONNX approach:**
- Use `Flip` (axes=[2]) and `Flip` (axes=[3]) for horizontal/vertical mirroring
- `Concat` the original with flipped versions
- Key ops: `Flip`, `Pad`, `Concat`

#### 5. Pattern Reconstruction from Gaps (~5 tasks)
**Tasks:** 17, 37, 112, 284, 333

**What's happening:** Input has a nearly-complete pattern with some pixels set to 0. Output fills those gaps by inferring the pattern from surrounding context.

**Examples:**
- Task 17: 21×21 grid with scattered 0-patches → all zeros filled with the repeating pattern
- Task 37: Scattered pixels → expanded into a full pattern

**ONNX approach:**
- Build a pattern model from non-zero pixels (e.g., by position modulo tile size)
- Use `Where` to replace 0-values with inferred values
- Or: use nearest-neighbor interpolation (`Resize` with nearest mode)

---

## Dilate (35 tasks)

### Sub-type breakdown

#### 1. Binary Morphological Dilation (~12 tasks)
**Tasks:** 5, 61, 110, 158, 175, 198, 214, 251, 270, 297, 305, 349

**What's happening:** Non-zero pixels expand outward by 1-2 cells in all directions (Manhattan or Chebyshev distance). The output is a binary mask where the dilated region is filled with a new color (not the original).

**Examples:**
- Task 5: Shape outlines (boxes with holes) → surrounding 0-cells filled with a new color
- Task 61: Pattern with 0-gaps → all gaps filled with the surrounding non-zero color
- Task 110: Large 29×29 grid → colored regions expand outward, filling empty space

**ONNX approach:**
- Core: max-pool over a kernel (3×3 or larger) to dilate binary mask
- `MaxPool` with `kernel_shape=[k,k]`, `pads=[1,1,1,1]` for k=3 dilation
- Or: `Conv` with all-ones kernel on binary mask, threshold > 0
- Fill new cells with computed color via `Where` mask

#### 2. Seed-to-Block Expansion (~8 tasks)
**Tasks:** 12, 62, 95, 220, 317, 357, 387, 392

**What's happening:** A single pixel or small cluster expands into a fixed-size rectangular block, often with a different color pattern inside the block.

**Examples:**
- Task 12: Small cross-shaped cluster → expands with new colors forming a larger diamond/surround pattern
- Task 62: Single seed → fills entire 10×10 grid with a background color, with the seed's region expanded
- Task 95: Single pixel → 3×3 block around it, with original color in center and new color as border

**ONNX approach:**
- Detect seed positions with `NonZero`
- Compute target block coordinates via `Arange` + broadcasting
- `ScatterND` to place block values at computed positions
- Key: determine block size from training examples (usually 3×3 or 5×5)

#### 3. Hollow-to-Filled Conversion (~5 tasks)
**Tasks:** 86, 102, 262, 363, 369

**What's happening:** Objects have a border color and a hollow interior (0 or different color). Dilation fills the interior with a new color while preserving the border.

**Examples:**
- Task 86: Rectangular outlines (border color 4, interior 6) → interior filled, border expanded outward with new color
- Task 102: Hollow rectangles → interior filled with color 2
- Task 369: Grid with 0-gaps → each 0-cell gets the color of its nearest non-zero neighbor

**ONNX approach:**
- Use flood-fill logic: detect 0-regions enclosed by non-zero pixels
- Or: iterate `MaxPool` until convergence (morphological closing)
- Alternative: `Where` input==0, assign nearest non-zero value (nearest-neighbor via `Resize`)

#### 4. Color-Mapped Dilation (~5 tasks)
**Tasks:** 76, 81, 127, 129, 199

**What's happening:** Each non-zero pixel gets a NEW color assigned based on some rule (e.g., color 1 → color 6, color 2 → color 3). The dilated region takes these mapped colors, not the original.

**Examples:**
- Task 76: Grid sections expand and each section gets a specific color based on its contents
- Task 127: 3×3 grid of seed values → each expands to a 3×3 block with a color mapping (1→6, 2→7, etc.)
- Task 129: Small expansion with new colors at the border

**ONNX approach:**
- Build a lookup table (color → new_color)
- Use `Gather` to map colors
- Apply dilation mask, then assign mapped colors via `ScatterND`
- Or: one-hot encode, permute channels, argmax back

#### 5. Boundary/Border Addition (~5 tasks)
**Tasks:** 258, 270, 305, 363, 369

**What's happening:** Each object gets a 1-pixel border added in a new color. The border color may depend on the object's color or position.

**Examples:**
- Task 270: Sparse pixels → each gets a 3×3 cross/diamond border around it with a computed color
- Task 305: Rectangles expand outward by 1 pixel with new border color
- Task 363: Regions expand, with new colors at the expansion boundary

**ONNX approach:**
- Use `Pad` with constant value on each channel
- Or: convolution-based edge detection (`Conv` with Laplacian kernel) → assign border color
- Alternative: `MaxPool` for dilation + `Where` to detect new cells

---

## ONNX Op Summary by Sub-type

| Sub-type | Primary ops | Secondary ops |
|----------|-------------|---------------|
| **Pattern: Tile/Repeat** | `Tile`, `Gather`, `Reshape` | FFT autocorrelation to find period |
| **Pattern: Diagonal** | `Arange`, `ScatterND`, `NonZero` | `Where`, broadcasting |
| **Pattern: Fill from Seed** | `NonZero`, `ScatterND`, `Where` | `Min`/`Max` for bounding boxes |
| **Pattern: Mirror** | `Flip`, `Concat`, `Pad` | `Transpose` for rotational symmetry |
| **Pattern: Gap Fill** | `Resize` (nearest), `Where` | `Gather` for pattern lookup |
| **Dilate: Binary Morph** | `MaxPool`, `Conv` (ones kernel) | `Where` for color assignment |
| **Dilate: Seed-to-Block** | `NonZero`, `ScatterND`, `Arange` | `Reshape` for block dimensions |
| **Dilate: Hollow Fill** | `MaxPool` (iterated), `Resize` | `Where`, flood-fill logic |
| **Dilate: Color Map** | `Gather` (LUT), `OneHot`, `ArgMax` | `ScatterND` for placement |
| **Dilate: Border Add** | `Pad`, `Conv` (edge kernel) | `MaxPool`, `Where` |

---

## Key Observations

1. **Pattern_complete** tasks share a core operation: detect a repeating unit from sparse input, then fill the grid. The hardest part is period detection (FFT autocorrelation) and handling edge cases where the pattern isn't perfectly periodic.

2. **Dilate** tasks are fundamentally about morphological operations. `MaxPool` with appropriate kernel size covers ~60% of cases. The remaining cases need color-mapping logic (a learned or computed LUT).

3. **Both categories** rely heavily on `Where`, `NonZero`, and `ScatterND` for conditional placement of values.

4. **Grid sizes** are highly variable (3×3 to 30×30), so any ONNX solution must handle dynamic shapes gracefully.

5. The **hardest sub-types** for ONNX:
   - Pattern_complete: Gap filling with non-obvious periodicity (tasks 17, 37)
   - Dilate: Color-mapped dilation where the color mapping is task-specific (tasks 127, 369)
