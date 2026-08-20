# NeuroGolf 400/400 Implementation Plan

> **Goal:** Solve all 400 NeuroGolf tasks with hand-crafted ONNX solvers in 17 days. No blending, no copying.

> **Current state:** 88/400 solved. 312 remaining.

> **Architecture:** Each solver detects a transformation pattern from training examples and builds an ONNX model (opset 10, max 1.44 MB) that implements it. Models input/output: [1, 10, 30, 30] one-hot encoded grids.

---

## Phase 1: Flood Fill Solver Family (Days 1-3) — Target: +50 tasks

### 1.1 Grid Section Partition Fill (16 tasks)
- **Pattern:** Grid lines (color 5 or other) partition space into cells. Each cell gets filled with a color based on some rule.
- **Detection:** Find consistent row/col indices where a color appears across all examples → these are grid lines. Check that output is constant within each cell.
- **ONNX approach:** Slice by grid lines → reduce within each cell → Scatter back.
- **Tasks to validate:** task011, task005, and others from flood_fill_analysis.md

### 1.2 Seed-Based Pattern Fill (14 tasks)  
- **Pattern:** Specific colored pixels (seeds) trigger fill patterns (cross, diagonal, neighbor expansion).
- **Detection:** Identify non-zero pixels in input that don't appear in same position in output → these are seeds. Check what pattern they trigger.
- **ONNX approach:** Where(input == seed_color, pattern, input) chains.
- **Key ops:** Equal, Where, Conv2d (for pattern generation)

### 1.3 Column/Row Linear Fill (10 tasks)
- **Pattern:** Fill between two pixels on same row/col with the color of one endpoint.
- **Detection:** For each row/col, find first and last non-zero pixel. Output has constant color between them.
- **ONNX approach:** Gather first/last non-zero per row/col → broadcast fill between.
- **Key ops:** GatherND, ScatterND, Where

### 1.4 Enclosed Region Fill (8 tasks)
- **Pattern:** Fill zeros inside closed boundaries with a specific color.
- **Detection:** Find connected zero regions completely surrounded by non-zero. Output fills these with a color.
- **ONNX approach:** Conv2d erosion to find interior → Where interior, fill_color, input.
- **Key ops:** Conv2d, Where, Equal

### 1.5 Connected Component Fill (8 tasks) — HARD
- **Pattern:** BFS from seed pixels through zeros, filling with seed color.
- **Challenge:** Requires Loop op (forbidden). Need iterative approach with fixed iterations.
- **ONNX approach:** Repeat dilate N times (N = max dimension). Each iteration: dilate seeds by 1 pixel, mask with zeros, combine.
- **Key ops:** MaxPool (as dilate), Where, Add, Clip

### 1.6 Object Projection Fill (5 tasks)
- **Pattern:** Objects project features in a direction (e.g., extend downward).
- **Detection:** Non-zero pixels in input appear shifted in output.
- **ONNX approach:** Slice + Pad to shift content.
- **Key ops:** Slice, Pad, Concat

---

## Phase 2: Pattern Complete Solver Family (Days 4-6) — Target: +40 tasks

### 2.1 Tile/Repeat Pattern (20 tasks)
- **Pattern:** Output is a tiled repetition of a small seed pattern from input.
- **Detection:** Find smallest repeating unit in output. Check if it matches a sub-region of input.
- **ONNX approach:** Tile op with appropriate repeats.
- **Key ops:** Tile, Reshape

### 2.2 Diagonal Propagation (8 tasks)
- **Pattern:** Values propagate along diagonals from seed pixels.
- **Detection:** Non-zero pixels in input appear along diagonals in output.
- **ONNX approach:** Transpose + Pad to shift along diagonal → combine.
- **Key ops:** Transpose, Pad, Where

### 2.3 Fill-from-Seed (15 tasks)
- **Pattern:** Given seed pixels, fill entire connected region with seed color.
- **Detection:** Similar to flood_fill but within pattern_complete context.
- **ONNX approach:** Iterative dilation (same as 1.5).
- **Key ops:** MaxPool, Where, Add

### 2.4 Mirror/Symmetric Completion (5 tasks)
- **Pattern:** Complete a symmetric pattern from partial input.
- **Detection:** Output has mirror symmetry that input lacks.
- **ONNX approach:** Slice left half → Flip → Concat to make right half.
- **Key ops:** Slice, Flip, Concat

### 2.5 Gap Fill (5 tasks)
- **Pattern:** Fill gaps (zeros) between non-zero pixels with interpolated values.
- **Detection:** Zeros between non-zeros in input become non-zero in output.
- **ONNX approach:** Dilate + Where to fill gaps.
- **Key ops:** MaxPool, Where

---

## Phase 3: Dilate Solver Family (Days 7-8) — Target: +25 tasks

### 3.1 Binary Morphological Dilation (12 tasks)
- **Pattern:** Expand all non-zero regions by 1 pixel in all directions.
- **Detection:** Every non-zero pixel in input has all 8 neighbors non-zero in output.
- **ONNX approach:** MaxPool(3,3) on binary mask → Where(mask > 0, 1, 0).
- **Key ops:** MaxPool, Where, Greater

### 3.2 Seed-to-Block Expansion (8 tasks)
- **Pattern:** Seed pixels expand to fill rectangular blocks.
- **Detection:** Single pixels in input become blocks in output.
- **ONNX approach:** Detect seeds → Pad to block size → Tile.
- **Key ops:** Equal, Where, Pad, Tile

### 3.3 Hollow-to-Filled (5 tasks)
- **Pattern:** Hollow shapes (outlines) become filled shapes.
- **Detection:** Input has outlines, output fills interior.
- **ONNX approach:** Erosion to find interior → combine with original.
- **Key ops:** MinPool (neg → MaxPool → neg), Where

### 3.4 Color-Mapped Dilation (5 tasks)
- **Pattern:** Each color expands with a different color replacement.
- **Detection:** Non-zero input pixels change color AND expand in output.
- **ONNX approach:** Per-color Where chains.
- **Key ops:** Equal, Where, Cast

### 3.5 Border Addition (5 tasks)
- **Pattern:** Add 1-pixel border around all objects.
- **Detection:** Output has 1px larger bounding boxes than input.
- **ONNX approach:** Dilate by 1px → Where(dilated > 0, border_color, input).
- **Key ops:** MaxPool, Where

---

## Phase 4: Improve Existing Solvers (Days 9-10) — Target: +20 tasks

### 4.1 Fix where_conditional solver
- Current bug: doesn't handle multi-color mappings well
- Fix: support multiple output colors with independent conditions
- Expected: +10 tasks

### 4.2 Fix learned_conv solver
- Current: only tries kernel sizes 1-21
- Add: try ALL kernel sizes up to grid size
- Add: try non-square kernels
- Expected: +5 tasks

### 4.3 Fix spatial_gather solver
- Current: detects 37 tasks but only 7 verify
- Fix: improve mapping consistency check
- Expected: +5 tasks

---

## Phase 5: Complex Task Analysis (Days 11-13) — Target: +20 tasks

### 5.1 Analyze 52 complex tasks
- Read each task, understand the pattern
- Group into sub-families
- Build targeted solvers for each sub-family

### 5.2 Variable-size tasks (28 tasks)
- Tasks where different train examples have different input/output sizes
- Need size-agnostic solvers
- Approach: detect size-independent transformations

---

## Phase 6: Remaining Tasks (Days 14-15) — Target: +15 tasks

### 6.1 Handle edge cases
- Tasks that don't fit any solver family
- May need per-task custom solvers
- Focus on tasks where the pattern is clear but our detection is wrong

---

## Phase 7: Validation and Submission (Days 16-17)

### 7.1 Full validation
- Run all 400 tasks through solver pipeline
- Verify each ONNX model against train + test + arc-gen examples
- Generate submission.zip

### 7.2 Final fixes
- Fix any remaining failures
- Optimize model sizes (max 1.44 MB)
- Ensure opset 10 compatibility

---

## Target Progress

| Phase | Tasks Solved | Cumulative |
|-------|-------------|------------|
| Current | 88 | 88 |
| Phase 1: Flood Fill | +50 | 138 |
| Phase 2: Pattern Complete | +40 | 178 |
| Phase 3: Dilate | +25 | 203 |
| Phase 4: Improve Existing | +20 | 223 |
| Phase 5: Complex | +20 | 243 |
| Phase 6: Remaining | +15 | 258 |
| Phase 7: Validation | - | 258+ |

**Note:** This plan targets 258+/400 with conservative estimates. The actual ceiling depends on how well solver families generalize. Some "complex" tasks may be solvable with existing patterns once analyzed.

**Fallback:** If hand-crafted solvers plateau below 400, consider:
1. Neural approach: Train a small model on solved tasks to predict ONNX ops
2. Program synthesis: Enumerate op sequences and find one that works
3. Hybrid: Use ML to detect pattern, then hand-crafted ops to implement it
