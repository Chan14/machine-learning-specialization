## 3-D broadcasting: every point against every centroid

`X` has shape (4, 2) and `C` has shape (3, 2). For each point `X[i]`, we need its difference with each centroid `C[k]`.

The trick:

```python
labels = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=-1).argmin(axis=-1)
```

**Step 1 — The inputs.** `X`: (4, 2). `C`: (3, 2).

![Step 1: X of shape (4, 2) and C of shape (3, 2)](images/broadcasting/step1_inputs.png)

**Step 2 — Add a singleton axis.** `None` inserts a new axis of length 1: `X[:, None, :]`: (4, 2) → (4, 1, 2), and `C[None, :, :]`: (3, 2) → (1, 3, 2).

> Note: when the two arrays have different numbers of axes, NumPy pads the shorter shape with 1s on the left. So plain `C` would also work: `X[:, None, :] - C` treats `C` as (1, 3, 2).

![Step 2: X[:, None, :] of shape (4, 1, 2) and C[None, :, :] of shape (1, 3, 2)](images/broadcasting/step2_singleton_axes.png)

**Step 3 — Stretch the length-1 axes.** Shapes are compared from the rightmost axis. Wherever one array has length 1, it is stretched to the other's length, so both become (4, 3, 2).

![Step 3: both arrays broadcast to (4, 3, 2)](images/broadcasting/step3_broadcast.png)

**Steps 4–7 — Distances and labels.**

- **Step 4:** element-wise subtraction → (4, 3, 2)
- **Step 5:** element-wise squaring → (4, 3, 2)
- **Step 6:** sum along the last (rightmost) axis, which removes that axis → (4, 3)
- **Step 7:** for each point (each row), take the index of the smallest value, which removes the last axis. On a tie, the lower index wins → (4,)

![Steps 4 to 7: differences, squares, squared distances and argmin labels [1, 2, 1, 0]](images/broadcasting/step4to7_distances_argmin.png)

> **Note:** no values are copied until the subtraction in Step 4. The new axes in Step 2 are views of `X` and `C`, and the stretching in Step 3 reuses the same memory.
