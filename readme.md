---
title: Space Resection
author: Aidan Hurwitz
date: December 2025
---
# Space Resection
**Aidan Hurwitz** | *Version: 1.0.0*

## Purpose
This code performs a space resection from known focal length, image dimensions, initial guesses for $\omega, \phi, \kappa, X_L, Y_L, Z_L$, and corresponding points in $\mathbb{R}^2$ and $\mathbb{R}^3$. We solve for these 6 parameters using collinearity equations and the gradient matrix $\Delta$.

## Use
There are two main uses:

1. Command Line Interface
    - Call `python3 space_resection.py ...` to run the space resection.
    - Additional options listed in detail below.
2. Direct function calls
    - import `space_resection.py` then use its functions accordingly. See function docstrings for more documentation.

## Command Line Options
### `-i, --input`
> Default `input.csv`

Specifies the name of the input file. Default is `input.csv`. The format of the file is as follows:
- should be a comma separated file (csv) readable by `pandas`.
- the first line should be
    - `<f>`: just the focal length of the camera, or
    - `<f>,<img_w>,<img_h>`: focal length, image width, and image height if 2d points need to be centered and reflected. This may be the case if points are picked directly from a plotting graph like `matplotlib` and require centering about the image origin $(x_0, y_0)$ and a reflection about the $x$-axis to orient $y$ upwards (for convention).
- the second line should include initial guesses
    - `<omega>,<phi>,<kappa>,<X_L>,<Y_L,<Z_L>`: $\omega, \phi, \kappa, X_L, Y_L, Z_L$ (angles in radians)
- every line following should represent an associated 2d and 3d point:
    - `<x>,<y>,<X>,<Y>,<Z>`

**Example input file: (already centered)**
```c
2900, 4032, 2268 # f, image width, image height
1.57, -0.5, 0, -7, -10, 8 # omega, phi, kappa, X_L, Y_L, Z_L guesses
-366, -1016, 0, 0, 0 # x, y, X, Y, Z for points
1234, -596, 12.25, 0, 0
434, -116, 12.25, 8.5, 0
384, 804, 12.25, 9, 9 
-996, 874, 0, 9, 9 
-906, -346, 0, 8.5, 0 
```

### `-c, --center | --no-center`
> Default: `True`

Centers 2d points about $(x_0, y_0)$ using the image width and height passed in the input file, line 1. Also reflects over the $x$-axis to orient $y$ upwards as per convention.

### `-t, --tol`
> Default: `0.01`

Defines the tolerance for when to stop iterating. Will quit when $||D||_2 < tol$.

### `-m, --max-iter`
> Default: `10`

Defines the maximum iterations. Will quit when $iter \geq max$.

### `-s, --scale`
> Default: `1.0`

Defines the scale at which to graph rotation vectors. Used for plotting only.

### `-i, --iterative, --no-iterative`
> Default: `True`

Determines whether iterative space resection will be performed (default) or just one iteration. Equivalent to `--max-iter 1` but preferred for readability

### `-v, --verbose, --no-verbose`
> Default: `False`

Prints extra information per iteration, along with step by step graphs.

### `-a, --angle`
> Default: `20 230`

Defines the angle at which to view 3d plots. Used for plotting only.

