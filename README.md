# CS 754 Advanced Image Processing

Solutions to the assignments of CS 754, Advanced Image Processing (Spring 2026). The course is about compressed sensing: recovering images from far fewer measurements than pixels, using sparse and low-rank structure.

The solvers (OMP, CoSaMP, ISTA, coordinate descent, K-SVD, singular value thresholding, robust PCA) are written from scratch in MATLAB.

| Assignment | Topic | Main methods |
|---|---|---|
| [1. Greedy recovery](assignment1-greedy-recovery) | Recovering sparse images from random measurements | OMP, CoSaMP, restricted isometry |
| [2. The LASSO](assignment2-lasso) | Denoising, and patches from half as many measurements as pixels | ISTA, cyclic coordinate descent |
| [3. Video and choosing λ](assignment3-video-cs-and-cross-validation) | Several video frames from one coded photo; tuning the LASSO | OMP, K-SVD, cross-validation, Morozov's principle |
| [4. Low-rank matrices](assignment4-matrix-completion) | Filling in missing matrix entries | Singular value thresholding, PCA |
| [5. Robust PCA](assignment5-robust-pca) | Separating low-rank and sparse parts; Gaussian priors | Augmented Lagrangian method, MAP estimation |

Each folder has a README with the problems (in my own words), the approach, the results and the written answers.

Five video frames recovered from a single coded snapshot, from [assignment 3](assignment3-video-cs-and-cross-validation):

![Five frames recovered from one snapshot](assignment3-video-cs-and-cross-validation/results/cars_T5_ksvd.png)

## Running the code

You need MATLAB R2021a or later with the Image Processing Toolbox. The Parallel Computing Toolbox is optional: without it, `parfor` loops run serially and take longer.

Scripts find their own data and shared functions, so they run from any folder:

```matlab
run('assignment1-greedy-recovery/greedy_recovery.m')
```

Each script prints its results and saves tables and figures to the `results` folder beside it. Random seeds are fixed. Most scripts take under a minute on a 14-core laptop; `matrix_completion.m` and `phase_transition.m` take several minutes.

To check the solvers against independent references:

```matlab
run('tests/run_tests.m')
```

## Layout

- `common/`: solvers and helpers shared by the assignments
- `assignmentN-.../`: scripts, data, results and README for each assignment
- `tests/`: checks of the solvers

## Error measure

"RMSE" always means the relative error below, unless stated otherwise. Lower is better, and 0 is perfect.

$$\text{RMSE} = \frac{\lVert x - \hat{x} \rVert_2}{\lVert x \rVert_2}$$

## Credits

The assignments were done in a group of three, and the code and answers were later revised for this repository. The images and videos in the `data` folders were provided by the course.
