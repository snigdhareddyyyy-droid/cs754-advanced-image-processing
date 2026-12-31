# Assignment 5: Robust PCA and Gaussian priors

| Question | Code |
|---|---|
| 1. Robust PCA | [phase_transition.m](phase_transition.m), [rpca_alm.m](rpca_alm.m) |
| 2. Robust PCA and L1-norm PCA | Written answer |
| 3. Four matrix problems | Written answer |
| 4. MAP estimation with a Gaussian prior | [map_gaussian.m](map_gaussian.m) |
| 5. Network unrolling | Written answer |

## Question 1: Robust PCA

### Problem

An $800 \times 900$ matrix $M = L + S$ is the sum of a matrix of rank $r$ and a sparse one, in which a fraction $f_s$ of the entries is nonzero, drawn from $N(0, 9)$. Recover both parts with the augmented Lagrangian method. For each $(r, f_s)$, estimate the probability of success over 15 trials. Success means a relative error of at most 0.001 in both $L$ and $S$.

### Solution

[The solver](rpca_alm.m) minimises $\lVert L \rVert_\ast + \lambda \lVert S \rVert_1$ subject to $M = L + S$, with $\lambda = 1/\sqrt{\max(n_1, n_2)}$. It uses the inexact augmented Lagrangian method of Lin, Chen and Ma. With multiplier $Y$ and penalty $\mu$, each iteration does:

1. $L \leftarrow$ singular value thresholding of $M - S + Y/\mu$ by $1/\mu$
2. $S \leftarrow$ soft thresholding of $M - L + Y/\mu$ by $\lambda/\mu$
3. $Y \leftarrow Y + \mu(M - L - S)$, then increase $\mu$ by a factor of 1.5

It stops when $\lVert M - L - S \rVert_F \le 10^{-7} \lVert M \rVert_F$.

$L$ is the truncated SVD of a Gaussian matrix, and each trial uses new random matrices.

### Results

![Success probability](results/phase_transition.png)

White means every trial succeeded and black means none did. The change is abrupt: 63 of the 64 settings have a success rate of exactly 0 or 1. The higher the rank, the fewer corrupted entries can be tolerated:

| Rank r | Largest $f_s$ with success in all 15 trials |
|---|---|
| 10 to 100 | 0.15 (the largest tested) |
| 125 | 0.10 |
| 150 | 0.08 |
| 200 | 0.01 |

A success, $r = 30$ and $f_s = 0.04$, with relative errors around $10^{-7}$:

![Successful separation](results/example_success.png)

A failure, $r = 200$ and $f_s = 0.15$, with errors of 0.22 in $L$ and 0.15 in $S$:

![Unsuccessful separation](results/example_failure.png)

The matrices are random, so the images look like noise and a failure is hard to see by eye. The errors in the titles show the difference.

## Question 2: Robust PCA and L1-norm PCA

### Problem

Give three fundamental differences between robust PCA and [L1-norm PCA](https://en.wikipedia.org/wiki/L1-norm_principal_component_analysis).

### Answer

| | Robust PCA | L1-norm PCA |
|---|---|---|
| **What it computes** | A split $M = L + S$ into low-rank and sparse parts | An orthonormal basis $Q$ of $K$ directions that maximises $\lVert X^\top Q \rVert_1$ |
| **Outliers** | Modelled explicitly: they end up in $S$, so we learn where they are. Suited to a few corrupted entries spread over the matrix | Only given less weight, because the L1 norm grows linearly. Suited to whole data points that are outliers |
| **Optimisation** | Convex, solvable in polynomial time, with guarantees of exact recovery | Not convex, and NP-hard in general |

Also, the number of components $K$ must be given to L1-norm PCA, while robust PCA finds the rank itself.

## Question 3: Four matrix problems

### Problem

Explain how to minimise each function efficiently, and give an application in image processing.

### Solution

**(a)** $\lVert A - A_r \rVert_F^2$ over matrices $A_r$ of rank $r$. Keep the $r$ largest singular values of $A = U\Sigma V^\top$, so $A_r = U_r \Sigma_r V_r^\top$ (Eckart–Young). *Application:* denoising a stack of similar patches, which is nearly low-rank.

**(b)** $\lVert A - RB \rVert_F^2$ over orthonormal $R$. This is the orthogonal Procrustes problem. Expanding, only $-2\thinspace \mathrm{tr}(R^\top AB^\top)$ depends on $R$. With the SVD $AB^\top = U\Sigma V^\top$, the best choice is $R = UV^\top$. *Application:* aligning two sets of matching landmarks. If reflections are not allowed and $\det(UV^\top) = -1$, flip the sign of the last column of $U$.

**(c)** $\lVert C - A \rVert_F^2 + \lambda \lVert A \rVert_1$. The problem separates over the entries. Setting the subgradient $2(A_{ij} - C_{ij}) + \lambda\thinspace \mathrm{sign}(A_{ij})$ to zero gives soft thresholding by $\lambda/2$:

$$A_{ij} = \mathrm{sign}(C_{ij}) \max(|C_{ij}| - \lambda/2,\enspace 0)$$

*Application:* denoising an image by shrinking its wavelet or DCT coefficients $C$.

**(d)** $\lVert C - A \rVert_F^2 + \lambda \lVert A \rVert_\ast$. Soft threshold the singular values of $C = U\Sigma V^\top$ by $\lambda/2$:

$$A = U \max(\Sigma - \lambda/2,\enspace 0)\thinspace V^\top$$

*Application:* one step of robust PCA, used to separate a video's static background from moving objects.

In (c) and (d) the threshold is $\lambda/2$, not $\lambda$, because the squared term has no factor of $\tfrac12$.

## Question 4: MAP estimation with a Gaussian prior

### Problem

Let $y = \Phi x + \eta$, where $x \in \mathbb{R}^{128}$ is drawn from $N(0, \Sigma)$ and $\eta$ from $N(0, \sigma^2 I)$. Derive the MAP estimate of $x$. Test it with $\Sigma = U \mathrm{diag}(i^{-\alpha}) U^\top$ for $\alpha = 3$ and $\alpha = 0$, for between 40 and 120 measurements.

### Solution

Taking the negative logarithm of $p(x \mid y) \propto p(y \mid x)\thinspace p(x)$, the MAP estimate minimises

$$\frac{1}{2\sigma^2} \lVert y - \Phi x \rVert_2^2 + \frac12 x^\top \Sigma^{-1} x$$

Setting the gradient to zero gives two equivalent forms:

$$\hat{x} = (\Phi^\top \Phi + \sigma^2 \Sigma^{-1})^{-1} \Phi^\top y = \Sigma \Phi^\top (\Phi \Sigma \Phi^\top + \sigma^2 I)^{-1} y$$

The code uses the second. It solves an $m \times m$ system instead of an $n \times n$ one, and does not need $\Sigma^{-1}$, which is badly conditioned for $\alpha = 3$.

### Results

Average over 10 signals. RMSE here is $\lVert x - \hat{x} \rVert_2 / \sqrt{n}$, and the relative error is $\lVert x - \hat{x} \rVert_2 / \lVert x \rVert_2$.

| m | RMSE, α = 3 | RMSE, α = 0 | Relative, α = 3 | Relative, α = 0 |
|---|---|---|---|---|
| 40 | 0.0030 | 0.863 | 0.035 | 0.841 |
| 50 | 0.0025 | 0.797 | 0.030 | 0.777 |
| 64 | 0.0019 | 0.697 | 0.022 | 0.680 |
| 80 | 0.0016 | 0.648 | 0.018 | 0.631 |
| 100 | 0.0014 | 0.479 | 0.015 | 0.466 |
| 120 | 0.0012 | 0.254 | 0.013 | 0.248 |

![MAP reconstruction error](results/map_rmse.png)

Signals with $\alpha = 3$ also have much less energy, so RMSE alone exaggerates the difference. The relative error shows that it is real.

- **α = 3:** the variances fall as $1, 1/8, 1/27, \dots$, so nearly all the energy lies in a few known directions. Forty measurements are plenty to find it.
- **α = 0:** $\Sigma = I$, so the prior prefers no direction. The part of $x$ that $\Phi$ does not see cannot be guessed. It holds a fraction $1 - m/n$ of the energy on average, so the relative error is about $\sqrt{1 - m/n}$, the dashed line in the figure.

The prior thus plays the part that sparsity plays in the other assignments: it makes up for the missing measurements, but only when it is informative.

## Question 5: Network unrolling

### Problem

Find a paper that applies network unrolling to a task other than super-resolution or compressed sensing. Describe the problem and the network.

### Answer

**Paper:** T. Vo and C. Y. Park, [Deep Joint Unrolling for Deblurring and Low-Light Image Enhancement (JUDE)](https://arxiv.org/abs/2412.07527), WACV 2025.

**Task.** Photos taken in the dark need long exposures, so they are often both dim and blurred. Fixing one problem at a time works poorly, so the paper handles them together.

**Model.** The observed image $M$ is a sharp but dark image $L$ blurred by a kernel $K$. By the Retinex model, $L$ is the product of a reflectance $R$ and an illumination $I$:

$$\min_{L, K, R, I} \frac{\lambda_1}{2} \lVert K \otimes L - M \rVert_2^2 + \frac{\lambda_2}{2} \lVert L - R \odot I \rVert_2^2 + \text{regularisers}$$

**Network.** The authors split this problem with an augmented Lagrangian method, the same idea as in question 1, and turn a fixed number of iterations into network blocks.

1. A CNN estimates the blur kernel.
2. Each unrolled block updates $L$, $R$ and $I$ with closed-form formulas. Auxiliary variables are updated by small CNNs, which take the place of hand-designed regularisers.
3. Further networks brighten the illumination and denoise the reflectance. Their results are combined into the final image.

**Why unroll?** Each block has a clear meaning, the physics of blur and lighting is built in, and only the priors have to be learned from data.
