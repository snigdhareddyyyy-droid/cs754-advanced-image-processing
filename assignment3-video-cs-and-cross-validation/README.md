# Assignment 3: Video compressed sensing and choosing λ

| Question | Code |
|---|---|
| 1. Error bound for the LASSO | Written answer |
| 2. Video from a coded snapshot | [video_snapshot.m](video_snapshot.m), [reconstruct_video.m](reconstruct_video.m), [ksvd.m](ksvd.m) |
| 3. Choosing λ | [choose_lambda.m](choose_lambda.m) |

## Question 1: Error bound for the LASSO

### Problem

Work through the proof of Theorem 11.1(b) in *Statistical Learning with Sparsity*, which bounds the error of

$$\hat\beta = \arg\min_\beta \frac{1}{2N} \lVert y - X\beta \rVert_2^2 + \lambda_N \lVert \beta \rVert_1$$

where $y = X\beta^\ast + w$, $X$ is $N \times p$, and $\beta^\ast$ has support $S$ of size $k$.

### Solution

Let $\hat\nu = \hat\beta - \beta^\ast$ be the error.

**(a) Restricted eigenvalue condition.** For some $\gamma > 0$,

$$\frac{1}{N} \lVert X\nu \rVert_2^2 \ge \gamma \lVert \nu \rVert_2^2 \quad \text{for all nonzero } \nu \text{ with } \lVert \nu_{S^c} \rVert_1 \le 3 \lVert \nu_S \rVert_1$$

When $p > N$, $X$ has a null space, so this cannot hold for every $\nu$. It is required only on this cone.

**(b) Basic inequality.** Let $G(\nu) = \frac{1}{2N} \lVert y - X(\beta^\ast + \nu) \rVert_2^2 + \lambda_N \lVert \beta^\ast + \nu \rVert_1$. This is the LASSO objective at $\beta^\ast + \nu$, and $\hat\beta = \beta^\ast + \hat\nu$ minimises it, so $G(\hat\nu) \le G(0)$.

**(c) Substitute the model.** Since $y - X(\beta^\ast + \hat\nu) = w - X\hat\nu$, expanding the square and cancelling $\lVert w \rVert_2^2 / 2N$ gives

$$\frac{\lVert X\hat\nu \rVert_2^2}{2N} \le \frac{w^\top X \hat\nu}{N} + \lambda_N \left( \lVert \beta^\ast \rVert_1 - \lVert \beta^\ast + \hat\nu \rVert_1 \right)$$

**(d) Bound both terms.** Hölder's inequality with the pair $(\infty, 1)$ gives $|w^\top X \hat\nu| \le \lVert X^\top w \rVert_\infty \lVert \hat\nu \rVert_1$. Because $\beta^\ast$ is zero outside $S$,

$$\lVert \beta^\ast + \hat\nu \rVert_1 = \lVert \beta^\ast_S + \hat\nu_S \rVert_1 + \lVert \hat\nu_{S^c} \rVert_1 \ge \lVert \beta^\ast_S \rVert_1 - \lVert \hat\nu_S \rVert_1 + \lVert \hat\nu_{S^c} \rVert_1$$

Together,

$$\frac{\lVert X\hat\nu \rVert_2^2}{2N} \le \frac{\lVert X^\top w \rVert_\infty}{N} \lVert \hat\nu \rVert_1 + \lambda_N \left( \lVert \hat\nu_S \rVert_1 - \lVert \hat\nu_{S^c} \rVert_1 \right)$$

**(e) Use the condition on λ.** If $\lambda_N \ge 2 \lVert X^\top w \rVert_\infty / N$, the first term is at most $\frac{\lambda_N}{2} (\lVert \hat\nu_S \rVert_1 + \lVert \hat\nu_{S^c} \rVert_1)$, so

$$\frac{\lVert X\hat\nu \rVert_2^2}{2N} \le \frac{3\lambda_N}{2} \lVert \hat\nu_S \rVert_1 - \frac{\lambda_N}{2} \lVert \hat\nu_{S^c} \rVert_1 \le \frac{3}{2} \sqrt{k}\thinspace \lambda_N \lVert \hat\nu \rVert_2$$

**(f) Finish.** The left side is nonnegative, so the middle expression shows $\lVert \hat\nu_{S^c} \rVert_1 \le 3 \lVert \hat\nu_S \rVert_1$. The error is in the cone (this is Lemma 11.1), and the restricted eigenvalue condition applies:

$$\frac{\gamma}{2} \lVert \hat\nu \rVert_2^2 \le \frac{3}{2} \sqrt{k}\thinspace \lambda_N \lVert \hat\nu \rVert_2 \quad \Rightarrow \quad \lVert \hat\nu \rVert_2 \le \frac{3}{\gamma} \sqrt{k}\thinspace \lambda_N$$

**(g) Where the bound on λ is used.** In step (e), so that the penalty outweighs the noise term. It is also what puts the error in the cone.

**(h) Why the cone is needed.** Without it, $\hat\nu$ could lie in the null space of $X$. Then $\lVert X\hat\nu \rVert_2 = 0$ would tell us nothing about $\lVert \hat\nu \rVert_2$.

**(i) Comparison with Theorem 3.**

| Advantages of this theorem | Advantages of Theorem 3 |
|---|---|
| The restricted eigenvalue condition is weaker than the RIP | Covers signals that are only approximately sparse |
| Uses the noise statistics: for Gaussian noise the error scales like $\sigma\sqrt{k \log p / N}$ | Needs only a bound on the noise size, not its distribution |
| Says how to choose $\lambda$ | Holds for every signal at once, not just with high probability |

**(j) Link to the Dantzig selector.** The Dantzig selector minimises $\lVert \beta \rVert_1$ subject to $\lVert X^\top (y - X\beta) \rVert_\infty \le \lambda$. The LASSO's optimality condition implies the same constraint, up to the scaling of $\lambda$. Both analyses need $\lambda$ to exceed the noise term $\lVert X^\top w \rVert_\infty$. Both give an error of order $\sigma \sqrt{k \log p}$ for unit-norm columns, which is within a logarithmic factor of what is possible when the support is known.

## Question 2: Video from a coded snapshot

### Problem

A coded-exposure camera records one image that adds up $T$ frames, each multiplied by its own random binary mask:

$$E = \sum_{t=1}^{T} C_t \odot F_t + \text{noise}, \qquad \sigma = 2$$

Recover the frames from $E$ and the masks. Use a $120 \times 240$ region of the cars video for $T = 3, 5, 7$, and 5 frames of the flame video. Then replace the 3D-DCT with a dictionary learned by K-SVD for $T = 5$.

### Solution

**As a linear system.** For an $8 \times 8$ patch, stack the $T$ frame patches into $x \in \mathbb{R}^{64T}$. Then $b = Ax$, where $b \in \mathbb{R}^{64}$ is the snapshot patch and

$$A = \left[\enspace \mathrm{diag}(c_1)\enspace \enspace \mathrm{diag}(c_2)\enspace \cdots\enspace \mathrm{diag}(c_T)\enspace \right] \in \mathbb{R}^{64 \times 64T}$$

For the whole image, $A$ has the same form with size $HW \times HWT$.

**Sparse coding.** There are $T$ times more unknowns than equations, so assume $x = \Psi\alpha$ with $\alpha$ sparse and find $\alpha$ with [OMP](../common/omp.m).

- $\Psi$ is the 3D-DCT: a 2D-DCT within each frame, combined with a 1D-DCT over time.
- OMP stops when the residual falls to the noise level $\sigma\sqrt{64}$, or at 40 atoms. Going further would fit noise.
- All overlapping patches are reconstructed and averaged.

**K-SVD.** [K-SVD](ksvd.m) learns 512 atoms from 10,000 patches. It alternates between coding every patch with 6 atoms and updating one atom at a time by a rank-1 SVD fit. As the question asks, the patches come from the true video. That is only possible in a simulation, so the K-SVD result is optimistic; a real camera would train on other videos.

### Results

| Video | T | Dictionary | RMSE |
|---|---|---|---|
| Cars | 3 | 3D-DCT | 0.110 |
| Cars | 5 | 3D-DCT | 0.138 |
| Cars | 7 | 3D-DCT | 0.159 |
| Cars | 5 | PCA, 128 components | 0.092 |
| Cars | 5 | K-SVD, 512 atoms | **0.065** |
| Flame | 5 | 3D-DCT | 0.016 |

Cars, $T = 5$:

![Cars, 5 frames, 3D-DCT and K-SVD](results/cars_T5_ksvd.png)

Flame, $T = 5$:

![Flame, 5 frames](results/flame_T5.png)

- More frames per snapshot means more unknowns for the same number of measurements, so the error grows with $T$.
- K-SVD halves the 3D-DCT's error. Its atoms match the edges and motion in this scene, so fewer are needed per patch.
- PCA also learns from the data, but K-SVD beats it because its dictionary is overcomplete and trained for sparse coding.
- The flame video is much easier: it is smooth and changes little between frames.

The other figures are [cars_T3.png](results/cars_T3.png), [cars_T5.png](results/cars_T5.png) and [cars_T7.png](results/cars_T7.png).

## Question 3: Choosing λ

### Problem

A signal of length 500 has $k$ nonzero DCT coefficients, drawn uniformly from 0 to 1000. It is measured with 300 random $\pm 1/\sqrt{300}$ patterns plus Gaussian noise. Choose $\lambda$ from 17 values between 0.0001 and 100 in

$$J(\theta) = \lVert y - \Phi\Psi\theta \rVert_2^2 + \lambda \lVert \theta \rVert_1$$

### Solution

- **Cross-validation (CV):** fit on 90% of the measurements, the set $R$, and choose the $\lambda$ with the lowest mean squared error on the other 10%, the set $V$.
- **Morozov's discrepancy principle:** fit on all $m$ measurements and choose the $\lambda$ whose squared residual is closest to its expected value under the true signal, $m\sigma^2$.

The LASSO is solved with accelerated ISTA, from the largest $\lambda$ to the smallest with warm starts.

### Results

**(a), (e)** Median chosen $\lambda$ and mean final RMSE over 20 trials. "Best" uses the true signal, which is not available in practice.

| k | λ, CV | λ, Morozov | λ, best | RMSE, CV | RMSE, Morozov | RMSE, best |
|---|---|---|---|---|---|---|
| 5 | 5 | 10 | 5 | 0.0078 | 0.0079 | 0.0069 |
| 10 | 5 | 10 | 5 | 0.0097 | 0.0095 | 0.0089 |
| 15 | 5 | 10 | 7.5 | 0.0124 | 0.0121 | 0.0112 |
| 20 | 10 | 10 | 5 | 0.0136 | 0.0144 | 0.0131 |

![Cross-validation](results/cross_validation.png)

The validation error and the true RMSE have the same shape and nearly the same minimum. A small $\lambda$ fits the noise; a large one shrinks the signal. In single trials the two choices can differ by a grid step or two, because $V$ has only 30 measurements.

![Morozov's principle](results/morozov.png)

Morozov's principle does about as well, but tends to choose a larger $\lambda$. The LASSO fits some of the noise, so at the best $\lambda$ its residual is below $m\sigma^2$, and matching $m\sigma^2$ exactly needs more shrinkage.

| | Cross-validation | Morozov |
|---|---|---|
| Needs the noise level σ | No | **Yes** |
| Measurements used while choosing λ | 90% to fit, 10% to test | All |
| Random | Yes, through the split | No |
| Fits per λ | One per fold, then a final fit | One |

**(b) If $V$ and $R$ were the same set.** The validation error would just be the training residual, which never decreases as $\lambda$ grows. The smallest $\lambda$ would always win, whatever the true error. The simulation confirms this: it picks 0.0001 for every $k$.

![Error when V = R](results/coincident_sets.png)

**(c) Why validation error stands in for the true error.** See Lemma 1 and Theorem 1 of Zhang et al., [On the theoretical analysis of cross validation in compressive sensing](https://ieeexplore.ieee.org/document/6854225). The held-out noise and rows of $\Phi$ are independent of the estimate. So the expected squared error on $m_{cv}$ held-out measurements is

$$\frac{m_{cv}}{m} \left( \lVert x - \hat{x} \rVert_2^2 + \sigma_n^2 \right)$$

where $\sigma_n^2$ is the total noise variance over all $m$ measurements. The noise adds the same constant for every $\lambda$, so both errors have the same minimiser on average. Theorem 1 turns this into a confidence interval for the true error.

**(d) Compared with the λ from question 1.** The theorem's $\lambda$ depends on σ, which is usually unknown, and is chosen to be safe in the worst case. That makes it larger than necessary and shrinks the estimate too much. CV adapts to the data and needs no noise level. The theorem's advantages are that it costs one fit instead of many, and comes with a direct error guarantee.

**(f) Theory of the cross-validated LASSO.** In Chetverikov, Liao and Chernozhukov, *On cross-validated Lasso in high dimensions* (Annals of Statistics, 2021), $K$ is the number of folds. The data are split into $K$ groups, and each is held out in turn. Theorem 4.1 shows that the prediction error is of order $\sqrt{s \log p / n}$, up to a small extra logarithmic factor. That is the rate of question 1, which there requires a well-chosen theoretical $\lambda$. So choosing $\lambda$ by cross-validation costs almost nothing.
