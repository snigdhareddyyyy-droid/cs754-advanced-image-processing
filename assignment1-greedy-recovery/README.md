# Assignment 1: Greedy recovery

| Question | Code |
|---|---|
| 1. Restricted isometry constant | [ric_exact.m](ric_exact.m) |
| 2. Neural networks for compressed sensing | Written answer |
| 3. Comparing two recovery theorems | Written answer |
| 4. OMP and CoSaMP | [greedy_recovery.m](greedy_recovery.m) |
| 5. Signals on and off the DCT grid | [offgrid_dct.m](offgrid_dct.m) |

## Question 1: Restricted isometry constant

### Problem

Give an algorithm for the restricted isometry constant $\delta_s$, of order $s$, of an $m \times n$ matrix $A$. This is the smallest $\delta$ such that, for every $s$-sparse $x$,

$$(1-\delta)\lVert x \rVert_2^2 \le \lVert Ax \rVert_2^2 \le (1+\delta)\lVert x \rVert_2^2$$

### Solution

If $x$ has support $T$, then $Ax = A_T x_T$, where $A_T$ holds the columns in $T$. The ratio $\lVert A_T x_T \rVert^2 / \lVert x_T \rVert^2$ takes every value between the smallest and largest eigenvalues of $A_T^\top A_T$, and nothing outside them. So:

1. For each of the $\binom{n}{s}$ supports $T$ of size $s$, find $\lambda_{\min}$ and $\lambda_{\max}$ of $A_T^\top A_T$.
2. Take the smallest $\lambda_{\min}$ and the largest $\lambda_{\max}$ over all supports.
3. Return $\delta_s = \max(1 - \lambda_{\min},\enspace \lambda_{\max} - 1)$.

Supports smaller than $s$ need no separate check, because each is contained in one of size $s$. The number of supports grows combinatorially, so this is practical only for tiny matrices. Computing $\delta_s$ is NP-hard in general.

## Question 2: Neural networks for compressed sensing

### Problem

Pick a paper on neural networks for compressed sensing that has a theoretical result. Describe its algorithm, application and main theorem.

### Answer

**Paper:** A. Behboodi, H. Rauhut and E. Schnoor, [Compressive Sensing and Neural Networks from a Statistical Learning Perspective](https://arxiv.org/abs/2010.15658).

**Algorithm.** The signal $x \in \mathbb{R}^N$ is sparse in an unknown orthogonal dictionary $\Phi \in \mathbb{R}^{N \times N}$, and is observed as $y = Ax \in \mathbb{R}^n$ with $n < N$. ISTA with a fixed number of iterations $L$ is treated as an $L$-layer network. With step size $\tau$ and threshold $\lambda$ (both scalars), each layer computes

$$z_{l+1} = S_{\tau\lambda}\left(z_l + \tau (A\Phi)^\top (y - A\Phi z_l)\right), \qquad z_l \in \mathbb{R}^N$$

where $S$ is soft thresholding. The output is $\hat{x} = \Phi z_L$. All layers share $\Phi$, which is learned from example pairs $(x_i, y_i)$.

**Application.** Reconstructing sparse signals and images from few linear measurements, together with learning the dictionary.

**Main result.** With $m$ training samples, the gap between the true loss $\mathcal{L}(h)$ and the training loss $\hat{\mathcal{L}}(h)$ is, with high probability and ignoring constants,

$$|\mathcal{L}(h) - \hat{\mathcal{L}}(h)| \lesssim \sqrt{\frac{(Nn + N^2)\log L}{m}}$$

Here $m$ counts **training samples** and $n$ counts measurements. The bound grows only logarithmically with depth, so deeper unfolded networks do not generalise much worse.

## Question 3: Comparing two recovery theorems

### Problem

The course's Theorem 3 guarantees recovery when $\delta_{2s} < 0.41$. Suppose another theorem gives exactly the same error bound but needs only $\delta_{2s} < 0.5$. Is its bound tighter or looser? Does it cover more matrices or fewer?

### Answer

**The bound is the same.** It has the form

$$\lVert \hat\theta - \theta \rVert_2 \le \frac{C_0}{\sqrt{s}} \lVert \theta - \theta_s \rVert_1 + C_1 \varepsilon$$

where $C_0$ and $C_1$ depend on the actual $\delta_{2s}$ of the matrix in use, not on the threshold 0.41 or 0.5. For a matrix covered by both theorems, the two bounds are equal.

**The new theorem covers more matrices.** Every matrix with $\delta_{2s} < 0.41$ also has $\delta_{2s} < 0.5$, but not the reverse. For the extra matrices, with $0.41 \le \delta_{2s} < 0.5$, the constants are larger, but the old theorem said nothing about them at all. The new theorem is therefore stronger.

## Question 4: OMP and CoSaMP

### Problem

Build $32 \times 32$ images from $k$ randomly chosen 2D-DCT basis images. Measure each with $m$ random $\pm 1$ patterns, $y = \Phi x$, and recover it with OMP and CoSaMP, assuming $k$ is known. Study how the error depends on $k$ and $m$.

### Solution

With $x = U\theta$, where $U$ is the 2D-DCT basis, the task is to find a $k$-sparse $\theta$ with $y = \Phi U \theta$.

- **[OMP](../common/omp.m)** adds one column at a time, the one most correlated with what is still unexplained, and refits by least squares. It stops after $k$ columns and never removes one.
- **[CoSaMP](../common/cosamp.m)** adds the $2k$ best columns at once, refits on up to $3k$ columns, then keeps the $k$ largest coefficients. It can correct earlier mistakes, but its least-squares step needs roughly $m \ge 3k$ to be well-posed.

### Results

Mean RMSE over 10 random trials. "0" means below $10^{-14}$.

| k | m | OMP | CoSaMP |
|---|---|---|---|
| 5 | 100 to 1000 | 0 | 0 |
| 50 | 100 | 1.092 | 0.942 |
| 50 | 200 | 0.004 | 0.100 |
| 50 | 300 | 0 | 0 |
| 200 | 300 | 1.114 | 0.939 |
| 200 | 400 | 0.777 | 0.716 |
| 200 | 500 | 0.035 | 0.530 |
| 200 | 600 | 0.001 | 0 |

![RMSE curves](results/rmse_curves.png)

- The error drops sharply from about 1 to almost 0 once $m$ is large enough, and denser images need more measurements.
- **Near the transition, OMP does better.** It copes with $k = 200$ at $m = 500$, where CoSaMP's least-squares step has 600 unknowns for 500 equations.
- **Past the transition, CoSaMP is exact**, while OMP sometimes keeps one wrong column with a tiny coefficient, leaving errors around $10^{-4}$ to $10^{-3}$.
- An RMSE above 1 is worse than returning a blank image. OMP reaches it because it fits all $k$ columns even when most are wrong.

![OMP reconstructions for fixed k](results/omp_images_fixed_k.png)
![CoSaMP reconstructions for fixed k](results/cosamp_images_fixed_k.png)

The reconstructions for fixed $m$ are in [omp_images_fixed_m.png](results/omp_images_fixed_m.png) and [cosamp_images_fixed_m.png](results/cosamp_images_fixed_m.png), and the full tables in [omp_rmse.csv](results/omp_rmse.csv) and [cosamp_rmse.csv](results/cosamp_rmse.csv).

## Question 5: Signals on and off the DCT grid

### Problem

Write $c_u(t) = \cos(\pi u (2t+1)/N)$. Find the 2D DCTs of these $N \times N$ signals, and say whether they are sparse:

- $f(x,y) = 6\thinspace c_3(x)\thinspace c_4(y) + 16\thinspace c_5(x)\thinspace c_7(y)$
- $g(x,y) = 5\thinspace c_3(x) + 10\thinspace c_3(y)$

Then do the same for $h(x,y) = 6\thinspace c_3(x)\thinspace c_{4.1}(y) + 16\thinspace c_{4.95}(x)\thinspace c_7(y)$, and explain how to recover $h$ from compressive measurements.

### Solution

The DCT basis function with index $(u,v)$ is

$$\alpha(u)\thinspace \alpha(v) \cos\frac{\pi u (2x+1)}{2N} \cos\frac{\pi v (2y+1)}{2N}, \qquad \alpha(0) = \sqrt{1/N},\quad \alpha(u) = \sqrt{2/N} \text{ for } u > 0$$

So $c_3$ is DCT index 6, $c_4$ is index 8, and so on. A cosine of amplitude $a$ at index $(u,v)$ has coefficient $a/(\alpha(u)\alpha(v))$:

| Signal | Nonzero coefficients |
|---|---|
| $f$ | $3N$ at (6, 8) and $8N$ at (10, 14) |
| $g$ | $5N/\sqrt{2}$ at (6, 0) and $5\sqrt{2}\thinspace N$ at (0, 6) |

Both are exactly 2-sparse. The script confirms these values for $N = 32$.

For $h$, the indices are (6, 8.2) and (9.9, 14), which are not integers. Its energy leaks along one row and one column of the DCT, giving 63 nonzero coefficients out of 1024. It is compressible but not sparse.

To recover $h$, use a dictionary of cosines spaced 0.1 of an index apart instead of 1. In that dictionary $h$ is again exactly 2-sparse, and OMP can find the two atoms. An alternative is to keep the usual basis and alternate between estimating the coefficients and small frequency offsets.

### Results

Median RMSE over 20 trials with $N = 32$:

| m | DCT basis, up to 20 atoms | Finer dictionary, 2 atoms | Trials recovered exactly |
|---|---|---|---|
| 20 | 0.302 | 0.185 | 25% |
| 40 | 0.273 | 0 | 70% |
| 80 | 0.156 | 0 | 90% |
| 100 | 0.121 | 0 | 100% |
| 200 | 0.060 | 0 | 100% |

![Recovering the off-grid signal](results/offgrid_recovery.png)

Neighbouring atoms in the finer dictionary are almost parallel, so OMP occasionally picks one right next to the correct atom. The error in those trials is small but not zero.
