# Assignment 4: Low-rank matrices and dictionaries

| Question | Code |
|---|---|
| 1. Best rank-r approximation | Written answer |
| 2. PCA with two directions | Written answer |
| 3. Adapting a dictionary | Written answer |
| 4. A variant of the LASSO | Written answer |
| 5. Matrix completion | [matrix_completion.m](matrix_completion.m), [svt_complete.m](svt_complete.m) |

## Question 1: Best rank-r approximation

### Problem

This is exercise 7.2 of *Statistical Learning with Sparsity*. Show that the closest matrix of rank $r$ to $Z$ in the Frobenius norm is its truncated SVD (the Eckart–Young theorem).

### Solution

Let $Z = UDV^\top$ be $m \times n$ with $m \le n$ and $d_1 \ge d_2 \ge \cdots \ge 0$. Any matrix of rank at most $r$ can be written $M = QA$, where $Q$ is $m \times r$ with $Q^\top Q = I$.

**(a) Best $A$ for a given $Q$.** Setting the gradient of $\lVert Z - QA \rVert_F^2$ to zero gives $A = Q^\top Z$.

**(b) Trace form.** Then $\lVert Z - QQ^\top Z \rVert_F^2 = \lVert Z \rVert_F^2 - \mathrm{tr}(Q^\top ZZ^\top Q)$, so we maximise the trace.

**(c) Use the SVD.** Since $ZZ^\top = UD^2U^\top$, putting $\tilde{Q} = U^\top Q$ turns the trace into $\mathrm{tr}(\tilde{Q}^\top D^2 \tilde{Q})$, still with $\tilde{Q}^\top \tilde{Q} = I$.

**(d) Reduce to weights.** Let $H = \tilde{Q}\tilde{Q}^\top$. The trace equals $\sum_i h_{ii} d_i^2$. As $H$ is a projection of rank $r$, $0 \le h_{ii} \le 1$ and $\sum_i h_{ii} = r$.

**(e) Best weights.** Moving weight from a smaller $d_j^2$ to a larger $d_i^2$ never lowers the sum. The maximum is therefore $d_1^2 + \cdots + d_r^2$, reached with $h_{11} = \cdots = h_{rr} = 1$ and the rest 0. This choice is unique if $d_r > d_{r+1}$.

**(f) Conclusion.** Those weights mean the columns of $Q$ span the first $r$ left singular vectors. Hence $\hat{Z} = QQ^\top Z = U_r U_r^\top Z = U_r D_r V_r^\top$.

## Question 2: PCA with two directions

### Problem

For centred data $y_1, \dots, y_n \in \mathbb{R}^d$, find the $d \times 2$ matrix $U$ with $U^\top U = I$ that minimises $\sum_i \lVert y_i - UU^\top y_i \rVert^2$.

### Solution

Since $UU^\top$ is an orthogonal projection, $\lVert y_i - UU^\top y_i \rVert^2 = \lVert y_i \rVert^2 - \lVert U^\top y_i \rVert^2$. So we maximise

$$\sum_i \lVert U^\top y_i \rVert^2 = n\thinspace \mathrm{tr}(U^\top S U), \qquad S = \frac{1}{n} \sum_i y_i y_i^\top$$

Let $S$ have eigenvalues $\lambda_1 \ge \lambda_2 \ge \cdots$ with orthonormal eigenvectors $v_1, v_2, \dots$.

**Upper bound.** Write $\mathrm{tr}(U^\top S U) = \sum_j \lambda_j w_j$ with $w_j = \lVert U^\top v_j \rVert^2$. Then $0 \le w_j \le 1$, because projecting a unit vector cannot lengthen it, and $\sum_j w_j = \lVert U \rVert_F^2 = 2$. The sum is therefore at most $\lambda_1 + \lambda_2$.

**The bound is reached** by $U = [v_1\enspace v_2]$, so this is optimal. So is $[v_1\enspace v_2]R$ for any $2 \times 2$ orthogonal $R$: the best subspace is determined (when $\lambda_2 > \lambda_3$), but not the basis within it.

The smallest error is $n \sum_{j \ge 3} \lambda_j$. The vectors $v_1, v_2$ are also the top two left singular vectors of $[y_1 \cdots y_n]$.

## Question 3: Adapting a dictionary

### Problem

A dictionary $D$ with atoms $d_1, \dots, d_K$ represents images of a class sparsely, $x \approx D\alpha$. Without learning again, build dictionaries for transformed versions of the class.

### Solution

If a transform $T$ is linear, then $T(D\alpha) = (TD)\alpha$. Transforming each atom gives a dictionary with the same sparse codes.

| Transformed class | New dictionary | Sparsity |
|---|---|---|
| (a) Affine warp $A_1$ for some images, $A_2$ for the others | $[A_1 D \mid A_2 D]$, side by side, with $2K$ atoms | Same: each image uses one half |
| (b) Intensity change $\alpha x^2 + \beta x + \gamma$ | $[D \mid d_i \odot d_j \text{ for } i \le j \mid \mathbf{1}]$ | At most $s + s(s+1)/2 + 1$ |
| (c) Downsampling by $k$ | Each atom downsampled the same way | Same |
| (d) Blur by an unknown combination of known kernels $h_1, \dots, h_B$ | $[h_1 \ast D \mid \cdots \mid h_B \ast D]$ | At most $sB$ |
| (e) 2D Fourier transform | Fourier transform of each atom (complex) | Same |

- **(a)** Warping an image is linear in its pixel values, even though the coordinates change by an affine map. The zero background and the foreground staying in view mean nothing is lost at the borders.
- **(b)** This is the only nonlinear case. Squaring $x = \sum_i \alpha_i d_i$ gives $\sum_{i,j} \alpha_i \alpha_j (d_i \odot d_j)$. **Products of different atoms are needed**, not just squares of single atoms. The constant image $\mathbf{1}$ represents $\gamma$.
- **(d)** If $h = \sum_b c_b h_b$, the code for block $b$ is $c_b \alpha$.
- New atoms should be rescaled to unit norm before use with OMP.

## Question 4: A variant of the LASSO

### Problem

Find a paper that proposes a variant of the LASSO. State the estimator and a key theorem, and explain its advantage over the LASSO.

### Answer

**Paper:** F. Bunea, J. Lederer and Y. She, *The Group Square-Root Lasso: Theoretical Properties and Fast Algorithms*, IEEE Transactions on Information Theory 60(2), 2014.

**Estimator.**

$$\hat\beta = \arg\min_{\beta \in \mathbb{R}^p} \frac{\lVert Y - X\beta \rVert_2}{\sqrt{n}} + \frac{\lambda}{n} \sum_{j=1}^{q} \sqrt{T_j}\thinspace \lVert \beta^j \rVert_2$$

| Symbol | Type | Meaning |
|---|---|---|
| $Y$ | vector, $n$ | Observations |
| $X$ | matrix, $n \times p$ | Predictors |
| $\beta$, $\hat\beta$ | vectors, $p$ | Coefficients and their estimate |
| $q$ | scalar | Number of groups; each coefficient is in exactly one |
| $\beta^j$ | vector, $T_j$ | Coefficients in group $j$, which has size $T_j$ |
| $\lambda$ | scalar | Regularisation parameter |

It differs from the LASSO in two ways. The residual norm is not squared, and the penalty acts on whole groups, so each group is either kept or set to zero together.

**Key theorem (Theorem 2.1).** Let $s^\ast$ be the total size of the nonzero groups and $\sigma$ the noise level. Suppose $X$ satisfies a compatibility condition with constant $\kappa$ (similar in spirit to the restricted eigenvalue condition), $s^\ast$ is not too large, and $\lambda$ exceeds a noise term. Then, up to constants,

$$\lVert X(\hat\beta - \beta) \rVert_2 \lesssim \frac{\sigma\lambda\sqrt{s^\ast}}{\kappa\sqrt{n}}, \qquad \sum_j \sqrt{T_j}\thinspace \lVert (\hat\beta - \beta)^j \rVert_2 \lesssim \frac{\sigma\lambda s^\ast}{\kappa^2 n}$$

**Advantage over the LASSO.** The noise term that $\lambda$ must exceed is a ratio in which $\sigma$ cancels, so a good $\lambda$ can be chosen **without knowing the noise level**. For the LASSO, the theoretical $\lambda$ is proportional to $\sigma$, and $\sigma$ is hard to estimate when $p > n$. The group penalty also helps when coefficients naturally belong together, such as the indicator variables of one category.

## Question 5: Matrix completion

### Problem

Create a $1000 \times 1000$ matrix of rank $r$, keep a random fraction $f$ of its entries, and add noise with standard deviation 0.02 times their mean absolute value. Recover the matrix by singular value thresholding (SVT), choosing the regularisation parameter by cross-validation. Report the error and the time taken.

### Solution

[SVT](svt_complete.m) (Cai, Candès and Shen, 2010) starts from a multiple of the observed matrix and repeats two steps:

$$X \leftarrow D_\tau(Y), \qquad Y \leftarrow Y + \delta\thinspace P_\Omega(M - X)$$

$D_\tau$ reduces every singular value by $\tau$ and drops those that would become negative. $P_\Omega$ keeps the observed entries and sets the rest to zero.

- **Threshold.** $\tau$ is chosen from four multiples of $\lVert P_\Omega(M) \rVert_2 / f$. Each is fitted on 90% of the observed entries and tested on the other 10%.
- **Step size.** $\delta = 1.2/f$, as the SVT paper recommends in practice. When few entries are seen, each step must be larger to make progress.
- **Stopping.** The iteration stops when the residual reaches the noise level, or after 400 iterations.

### Results

"Samples per unknown" is the number of observed entries divided by $r(2n - r)$, the number of free parameters in a matrix of rank $r$. Below 1, recovery is impossible. Times are for the final fit on a 14-core laptop.

| r | f | Samples per unknown | RMSE | Recovered rank | Time (s) |
|---|---|---|---|---|---|
| 3 | 0.05 | 8.3 | 0.009 | 3 | 30.9 |
| 3 | 0.15 | 25.1 | 0.004 | 3 | 2.6 |
| 3 | 0.30 | 50.1 | 0.003 | 3 | 2.5 |
| 3 | 0.40 | 66.9 | 0.002 | 3 | 2.2 |
| 10 | 0.05 | 2.5 | 0.218 | 9 | 31.6 |
| 10 | 0.15 | 7.6 | 0.009 | 10 | 4.0 |
| 10 | 0.30 | 15.1 | 0.006 | 10 | 2.0 |
| 10 | 0.40 | 20.1 | 0.005 | 10 | 3.3 |
| 40 | 0.05 | 0.6 | 0.861 | 67 | 32.0 |
| 40 | 0.15 | 1.9 | 0.238 | 58 | 34.1 |
| 40 | 0.30 | 3.8 | 0.015 | 40 | 9.1 |
| 40 | 0.40 | 5.1 | 0.012 | 40 | 2.0 |
| 80 | 0.05 | 0.3 | 0.974 | 37 | 0.3 |
| 80 | 0.15 | 1.0 | 0.578 | 175 | 36.5 |
| 80 | 0.30 | 2.0 | 0.112 | 142 | 36.0 |
| 80 | 0.40 | 2.6 | 0.021 | 87 | 11.0 |

![SVT error against observed fraction](results/svt_rmse.png)

- With about 4 or more samples per unknown, the error is 1.5% or less, below the 2% noise added to each entry. The low rank averages the noise out. The exact rank is recovered too.
- Between 1 and 3 samples per unknown, recovery is partial. Below 1, it fails.
- Easy cases take a few seconds. Most hard ones run to the 400-iteration limit, so they take longest and might improve a little with more iterations.

The assignment also mentions $n = 3000$, but leaves the list of ranks blank, so that case is not included.
