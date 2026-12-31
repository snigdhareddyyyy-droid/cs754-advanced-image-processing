% Quick checks of the solvers against independent references.
% Run from anywhere: run('tests/run_tests.m')
here = fileparts(mfilename('fullpath'));
folders = {'common', 'assignment1-greedy-recovery', ...
    'assignment3-video-cs-and-cross-validation', ...
    'assignment4-matrix-completion', 'assignment5-robust-pca'};
for i = 1:numel(folders)
    addpath(fullfile(here, '..', folders{i}));
end
rng(0);

% 2D-DCT basis: orthonormal, and agrees with dct2
U = dct2_basis(8);
X = randn(8);
check('dct2_basis is orthonormal', norm(U' * U - eye(64)) < 1e-12);
check('dct2_basis agrees with dct2', norm(U' * X(:) - reshape(dct2(X), [], 1)) < 1e-12);

% Greedy recovery of a sparse vector
A = randn(80, 200);
theta = zeros(200, 1);
theta(randperm(200, 8)) = randn(8, 1);
check('OMP recovers a sparse vector', rrmse(theta, omp(A, A * theta, 8, 1e-12)) < 1e-10);
check('CoSaMP recovers a sparse vector', rrmse(theta, cosamp(A, A * theta, 8, 50, 1e-12)) < 1e-10);
b = randn(80, 1);
[est, support] = omp(A, b, 20, 0);
check('OMP coefficients are the least-squares fit', norm(est(support) - A(:, support) \ b) < 1e-10);

% LASSO: optimality conditions, and agreement between solvers
Y = A * theta + 0.1 * randn(80, 1);
lambda = 5;
sols = {lasso_ista(A, Y, lambda, maxIter=1e5, tol=1e-12), ...
    lasso_ista(A, Y, lambda, maxIter=1e5, tol=1e-12, accelerate=true), ...
    lasso_cd(A, Y, lambda, maxIter=1e4, tol=1e-12), ...
    lasso_path(@lasso_cd, A, Y, [500 50 5], 'maxIter', 1e4, 'tol', 1e-12)};
names = {'ISTA', 'FISTA', 'Coordinate descent', 'Warm-started path'};
for i = 1:4
    t = sols{i};
    g = A' * (Y - A * t);       % must be lambda*sign(t) on the support
    on = t ~= 0;
    check([names{i} ' satisfies the LASSO optimality conditions'], ...
        all(abs(g) <= lambda + 1e-5) && norm(g(on) - lambda * sign(t(on))) < 1e-5);
    if i > 1
        check([names{i} ' agrees with ISTA'], norm(t - sols{1}) < 1e-6);
    end
end

% Patches: splitting and averaging gives the image back
I = randn(20, 30);
check('patches_to_image inverts im2col', ...
    norm(patches_to_image(im2col(I, [8 8], 'sliding'), size(I), 8) - I, 'fro') < 1e-12);

% Restricted isometry constant against a direct search
B = randn(6, 7) / sqrt(6);
delta = 0;
T = nchoosek(1:7, 2);
for i = 1:size(T, 1)
    delta = max(delta, max(abs(svd(B(:, T(i, :))).^2 - 1)));
end
check('ric_exact agrees with a singular value search', abs(ric_exact(B, 2) - delta) < 1e-12);

% K-SVD lowers the training error
Y = randn(16, 24) * full(sprandn(24, 400, 0.1));
D = randn(16, 24);
D = D ./ vecnorm(D);
[D, history] = ksvd(Y, D, 3, 8);
check('K-SVD lowers the training error', history(end) < 0.8 * history(1));
check('K-SVD atoms have unit norm', max(abs(vecnorm(D) - 1)) < 1e-10);

% Singular value thresholding against a plain SVD
Z = randn(40, 25);
[P, S, Q] = svd(Z, 'econ');
ref = P * diag(max(diag(S) - 4, 0)) * Q';
check('singular_value_threshold agrees with svd', ...
    norm(singular_value_threshold(Z, 4) - ref, 'fro') < 1e-10);

% Matrix completion and robust PCA on easy problems
X = randn(150, 2) * randn(2, 150);
seen = rand(150) < 0.5;
est = svt_complete(X, seen, 5 * norm(X), 2, 500, 1e-6);
check('SVT completes a rank-2 matrix', rrmse(X, est) < 1e-4);
L = randn(150, 3) * randn(3, 160);
S = zeros(150, 160);
S(randperm(24000, 800)) = 5 * randn(800, 1);
[Lhat, Shat] = rpca_alm(L + S, 1 / sqrt(160));
check('Robust PCA separates low-rank and sparse parts', ...
    rrmse(L, Lhat) < 1e-4 && rrmse(S, Shat) < 1e-4);

% The two forms of the Gaussian MAP estimate
Phi = randn(10, 20);
C = randn(20);
C = C * C' + eye(20);
y = randn(10, 1);
check('Both MAP formulas agree', norm((Phi' * Phi + 0.1 * inv(C)) \ (Phi' * y) - ...
    C * Phi' * ((Phi * C * Phi' + 0.1 * eye(10)) \ y)) < 1e-8);

% Procrustes: R = U*V' from the SVD of A*B' beats nearby rotations (HW5 Q3b)
A = randn(4, 9);
B = randn(4, 9);
[P, ~, Q] = svd(A * B');
R = P * Q';
worse = true;
for i = 1:200
    K = 0.3 * randn(4);
    W = expm(K - K');           % random rotation
    worse = worse && norm(A - R * W * B, 'fro') >= norm(A - R * B, 'fro') - 1e-12;
end
check('Procrustes solution is optimal', worse);
fprintf('All checks passed.\n');

function check(name, ok)
    assert(ok, 'FAILED: %s', name);
    fprintf('ok  %s\n', name);
end
