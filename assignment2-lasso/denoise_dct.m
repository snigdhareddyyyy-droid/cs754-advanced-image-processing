% Q2(a): remove Gaussian noise (variance 4) from Barbara using the sparsity of
% 8x8 patches in the 2D-DCT basis.
%
% For y = U*theta + noise with U orthonormal, the LASSO
%     min 0.5*||y - U*theta||^2 + lambda*||theta||_1
% is solved by one ISTA step of size 1: theta = soft_threshold(U'*y, lambda).
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
outDir = fullfile(here, 'results');
rng(0);

p = 8;
sigma = 2;
U = dct2_basis(p);
X = double(imread(fullfile(here, 'data', 'barbara256.png')));
Y = X + sigma * randn(size(X));
coeffs = U' * im2col(Y, [p p], 'sliding');

restore = @(theta) patches_to_image(U * theta, size(X), p);
lambdas = 0:0.25:8;
softErr = arrayfun(@(l) rrmse(X, restore(soft_threshold(coeffs, l))), lambdas);
hardErr = arrayfun(@(l) rrmse(X, restore(coeffs .* (abs(coeffs) >= l))), lambdas);
[bestSoft, iSoft] = min(softErr);

% Solving with ISTA itself must give the same answer as the closed form
viaIsta = restore(lasso_ista(U, im2col(Y, [p p], 'sliding'), 1));
Xsoft = restore(soft_threshold(coeffs, lambdas(iSoft)));
Xhard = restore(coeffs .* (abs(coeffs) >= 3 * sigma));

T = table(["Noisy"; "ISTA, lambda = 1"; "ISTA, lambda = " + lambdas(iSoft); "Hard threshold, 3 sigma"], ...
    [rrmse(X, Y); rrmse(X, viaIsta); bestSoft; rrmse(X, Xhard)], ...
    'VariableNames', {'Method', 'RMSE'});
disp(T);
fprintf('ISTA against closed form at lambda = 1: difference %.1e\n', ...
    abs(rrmse(X, viaIsta) - softErr(lambdas == 1)));
writetable(T, fullfile(outDir, 'denoising_rmse.csv'));

fig = figure('Position', [100 100 1100 330]);
tiledlayout(1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
nexttile; imshow(uint8(Y)); title(sprintf('Noisy, RMSE %.4f', rrmse(X, Y)));
nexttile; imshow(uint8(Xsoft));
title(sprintf('ISTA, \\lambda = %.2f, RMSE %.4f', lambdas(iSoft), bestSoft));
nexttile; imshow(uint8(Xhard)); title(sprintf('Hard, 3\\sigma, RMSE %.4f', rrmse(X, Xhard)));
nexttile; plot(lambdas, [softErr; hardErr], 'LineWidth', 1.4); grid on;
xlabel('threshold'); ylabel('RMSE'); legend('soft (ISTA)', 'hard', 'Location', 'northwest');
save_figure(fig, outDir, 'denoising');
