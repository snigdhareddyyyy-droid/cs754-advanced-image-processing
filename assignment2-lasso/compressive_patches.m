% Q2(b, c): reconstruct every overlapping 8x8 patch from 32 Gaussian
% measurements by minimising
%     0.5*||y - Phi*U*theta||^2 + lambda*||theta||_1,   lambda = 1,
% with ISTA and with cyclic coordinate descent. Both minimise the same
% objective, so their results should agree.
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
outDir = fullfile(here, 'results');
rng(0);

p = 8;
m = 32;
lambda = 1;
U = dct2_basis(p);
Phi = randn(m, p^2);            % iid N(0, 1), as the question specifies
A = Phi * U;

names = {'barbara256', 'goldhill'};
labels = {'Barbara', 'Goldhill'};
solvers = {'ISTA', 'Coordinate descent'};
rows = {};
for i = 1:2
    X = double(imread(fullfile(here, 'data', [names{i} '.png'])));
    X = X(1:256, 1:256);
    Y = Phi * im2col(X, [p p], 'sliding');
    % Warm starts: from the smallest lambda that gives theta = 0, down to 1
    lambdas = logspace(log10(max(abs(A' * Y), [], 'all')), log10(lambda), 40);
    results = cell(1, 2);
    fits = cell(1, 2);
    for s = 1:2
        tic;
        if s == 1
            Theta = lasso_path(@lasso_ista, A, Y, lambdas, 'maxIter', 100, 'tol', 1e-7);
        else
            Theta = lasso_path(@lasso_cd, A, Y, lambdas, 'maxIter', 20, 'tol', 1e-4);
        end
        seconds = toc;
        objective = 0.5 * norm(Y - A * Theta, 'fro')^2 + lambda * sum(abs(Theta), 'all');
        Xhat = min(max(patches_to_image(U * Theta, size(X), p), 0), 255);
        results{s} = Xhat;
        fits{s} = rrmse(X, Xhat);
        rows(end + 1, :) = {labels{i}, solvers{s}, fits{s}, objective, seconds}; %#ok<SAGROW>
    end
    fig = figure('Position', [100 100 900 330]);
    tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    nexttile; imshow(uint8(X)); title([labels{i} ', original']);
    for s = 1:2
        nexttile; imshow(uint8(results{s}));
        title(sprintf('%s, RMSE %.4f', solvers{s}, fits{s}));
    end
    save_figure(fig, outDir, ['compressive_' lower(labels{i})]);
end
T = cell2table(rows, 'VariableNames', ...
    {'Image', 'Solver', 'RMSE', 'Objective', 'Seconds'});
disp(T);
writetable(T(:, 1:4), fullfile(outDir, 'compressive_rmse.csv'));
