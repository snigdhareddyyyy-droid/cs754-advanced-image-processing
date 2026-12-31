% Q1: probability that robust PCA separates L (rank r) from S (a fraction fs
% of nonzero entries), for M = L + S of size 800 x 900.
% Takes several minutes on a parallel pool: 64 settings x 15 trials.
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
outDir = fullfile(here, 'results');

n1 = 800;
n2 = 900;
rList = [10 30 50 75 100 125 150 200];
fsList = [0.01 0.02 0.03 0.04 0.06 0.08 0.1 0.15];
numTrials = 15;
tol = 1e-3;
lambda = 1 / sqrt(max(n1, n2));
grid3 = [numel(fsList), numel(rList), numTrials];

errL = zeros(grid3);
errS = zeros(grid3);
parfor job = 1:prod(grid3)
    [i, j, ~] = ind2sub(grid3, job);
    [L, S] = make_problem(n1, n2, rList(j), fsList(i), job);
    [Lhat, Shat] = rpca_alm(L + S, lambda);
    errL(job) = rrmse(L, Lhat);
    errS(job) = rrmse(S, Shat);
end
success = mean(errL <= tol & errS <= tol, 3);

T = array2table(success, 'VariableNames', compose('r%d', rList), ...
    'RowNames', compose('fs=%.2f', fsList));
disp(T);
writetable(T, fullfile(outDir, 'success_probability.csv'), 'WriteRowNames', true);

% The grids are not evenly spaced, so plot by index and label the ticks
fig = figure('Position', [100 100 560 440]);
imagesc(success, [0 1]); axis xy; colormap gray; colorbar;
xticks(1:numel(rList)); xticklabels(string(rList));
yticks(1:numel(fsList)); yticklabels(string(fsList));
xlabel('rank r'); ylabel('sparse fraction f_s');
title(sprintf('Robust PCA success probability (%d trials)', numTrials));
save_figure(fig, outDir, 'phase_transition');

show_example(n1, n2, 30, 0.04, lambda, 'Successful', outDir, 'example_success');
show_example(n1, n2, 200, 0.15, lambda, 'Unsuccessful', outDir, 'example_failure');

function [L, S] = make_problem(n1, n2, r, fs, seed)
    stream = RandStream('Threefry', 'Seed', seed);
    [U, D, V] = svd(randn(stream, n1, n2), 'econ');     % truncated SVD of a
    L = U(:, 1:r) * D(1:r, 1:r) * V(:, 1:r)';           % Gaussian matrix
    S = zeros(n1, n2);
    s = round(fs * n1 * n2);
    S(randperm(stream, n1 * n2, s)) = 3 * randn(stream, s, 1);   % N(0, 9)
end

function show_example(n1, n2, r, fs, lambda, label, outDir, name)
    [L, S] = make_problem(n1, n2, r, fs, 1);
    [Lhat, Shat] = rpca_alm(L + S, lambda);
    rangeL = 3 * std(L(:)) * [-1 1];
    rangeS = [-6 6];
    fig = figure('Position', [100 100 640 620]);
    layout = tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(layout, sprintf('%s: r = %d, f_s = %.2f', label, r, fs));
    nexttile; imshow(L, rangeL); title('True L');
    nexttile; imshow(S, rangeS); title('True S');
    nexttile; imshow(Lhat, rangeL); title(sprintf('Estimated L, error %.1e', rrmse(L, Lhat)));
    nexttile; imshow(Shat, rangeS); title(sprintf('Estimated S, error %.1e', rrmse(S, Shat)));
    fprintf('%s example: error L %.2e, error S %.2e\n', label, rrmse(L, Lhat), rrmse(S, Shat));
    save_figure(fig, outDir, name);
end
