% Q5: recover a noisy low-rank matrix from a fraction f of its entries with
% singular value thresholding, choosing tau by cross-validation.
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
outDir = fullfile(here, 'results');

n = 1000;
rList = [3 10 40 80];
fList = [0.05 0.15 0.3 0.4];
tauFactors = [1 2 5 10];        % tau = factor * ||P(M)||_2 / f
cvIter = 200;
finalIter = 400;
[ff, rr] = ndgrid(fList, rList);
numConfigs = numel(rr);
numTau = numel(tauFactors);

% Cross-validation: fit on 90% of the observed entries, test on the rest
cvErr = zeros(numConfigs, numTau);
parfor job = 1:numConfigs * numTau
    [c, a] = ind2sub([numConfigs numTau], job);
    [~, M, observed, sigma, stream] = make_problem(n, rr(c), ff(c), c);
    held = observed & rand(stream, n) < 0.1;
    train = observed & ~held;
    fTrain = nnz(train) / n^2;
    PM = M .* train;
    tau = tauFactors(a) * norm(PM) / fTrain;
    X = svt_complete(M, train, tau, 1.2 / fTrain, cvIter, noise_level(PM, train, sigma));
    cvErr(job) = norm(M(held) - X(held)) / norm(M(held));
end
[~, best] = min(cvErr, [], 2);

% Final fit on all observed entries, one at a time so the timings are fair
rows = cell(numConfigs, 7);
for c = 1:numConfigs
    [X, M, observed, sigma] = make_problem(n, rr(c), ff(c), c);
    PM = M .* observed;
    tau = tauFactors(best(c)) * norm(PM) / ff(c);
    tic;
    [Xhat, info] = svt_complete(M, observed, tau, 1.2 / ff(c), finalIter, ...
        noise_level(PM, observed, sigma));
    seconds = toc;
    % Entries observed per degree of freedom r(2n - r); below 1 is hopeless
    ratio = nnz(observed) / (rr(c) * (2 * n - rr(c)));
    rows(c, :) = {rr(c), ff(c), ratio, tauFactors(best(c)), rrmse(X, Xhat), info.rank, seconds};
end
T = cell2table(rows, 'VariableNames', ...
    {'r', 'f', 'samples_per_dof', 'tau_factor', 'RMSE', 'recovered_rank', 'seconds'});
disp(T);
writetable(T, fullfile(outDir, 'svt_results.csv'));

fig = figure('Position', [100 100 560 400]);
semilogy(fList, reshape(T.RMSE, numel(fList), []), '-o', 'LineWidth', 1.4); grid on;
xlabel('observed fraction f'); ylabel('RMSE'); xticks(fList);
title(sprintf('SVT matrix completion, n = %d, 2%% noise', n));
legend(compose('r = %d', rList), 'Location', 'southwest');
save_figure(fig, outDir, 'svt_rmse');

function [X, M, observed, sigma, stream] = make_problem(n, r, f, seed)
    stream = RandStream('Threefry', 'Seed', seed);
    [U, ~] = qr(randn(stream, n, r), 'econ');
    [V, ~] = qr(randn(stream, n, r), 'econ');
    X = n * U * diag(linspace(10, 1, r)) * V';
    observed = rand(stream, n) < f;
    sigma = 0.02 * mean(abs(X(observed)));
    M = X + sigma * randn(stream, n);
end

function level = noise_level(PM, mask, sigma)
% Relative size of the noise on the observed entries: no point fitting closer
    level = sigma * sqrt(nnz(mask)) / norm(PM, 'fro');
end
