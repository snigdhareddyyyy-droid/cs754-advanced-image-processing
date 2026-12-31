% Q3: choose the LASSO parameter lambda in
%     J(theta) = ||y - Phi*Psi*theta||^2 + lambda*||theta||_1
% by cross-validation (a, b) and by Morozov's discrepancy principle (e).
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
outDir = fullfile(here, 'results');

n = 500;
m = 300;
mTrain = 0.9 * m;
kList = [5 10 15 20];
lambdas = [0.0001 0.0005 0.001 0.005 0.01 0.05 0.1 0.5 1 2 5 10 15 20 30 50 100];
numTrials = 20;
nk = numel(kList);
nl = numel(lambdas);
Psi = dctmtx(n)';

VE = zeros(nk, nl, numTrials);          % validation error, disjoint sets
trainErr = zeros(nk, nl, numTrials);    % "validation" error if V = R
rmseCV = zeros(nk, nl, numTrials);      % RMSE of the fit to R only
rmseFull = zeros(nk, nl, numTrials);    % RMSE of the fit to all m values
gap = zeros(nk, nl, numTrials);         % | ||y - A*theta||^2 - m*sigma^2 |

parfor trial = 1:numTrials
    stream = RandStream('Threefry', 'Seed', trial);
    out = zeros(nk, nl, 5);
    for i = 1:nk
        Phi = (2 * randi(stream, [0 1], m, n) - 1) / sqrt(m);
        A = Phi * Psi;
        theta = zeros(n, 1);
        theta(randperm(stream, n, kList(i))) = 1000 * rand(stream, kList(i), 1);
        clean = A * theta;
        sigma = 0.025 * mean(abs(clean));
        y = clean + sigma * randn(stream, m, 1);

        order = randperm(stream, m);
        R = order(1:mTrain);
        V = order(mTrain + 1:end);

        fitR = zeros(n, 1);
        fitAll = zeros(n, 1);
        for j = nl:-1:1                 % large to small, with warm starts
            % LASSO_ISTA has a factor 1/2 on the data term, hence lambda/2
            fitR = lasso_ista(A(R, :), y(R), lambdas(j) / 2, ...
                maxIter=20000, tol=1e-9, accelerate=true, init=fitR);
            fitAll = lasso_ista(A, y, lambdas(j) / 2, ...
                maxIter=20000, tol=1e-9, accelerate=true, init=fitAll);
            % Psi is orthonormal, so errors in theta equal errors in x
            out(i, j, :) = [mean((y(V) - A(V, :) * fitR).^2), ...
                mean((y(R) - A(R, :) * fitR).^2), ...
                rrmse(theta, fitR), rrmse(theta, fitAll), ...
                abs(norm(y - A * fitAll)^2 - m * sigma^2)];
        end
    end
    VE(:, :, trial) = out(:, :, 1);
    trainErr(:, :, trial) = out(:, :, 2);
    rmseCV(:, :, trial) = out(:, :, 3);
    rmseFull(:, :, trial) = out(:, :, 4);
    gap(:, :, trial) = out(:, :, 5);
end

% Lambda chosen in each trial, and the error of the final estimate. Both
% methods end with a fit to all m measurements at the chosen lambda.
rows = {};
for i = 1:nk
    chosen = zeros(numTrials, 3);
    final = zeros(numTrials, 3);
    for trial = 1:numTrials
        [~, a] = min(VE(i, :, trial));
        [~, b] = min(gap(i, :, trial));
        [~, c] = min(rmseFull(i, :, trial));
        chosen(trial, :) = lambdas([a b c]);
        final(trial, :) = rmseFull(i, [a b c], trial);
    end
    rows(end + 1, :) = [{kList(i)}, num2cell(median(chosen)), num2cell(mean(final))]; %#ok<SAGROW>
end
T = cell2table(rows, 'VariableNames', {'k', 'lambda_CV', 'lambda_Morozov', ...
    'lambda_oracle', 'RMSE_CV', 'RMSE_Morozov', 'RMSE_oracle'});
fprintf('Median chosen lambda and mean final RMSE over %d trials\n', numTrials);
disp(T);
writetable(T, fullfile(outDir, 'chosen_lambda.csv'));

[~, smallest] = min(mean(trainErr, 3), [], 2);
fprintf('If V = R, the chosen lambda is: %s\n', mat2str(lambdas(smallest)));

names = compose('k = %d', kList);
fig = figure('Position', [100 100 1000 380]);
tiledlayout(1, 2, 'TileSpacing', 'compact');
curves(lambdas, VE, 'validation error', 'Validation error, disjoint V and R', names);
curves(lambdas, rmseCV, 'RMSE', 'RMSE of the estimate from R', names);
save_figure(fig, outDir, 'cross_validation');

fig = figure('Position', [100 100 1000 380]);
tiledlayout(1, 2, 'TileSpacing', 'compact');
curves(lambdas, gap, '| ||y - \Phi x||^2 - m\sigma^2 |', 'Morozov discrepancy', names);
curves(lambdas, rmseFull, 'RMSE', 'RMSE of the estimate from all measurements', names);
save_figure(fig, outDir, 'morozov');

fig = figure('Position', [100 100 520 380]);
tiledlayout(1, 1);
curves(lambdas, trainErr, 'mean squared residual', '"Validation" error when V = R', names);
save_figure(fig, outDir, 'coincident_sets');

function curves(lambdas, values, yText, heading, names)
    nexttile;
    loglog(lambdas, mean(values, 3)', '-o', 'LineWidth', 1.3);
    grid on; xlabel('\lambda'); ylabel(yText); title(heading);
    legend(names, 'Location', 'best');
end
