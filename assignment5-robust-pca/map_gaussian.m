% Q4: MAP estimation from y = Phi*x + noise when x ~ N(0, Sigma) with
% Sigma = U*diag(i^-alpha)*U', for alpha = 3 and alpha = 0.
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
outDir = fullfile(here, 'results');
rng(0);

n = 128;
mList = [40 50 64 80 100 120];
alphas = [3 0];
numSignals = 10;
rmse = zeros(numel(alphas), numel(mList));      % ||x - xhat|| / sqrt(n)
relative = zeros(numel(alphas), numel(mList));  % ||x - xhat|| / ||x||

for a = 1:numel(alphas)
    [U, ~] = qr(randn(n));
    ev = (1:n)'.^(-alphas(a));
    Sigma = U * (ev .* U');
    X = U * (sqrt(ev) .* randn(n, numSignals));
    for b = 1:numel(mList)
        m = mList(b);
        for s = 1:numSignals
            x = X(:, s);
            Phi = randn(m, n) / sqrt(m);
            clean = Phi * x;
            sigma = 0.01 * mean(abs(clean));
            y = clean + sigma * randn(m, 1);
            xhat = Sigma * Phi' * ((Phi * Sigma * Phi' + sigma^2 * eye(m)) \ y);
            rmse(a, b) = rmse(a, b) + norm(x - xhat) / sqrt(n) / numSignals;
            relative(a, b) = relative(a, b) + rrmse(x, xhat) / numSignals;
        end
    end
end

T = table(mList', rmse(1, :)', rmse(2, :)', relative(1, :)', relative(2, :)', ...
    sqrt(1 - mList' / n), 'VariableNames', {'m', 'RMSE_alpha3', 'RMSE_alpha0', ...
    'relative_alpha3', 'relative_alpha0', 'theory_alpha0'});
disp(T);
writetable(T, fullfile(outDir, 'map_rmse.csv'));

fig = figure('Position', [100 100 1000 380]);
tiledlayout(1, 2, 'TileSpacing', 'compact');
nexttile; semilogy(mList, rmse, '-o', 'LineWidth', 1.4); grid on;
xlabel('measurements m'); ylabel('average RMSE'); title('||x - xhat|| / \surdn');
legend('\alpha = 3', '\alpha = 0', 'Location', 'east');
nexttile; semilogy(mList, relative, '-o', 'LineWidth', 1.4); hold on; grid on;
semilogy(mList, sqrt(1 - mList / n), 'k--');
xlabel('measurements m'); ylabel('average relative error'); title('||x - xhat|| / ||x||');
legend('\alpha = 3', '\alpha = 0', '\surd(1 - m/n)', 'Location', 'east');
save_figure(fig, outDir, 'map_rmse');
