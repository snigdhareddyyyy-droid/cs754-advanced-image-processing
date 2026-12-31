% Q4: recover 32x32 images that are sparse in the 2D-DCT basis from m random
% +/-1 measurements, using OMP and CoSaMP with known sparsity k.
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
outDir = fullfile(here, 'results');

p = 32;
n = p^2;
kList = [5 10 20 30 50 100 150 200];
mList = 100:100:1000;
numTrials = 10;                 % errors are averaged over independent trials
algorithms = {'OMP', 'CoSaMP'};
kShow = [5 50 200];             % fixed-k plots
mShow = [500 700];              % fixed-m plots

U = dct2_basis(p);
nk = numel(kList);
nm = numel(mList);
err = zeros(nk, nm, 2, numTrials);
truth = zeros(n, nk);           % images from trial 1, kept for display
recon = zeros(n, nk, nm, 2);

parfor trial = 1:numTrials
    stream = RandStream('Threefry', 'Seed', trial);
    e = zeros(nk, nm, 2);
    X = zeros(n, nk);
    Xhat = zeros(n, nk, nm, 2);
    for a = 1:nk
        k = kList(a);
        theta = zeros(n, 1);
        theta(randperm(stream, n, k)) = randn(stream, k, 1);
        x = U * theta;
        X(:, a) = x;
        for b = 1:nm
            m = mList(b);
            Phi = 2 * randi(stream, [0 1], m, n) - 1;
            A = Phi * U;
            y = Phi * x;
            estimates = [omp(A, y, k, 1e-9 * norm(y)), cosamp(A, y, k, 100, 1e-9)];
            Xhat(:, a, b, :) = U * estimates;
            for c = 1:2
                e(a, b, c) = rrmse(x, U * estimates(:, c));
            end
        end
    end
    err(:, :, :, trial) = e;
    if trial == 1
        truth = truth + X;
        recon = recon + Xhat;
    end
end
meanErr = mean(err, 4);

for c = 1:2
    name = algorithms{c};
    T = array2table(meanErr(:, :, c), 'VariableNames', compose('m%d', mList), ...
        'RowNames', compose('k=%d', kList));
    fprintf('\n%s: mean RMSE over %d trials\n', name, numTrials);
    disp(T);
    writetable(T, fullfile(outDir, [lower(name) '_rmse.csv']), 'WriteRowNames', true);
end

% RMSE against m for fixed k, and against k for fixed m
fig = figure('Position', [100 100 1000 400]);
styles = {'-o', '--s'};
colors = lines(3);
tiledlayout(1, 2, 'TileSpacing', 'compact');
nexttile; hold on; grid on;
for a = 1:numel(kShow)
    for c = 1:2
        plot(mList, meanErr(kList == kShow(a), :, c), styles{c}, 'Color', colors(a, :), ...
            'LineWidth', 1.4, 'DisplayName', sprintf('%s, k = %d', algorithms{c}, kShow(a)));
    end
end
xlabel('measurements m'); ylabel('mean RMSE'); title('Fixed sparsity k'); legend;
nexttile; hold on; grid on;
for b = 1:numel(mShow)
    for c = 1:2
        plot(kList, meanErr(:, mList == mShow(b), c), styles{c}, 'Color', colors(b, :), ...
            'LineWidth', 1.4, 'DisplayName', sprintf('%s, m = %d', algorithms{c}, mShow(b)));
    end
end
xlabel('sparsity k'); ylabel('mean RMSE'); title('Fixed number of measurements m');
legend('Location', 'northwest');
save_figure(fig, outDir, 'rmse_curves');

% Reconstructed images. Each row shares the grey range of its ground truth.
for c = 1:2
    show_grid(truth, recon(:, :, :, c), kList, mList, kShow, mList, p, ...
        sprintf('%s: fixed k, varying m', algorithms{c}), outDir, ...
        [lower(algorithms{c}) '_images_fixed_k']);
    show_grid(truth, recon(:, :, :, c), kList, mList, kList, mShow, p, ...
        sprintf('%s: fixed m, varying k', algorithms{c}), outDir, ...
        [lower(algorithms{c}) '_images_fixed_m']);
end

function show_grid(truth, recon, kList, mList, rowsK, colsM, p, heading, outDir, name)
    nr = numel(rowsK);
    nc = numel(colsM) + 1;
    fig = figure('Position', [50 50 120 * nc, 130 * nr + 40]);
    layout = tiledlayout(nr, nc, 'TileSpacing', 'tight', 'Padding', 'compact');
    title(layout, heading);
    for r = 1:nr
        a = find(kList == rowsK(r));
        x = truth(:, a);
        range = [min(x) max(x)];
        nexttile; imshow(reshape(x, p, p), range);
        title(sprintf('k=%d, truth', rowsK(r)), 'FontSize', 8);
        for b = 1:numel(colsM)
            nexttile;
            imshow(reshape(recon(:, a, mList == colsM(b)), p, p), range);
            title(sprintf('k=%d, m=%d', rowsK(r), colsM(b)), 'FontSize', 8);
        end
    end
    save_figure(fig, outDir, name);
end
