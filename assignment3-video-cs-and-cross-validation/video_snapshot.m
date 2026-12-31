% Q2: recover T video frames from a single coded snapshot
%     E = sum_t C_t .* F_t + noise,
% using OMP in the 3D-DCT basis, then in a K-SVD dictionary for T = 5.
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
outDir = fullfile(here, 'results');
rng(0);

p = 8;                  % patch size
sigma = 2;              % noise standard deviation
maxAtoms = 40;
rows = 120:239;         % 120 x 240 region around the cars
cols = 100:339;

experiments = {'cars', 3; 'cars', 5; 'cars', 7; 'flame', 5};
summary = {};
for e = 1:size(experiments, 1)
    [name, T] = experiments{e, :};
    F = load_frames(fullfile(here, 'data'), name, T, rows, cols);
    codes = randi([0 1], size(F));
    snapshot = sum(codes .* F, 3) + sigma * randn(numel(rows), numel(cols));

    Psi = kron(dctmtx(T)', dct2_basis(p));   % 3D-DCT: time x space
    X = reconstruct_video(snapshot, codes, Psi, p, maxAtoms, sigma);
    err = rrmse(F, X);
    summary(end + 1, :) = {name, T, '3D-DCT', err}; %#ok<SAGROW>
    fprintf('%s, T = %d, 3D-DCT: RMSE %.4f\n', name, T, err);
    show_result(F, snapshot, {X}, {sprintf('3D-DCT, RMSE %.4f', err)}, ...
        outDir, sprintf('%s_T%d', name, T));

    if strcmp(name, 'cars') && T == 5
        % Learn from patches of the true video, as the question asks. This is
        % a simulation: a real camera would need other, similar videos.
        train = video_patches(F, p);
        train = train(:, randperm(size(train, 2), 10000));

        % PCA of the same patches, as a simpler learned dictionary to compare
        [Upca, ~, ~] = svd(train, 'econ');
        % Start K-SVD from the 3D-DCT plus random training patches
        numExtra = 192;
        extra = train(:, randperm(size(train, 2), numExtra));
        D0 = [Psi, extra ./ vecnorm(extra)];
        [D, history] = ksvd(train, D0, 6, 15);
        fprintf('K-SVD training error: %.4f -> %.4f\n', history(1), history(end));

        Xpca = reconstruct_video(snapshot, codes, Upca(:, 1:128), p, maxAtoms, sigma);
        Xksvd = reconstruct_video(snapshot, codes, D, p, maxAtoms, sigma);
        summary(end + 1, :) = {name, T, 'PCA, 128 components', rrmse(F, Xpca)}; %#ok<SAGROW>
        summary(end + 1, :) = {name, T, 'K-SVD, 512 atoms', rrmse(F, Xksvd)}; %#ok<SAGROW>
        show_result(F, snapshot, {X, Xksvd}, ...
            {sprintf('3D-DCT, RMSE %.4f', err), sprintf('K-SVD, RMSE %.4f', rrmse(F, Xksvd))}, ...
            outDir, 'cars_T5_ksvd');
    end
end
S = cell2table(summary, 'VariableNames', {'Video', 'T', 'Dictionary', 'RMSE'});
disp(S);
writetable(S, fullfile(outDir, 'video_rmse.csv'));

function F = load_frames(folder, name, T, rows, cols)
    F = zeros(numel(rows), numel(cols), T);
    for t = 1:T
        frame = double(imread(fullfile(folder, sprintf('%s_%d.png', name, t))));
        F(:, :, t) = frame(rows, cols);
    end
end

function P = video_patches(F, p)
    P = [];
    for t = 1:size(F, 3)
        P = [P; im2col(F(:, :, t), [p p], 'sliding')]; %#ok<AGROW>
    end
end

function show_result(F, snapshot, recons, labels, outDir, name)
    T = size(F, 3);
    nr = numel(recons) + 2;
    fig = figure('Position', [50 50 230 * T, 145 * nr]);
    tiledlayout(nr, T, 'TileSpacing', 'tight', 'Padding', 'compact');
    nexttile([1 T]); imshow(snapshot, []); title('Coded snapshot');
    for t = 1:T
        nexttile; imshow(uint8(F(:, :, t))); title(sprintf('Frame %d', t));
    end
    for r = 1:numel(recons)
        for t = 1:T
            nexttile; imshow(uint8(recons{r}(:, :, t)));
            if t == 1
                title(labels{r});
            end
        end
    end
    save_figure(fig, outDir, name);
end
