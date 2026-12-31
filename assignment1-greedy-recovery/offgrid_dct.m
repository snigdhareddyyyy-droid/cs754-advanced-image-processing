% Q5: check the 2D-DCT coefficients of f and g, and recover h, whose
% frequencies fall between DCT frequencies, from compressive measurements.
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
outDir = fullfile(here, 'results');
rng(0);

N = 32;
[x, y] = ndgrid(0:N-1);
wave = @(u, t) cos(pi * u * (2 * t + 1) / N);    % u = 3 is DCT index 6

f = 6 * wave(3, x) .* wave(4, y) + 16 * wave(5, x) .* wave(7, y);
g = 5 * wave(3, x) + 10 * wave(3, y);
h = 6 * wave(3, x) .* wave(4.1, y) + 16 * wave(4.95, x) .* wave(7, y);

F = dct2(f);
G = dct2(g);
fprintf('f: (6,8) = %.4f = %.4f N, (10,14) = %.4f = %.4f N\n', ...
    F(7, 9), F(7, 9) / N, F(11, 15), F(11, 15) / N);
fprintf('g: (6,0) = %.4f = %.4f N, (0,6) = %.4f = %.4f N\n', ...
    G(7, 1), G(7, 1) / N, G(1, 7), G(1, 7) / N);
H = dct2(h);
fprintf('Coefficients above 1e-9: f %d, g %d, h %d of %d\n', ...
    nnz(abs(F) > 1e-9), nnz(abs(G) > 1e-9), nnz(abs(H) > 1e-9), N^2);

% Two dictionaries: the usual DCT, and one with 10x finer frequencies.
% h has DCT indices (6, 8.2) and (9.9, 14), which lie on the finer grid.
fine = 0:0.1:N-0.1;
D1 = cos(pi * (2 * (0:N-1)' + 1) * fine / (2 * N));
D1 = D1 ./ vecnorm(D1);

mList = 20:20:200;
kDct = 20;
numTrials = 20;
err = zeros(numel(mList), 2, numTrials);
U = dct2_basis(N);
for trial = 1:numTrials
    for i = 1:numel(mList)
        m = mList(i);
        Phi = 2 * randi([0 1], m, N^2) - 1;
        b = Phi * h(:);
        theta = omp(Phi * U, b, min(kDct, floor(m / 2)), 1e-9 * norm(b));
        err(i, 1, trial) = rrmse(h, U * theta);
        err(i, 2, trial) = rrmse(h, omp_separable(Phi, D1, b, 2, N));
    end
end
% Neighbouring atoms of the fine dictionary are nearly parallel, so now and
% then OMP picks a neighbour of the right atom. Report medians and the fraction
% of trials with exact recovery, rather than a mean ruled by those trials.
medErr = median(err, 3);
T = table(mList', medErr(:, 1), medErr(:, 2), mean(err(:, 2, :) < 1e-6, 3), ...
    'VariableNames', {'m', 'DCT_20_atoms', 'FineDCT_2_atoms', 'FineDCT_exact_fraction'});
disp(T);
writetable(T, fullfile(outDir, 'offgrid_rmse.csv'));

fig = figure('Position', [100 100 560 400]);
semilogy(mList, max(medErr, 1e-16), '-o', 'LineWidth', 1.4); grid on;
xlabel('measurements m'); ylabel('median RMSE');
title('Recovering h(x, y), whose frequencies are off the DCT grid');
legend('DCT basis, up to 20 atoms', '10x finer dictionary, 2 atoms', 'Location', 'east');
save_figure(fig, outDir, 'offgrid_recovery');

function xhat = omp_separable(Phi, D1, b, numAtoms, N)
% OMP on the 2D dictionary kron(D1, D1) without storing its columns.
% <r, Phi*kron(dv, du)> = du' * reshape(Phi'*r, N, N) * dv, so all
% correlations with the unprojected atoms come from two small products.
% Column norms of Phi*atom are close to sqrt(m) for +/-1 matrices.
    residual = b;
    atoms = zeros(N^2, 0);
    for s = 1:numAtoms
        C = abs(D1' * reshape(Phi' * residual, N, N) * D1);
        % Rescore the leading candidates with their exact projected norms
        [~, top] = maxk(C(:), 2000);
        [iu, iv] = ind2sub(size(C), top);
        candidates = zeros(N^2, numel(top));
        for q = 1:numel(top)
            candidates(:, q) = reshape(D1(:, iu(q)) * D1(:, iv(q))', [], 1);
        end
        projected = Phi * candidates;
        [~, best] = max(abs(projected' * residual) ./ vecnorm(projected)');
        atoms(:, end + 1) = candidates(:, best); %#ok<AGROW>
        coef = (Phi * atoms) \ b;
        residual = b - Phi * atoms * coef;
    end
    xhat = atoms * coef;
end
