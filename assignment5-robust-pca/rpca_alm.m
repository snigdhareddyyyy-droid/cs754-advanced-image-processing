function [L, S, iter] = rpca_alm(M, lambda)
%RPCA_ALM  Robust PCA by the inexact augmented Lagrangian method.
%   Solves  min ||L||_* + lambda*||S||_1  subject to  M = L + S
%   (Lin, Chen and Ma, 2010). Each iteration minimises the augmented Lagrangian
%   over L (singular value thresholding), then over S (soft thresholding), then
%   updates the multiplier Y and raises the penalty mu.
    spectral = norm(M);
    % Dual-feasible start. The second term is the largest ENTRY of |M|;
    % norm(M, 'inf') would be the largest row sum, which is far bigger.
    Y = M / max(spectral, max(abs(M(:))) / lambda);
    S = zeros(size(M));
    mu = 1.25 / spectral;
    muMax = mu * 1e7;
    rho = 1.5;
    scale = norm(M, 'fro');

    for iter = 1:500
        L = singular_value_threshold(M - S + Y / mu, 1 / mu);
        S = soft_threshold(M - L + Y / mu, lambda / mu);
        Z = M - L - S;
        if norm(Z, 'fro') <= 1e-7 * scale
            break;
        end
        Y = Y + mu * Z;
        mu = min(rho * mu, muMax);
    end
end
