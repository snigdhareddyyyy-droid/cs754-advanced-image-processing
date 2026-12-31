function [theta, support] = omp(A, y, maxAtoms, tol)
%OMP  Orthogonal matching pursuit for y ~ A*theta with sparse theta.
%   Adds one column of A at a time, the one most correlated with the residual
%   after normalising the columns, and refits by least squares. It stops after
%   maxAtoms columns or once ||residual||_2 <= tol.
%
%   The least-squares fit is kept as a QR factorisation that grows by one
%   column per step, which avoids solving from scratch every time.
    [m, n] = size(A);
    maxAtoms = min(maxAtoms, m);
    colNorm = sqrt(sum(A.^2, 1))';
    usable = colNorm > 0;
    colNorm(~usable) = 1;

    Q = zeros(m, maxAtoms);
    R = zeros(maxAtoms);
    support = zeros(1, 0);
    residual = y;

    while numel(support) < maxAtoms && norm(residual) > tol
        score = abs(A' * residual) ./ colNorm;
        score(~usable) = -inf;
        [best, j] = max(score);
        if best <= 0
            break;
        end
        usable(j) = false;

        % Gram-Schmidt, applied twice for numerical safety
        k = numel(support);
        v = A(:, j);
        h1 = Q(:, 1:k)' * v;   v = v - Q(:, 1:k) * h1;
        h2 = Q(:, 1:k)' * v;   v = v - Q(:, 1:k) * h2;
        if norm(v) < 1e-10 * colNorm(j)
            continue;   % column already in the span of the chosen ones
        end
        R(1:k, k+1) = h1 + h2;
        R(k+1, k+1) = norm(v);
        Q(:, k+1) = v / norm(v);
        support(k+1) = j; %#ok<AGROW>
        residual = residual - Q(:, k+1) * (Q(:, k+1)' * residual);
    end

    k = numel(support);
    theta = zeros(n, 1);
    theta(support) = R(1:k, 1:k) \ (Q(:, 1:k)' * y);
end
