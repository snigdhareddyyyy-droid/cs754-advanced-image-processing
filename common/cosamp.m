function theta = cosamp(A, y, k, maxIter, tol)
%COSAMP  Compressive sampling matching pursuit (Needell and Tropp, 2009).
%   Every iteration merges the 2k columns most correlated with the residual
%   into the current support, solves least squares on the merged set and keeps
%   the k largest coefficients. It stops when the relative residual falls below
%   tol, when the support repeats, or after maxIter iterations. The residual can
%   go up when there are too few measurements, so the best iterate is returned.
    n = size(A, 2);
    theta = zeros(n, 1);
    residual = y;
    support = zeros(0, 1);
    bestNorm = norm(y);

    for it = 1:maxIter
        [~, order] = maxk(abs(A' * residual), 2 * k);
        merged = union(order, support);
        b = lsqminnorm(A(:, merged), y);     % safe when 3k > number of rows
        [~, keep] = maxk(abs(b), k);

        candidate = zeros(n, 1);
        candidate(merged(keep)) = b(keep);
        residual = y - A * candidate;
        if norm(residual) < bestNorm
            bestNorm = norm(residual);
            theta = candidate;
        end
        newSupport = sort(merged(keep));
        if bestNorm <= tol * norm(y) || isequal(newSupport, support)
            break;
        end
        support = newSupport;
    end
end
