function [X, info] = svt_complete(M, observed, tau, delta, maxIter, tol)
%SVT_COMPLETE  Low-rank matrix completion (Cai, Candes and Shen, 2010).
%   M         data matrix; only the entries where observed is true are used
%   tau       threshold on the singular values
%   delta     step size
%   tol       stop when ||P(X - M)||_F / ||P(M)||_F <= tol
%
%   The iteration is
%       X = shrink the singular values of Y by tau
%       Y = Y + delta * P(M - X)
%   where P keeps the observed entries and zeroes the rest. The best iterate
%   is returned, because the residual can grow when too little is observed.
    PM = zeros(size(M));
    PM(observed) = M(observed);
    scale = norm(PM, 'fro');

    % Start at the first multiple of delta*P(M) that survives the threshold
    Y = ceil(tau / (delta * norm(PM))) * delta * PM;
    X = zeros(size(M));
    info = struct('iterations', maxIter, 'residual', 1, 'rank', 0);
    for it = 1:maxIter
        [Xnew, r] = singular_value_threshold(Y, tau);
        D = (PM - Xnew) .* observed;
        residual = norm(D, 'fro') / scale;
        if residual < info.residual
            X = Xnew;
            info.residual = residual;
            info.rank = r;
        end
        if residual <= tol || residual > 10
            info.iterations = it;
            break;
        end
        Y = Y + delta * D;
    end
end
