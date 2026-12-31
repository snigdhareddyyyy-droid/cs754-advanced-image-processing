function [X, r] = singular_value_threshold(Y, tau)
%SINGULAR_VALUE_THRESHOLD  Shrink the singular values of Y by tau.
%   X minimises 0.5*||X - Y||_F^2 + tau*||X||_*, and r is its rank.
%
%   If Y = U*S*V', then X = U*max(S - tau, 0)*V' = U*diag(max(1 - tau./s, 0))*U'*Y.
%   U and s come from the eigendecomposition of Y*Y', which is faster than an
%   SVD. Only singular values above tau are used, so the precision lost on the
%   tiny ones by squaring does not matter.
    if size(Y, 1) > size(Y, 2)
        [X, r] = singular_value_threshold(Y', tau);
        X = X';
        return;
    end
    G = Y * Y';
    [U, d] = eig((G + G') / 2, 'vector');
    s = sqrt(max(d, 0));
    keep = s > tau;
    r = nnz(keep);
    U = U(:, keep);
    X = U * ((1 - tau ./ s(keep)) .* (U' * Y));
end
