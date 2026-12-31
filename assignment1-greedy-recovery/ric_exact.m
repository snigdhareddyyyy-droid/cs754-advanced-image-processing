function delta = ric_exact(A, s)
%RIC_EXACT  Order-s restricted isometry constant by checking every support (Q1).
%   For a support T, ||A_T z||^2 / ||z||^2 lies between the smallest and largest
%   eigenvalues of A_T'*A_T. The constant is the largest deviation from 1 over
%   all nchoosek(n, s) supports, so this is only feasible for tiny problems.
%   Example: ric_exact(randn(10, 14) / sqrt(10), 3)
    supports = nchoosek(1:size(A, 2), s);
    G = A' * A;
    delta = 0;
    for i = 1:size(supports, 1)
        T = supports(i, :);
        ev = eig(G(T, T));
        delta = max([delta, 1 - min(ev), max(ev) - 1]);
    end
end
