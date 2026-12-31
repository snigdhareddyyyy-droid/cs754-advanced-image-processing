function [D, history] = ksvd(Y, D, sparsity, numIter)
%KSVD  Learn a dictionary D so that every column of Y is ~ D*(sparse vector).
%   D          initial dictionary with unit-norm columns
%   sparsity   number of atoms allowed per training column
%   history    relative training error after each iteration
%
%   Each iteration codes all columns with OMP, then updates one atom at a time:
%   for the columns using atom j, form the error without atom j and replace the
%   atom and its coefficients by the best rank-1 fit, from the SVD.
    K = size(D, 2);
    N = size(Y, 2);
    history = zeros(1, numIter);
    for iter = 1:numIter
        X = zeros(K, N);
        parfor i = 1:N
            X(:, i) = omp(D, Y(:, i), sparsity, 1e-6);
        end
        E = Y - D * X;
        for j = randperm(K)
            users = find(X(j, :));
            if isempty(users)
                % Unused atom: replace it by the worst-represented column
                [~, worst] = max(sum(E.^2, 1));
                D(:, j) = Y(:, worst) / max(norm(Y(:, worst)), eps);
                continue;
            end
            Ej = E(:, users) + D(:, j) * X(j, users);
            [u, s, v] = svds(Ej, 1);
            D(:, j) = u;
            X(j, users) = s * v';
            E(:, users) = Ej - D(:, j) * X(j, users);
        end
        history(iter) = norm(E, 'fro') / norm(Y, 'fro');
    end
end
