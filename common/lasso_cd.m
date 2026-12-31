function [Theta, sweep] = lasso_cd(A, Y, lambda, opts)
%LASSO_CD  Cyclic coordinate descent for the same objective as LASSO_ISTA:
%       min 0.5*||y - A*theta||_2^2 + lambda*||theta||_1   (per column of Y)
%   Coordinate j has the closed-form minimiser
%       theta_j = S_lambda( a_j' * r_j ) / ||a_j||^2,
%   where r_j is the residual with coordinate j left out. All columns of Y are
%   swept together; columns that have converged are dropped from later sweeps.
%   opts.maxIter  sweep limit                                     (default 1000)
%   opts.tol      stop when no coefficient moves more than this   (default 1e-6)
%   opts.init     starting point                                  (default zeros)
    arguments
        A double
        Y double
        lambda (1,1) double
        opts.maxIter (1,1) double = 1000
        opts.tol (1,1) double = 1e-6
        opts.init double = []
    end
    G = A' * A;
    AtY = A' * Y;
    [p, N] = size(AtY);
    Theta = opts.init;
    if isempty(Theta)
        Theta = zeros(p, N);
    end
    active = 1:N;

    for sweep = 1:opts.maxIter
        T = Theta(:, active);
        C = AtY(:, active);
        biggest = zeros(1, numel(active));
        for j = 1:p
            old = T(j, :);
            rho = C(j, :) - G(j, :) * T + G(j, j) * old;
            T(j, :) = soft_threshold(rho, lambda) / G(j, j);
            biggest = max(biggest, abs(T(j, :) - old));
        end
        Theta(:, active) = T;
        active = active(biggest > opts.tol);
        if isempty(active)
            break;
        end
    end
end
