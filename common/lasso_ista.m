function [Theta, iter] = lasso_ista(A, Y, lambda, opts)
%LASSO_ISTA  Solve min 0.5*||y - A*theta||_2^2 + lambda*||theta||_1 per column of Y.
%   opts.maxIter     iteration limit                              (default 5000)
%   opts.tol         stop when ||change||_F <= tol*||Theta||_F    (default 1e-6)
%   opts.accelerate  use FISTA momentum with adaptive restart     (default false)
%   opts.init        starting point                               (default zeros)
    arguments
        A double
        Y double
        lambda (1,1) double
        opts.maxIter (1,1) double = 5000
        opts.tol (1,1) double = 1e-6
        opts.accelerate (1,1) logical = false
        opts.init double = []
    end
    AtA = A' * A;
    AtY = A' * Y;
    step = 1 / norm(AtA);        % 1/L, L = largest eigenvalue of A'A

    Theta = opts.init;
    if isempty(Theta)
        Theta = zeros(size(A, 2), size(Y, 2));
    end
    Z = Theta;
    t = 1;
    for iter = 1:opts.maxIter
        New = soft_threshold(Z - step * (AtA * Z - AtY), step * lambda);
        change = New - Theta;
        if opts.accelerate
            if sum((Z - New) .* change, 'all') > 0
                t = 1;           % momentum points uphill: restart it
            end
            tNew = (1 + sqrt(1 + 4 * t^2)) / 2;
            Z = New + ((t - 1) / tNew) * change;
            t = tNew;
        else
            Z = New;
        end
        Theta = New;
        if norm(change, 'fro') <= opts.tol * max(norm(Theta, 'fro'), eps)
            break;
        end
    end
end
