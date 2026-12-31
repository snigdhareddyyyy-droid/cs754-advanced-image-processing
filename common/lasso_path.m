function Theta = lasso_path(solver, A, Y, lambdas, varargin)
%LASSO_PATH  Solve the LASSO for a decreasing list of lambdas with warm starts.
%   Theta = lasso_path(@lasso_ista, A, Y, lambdas, 'maxIter', 100) returns the
%   solution at lambdas(end). Going straight to a small lambda from zero is very
%   slow: the first steps fit y with a dense vector, and each later step can
%   shrink it only by lambda/L. Approaching from large lambdas keeps the
%   iterates sparse and reaches the same minimiser much sooner.
    Theta = zeros(size(A, 2), size(Y, 2));
    for lambda = sort(lambdas, 'descend')
        Theta = solver(A, Y, lambda, 'init', Theta, varargin{:});
    end
end
