function X = reconstruct_video(snapshot, codes, Psi, p, maxAtoms, sigma)
%RECONSTRUCT_VIDEO  Recover T frames from one coded snapshot, patch by patch.
%   For each p-by-p patch the model is b = A*x with
%       b = vectorised snapshot patch                       (p^2 x 1)
%       A = [diag(c_1) ... diag(c_T)]                       (p^2 x p^2*T)
%       x = Psi*alpha, the stacked video patch              (p^2*T x 1)
%   and alpha comes from OMP. OMP stops once the residual reaches the noise
%   level sigma*p; adding atoms past that point would only fit noise.
%   All overlapping patches are used and overlapping pixels are averaged.
    [H, W, T] = size(codes);
    n = p^2;
    numAtoms = size(Psi, 2);
    B = im2col(snapshot, [p p], 'sliding');
    N = size(B, 2);
    C = zeros(n, N, T);
    for t = 1:T
        C(:, :, t) = im2col(codes(:, :, t), [p p], 'sliding');
    end
    C = permute(C, [1 3 2]);                 % n x T x N
    blocks = reshape(Psi, n, T, numAtoms);   % block (:, t, :) belongs to frame t

    P = zeros(n * T, N);
    parfor i = 1:N
        D = reshape(sum(C(:, :, i) .* blocks, 2), n, numAtoms);   % A*Psi
        P(:, i) = Psi * omp(D, B(:, i), maxAtoms, sigma * p);
    end

    X = zeros(H, W, T);
    for t = 1:T
        X(:, :, t) = patches_to_image(P((t - 1) * n + (1:n), :), [H W], p);
    end
end
