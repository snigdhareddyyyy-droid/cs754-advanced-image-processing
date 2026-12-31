function X = patches_to_image(P, imageSize, p)
%PATCHES_TO_IMAGE  Average overlapping patches back into an image.
%   P holds one vectorised p-by-p patch per column, in the order produced by
%   im2col(X, [p p], 'sliding').
    H = imageSize(1);
    W = imageSize(2);
    nr = H - p + 1;
    nc = W - p + 1;
    total = zeros(H, W);
    count = zeros(H, W);
    for k = 1:p^2
        [dr, dc] = ind2sub([p p], k);
        rows = dr:dr + nr - 1;
        cols = dc:dc + nc - 1;
        total(rows, cols) = total(rows, cols) + reshape(P(k, :), nr, nc);
        count(rows, cols) = count(rows, cols) + 1;
    end
    X = total ./ count;
end
