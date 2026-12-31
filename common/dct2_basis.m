function U = dct2_basis(p)
%DCT2_BASIS  Orthonormal 2D-DCT synthesis basis for vectorised p-by-p images.
%   Each column of U is one vectorised 2D-DCT basis image, so x = U*theta
%   builds the image and theta = U'*x equals reshape(dct2(X), [], 1).
%
%   dctmtx(p) holds the 1D basis vectors in its ROWS, hence the transposes.
%   dctmtx(p^2) is a different thing: a 1D DCT of the column-stacked image.
    D = dctmtx(p);
    U = kron(D', D');
end
