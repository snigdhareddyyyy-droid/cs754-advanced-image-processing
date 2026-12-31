function e = rrmse(truth, estimate)
%RRMSE  Relative error ||truth - estimate||_2 / ||truth||_2 over all entries.
    e = norm(truth(:) - estimate(:)) / norm(truth(:));
end
