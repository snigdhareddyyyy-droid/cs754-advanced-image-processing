function z = soft_threshold(v, t)
%SOFT_THRESHOLD  Shrink every entry of v towards zero by t.
    z = sign(v) .* max(abs(v) - t, 0);
end
