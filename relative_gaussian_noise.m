function noise = relative_gaussian_noise(b_reference,relative_noise_level)
%RELATIVE_GAUSSIAN_NOISE Gaussian noise with a prescribed relative norm.

b_reference = b_reference(:);
validateattributes(relative_noise_level,{'numeric'}, ...
    {'scalar','real','finite','nonnegative'});

if relative_noise_level == 0
    noise = zeros(size(b_reference));
    return
end

reference_norm = norm(b_reference,2);
if reference_norm == 0
    error('relative_gaussian_noise:ZeroReferenceNorm', ...
        'The reference right-hand side must have nonzero norm.');
end

direction = randn(size(b_reference));
direction_norm = norm(direction,2);
if direction_norm == 0
    error('relative_gaussian_noise:ZeroDirectionNorm', ...
        'The sampled Gaussian direction has zero norm.');
end

noise = relative_noise_level*reference_norm*direction/direction_norm;
end
