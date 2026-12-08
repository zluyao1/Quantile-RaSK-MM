function noise = relative_uniform_noise(b_reference,relative_noise_level)
%RELATIVE_UNIFORM_NOISE Scaled U(-0.02,0.02) noise for Sections 5.3.3/5.5.

b_reference = b_reference(:);
validateattributes(relative_noise_level,{'numeric'}, ...
    {'scalar','real','finite','nonnegative'});
if relative_noise_level == 0
    noise = zeros(size(b_reference));
    return
end

reference_norm = norm(b_reference,2);
if reference_norm == 0
    error('relative_uniform_noise:ZeroReferenceNorm', ...
        'The reference right-hand side must have nonzero norm.');
end
direction = -0.02+0.04*rand(size(b_reference));
direction_norm = norm(direction,2);
if direction_norm == 0
    error('relative_uniform_noise:ZeroDirectionNorm', ...
        'The sampled uniform direction has zero norm.');
end
noise = relative_noise_level*reference_norm*direction/direction_norm;
end
