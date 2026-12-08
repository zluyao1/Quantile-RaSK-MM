function perturbation = construct_b(m,beta,noiselev,kk)
%CONSTRUCT_B Construct noise and sparse uniform corruptions.
%   construct_b(m,beta,noiselev,kk) is the original interface used by the
%   Section 5.4 corrupted SuiteSparse experiment.
%   construct_b(b_ref,beta,noiselev,kk) is also supported; in that form the
%   noise is scaled relative to norm(b_ref,2).

if isscalar(m)
    validateattributes(m,{'numeric'},{'integer','positive'},mfilename,'m',1);
    b_ref = [];
else
    b_ref = m(:);
    m = length(b_ref);
end

validateattributes(beta,{'numeric'},{'scalar','real','finite','>=',0,'<=',1}, ...
    mfilename,'beta',2);
validateattributes(noiselev,{'numeric'}, ...
    {'scalar','real','finite','nonnegative'},mfilename,'noiselev',3);
validateattributes(kk,{'numeric'},{'scalar','real','finite','nonnegative'}, ...
    mfilename,'kk',4);

if isempty(b_ref)
    % Original four-input construction: componentwise U(-0.02,0.02) noise.
    noise = noiselev*(-0.02+0.04*rand(m,1));
else
    % Relative-noise form used by the other experiments in code-v1.
    noise = zeros(m,1);
    if noiselev > 0
        direction = -0.02+0.04*rand(m,1);
        direction_norm = norm(direction,2);
        reference_norm = norm(b_ref,2);
        if direction_norm > 0 && reference_norm > 0
            noise = noiselev*reference_norm*direction/direction_norm;
        end
    end
end

num_corrupt = round(beta*m);
corruptions = zeros(m,1);
if num_corrupt > 0 && kk > 0
    corruption_values = -kk+2*kk*rand(num_corrupt,1);
    row_order = randperm(m);
    corruptions(row_order(1:num_corrupt)) = corruption_values;
end

perturbation = noise+corruptions;
end
