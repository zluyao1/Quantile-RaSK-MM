function value = exp1_betaq(q,beta,n,maxiter,num_repeats)
%EXP1_BETAQ Original beta-q experiment with a selectable column dimension.
%   exp1_betaq(q,beta) reproduces the original 500-by-2000 setup.

if nargin < 3 || isempty(n), n = 2000; end
if nargin < 4 || isempty(maxiter), maxiter = 2000; end
if nargin < 5 || isempty(num_repeats), num_repeats = 10; end

m = 500;
s = 10;
lambda = 1;
noiselev = 0;

fprintf('Experiment A, n=%d, m=%d, s=%d, maxiter=%d, noiselev = %e\n', ...
    n,m,s,maxiter,noiselev)
err_qraskb = zeros(maxiter,num_repeats);

% Keep the original random-number sequence for reproducible comparisons.
seed = 69462991;
rng(seed,'twister')
for repeats = 1:num_repeats
    fprintf('# %d, ',repeats)

    A = randn(m,n);
    for i = 1:m
        A(i,:) = A(i,:)/norm(A(i,:));
    end

    A2 = svds(A,1)^2;

    xhat = sparserandn(n,s);
    b = A*xhat;

    S = @(z) max(abs(z)-lambda,0).*sign(z);

    % Add relative Gaussian noise (if noiselev>0) and sparse corruptions.
    b = b + construct_b(m,beta,noiselev,100);

    yqraskb = zeros(m,1);
    yqraskb_old = zeros(m,1);
    xqraskb = zeros(n,1);

    gamma = 0.01;
    curvature = 2*gamma+A2;

    for iter = 1:maxiter
        resi = A*xqraskb-b;
        residual = abs(resi);
        Q = quantile(residual,q);
        accept = find(residual <= Q);
        row_id = accept(randi(numel(accept)));

        step = resi(row_id);
        v_k_star = yqraskb-yqraskb_old;
        s2 = v_k_star'*v_k_star;
        s3 = v_k_star(row_id);
        s4 = resi'*v_k_star;
        gram = s2-s3^2;
        if step^2*gram > 0
            alpha = (step*s2-s3*s4)/(curvature*step*gram);
            w = (-s4+step*s3)/(curvature*gram);
        elseif s2 > 0
            alpha = 1;
            w = (curvature*step*s3-s4)/(curvature*s2);
        else
            alpha = 1/curvature;
            w = 0;
        end

        yqraskb_old = yqraskb;
        yqraskb = yqraskb+w*v_k_star;
        yqraskb(row_id) = yqraskb(row_id)-alpha*step;
        xqraskb = S(A'*yqraskb);

        err_qraskb(iter,repeats) = norm(xqraskb-xhat)/norm(xhat);
    end
end

value = median(err_qraskb(maxiter,:),2);
end
