function [meanerr_qraskmm, err_qraskmm] = exp1_gamma(gamma,m,n,s,lambda,maxiter,num_repeats,beta,q,noiselev,outlier_bound)
%EXP1_GAMMA  Parameter tuning experiment for gamma in Quantile-RaSK-MM.
%
% The defaults match Section 5.2.2, using the underdetermined setting from
% Section 5.2.1: A in R^{500 x 2000}, s = 10, beta = 0.2, q = 0.8, and
% corruptions drawn from U(-100,100).

if nargin < 2 || isempty(m)
    m = 500;
end
if nargin < 3 || isempty(n)
    n = 2000;
end
if nargin < 4 || isempty(s)
    s = 10;
end
if nargin < 5 || isempty(lambda)
    lambda = 1;
end
if nargin < 6 || isempty(maxiter)
    maxiter = 2000;
end
if nargin < 7 || isempty(num_repeats)
    num_repeats = 50;
end
if nargin < 8 || isempty(beta)
    beta = 0.2;
end
if nargin < 9 || isempty(q)
    q = 0.8;
end
if nargin < 10 || isempty(noiselev)
    noiselev = 0;
end
if nargin < 11 || isempty(outlier_bound)
    outlier_bound = 100;
end

err_qraskmm = zeros(maxiter,num_repeats);

fprintf(['Experiment gamma, gamma=%g, m=%d, n=%d, s=%d, beta=%g, q=%g, ', ...
    'maxiter=%d, num_repeats=%d, noiselev=%e, outlier_bound=%g\n'], ...
    gamma,m,n,s,beta,q,maxiter,num_repeats,noiselev,outlier_bound)

base_seed = 69462991;
% Each trial has a distinct fixed seed and is reproducible independently.
for repeats = 1:num_repeats
    rng(base_seed + repeats - 1,'twister')
    fprintf('# %d, ',repeats)

    A = randn(m,n);
    A = A./sqrt(sum(A.^2,2));

    A2 = svds(A,1)^2;

    xhat = sparserandn(n,s);
    b = A*xhat;
    b = b + construct_b(m,beta,noiselev,outlier_bound);

    S = @(z) max(abs(z)-lambda,0).*sign(z);

    yqraskmm = zeros(m,1);
    yqraskmm_old = zeros(m,1);
    xqraskmm = zeros(n,1);

    for iter = 1:maxiter
        resi = A*xqraskmm-b;
        residual = abs(resi);
        Q = quantile(residual,q);
        accept = find(residual <= Q);
        nita = length(accept);
        iteraion = accept(randi(nita));

        step = resi(iteraion);
        v_k_star = yqraskmm-yqraskmm_old;
        s2 = v_k_star'*v_k_star;
        s3 = v_k_star(iteraion);
        s4 = resi'*v_k_star;
        gram = s2-s3^2;
        curvature = 2*gamma+A2;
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

        yqraskmm_old = yqraskmm;
        yqraskmm = yqraskmm+w*v_k_star;
        yqraskmm(iteraion) = yqraskmm(iteraion)-alpha*step;
        xqraskmm = S(A'*yqraskmm);

        err_qraskmm(iter,repeats) = norm(xqraskmm-xhat)/norm(xhat);
    end
    fprintf('\n')
end

meanerr_qraskmm = median(err_qraskmm,2);
end
