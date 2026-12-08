function [tau_average,tau_bar,k_opt] = exp3_corrupt_ME_train_tau(m,n,sp,q,beta,lambda,maxiter,num_repeats,noiselev)
%EXP3_CORRUPT_ME_TRAIN_TAU Train tau_ME on perturbations of one problem.

tau_bar = nan(num_repeats,1);
k_opt = zeros(num_repeats,1);
seed = 69462991;
rng(seed,'twister');

A = randn(m,n);
A = A./vecnorm(A,2,2);
A2 = svds(A,1)^2;
xhat = sparserandn(n,sp);
b_real = A*xhat;
S = @(z) max(abs(z)-lambda,0).*sign(z);
r = 0.01;
validateattributes(q,{'numeric'},{'scalar','real','>',0,'<=',1});

for repeats = 1:num_repeats
    b = b_real+construct_b(b_real,beta,noiselev,100);
    delta = norm(b-b_real,2);
    if delta == 0
        error('ME training requires nonzero perturbation.');
    end

    y = zeros(m,1);
    y_old = zeros(m,1);
    z = zeros(n,1);
    x = zeros(n,1);
    errors = zeros(maxiter+1,1);
    criteria = nan(maxiter+1,1);
    errors(1) = Bregman_distance(z,xhat,lambda);

    for update = 1:maxiter
        resi = A*x-b;
        Q = quantile(abs(resi),q);
        accepted = find(abs(resi) <= Q);
        row_index = accepted(randi(numel(accepted)));
        step = resi(row_index);
        v = y-y_old;
        ss1 = norm(v,2)^2;
        ss2 = v(row_index);
        ss3 = resi'*v;

        if step^2*(ss1-ss2^2)>0
            alpha = (step*ss1-ss2*ss3)/((2*r+A2)*step*(ss1-ss2^2));
            w = (-ss3+step*ss2)/((2*r+A2)*(ss1-ss2^2));
        elseif ss1>0
            alpha = 1;
            w = ((2*r+A2)*step*ss2-resi'*v)/((2*r+A2)*ss1);
        else
            alpha = 1/(2*r+A2);
            w = 0;
        end

        y_new = y+w*v;
        y_new(row_index) = y_new(row_index)-alpha*step;
        y_old = y;
        y = y_new;
        z = A'*y;
        x = S(z);

        storage_index = update+1;
        errors(storage_index) = Bregman_distance(z,xhat,lambda);
        v_next_norm = norm(y-y_old,2);
        S_value = -A2*w^2*ss1/2-w*(ss3-alpha*A2*step*ss2) ...
            +(alpha-A2*alpha^2/2)*step^2;
        if v_next_norm > 0
            criteria(storage_index) = S_value/(delta*v_next_norm);
        end
    end

    [~,storage_opt] = min(errors);
    k_opt(repeats) = storage_opt-1;
    if storage_opt < 3
        fprintf('  trial %3d: invalid ME interval (k_opt = %d)\n', ...
            repeats,k_opt(repeats));
        continue;
    end

    lower = criteria(storage_opt);
    upper = criteria(storage_opt-1);
    if ~isfinite(lower) || ~isfinite(upper) || lower < 0 || lower >= upper
        fprintf('  trial %3d: invalid ME interval [%.16g, %.16g)\n', ...
            repeats,lower,upper);
        continue;
    end
    tau_bar(repeats) = (lower+upper)/2;

    fprintf('  trial %3d: k_opt = %6d, tau_ME = %.16g\n', ...
        repeats,k_opt(repeats),tau_bar(repeats));
end

valid = isfinite(tau_bar);
if ~any(valid)
    error('No training trial produced a valid ME acceptance interval.');
end
tau_average = mean(tau_bar(valid));
fprintf('Average tau_ME over %d valid trials (%d failed) = %.16g\n', ...
    nnz(valid),num_repeats-nnz(valid),tau_average);
end
