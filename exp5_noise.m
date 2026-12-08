function data = exp5_noise(m,n,sp,gamma_values,noiselev,lambda, ...
    maxiter,num_repeats,target_error,make_plots)
%EXP5_NOISE Compare RaSK, ERaSK, and RaSK-MM on noisy Gaussian systems.
%   For noisy systems, Quantile-RaSK-MM uses q=1 and beta=0 and therefore
%   reduces to RaSK-MM. Each trial uses the same normalized Gaussian matrix,
%   sparse truth, noisy right-hand side, and sampled row sequence for every
%   method. IT and CPU are the trialwise first-hit iteration and the
%   cumulative CPU time at that same iteration.
%   All inputs are required and are set in driver_exp5_noise.m.

narginchk(10,10);

validateattributes(m,{'numeric'},{'scalar','integer','positive'});
validateattributes(n,{'numeric'},{'scalar','integer','positive'});
validateattributes(sp,{'numeric'},{'scalar','integer','positive','<=',n});
validateattributes(gamma_values,{'numeric'}, ...
    {'vector','nonempty','real','finite','positive'});
validateattributes(noiselev,{'numeric'}, ...
    {'scalar','real','finite','nonnegative'});
validateattributes(lambda,{'numeric'}, ...
    {'scalar','real','finite','nonnegative'});
validateattributes(maxiter,{'numeric'},{'scalar','integer','>=',2});
validateattributes(num_repeats,{'numeric'}, ...
    {'scalar','integer','positive'});
validateattributes(target_error,{'numeric'}, ...
    {'scalar','real','finite','positive'});
validateattributes(make_plots,{'numeric','logical'},{'scalar'});

gamma_values = gamma_values(:)';
num_gamma = numel(gamma_values);
method_names = {'RaSK','ERaSK'};
for gamma_id = 1:num_gamma
    method_names{end+1} = sprintf('RaSK-MM, gamma=%g', ...
        gamma_values(gamma_id)); %#ok<AGROW>
end
num_methods = numel(method_names);

% Index 1 stores x_0; indices 2:maxiter+1 store iterations 1:maxiter.
err = zeros(maxiter+1,num_repeats,num_methods);
cpu = zeros(maxiter+1,num_repeats,num_methods);
err(1,:,:) = 1;

fprintf('experiment ')
seed = 69462991;
% One reset reproduces the complete set of independent trials on every run.
rng(seed,'twister')
for repeats = 1:num_repeats
    fprintf('# %d, ',repeats)

    % Generate one shared row-normalized noisy system for this trial.
    A = randn(m,n);
    row_norms = sqrt(sum(A.^2,2));
    A = A./row_norms;
    A2 = svds(A,1)^2;

    xhat = sparserandn(n,sp);
    xhat_norm = norm(xhat);
    b_exact = A*xhat;
    noise = relative_gaussian_noise(b_exact,noiselev);
    b_noisy = b_exact+noise;

    % Because every row has unit norm, q=1 gives uniform row sampling.
    sampled_rows = randi(m,maxiter,1);
    S = @(z) max(abs(z)-lambda,0).*sign(z);

    z_rask = zeros(n,1);
    x_rask = zeros(n,1);
    z_erask = zeros(n,1);
    x_erask = zeros(n,1);

    y_mm = zeros(m,num_gamma);
    y_mm_old = zeros(m,num_gamma);
    x_mm = zeros(n,num_gamma);

    for k = 1:maxiter
        storage_index = k+1;
        row_id = sampled_rows(k);

        timer = tic;
        step = A(row_id,:)*x_rask-b_noisy(row_id);
        z_rask = z_rask-step*A(row_id,:)';
        x_rask = S(z_rask);
        cpu(storage_index,repeats,1) = ...
            cpu(storage_index-1,repeats,1)+toc(timer);
        err(storage_index,repeats,1) = norm(x_rask-xhat)/xhat_norm;

        timer = tic;
        [x_erask,z_erask] = linesearch_shrinkage( ...
            x_erask,z_erask,A(row_id,:)',b_noisy(row_id),lambda);
        cpu(storage_index,repeats,2) = ...
            cpu(storage_index-1,repeats,2)+toc(timer);
        err(storage_index,repeats,2) = norm(x_erask-xhat)/xhat_norm;

        for gamma_id = 1:num_gamma
            method_id = gamma_id+2;
            gamma = gamma_values(gamma_id);
            L = A2+2*gamma;

            timer = tic;
            x_current = x_mm(:,gamma_id);
            y_current = y_mm(:,gamma_id);
            v_k_star = y_current-y_mm_old(:,gamma_id);
            residual = A*x_current-b_noisy;
            step = residual(row_id);

            v_norm_sq = norm(v_k_star)^2;
            row_component = v_k_star(row_id);
            residual_momentum = residual'*v_k_star;
            direction_gap = v_norm_sq-row_component^2;
            independence_measure = step^2*direction_gap;
            independence_tol = 100*eps(max(1,step^2*v_norm_sq));
            momentum_tol = 100*eps(max(1,v_norm_sq));

            if independence_measure > independence_tol
                alpha = (step*v_norm_sq- ...
                    row_component*residual_momentum)/( ...
                    L*step*direction_gap);
                w = (-residual_momentum+step*row_component)/( ...
                    L*direction_gap);
            elseif v_norm_sq > momentum_tol
                % Linearly dependent directions with nonzero momentum.
                alpha = 1;
                w = (L*step*row_component-residual_momentum)/( ...
                    L*v_norm_sq);
            else
                % v_k^*=0: minimize the quadratic model in the row direction.
                alpha = 1/L;
                w = 0;
            end

            y_mm_old(:,gamma_id) = y_current;
            y_mm(:,gamma_id) = y_current+w*v_k_star;
            y_mm(row_id,gamma_id) = y_mm(row_id,gamma_id)-alpha*step;
            x_mm(:,gamma_id) = S(A'*y_mm(:,gamma_id));

            cpu(storage_index,repeats,method_id) = ...
                cpu(storage_index-1,repeats,method_id)+toc(timer);
            err(storage_index,repeats,method_id) = ...
                norm(x_mm(:,gamma_id)-xhat)/xhat_norm;
        end
    end
end
fprintf('\n')

median_error = reshape(median(err,2),maxiter+1,num_methods);
median_cpu_curve = reshape(median(cpu,2),maxiter+1,num_methods);
[median_it,median_cpu,hit_count,first_hit_it,first_hit_cpu] = ...
    first_hit_statistics(err,cpu,target_error);
print_median_statistics(method_names,median_it,median_cpu,hit_count, ...
    num_repeats,target_error);

if make_plots
    plot_comparison(median_error,median_cpu_curve,method_names, ...
        gamma_values,m,n,sp);
end

data = struct( ...
    'section','5.3.1', ...
    'problem_type','noisy', ...
    'method_names',{method_names}, ...
    'err',err, ...
    'cpu',cpu, ...
    'median_error',median_error, ...
    'median_cpu_curve',median_cpu_curve, ...
    'first_hit_it',first_hit_it, ...
    'first_hit_cpu',first_hit_cpu, ...
    'median_it',median_it, ...
    'median_cpu',median_cpu, ...
    'hit_count',hit_count, ...
    'target_error',target_error, ...
    'gamma_values',gamma_values, ...
    'noiselev',noiselev, ...
    'lambda',lambda, ...
    'm',m,'n',n,'sp',sp, ...
    'maxiter',maxiter, ...
    'num_repeats',num_repeats);

% Compatibility fields used by the existing median scripts.
data.err_qrask = err(:,:,1);
data.err_qerask = err(:,:,2);
data.t_rask = cpu(:,:,1);
data.t_erask = cpu(:,:,2);
if num_gamma >= 1
    data.err_qraskb_re = err(:,:,3);
    data.t_raskb_re = cpu(:,:,3);
end
if num_gamma >= 2
    data.err_qraskb_re1 = err(:,:,4);
    data.t_raskb_re1 = cpu(:,:,4);
end
end

function [median_it,median_cpu,hit_count,first_hit_it,first_hit_cpu] = ...
    first_hit_statistics(err,cpu,target_error)
num_methods = size(err,3);
num_repeats = size(err,2);
first_hit_it = Inf(num_methods,num_repeats);
first_hit_cpu = Inf(num_methods,num_repeats);

for method_id = 1:num_methods
    for repeats = 1:num_repeats
        errors = err(2:end,repeats,method_id);
        cpu_times = cpu(2:end,repeats,method_id);
        hit = find(errors < target_error & isfinite(errors) & ...
            cpu_times > 0 & isfinite(cpu_times),1,'first');
        if ~isempty(hit)
            first_hit_it(method_id,repeats) = hit;
            first_hit_cpu(method_id,repeats) = cpu_times(hit);
        end
    end
end

hit_count = sum(isfinite(first_hit_it),2);
median_it = median(first_hit_it,2);
median_cpu = median(first_hit_cpu,2);
end

function print_median_statistics(method_names,median_it,median_cpu, ...
    hit_count,num_repeats,target_error)
fprintf('Median first-hit IT and CPU (target relative error %.1e)\n', ...
    target_error);
fprintf('%-28s %12s %12s %12s\n','Method','Median IT', ...
    'Median CPU','Successful');
for method_id = 1:numel(method_names)
    it_text = '--';
    cpu_text = '--';
    if isfinite(median_it(method_id))
        it_text = sprintf('%.4f',median_it(method_id));
    end
    if isfinite(median_cpu(method_id))
        cpu_text = sprintf('%.4f',median_cpu(method_id));
    end
    fprintf('%-28s %12s %12s %6d/%-5d\n',method_names{method_id}, ...
        it_text,cpu_text,hit_count(method_id),num_repeats);
end
end

function plot_comparison(median_error,median_cpu_curve,method_names, ...
    gamma_values,m,n,sp)
legacy_colors = [ ...
    0.8500 0.3250 0.0980; ...
    0.6350 0.0780 0.1840; ...
    0.4660 0.6740 0.1880; ...
    0      0.4470 0.7410];
num_methods = numel(method_names);
if num_methods <= size(legacy_colors,1)
    colors = legacy_colors(1:num_methods,:);
else
    colors = [legacy_colors;lines(num_methods-size(legacy_colors,1))];
end

legend_names = {'RaSK','ERaSK'};
for gamma_id = 1:numel(gamma_values)
    legend_names{end+1} = sprintf('RaSK-MM,\gamma=%g', ...
        gamma_values(gamma_id)); %#ok<AGROW>
end
positive_error = median_error(isfinite(median_error) & median_error > 0);
if isempty(positive_error)
    error_floor = realmin;
else
    error_floor = max(realmin,min(positive_error)*0.1);
end
log_error = log10(max(median_error,error_floor));
iteration_axis = (0:size(median_error,1)-1)';

figure('Visible','on','Color','w','Position',[80 80 1600 650]);
subplot(1,2,1)
hold on
for method_id = 1:num_methods
    plot(iteration_axis,log_error(:,method_id), ...
        'Color',colors(method_id,:),'LineWidth',3)
end
hold off
paper_plot_style(gca)
format_log10_error_axis(gca,log_error)
xlabel('iteration')
ylabel('Error')
title(sprintf('m = %d, n = %d, s = %d',m,n,sp),'FontSize',30)
legend(legend_names,'Location','NorthEast','Interpreter','tex', ...
    'FontSize',18,'FontName','Times')

subplot(1,2,2)
hold on
for method_id = 1:num_methods
    plot(median_cpu_curve(:,method_id),log_error(:,method_id), ...
        'Color',colors(method_id,:),'LineWidth',3)
end
hold off
paper_plot_style(gca)
format_log10_error_axis(gca,log_error)
xlabel('time(s)')
ylabel('Error')
title(sprintf('m = %d, n = %d, s = %d',m,n,sp),'FontSize',30)
legend(legend_names,'Location','NorthEast','Interpreter','tex', ...
    'FontSize',18,'FontName','Times')
set_time_axis_ticks(gca,max(median_cpu_curve(:)))
drawnow
end
