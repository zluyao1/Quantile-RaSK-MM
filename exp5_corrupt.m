function data = exp5_corrupt(m,n,sp,gamma_values,beta,lambda, ...
    maxiter,num_repeats,target_error,q_baseline,q_mm,make_plots)
%EXP5_CORRUPT Compare quantile sparse Kaczmarz methods with outliers.
%   This is the Section 5.3.2 simulated experiment. In every trial, all
%   methods use the same normalized Gaussian matrix, sparse truth, corrupted
%   right-hand side, and uniform random numbers for accepted-row selection.
%   The corruption has beta*m nonzeros sampled from U(-100,100).
%   All inputs are required and are set in driver_exp5_corrupt.m.

narginchk(12,12);

validateattributes(m,{'numeric'},{'scalar','integer','positive'});
validateattributes(n,{'numeric'},{'scalar','integer','positive'});
validateattributes(sp,{'numeric'},{'scalar','integer','positive','<=',n});
validateattributes(gamma_values,{'numeric'}, ...
    {'vector','nonempty','real','finite','positive'});
validateattributes(beta,{'numeric'}, ...
    {'scalar','real','finite','>',0,'<',0.5});
validateattributes(lambda,{'numeric'}, ...
    {'scalar','real','finite','nonnegative'});
validateattributes(maxiter,{'numeric'},{'scalar','integer','positive'});
validateattributes(num_repeats,{'numeric'}, ...
    {'scalar','integer','positive'});
validateattributes(target_error,{'numeric'}, ...
    {'scalar','real','finite','positive'});
validateattributes(q_baseline,{'numeric'}, ...
    {'scalar','real','finite','>',beta,'<',1-beta});
validateattributes(q_mm,{'numeric'}, ...
    {'scalar','real','finite','>',beta,'<=',1-beta});
validateattributes(make_plots,{'numeric','logical'},{'scalar'});

corrupt_count = round(beta*m);
baseline_accept_count = round(q_baseline*m);
mm_accept_count = round(q_mm*m);
integer_tolerance = 100*eps(max(1,m));
if abs(beta*m-corrupt_count) > integer_tolerance || ...
        abs(q_baseline*m-baseline_accept_count) > integer_tolerance || ...
        abs(q_mm*m-mm_accept_count) > integer_tolerance
    error('exp5_corrupt:NonintegerCardinality', ...
        'beta*m, q_baseline*m, and q_mm*m must be integers.');
end

gamma_values = gamma_values(:)';
num_gamma = numel(gamma_values);
method_names = {'Quantile-RaSK','Quantile-ERaSK'};
for gamma_id = 1:num_gamma
    method_names{end+1} = sprintf('Quantile-RaSK-MM, gamma=%g', ...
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

    % Generate one shared row-normalized corrupted system for this trial.
    A = randn(m,n);
    row_norms = sqrt(sum(A.^2,2));
    A = A./row_norms;
    A2 = svds(A,1)^2;

    xhat = sparserandn(n,sp);
    xhat_norm = norm(xhat);
    b_exact = A*xhat;
    corruption = zeros(m,1);
    corrupt_rows = randperm(m,corrupt_count);
    corruption(corrupt_rows) = -100+200*rand(corrupt_count,1);
    b_corrupt = b_exact+corruption;

    % The same uniform number is mapped into each method's accepted set.
    selection_uniforms = rand(maxiter,1);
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
        u = selection_uniforms(k);

        timer = tic;
        residual = A*x_rask-b_corrupt;
        Q = quantile(abs(residual),q_baseline);
        accept = find(abs(residual) <= Q);
        row_id = uniform_accepted_row(accept,u);
        step = residual(row_id);
        z_rask = z_rask-step*A(row_id,:)';
        x_rask = S(z_rask);
        cpu(storage_index,repeats,1) = ...
            cpu(storage_index-1,repeats,1)+toc(timer);
        err(storage_index,repeats,1) = norm(x_rask-xhat)/xhat_norm;

        timer = tic;
        residual = A*x_erask-b_corrupt;
        Q = quantile(abs(residual),q_baseline);
        accept = find(abs(residual) <= Q);
        row_id = uniform_accepted_row(accept,u);
        [x_erask,z_erask] = linesearch_shrinkage( ...
            x_erask,z_erask,A(row_id,:)',b_corrupt(row_id),lambda);
        cpu(storage_index,repeats,2) = ...
            cpu(storage_index-1,repeats,2)+toc(timer);
        err(storage_index,repeats,2) = norm(x_erask-xhat)/xhat_norm;

        for gamma_id = 1:num_gamma
            method_id = gamma_id+2;
            timer = tic;

            x_current = x_mm(:,gamma_id);
            y_current = y_mm(:,gamma_id);
            residual = A*x_current-b_corrupt;
            Q = quantile(abs(residual),q_mm);
            accept = find(abs(residual) <= Q);
            row_id = uniform_accepted_row(accept,u);
            step = residual(row_id);
            v_k_star = y_current-y_mm_old(:,gamma_id);

            s2 = v_k_star'*v_k_star;
            s3 = v_k_star(row_id);
            s4 = residual'*v_k_star;
            gram = s2-s3^2;
            curvature = A2+2*gamma_values(gamma_id);

            if step^2*gram > 100*eps(max(1,step^2*s2))
                alpha = (step*s2-s3*s4)/(curvature*step*gram);
                w = (-s4+step*s3)/(curvature*gram);
            elseif s2 > 100*eps(max(1,s2))
                alpha = 1;
                w = (curvature*step*s3-s4)/(curvature*s2);
            else
                alpha = 1/curvature;
                w = 0;
            end
            if ~isfinite(alpha) || ~isfinite(w)
                error('Quantile-RaSK-MM produced a nonfinite alpha or w.');
            end

            y_mm_old(:,gamma_id) = y_current;
            y_mm(:,gamma_id) = y_current+w*v_k_star;
            y_mm(row_id,gamma_id) = ...
                y_mm(row_id,gamma_id)-alpha*step;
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
    'section','5.3.2', ...
    'problem_type','corrupted', ...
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
    'beta',beta, ...
    'q_baseline',q_baseline, ...
    'q_mm',q_mm, ...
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

function row_id = uniform_accepted_row(accept,u)
position = min(floor(u*numel(accept))+1,numel(accept));
row_id = accept(position);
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
fprintf('%-36s %12s %12s %12s\n','Method','Median IT', ...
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
    fprintf('%-36s %12s %12s %6d/%-5d\n',method_names{method_id}, ...
        it_text,cpu_text,hit_count(method_id),num_repeats);
end
end

function plot_comparison(median_error,median_cpu_curve,method_names, ...
    gamma_values,m,n,sp)
legacy_colors = [ ...
    0.6    0.6    0.6; ...
    0.2    0.2    0.2; ...
    0.4660 0.6740 0.1880; ...
    0      0.4470 0.7410];
num_methods = numel(method_names);
if num_methods <= size(legacy_colors,1)
    colors = legacy_colors(1:num_methods,:);
else
    colors = [legacy_colors;lines(num_methods-size(legacy_colors,1))];
end

legend_names = {'Quantile-RaSK','Quantile-ERaSK'};
for gamma_id = 1:numel(gamma_values)
    legend_names{end+1} = sprintf('Quantile-RaSK-MM,\gamma=%g', ...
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
