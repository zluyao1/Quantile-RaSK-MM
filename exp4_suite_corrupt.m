function data = exp4_suite_corrupt(A,sp,beta,lambda,maxiter,num_repeats,noiselev)
% function data = exp3_suite_corrupt(m,n,sp,q,beta,lambda,maxiter,num_repeats,noiselev)
% q: Quantile, acceptable rows
% beta: corrupted rows
% kk: Uniform(-kk,kk)
% erro: torelence
% Initialize storage for results
err_qerask = zeros(maxiter,num_repeats);
err_qrask = zeros(maxiter,num_repeats);
err_qraskb_re = zeros(maxiter,num_repeats);
err_qraskb_re1 = zeros(maxiter,num_repeats);

t_erask = zeros(maxiter,num_repeats);
t_rask = zeros(maxiter,num_repeats);
t_raskb_re = zeros(maxiter,num_repeats);
t_raskb_re1 = zeros(maxiter,num_repeats);

fprintf('experiment ')
% Loop over number of repeats
seed = 69462991;
% Reset once before the loop: repeated calls reproduce the same trial set,
% while successive trials still use different random numbers.
rng(seed,'twister')
for repeats = 1:num_repeats
    fprintf('# %d, ',repeats)
    % Set up instance          % Operator
    % A = randn(m,n); 
    [m,n] = size(A);

    for i = 1:m
        A(i,:) = A(i,:)/norm(A(i,:));
    end

    A2 = svds(A,1)^2;

    % sp = floor(0.1 * n);

    xhat = sparserandn(n,sp);  % true solution    
    b = A*xhat;               % exact data

    S = @(z) max(abs(z)-lambda,0).*sign(z); % Soft thresholding
    
    b = b + construct_b(m,beta,noiselev,100);

    % Initialize methods
    zeqrask = zeros(n,1); 
    xeqrask = zeros(n,1);
    zqrask = zeros(n,1); 
    xqrask = zeros(n,1);

    yqraskb_re = zeros(m,1);
    yqraskb_re_old = zeros(m,1);
    xqraskb_re = zeros(n,1);

    yqraskb_re1 = zeros(m,1);
    yqraskb_re_old1 = zeros(m,1);
    xqraskb_re1 = zeros(n,1);

    % Row 1 represents the initial iterate x_0 = 0, whose relative error
    % is ||x_0-xhat||/||xhat|| = 1.  Leaving this row at its preallocated
    % zero value creates a false vertical line after taking log10.
    err_qerask(1,repeats) = 1;
    err_qrask(1,repeats) = 1;
    err_qraskb_re(1,repeats) = 1;
    err_qraskb_re1(1,repeats) = 1;

    q = 0.799;

    for iter = 2:maxiter
       
        % Q-ERaSK
        tic
        residual = abs(A*xeqrask-b);
        Q = quantile(residual,q);
        %接受的序列号
        accept = find(residual <= Q);
        accept_size = size(accept);
        nita = accept_size(1);
        iteraion = randi(nita);
        iteraion = accept(iteraion);

        [~,~,step] = linesearch_shrinkage(xeqrask,zeqrask,A(iteraion,:)',b(iteraion),lambda);
        % step = A(iteraion,:)*xeqrask-b(iteraion);
        zeqrask = zeqrask - step*A(iteraion,:)';
        xeqrask = S(zeqrask);
        t_erask(iter,repeats)=t_erask(iter-1,repeats)+toc;

        err_qerask(iter,repeats) = norm(xeqrask-xhat)/norm(xhat);
    end

    for iter = 2:maxiter

        % Q-RaSK
        tic
        residual = abs(A*xqrask-b);
        Q = quantile(residual,q);
        %接受的序列号
        accept = find(residual <= Q);
        accept_size = size(accept);
        nita = accept_size(1);
        iteraion = randi(nita);
        iteraion = accept(iteraion);

        %step = linesearch_shrinkage(xqrask,zqrask,A(iteraion,:)',b(iteraion),lambda);
        step = A(iteraion,:)*xqrask-b(iteraion);
        zqrask = zqrask - step*A(iteraion,:)';
        xqrask = S(zqrask);
        t_rask(iter,repeats) = t_rask(iter-1,repeats)+toc;

        err_qrask(iter,repeats) = norm(xqrask-xhat)/norm(xhat);

    end

    r = 0.01;
    q = 0.8;

    for iter = 2:maxiter

        % Q-RaSK_heavy ball_relax
        tic
        residual = abs(A*xqraskb_re-b);
        if norm(residual) == 0
            break;
        end
        Q = quantile(residual,q);
        %接受的序列号
        accept = find(residual <= Q);
        accept_size = size(accept);
        nita = accept_size(1);

        %iteraion = randi([1,nita]);
        iteraion = randi(nita);
        iteraion = accept(iteraion);

        %step = linesearch_shrinkage(xqrask,zqrask,A(iteraion,:)',b(iteraion),lambda);
        step = A(iteraion,:)*xqraskb_re-b(iteraion);
        U = zeros(m,1);
        U(iteraion) = 1;

        v_k_star = yqraskb_re-yqraskb_re_old;

        ss1 = norm(v_k_star,2)^2;
        ss2 = U'*v_k_star;
        ss3 = (A*xqraskb_re-b)'*v_k_star;
        judge = step^2*(ss1-ss2^2);
        if judge > 0
            alpha = (step*ss1-ss2*ss3)/((2*r+A2)*step*(ss1-ss2^2));
            w = (-ss3+step*ss2)/((2*r+A2)*(ss1-ss2^2));
        elseif ss1 > 0
            alpha = 1;
            w = ((2*r+A2)*step*ss2-ss3)/((2*r+A2)*ss1);
        else
            alpha = 1/(2*r+A2);
            w = 0;
        end

        yqraskb_re_old = yqraskb_re;
        yqraskb_re = yqraskb_re - alpha*U*step + w*v_k_star;
        xqraskb_re = S(A'*yqraskb_re);
        t_raskb_re(iter,repeats) = t_raskb_re(iter-1,repeats)+toc;

        err_qraskb_re(iter,repeats) = norm(xqraskb_re-xhat)/norm(xhat);
    end

    r = 0.1;
    for iter = 2:maxiter

        % Q-RaSK_heavy ball_relax
        tic
        residual = abs(A*xqraskb_re1-b);
        if norm(residual) == 0
            break;
        end
        Q = quantile(residual,q);
        %接受的序列号
        accept = find(residual <= Q);
        accept_size = size(accept);
        nita = accept_size(1);

        %iteraion = randi([1,nita]);
        iteraion = randi(nita);
        iteraion = accept(iteraion);

        %step = linesearch_shrinkage(xqrask,zqrask,A(iteraion,:)',b(iteraion),lambda);
        step = A(iteraion,:)*xqraskb_re1-b(iteraion);
        U = zeros(m,1);
        U(iteraion) = 1;

        v_k_star = yqraskb_re1-yqraskb_re_old1;
        
        ss1 = norm(v_k_star,2)^2;
        ss2 = U'*v_k_star;
        ss3 = (A*xqraskb_re1-b)'*v_k_star;
        judge = step^2*(ss1-ss2^2);
        if judge > 0
            alpha = (step*ss1-ss2*ss3)/((2*r+A2)*step*(ss1-ss2^2));
            w = (-ss3+step*ss2)/((2*r+A2)*(ss1-ss2^2));
        elseif ss1 > 0
            alpha = 1;
            w = ((2*r+A2)*step*ss2-ss3)/((2*r+A2)*ss1);
        else
            alpha = 1/(2*r+A2);
            w = 0;
        end

        yqraskb_re_old1 = yqraskb_re1;
        yqraskb_re1 = yqraskb_re1 - alpha*U*step + w*v_k_star;
        xqraskb_re1 = S(A'*yqraskb_re1);
        t_raskb_re1(iter,repeats) = t_raskb_re1(iter-1,repeats)+toc;

        err_qraskb_re1(iter,repeats) = norm(xqraskb_re1-xhat)/norm(xhat);       
    end
    

end  % end for loop over repeats

%% Median first-hit IT and CPU at relative error 10^-6
target_error = 1e-6;
method_names = {'Quantile-RaSK';'Quantile-ERaSK'; ...
    'Quantile-RaSK-MM gamma=0.01';'Quantile-RaSK-MM gamma=0.1'};
median_it = nan(4,1);
median_cpu = nan(4,1);
hit_count = zeros(4,1);

[median_it(1),median_cpu(1),hit_count(1)] = ...
    median_first_hit(err_qrask,t_rask,target_error);
[median_it(2),median_cpu(2),hit_count(2)] = ...
    median_first_hit(err_qerask,t_erask,target_error);
[median_it(3),median_cpu(3),hit_count(3)] = ...
    median_first_hit(err_qraskb_re,t_raskb_re,target_error);
[median_it(4),median_cpu(4),hit_count(4)] = ...
    median_first_hit(err_qraskb_re1,t_raskb_re1,target_error);

results = table(method_names,median_it,median_cpu,hit_count, ...
    'VariableNames',{'Method','MedianIT','MedianCPU','SuccessfulTrials'});
print_median_first_hit_results(method_names,median_it,median_cpu, ...
    hit_count,target_error)
            
    
%% Plot results and export data for residuals

close all%关闭所有窗口

mediumgray = [0.6 0.6 0.6];
mediumgreen = [0.4660 0.6740 0.1880];
mediumblue = [0 0.4470 0.7410];
mediumblack = [0.2 0.2 0.2];

%% Plot results for errors
meanerr_qerask = median(err_qerask,2);
meanerr_qrask = median(err_qrask,2);
meanerr_qraskb_re = median(err_qraskb_re,2);
meanerr_qraskb_re1 = median(err_qraskb_re1,2);

mean_t_erask = median(t_erask,2);
mean_t_rask = median(t_rask,2);
mean_t_raskb_re = median(t_raskb_re,2);
mean_t_raskb_re1 = median(t_raskb_re1,2);

median_error = [meanerr_qrask,meanerr_qerask, ...
    meanerr_qraskb_re,meanerr_qraskb_re1];
positive_error = median_error(isfinite(median_error) & median_error > 0);
if isempty(positive_error)
    error_floor = realmin;
else
    error_floor = max(realmin,min(positive_error)*0.1);
end
log_error = log10(max(median_error,error_floor));
plot_time = [mean_t_rask,mean_t_erask,mean_t_raskb_re,mean_t_raskb_re1];
plot_colors = [mediumgray;mediumblack;mediumgreen;mediumblue];
legend_names = {'Quantile-RaSK','Quantile-ERaSK', ...
    'Quantile-RaSK-MM,\gamma=0.01','Quantile-RaSK-MM,\gamma=0.1'};

figure('Color','w','Position',[80 80 1600 650]);
subplot(1,2,1)
hold on
iteration_axis = 0:maxiter-1;
for method_id = 1:4
    plot(iteration_axis,log_error(:,method_id), ...
        'Color',plot_colors(method_id,:),'LineWidth',3);
end
hold off
paper_plot_style(gca)
format_log10_error_axis(gca,log_error)
xlabel('iteration');
ylabel('Error');
title(sprintf('m = %d, n = %d, s = %d',m,n,sp),'FontSize',30);
legend(legend_names,'Location','NorthEast','Interpreter','tex', ...
    'FontSize',18,'FontName','Times');

subplot(1,2,2)
hold on
for method_id = 1:4
    plot(plot_time(:,method_id),log_error(:,method_id), ...
        'Color',plot_colors(method_id,:),'LineWidth',3);
end
hold off
paper_plot_style(gca)
format_log10_error_axis(gca,log_error)
xlabel('time(s)');
ylabel('Error');
title(sprintf('m = %d, n = %d, s = %d',m,n,sp),'FontSize',30);
legend(legend_names,'Location','NorthEast','Interpreter','tex', ...
    'FontSize',18,'FontName','Times');
set_time_axis_ticks(gca,max(plot_time(:)));

data = struct('err_qrask',err_qrask,'err_qerask',err_qerask,'err_qraskb_re',err_qraskb_re,'err_qraskb_re1',err_qraskb_re1,...
    't_rask',t_rask,'t_erask',t_erask,'t_raskb_re',t_raskb_re,'t_raskb_re1',t_raskb_re1);
data.results = results;
data.target_error = target_error;


end
