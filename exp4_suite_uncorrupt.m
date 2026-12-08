function data = exp4_suite_uncorrupt(A,sp,lambda,maxiter,num_repeats)
% q: Quantile, acceptable rows
% beta: corrupted rows
% kk: Uniform(-kk,kk)
% erro: torelence
% Initialize storage for results
tol_lorenz = 1e-6; 

err_em = zeros(maxiter,num_repeats);
err_rem = zeros(maxiter,num_repeats);
err_qerask = zeros(maxiter,num_repeats);
err_qrask = zeros(maxiter,num_repeats);
err_qraskb_re = zeros(maxiter,num_repeats);

% Index 1 represents the initial iterate x_0 = 0. Its relative error is
% norm(x_0-xhat)/norm(xhat) = 1. Leaving this row at zero creates a false
% vertical line after the logarithmic plotting transformation.
err_em(1,:) = 1;
err_rem(1,:) = 1;
err_qerask(1,:) = 1;
err_qrask(1,:) = 1;
err_qraskb_re(1,:) = 1;

t_em = zeros(maxiter,num_repeats);
t_rem = zeros(maxiter,num_repeats);
t_erask = zeros(maxiter,num_repeats);
t_rask = zeros(maxiter,num_repeats);
t_raskb_re = zeros(maxiter,num_repeats);

fprintf('experiment ')
% Loop over number of repeats
seed = 69462991;
% Reset once before the loop: repeated calls reproduce the same trial set,
% while successive trials still use different random numbers.
rng(seed,'twister')
for repeats = 1:num_repeats
    fprintf('# %d, ',repeats)
    % Set up instance          % Operator
    [m,n] = size(A);
    for i = 1:m
        A(i,:) = A(i,:)/norm(A(i,:));
    end

    A2 = svds(A,1)^2;

    rowsamp = 'rownorms_squared';
    normA_sqr = vecnorm(A,2,2).^2; % precompute squared norms of A

    switch lower(rowsamp)
        case {'rownorms_squared'}
            p = normA_sqr./sum(normA_sqr);
            P = cumsum(p);
            sampling = @(k) nnz(rand>P)+1;
        case {'uniform'}
            sampling = @(k) randi(m,1);
        case {'random_probabilies'}
            p = rand(m,1); p=p/sum(p);
            P = cumsum(p);
            sampling = @(k) nnz(rand>P)+1;
    end 

    %sp = floor(0.1*n);
    xhat = sparserandn(n,sp);  % true solution
    %xhat = randn(n,1);
    b = A*xhat;               % exact data

%     noise = randn(size(b));
%     noise = noise/norm(noise);
%     b = b + noise*noiselev*norm(b);

    S = @(z) max(abs(z)-lambda,0).*sign(z); % Soft thresholding

    % Initialize methods
    y_em = zeros(n,1);
    y_em_old = zeros(n,1);
    x_em = zeros(n,1);
    s_em = 0;

    y_rem = zeros(n,1);
    y_rem_old = zeros(n,1);
    x_rem = zeros(n,1);
    s_rem = 0; 

    zeqrask = zeros(n,1); 
    xeqrask = zeros(n,1);
    zqrask = zeros(n,1); 
    xqrask = zeros(n,1);

    yqraskb_re = zeros(m,1);
    yqraskb_re_old = zeros(m,1);
    xqraskb_re = zeros(n,1);

    for iter = 2:maxiter   
        iteraion = sampling(iter);
        % BK-EM in Lorenz
        tic

        step = A(iteraion,:)*x_em-b(iteraion);
        y_k_star = y_em - step*A(iteraion,:)';
        y = S(y_k_star);

        v_k_star = y_em - y_em_old;
        
        if norm(v_k_star) > tol_lorenz
            [~,~,w] = linesearch_shrinkage(y,y_k_star,-v_k_star,-s_em,lambda);
        else
            w = 0;
        end
        y_em_old = y_em;
        y_em = y_k_star + w*v_k_star;
        x_em = S(y_em);
        s_em = -step*b(iteraion) + w*s_em;

        t_em(iter,repeats) = t_em(iter-1,repeats)+toc;

        err_em(iter,repeats) = norm(x_em-xhat)/norm(xhat);
    end
       
        % BK-REM in Lorenz
    for iter = 2:maxiter   
        iteraion = sampling(iter);
        tic

        v_k_star = y_rem-y_rem_old;
        step = A(iteraion,:)*x_rem-b(iteraion);
        s_1 = norm(v_k_star,2)^2;
        s_2 = A(iteraion,:)*v_k_star;
        s_3 = x_rem'*v_k_star;

        judge = step^2*(s_1-s_2^2);
        
        if judge > tol_lorenz^2
            alpha = (step*s_1+s_2*(s_rem-s_3))/(step*s_1-step*s_2^2);
            w = (step*s_2+s_rem-s_3)/(s_1-s_2^2);
        else
            alpha = 1;
            w = 0;
        end
        y_rem_old = y_rem;
        y_rem = y_rem - alpha*step*A(iteraion,:)' + w*v_k_star;
        x_rem = S(y_rem);
        s_rem = -alpha*step*b(iteraion) + w*s_rem;

        t_rem(iter,repeats) = t_rem(iter-1,repeats)+toc;

        err_rem(iter,repeats) = norm(x_rem-xhat)/norm(xhat);
    end

        % ERaSK
    for iter = 2:maxiter   
        iteraion = sampling(iter);
        tic

        [~,~,w] = linesearch_shrinkage(xeqrask,zeqrask,A(iteraion,:)',b(iteraion),lambda);
        zeqrask = zeqrask - w*A(iteraion,:)';
        xeqrask = S(zeqrask);

        t_erask(iter,repeats) = t_erask(iter-1,repeats)+toc;
        err_qerask(iter,repeats) = norm(xeqrask-xhat)/norm(xhat);    
    end

        % RaSK
    for iter = 2:maxiter   
        iteraion = sampling(iter);
        tic
     
        step = A(iteraion,:)*xqrask-b(iteraion);
        zqrask = zqrask - step*A(iteraion,:)';
        xqrask = S(zqrask);
        t_rask(iter,repeats) = t_rask(iter-1,repeats)+toc;

        err_qrask(iter,repeats) = norm(xqrask-xhat)/norm(xhat);
    end

    % RaSK_heavy ball momentum    
    for iter = 2:maxiter   
        iteraion = sampling(iter);
        % Q-RaSK_heavy ball_relax
        tic

        %step = linesearch_shrinkage(xqrask,zqrask,A(iteraion,:)',b(iteraion),lambda);
        step = A(iteraion,:)*xqraskb_re-b(iteraion);
        U = zeros(m,1);
        U(iteraion) = 1;

        v_k_star = yqraskb_re - yqraskb_re_old;
        
        ss1 = norm(v_k_star,2)^2;
        ss2 = U'*v_k_star;
        ss3 = (A*xqraskb_re-b)'*v_k_star;
        judge = step^2*(ss1-ss2^2);
        if judge > 0
            alpha = (step*ss1-ss2*ss3)/(A2*step*(ss1-ss2^2));
            w = (-ss3+step*ss2)/(A2*(ss1-ss2^2));
        elseif ss1 > 0
            alpha = 1;
            w = (A2*step*ss2-ss3)/(A2*ss1);
        else
            alpha = 1/A2;
            w = 0;
        end
        yqraskb_re_old = yqraskb_re;
        yqraskb_re = yqraskb_re-alpha*U*step+w*v_k_star;
        xqraskb_re = S(A'*yqraskb_re);
        t_raskb_re(iter,repeats) = t_raskb_re(iter-1,repeats)+toc;

        err_qraskb_re(iter,repeats) = norm(xqraskb_re-xhat)/norm(xhat);        
    end

end  % end for loop over repeats

%% Median first-hit IT and CPU at relative error 10^-6
target_error = 1e-6;
method_names = {'BK-EM';'BK-REM';'RaSK';'ERaSK';'RaSK-MM'};
median_it = nan(5,1);
median_cpu = nan(5,1);
hit_count = zeros(5,1);

[median_it(1),median_cpu(1),hit_count(1)] = ...
    median_first_hit(err_em,t_em,target_error);
[median_it(2),median_cpu(2),hit_count(2)] = ...
    median_first_hit(err_rem,t_rem,target_error);
[median_it(3),median_cpu(3),hit_count(3)] = ...
    median_first_hit(err_qrask,t_rask,target_error);
[median_it(4),median_cpu(4),hit_count(4)] = ...
    median_first_hit(err_qerask,t_erask,target_error);
[median_it(5),median_cpu(5),hit_count(5)] = ...
    median_first_hit(err_qraskb_re,t_raskb_re,target_error);

results = table(method_names,median_it,median_cpu,hit_count, ...
    'VariableNames',{'Method','MedianIT','MedianCPU','SuccessfulTrials'});
print_median_first_hit_results(method_names,median_it,median_cpu, ...
    hit_count,target_error)
            
    
%% Plot results and export data for residuals

close all%关闭所有窗口

mediumgray = [0.6 0.6 0.6];
mediumred = [0.6350 0.0780 0.1840];
mediumblue = [0 0.4470 0.7410];
mediumblack = [0.2 0.2 0.2];
mediumyellow = [0.8500 0.3250 0.0980];

%% Plot results for errors
meanerr_em = median(err_em,2);
meanerr_rem = median(err_rem,2);
meanerr_qerask = median(err_qerask,2);
meanerr_qrask = median(err_qrask,2);
meanerr_qraskb_re = median(err_qraskb_re,2);

mean_t_em = median(t_em,2);
mean_t_rem = median(t_rem,2);
mean_t_erask = median(t_erask,2);
mean_t_rask = median(t_rask,2);
mean_t_raskb_re = median(t_raskb_re,2);

median_error = [meanerr_em,meanerr_rem,meanerr_qrask, ...
    meanerr_qerask,meanerr_qraskb_re];
positive_error = median_error(isfinite(median_error) & median_error > 0);
if isempty(positive_error)
    error_floor = realmin;
else
    error_floor = max(realmin,min(positive_error)*0.1);
end
log_error = log10(max(median_error,error_floor));
plot_time = [mean_t_em,mean_t_rem,mean_t_rask,mean_t_erask,mean_t_raskb_re];
plot_colors = [mediumgray;mediumblack;mediumyellow;mediumred;mediumblue];
legend_names = {'BK-EM','BK-REM','RaSK','ERaSK','RaSK-MM'};
iteration_axis = 0:maxiter-1;

figure('Color','w','Position',[80 80 1600 650]);
subplot(1,2,1)
hold on
for method_id = 1:5
    plot(iteration_axis,log_error(:,method_id), ...
        'Color',plot_colors(method_id,:),'LineWidth',3);
end
hold off
paper_plot_style(gca)
format_log10_error_axis(gca,log_error)
xlabel('iteration');
ylabel('Error');
title(sprintf('m = %d, n = %d, s = %d',m,n,sp),'FontSize',30);
legend(legend_names,'Location','NorthEast','Interpreter','none', ...
    'FontSize',18,'FontName','Times');

subplot(1,2,2)
hold on
for method_id = 1:5
    plot(plot_time(:,method_id),log_error(:,method_id), ...
        'Color',plot_colors(method_id,:),'LineWidth',3);
end
hold off
paper_plot_style(gca)
format_log10_error_axis(gca,log_error)
xlabel('time(s)');
ylabel('Error');
title(sprintf('m = %d, n = %d, s = %d',m,n,sp),'FontSize',30);
legend(legend_names,'Location','NorthEast','Interpreter','none', ...
    'FontSize',18,'FontName','Times');
set_time_axis_ticks(gca,max(plot_time(:)));

data = struct('err_em',err_em,'err_rem',err_rem,'err_qrask',err_qrask,'err_qerask',err_qerask,'err_qraskb_re',err_qraskb_re,...
    't_em',t_em,'t_rem',t_rem,'t_rask',t_rask,'t_erask',t_erask,'t_raskb_re',t_raskb_re);
data.results = results;
data.target_error = target_error;


end
