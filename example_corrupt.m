clear;clc;
tol = 0;
tol2 = 0;
% 400,1000,3000; 400,2000,5000
m = 400; 
n = 2000;
sp = 10;
q = 0.8;
beta = 0.2;
lambda = 1;
maxiter = 5000;
num_repeats = 50;
M = 1000;
Ntr = 10;
noiselev = 0;

[tau,tau_bar] = exp3_corrupt_ME_train_tau(m,n,sp,q,beta,lambda,maxiter,Ntr,noiselev);
[tau2,tau_bar2] = exp3_corrupt_DP_train_tau(m,n,sp,q,beta,lambda,maxiter,Ntr,noiselev);

err_qraskb_re = zeros(maxiter+1,num_repeats);
t_raskb_re = zeros(maxiter+1,num_repeats);
k_iter =  zeros(num_repeats,1);
k_iter2 =  zeros(num_repeats,1);

fprintf('experiment ')
% Loop over number of repeats
test_seed = 79462991;
rng(test_seed,'twister') % independent of the training samples

for repeats = 1:num_repeats

    fprintf('# %d, ',repeats)
    % Set up instance          % Operator
    A = randn(m,n); 
    % [m,n] = size(A);

    for i = 1:m
        A(i,:) = A(i,:)/norm(A(i,:));
    end

    A2 = svds(A,1)^2;

    % sp = floor(0.1 * n);

    xhat = sparserandn(n,sp);  % true solution    
    b_real = A*xhat;               % exact data

    S = @(z) max(abs(z)-lambda,0).*sign(z); % Soft thresholding

    b = b_real + construct_b(b_real,beta,noiselev,100);

    yqraskb_re = zeros(m,1);
    %yqraskb_re_old = zeros(m,1);
    xqraskb_re = zeros(n,1);

    r = 0.01;
    v_k_star = zeros(m,1);
    v_k_star_norm = 0;

    delta = norm(b-b_real,2);
    
    initial_distance = Bregman_distance(zeros(n,1),xhat,lambda);
    err_qraskb_re(1,repeats) = initial_distance;

    flag_ME = false;
    flag_DP = false;
    for iter = 2:maxiter+1

        % Q-RaSK_heavy ball_relax
        tic
        resi = A*xqraskb_re-b;
        
        residual = abs(resi);
        if norm(residual) == 0
            break;
        end
        Q = quantile(residual,q);
        accept = find(residual <= Q);
        nita = numel(accept);

        %iteraion = randi([1,nita]);
        iteraion = randi(nita);
        iteraion = accept(iteraion);
        %step = linesearch_shrinkage(xqrask,zqrask,A(iteraion,:)',b(iteraion),lambda);
        step = resi(iteraion);
        U = zeros(m,1);
        U(iteraion) = 1;

        ss1 = v_k_star_norm^2;
        ss2 = U'*v_k_star;
        ss3 = resi'*v_k_star;

        if step^2*(ss1-ss2^2)>0
            alpha = (step*ss1-ss2*ss3)/((2*r+A2)*step*(ss1-ss2^2));
            w = (-ss3+step*ss2)/((2*r+A2)*(ss1-ss2^2));
        elseif ss1>0
            alpha = 1;
            w = ((2*r+A2)*step*ss2-resi'*v_k_star)/((2*r+A2)*ss1);
        else
            alpha = 1/(2*r+A2);
            w = 0;
        end

        yqraskb_re_old = yqraskb_re;
        yqraskb_re = yqraskb_re - alpha*U*step + w*v_k_star;
        zqraskb_re = A'*yqraskb_re;
        xqraskb_re = S(zqraskb_re);

        v_k_star = yqraskb_re - yqraskb_re_old;
        v_k_star_norm = norm(v_k_star,2);

        t_raskb_re(iter,repeats) = t_raskb_re(iter-1,repeats)+toc;

        err_qraskb_re(iter,repeats) = Bregman_distance(zqraskb_re,xhat,lambda);

        righthand = - A2*w^2*ss1/2 - w*(ss3 - alpha*A2*step*ss2) + (alpha-A2*alpha^2/2)*step^2;

        % The completed update is k=iter-1, so iter>M is equivalent to k>=M.
        if ~flag_ME && tau*delta*v_k_star_norm >= righthand && iter>M 
            fprintf('第 %d 次迭代时满足 ME 准则\n', iter-1);
            k_iter(repeats) = iter-1;
            flag_ME = true;
        end
        residual_after_update = A*xqraskb_re-b;
        if ~flag_DP && norm(residual_after_update,2) <= tau2*delta 
            fprintf('第 %d 次迭代时满足 DP 准则\n', iter-1);
            k_iter2(repeats) = iter-1;
            flag_DP = true;
        end
    end
    

end  % end for loop over repeats
k_iter(k_iter == 0) = maxiter;
N1 = round(mean(k_iter));
k_iter2(k_iter2 == 0) = maxiter;
N2 = round(mean(k_iter2));
    
%% Plot results and export data for residuals

figure('Color','w','Position',[100 100 1000 700], ...
    'Name',sprintf('Corrupted stopping rules: m=%d, n=%d',m,n));

lightgray = [0.8 0.8 0.8];
mediumgray = [0.6 0.6 0.6];
lightred = [1 0.9 0.9];
mediumred = [0.6350 0.0780 0.1840];
lightgreen = [0.6 1 0.6];
mediumgreen = [0.4660 0.6740 0.1880];
lightblue = [0.6 0.6 1];
mediumblue = [0 0.4470 0.7410];
lightblack = [0, 0, 0];
mediumblack = [0.2 0.2 0.2];
lightyellow = [1 1 0];
mediumyellow = [0.8500 0.3250 0.0980];

%% Plot results for errors



% Median Bregman-distance curve over the 50 independent experiments.
median_error = median(err_qraskb_re,2);
error_floor = 1e-15;
log_error = log10(max(median_error,error_floor));

plot(0:maxiter,log_error,'k','LineWidth',3);
hold on

% Put both stopping markers on the same median-error curve.
h_ME = plot(N1,log_error(N1+1),'go','MarkerSize',10, ...
    'MarkerFaceColor',mediumgreen,'LineWidth',3);
h_DP = plot(N2,log_error(N2+1),'bs','MarkerSize',10, ...
    'MarkerFaceColor',mediumblue,'LineWidth',3);

paper_plot_style(gca)
format_log10_error_axis(gca,log_error)
legend([h_ME,h_DP],{'ME','DP'},'Location','NorthEast', ...
    'Interpreter','none','FontSize',18,'FontName','Times');
xlabel('iteration');
ylabel('$D_f^{x_k^*}(x_k,\hat{x})$','Interpreter','latex');
title(sprintf('m = %d, n = %d, s = %d',m,n,sp), ...
    'FontSize',30,'FontName','Times');

xlim([0,maxiter]);
xticks([0,round(maxiter/2),maxiter]);
hold off
