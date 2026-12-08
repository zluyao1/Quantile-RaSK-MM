%CT_RECONSTRUCTION_EXPERIMENT Run the complete multitrial CT experiment.
%   RESULTS = CT_RECONSTRUCTION_EXPERIMENT() runs the Section 5.5 setup
%   with N=30, 5000 updates, and 50 independent trials. This file contains
%   both the former driver and all experiment routines; no separate driver
%   script is needed.
%
%   Corrupted data (beta=0.2, U(-100,100) nonzero corruptions):
%     Quantile-RaSK and Quantile-ERaSK use q=0.799. Quantile-RaSK-MM
%     uses q=0.8 and gamma in {0.01,0.1}.
%
%   Noisy data (5 percent relative noise):
%     RaSK, ERaSK, and RaSK-MM with gamma=0.01.
%
%   The reported PSNR and CPU values are medians over trials. Each plotted
%   reconstruction is an actual trial whose PSNR is closest to the method's
%   median PSNR; this avoids displaying an artificial pixelwise average.
%
%   Optional inputs:
%     N             phantom width (default 30)
%     MAXITER       updates per method (default 5000)
%     NUM_TRIALS    number of independent trials (default 50)
%     DO_PLOT       create the two reconstruction figures (default true)

N = 30;
maxiter = 10000;
num_trials = 50;
do_plot = true;

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end
validateattributes(N,{'numeric'},{'scalar','integer','positive'},mfilename,'N',1);
validateattributes(maxiter,{'numeric'},...
    {'scalar','integer','positive'},mfilename,'maxiter',2);
validateattributes(num_trials,{'numeric'},...
    {'scalar','integer','positive'},mfilename,'num_trials',3);
validateattributes(do_plot,{'numeric','logical'},{'scalar'}, ...
    mfilename,'do_plot',4);

% AIRTools geometry requested in Reviewer 1, Comment 6.
theta = 0:5:179;
p = 150;
d = 1.4*N;
rng(8219,'twister');
[A,b_exact,xhat] = paralleltomo(N,theta,p,d);

row_norms = sqrt(sum(A.^2,2));
active_rows = row_norms > 0;
A = A(active_rows,:);
b_exact = b_exact(active_rows);
row_norms = row_norms(active_rows);
A = spdiags(1./row_norms,0,numel(row_norms),numel(row_norms))*A;
b_exact = b_exact./row_norms;
[m,n] = size(A);

lambda = 1;
gamma_values = [0.01,0.1];
beta = 0.2;
q_baseline = 0.799;
q_mm = 0.8;
noiselev = 0.05;
corruption_bound = 100;
A2 = svds(A,1)^2;
base_seed = 69462991;

corrupted_method_names = {'Quantile-RaSK';'Quantile-ERaSK';...
    'Quantile-RaSK-MM (gamma=0.01)';...
    'Quantile-RaSK-MM (gamma=0.1)'};
noisy_method_names = {'RaSK';'ERaSK';...
    'RaSK-MM (gamma=0.01)';...
    'RaSK-MM (gamma=0.1)'};
num_methods = numel(corrupted_method_names);

corrupted_solutions = zeros(n,num_methods,num_trials);
noisy_solutions = zeros(n,num_methods,num_trials);
corrupted_psnr = zeros(num_methods,num_trials);
noisy_psnr = zeros(num_methods,num_trials);
corrupted_cpu = zeros(num_methods,num_trials);
noisy_cpu = zeros(num_methods,num_trials);

fprintf(['CT experiment: A is %d-by-%d, N=%d, maxiter=%d, ',...
    'independent trials=%d.\n'],m,n,N,maxiter,num_trials);
experiment_timer = tic;
for trial = 1:num_trials
    % Independent data perturbations and independent sampling streams.
    rng(base_seed+10000*trial,'twister');
    b_corrupted = b_exact+construct_b(m,beta,0,corruption_bound);
    rng(base_seed+20000*trial,'twister');
    b_noisy = b_exact+relative_uniform_noise(b_exact,noiselev);
    rng(base_seed+30000*trial,'twister');
    quantile_random_numbers = rand(maxiter,1);
    rng(base_seed+40000*trial,'twister');
    uniform_rows = randi(m,maxiter,1);

    [corrupted_solutions(:,1,trial),corrupted_cpu(1,trial)] = ...
        run_rask(A,b_corrupted,lambda,maxiter,true,q_baseline,...
        quantile_random_numbers,[]);
    [corrupted_solutions(:,2,trial),corrupted_cpu(2,trial)] = ...
        run_erask(A,b_corrupted,lambda,maxiter,true,q_baseline,...
        quantile_random_numbers,[]);
    for gamma_index = 1:numel(gamma_values)
        method_index = gamma_index+2;
        [corrupted_solutions(:,method_index,trial),...
            corrupted_cpu(method_index,trial)] = run_raskmm(...
            A,A2,b_corrupted,lambda,gamma_values(gamma_index),...
            maxiter,true,q_mm,quantile_random_numbers,[]);
    end

    [noisy_solutions(:,1,trial),noisy_cpu(1,trial)] = ...
        run_rask(A,b_noisy,lambda,maxiter,false,1,[],uniform_rows);
    [noisy_solutions(:,2,trial),noisy_cpu(2,trial)] = ...
        run_erask(A,b_noisy,lambda,maxiter,false,1,[],uniform_rows);
    for gamma_index = 1:numel(gamma_values)
        method_index = gamma_index+2;
        [noisy_solutions(:,method_index,trial),...
            noisy_cpu(method_index,trial)] = run_raskmm(...
            A,A2,b_noisy,lambda,gamma_values(gamma_index),...
            maxiter,false,1,[],uniform_rows);
    end

    corrupted_psnr(:,trial) = column_psnr(...
        corrupted_solutions(:,:,trial),xhat);
    noisy_psnr(:,trial) = column_psnr(noisy_solutions(:,:,trial),xhat);

    elapsed = toc(experiment_timer);
    remaining = elapsed/trial*(num_trials-trial);
    fprintf('  trial %d/%d complete (elapsed %.1f min, estimated %.1f min remaining).\n',...
        trial,num_trials,elapsed/60,remaining/60);
end

corrupted_median_psnr = median(corrupted_psnr,2);
noisy_median_psnr = median(noisy_psnr,2);
corrupted_median_cpu = median(corrupted_cpu,2);
noisy_median_cpu = median(noisy_cpu,2);

[corrupted_images,corrupted_image_psnr,corrupted_trial] = ...
    median_representatives(corrupted_solutions,corrupted_psnr);
[noisy_images,noisy_image_psnr,noisy_trial] = ...
    median_representatives(noisy_solutions,noisy_psnr);

data_type = [repmat({'Corrupted'},num_methods,1);...
    repmat({'Noisy'},num_methods,1)];
method = [corrupted_method_names;noisy_method_names];
gamma = [NaN;NaN;gamma_values(:);NaN;NaN;gamma_values(:)];
median_psnr_db = [corrupted_median_psnr;noisy_median_psnr];
median_cpu_s = [corrupted_median_cpu;noisy_median_cpu];
iterations = repmat(maxiter,2*num_methods,1);
trials = repmat(num_trials,2*num_methods,1);
summary = table(data_type,method,gamma,median_psnr_db,median_cpu_s,...
    iterations,trials,'VariableNames',{'Data','Method','Gamma',...
    'Median_PSNR_dB','Median_CPU_s','Iterations','Trials'});

corrupted_png = fullfile(script_dir,...
    sprintf('ct_corrupted_N%d_median_%d_trials.png',N,num_trials));
noisy_png = fullfile(script_dir,...
    sprintf('ct_noisy_N%d_median_%d_trials.png',N,num_trials));
results_file = fullfile(script_dir,...
    sprintf('data_ct_N%d_median_%d_trials.mat',N,num_trials));

results = struct('N',N,'m',m,'n',n,'theta',theta,'p',p,'d',d,...
    'lambda',lambda,'gamma_values',gamma_values,'beta',beta,...
    'q_baseline',q_baseline,'q_mm',q_mm,...
    'noiselev',noiselev,'corruption_bound',corruption_bound,...
    'maxiter',maxiter,'num_trials',num_trials,'base_seed',base_seed,...
    'xhat',xhat,'b_exact',b_exact,'corrupted_solutions',...
    corrupted_solutions,'noisy_solutions',noisy_solutions,...
    'corrupted_psnr_trials',corrupted_psnr,...
    'noisy_psnr_trials',noisy_psnr,...
    'corrupted_cpu_trials',corrupted_cpu,'noisy_cpu_trials',noisy_cpu,...
    'corrupted_representative_images',corrupted_images,...
    'noisy_representative_images',noisy_images,...
    'corrupted_representative_psnr',corrupted_image_psnr,...
    'noisy_representative_psnr',noisy_image_psnr,...
    'corrupted_representative_trial',corrupted_trial,...
    'noisy_representative_trial',noisy_trial,'summary',summary,...
    'corrupted_figure',corrupted_png,'noisy_figure',noisy_png,...
    'results_file',results_file);

if do_plot
    make_reconstruction_figure(N,xhat,corrupted_images,...
        corrupted_image_psnr,corrupted_method_names,...
        sprintf('Corrupted data: representative median reconstructions (%d trials)',...
        num_trials),corrupted_png);
    make_reconstruction_figure(N,xhat,noisy_images,noisy_image_psnr,...
        noisy_method_names,...
        sprintf('Noisy data: representative median reconstructions (%d trials)',...
        num_trials),noisy_png);
end

save(results_file,'results','-v7');

fprintf('\nMedian CT results across %d independent trials:\n',num_trials);
fprintf('%-10s %-38s %9s %16s %16s %14s\n',...
    'Data','Method','Gamma','Median PSNR','Median IT','Median CPU (s)');
for row = 1:height(summary)
    if isnan(summary.Gamma(row))
        gamma_text = '-';
    else
        gamma_text = sprintf('%.2f',summary.Gamma(row));
    end
    fprintf('%-10s %-38s %9s %16.2f %16.4f %14.4f\n',...
        summary.Data{row},summary.Method{row},gamma_text,...
        summary.Median_PSNR_dB(row),double(summary.Iterations(row)),...
        summary.Median_CPU_s(row));
end
fprintf('Saved results: %s\n',results_file);
if do_plot
    fprintf('Saved corrupted-data figure: %s\n',corrupted_png);
    fprintf('Saved noisy-data figure: %s\n',noisy_png);
end


function [x,cpu] = run_rask(A,b,lambda,maxiter,use_quantile,q,u,rows)
[~,n] = size(A);
z = zeros(n,1);
x = zeros(n,1);
shrink = @(value) max(abs(value)-lambda,0).*sign(value);
timer = tic;
for update = 1:maxiter
    if use_quantile
        residual = A*x-b;
        accepted = find(abs(residual) <= quantile(abs(residual),q));
        row_index = choose_accepted(accepted,u(update));
        step = residual(row_index);
    else
        row_index = rows(update);
        step = A(row_index,:)*x-b(row_index);
    end
    z = z-step*A(row_index,:)';
    x = shrink(z);
end
cpu = toc(timer);
end

function [x,cpu] = run_erask(A,b,lambda,maxiter,use_quantile,q,u,rows)
[~,n] = size(A);
z = zeros(n,1);
x = zeros(n,1);
timer = tic;
for update = 1:maxiter
    if use_quantile
        residual = A*x-b;
        accepted = find(abs(residual) <= quantile(abs(residual),q));
        row_index = choose_accepted(accepted,u(update));
    else
        row_index = rows(update);
    end
    [x,z] = linesearch_shrinkage(...
        x,z,A(row_index,:)',b(row_index),lambda);
end
cpu = toc(timer);
end

function [x,cpu] = run_raskmm(A,A2,b,lambda,gamma_value,maxiter,...
    use_quantile,q,u,rows)
[m,n] = size(A);
y = zeros(m,1);
y_old = zeros(m,1);
x = zeros(n,1);
shrink = @(value) max(abs(value)-lambda,0).*sign(value);
L = 2*gamma_value+A2;
timer = tic;
for update = 1:maxiter
    residual = A*x-b;
    if use_quantile
        accepted = find(abs(residual) <= quantile(abs(residual),q));
        row_index = choose_accepted(accepted,u(update));
    else
        row_index = rows(update);
    end
    step = residual(row_index);
    v = y-y_old;
    v_norm_squared = norm(v,2)^2;
    v_row = v(row_index);
    residual_v = residual'*v;
    gram = v_norm_squared-v_row^2;
    if step^2*gram > 0
        alpha = (step*v_norm_squared-v_row*residual_v)/...
            (L*step*gram);
        w = (-residual_v+step*v_row)/(L*gram);
    elseif v_norm_squared > 0
        alpha = 1;
        w = (L*step*v_row-residual_v)/(L*v_norm_squared);
    else
        alpha = 1/L;
        w = 0;
    end
    y_new = y+w*v;
    y_new(row_index) = y_new(row_index)-alpha*step;
    y_old = y;
    y = y_new;
    x = shrink(A'*y);
end
cpu = toc(timer);
end

function row_index = choose_accepted(accepted,random_number)
position = min(floor(random_number*numel(accepted))+1,numel(accepted));
row_index = accepted(position);
end

function values = column_psnr(images,xhat)
peak_value = max(xhat)-min(xhat);
if peak_value == 0
    peak_value = 1;
end
values = zeros(size(images,2),1);
for column = 1:size(images,2)
    mse = mean((images(:,column)-xhat).^2);
    if mse == 0
        values(column) = Inf;
    else
        values(column) = 10*log10(peak_value^2/mse);
    end
end
end

function [images,image_psnr,trial_indices] = ...
    median_representatives(all_solutions,all_psnr)
num_methods = size(all_solutions,2);
images = zeros(size(all_solutions,1),num_methods);
image_psnr = zeros(num_methods,1);
trial_indices = zeros(num_methods,1);
target_psnr = median(all_psnr,2);
for method_index = 1:num_methods
    [~,trial_index] = min(abs(all_psnr(method_index,:)-...
        target_psnr(method_index)));
    images(:,method_index) = all_solutions(:,method_index,trial_index);
    image_psnr(method_index) = all_psnr(method_index,trial_index);
    trial_indices(method_index) = trial_index;
end
end

function make_reconstruction_figure(N,xhat,images,psnr_values,...
    method_names,figure_heading,png_file)
num_panels = numel(method_names)+1;
fig = figure('Color','w','Units','pixels','Position',[50,100,2600,620],...
    'Renderer','painters','Name',figure_heading,'NumberTitle','off');
layout = tiledlayout(fig,1,num_panels,'TileSpacing','compact', ...
    'Padding','compact');
display_limits = [min(xhat),max(xhat)];
panel_images = [xhat,images];
panel_names = [{'Ground truth'};method_names(:)];
panel_psnr = [Inf;psnr_values(:)];
for panel = 1:num_panels
    ax = nexttile(layout,panel);
    imagesc(ax,reshape(panel_images(:,panel),N,N),display_limits);
    axis(ax,'image');
    axis(ax,'off');
    if isinf(panel_psnr(panel))
        psnr_text = '';
    else
        psnr_text = sprintf('PSNR = %.2f dB',panel_psnr(panel));
    end
    display_name = panel_names{panel};
    method_interpreter = 'none';
    if contains(display_name,'gamma')
        display_name = strrep(display_name,'gamma','\gamma');
        method_interpreter = 'tex';
    end
    text(ax,0.5,1.04,psnr_text,'Units','normalized',...
        'HorizontalAlignment','center','VerticalAlignment','bottom',...
        'FontName','Times New Roman','FontSize',30,'FontWeight','normal',...
        'Interpreter','none','Clipping','off');
    text(ax,0.5,-0.09,display_name,'Units','normalized',...
        'HorizontalAlignment','center','VerticalAlignment','top',...
        'FontName','Times New Roman','FontSize',30,'FontWeight','normal',...
        'Interpreter',method_interpreter,'Clipping','off');
end
colormap(fig,gray(256));
print(fig,png_file,'-dpng','-r300');
end
