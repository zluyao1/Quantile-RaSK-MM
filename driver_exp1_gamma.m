clear;clc;
%% Section 5.2.2: parameter tuning for gamma in Quantile-RaSK-MM

m = 500;
n = 2000;
s = 10;
lambda = 1;
maxiter = 5000;
num_repeats = 50;
beta = 0.2;
q = 0.8;
noiselev = 0;
outlier_bound = 100;

gamma_values = [0.00001,0.0001,0.001,0.01,0.05,0.1,0.5,1,10];
results = zeros(maxiter,length(gamma_values));
err_all = cell(length(gamma_values),1);

for i = 1:length(gamma_values)
    gamma = gamma_values(i);
    [results(:,i),err_all{i}] = exp1_gamma(gamma,m,n,s,lambda,maxiter, ...
        num_repeats,beta,q,noiselev,outlier_bound);
end

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end
figures_dir = fullfile(script_dir,'figures');
if ~exist(figures_dir,'dir')
    mkdir(figures_dir);
end

file_tag = sprintf('%d%d_%d',m,n,maxiter);
data_file = fullfile(script_dir,['data_gamma_',file_tag,'.mat']);
save(data_file,'results','err_all','gamma_values','m','n','s','lambda', ...
    'maxiter','num_repeats','beta','q','noiselev','outlier_bound');

fig = figure('Color','w','Position',[100 100 1000 700]);
mediumblack = [0.2 0.2 0.2];
mediumblue = [0 0.4470 0.7410];
mediumred = [0.6350 0.0780 0.1840];
mediumgreen = [0.4660 0.6740 0.1880];
mediumyellow = [0.8500 0.3250 0.0980];
mediumpurple = [0.4940 0.1840 0.5560];
mediumcyan = [0.3010 0.7450 0.9330];
colors = [mediumblack; mediumblue; mediumred; mediumgreen; ...
    mediumyellow; mediumpurple; mediumcyan];

plot_results = results;
positive_results = plot_results(isfinite(plot_results) & plot_results > 0);
if isempty(positive_results)
    positive_floor = realmin;
else
    positive_floor = min(positive_results);
end
plot_results(~isfinite(plot_results) | plot_results <= 0) = positive_floor;
log_results = log10(plot_results);

hold on
for i = 1:length(gamma_values)
    plot(1:maxiter,log_results(:,i),'Color',colors(i,:), ...
        'LineStyle','-','LineWidth',3)
end
hold off

legend_entries = cell(length(gamma_values),1);
for i = 1:length(gamma_values)
    legend_entries{i} = sprintf('\\gamma = %g',gamma_values(i));
end

paper_plot_style(gca)
format_log10_error_axis(gca,log_results)
legend(legend_entries,'Location','NorthEast','Interpreter','tex', ...
    'FontSize',18,'FontName','Times');
xlabel('iteration','Fontsize',30);
ylabel('Error','Fontsize',30);
title(sprintf('m = %d, n = %d, s = %d',m,n,s), ...
    'Fontsize',30);

figure_name = sprintf('figure_exp1_gamma_%dx%d',m,n);
savefig(fig,fullfile(figures_dir,[figure_name,'.fig']));
print(fig,fullfile(figures_dir,[figure_name,'.png']),'-dpng','-r300');
