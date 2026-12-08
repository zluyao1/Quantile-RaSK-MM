function fig = plot_exp1_betaq(n,maxiter)
%PLOT_EXP1_BETAQ Plot the Section 5.2.1 beta-q experiment.

if nargin < 1 || isempty(n), n = 2000; end
if nargin < 2 || isempty(maxiter), maxiter = 2000; end

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir), script_dir = pwd; end
m = 500;
s = 10;
loaded = load(fullfile(script_dir, ...
    sprintf('data_betaq_%d%d_%d.mat',m,n,maxiter)),'results');
results = loaded.results;

colors = [0.2 0.2 0.2;0 0.4470 0.7410; ...
    0.6350 0.0780 0.1840;0.4660 0.6740 0.1880; ...
    0.8500 0.3250 0.0980];
beta_values = 0.1:0.1:0.5;
q_values = 0.1:0.1:1;
positive_results = results(isfinite(results) & results > 0);
if isempty(positive_results)
    error_floor = realmin;
else
    error_floor = max(realmin,min(positive_results)*0.1);
end
log_results = log10(max(results,error_floor));

fig = figure('Visible','on','Color','w','Position',[100 100 1000 700]);
hold on
for beta_id = 1:numel(beta_values)
    plot(q_values,log_results(beta_id,:), ...
        'Color',colors(beta_id,:),'LineStyle','-','LineWidth',3);
end
hold off
paper_plot_style(gca)
format_log10_error_axis(gca,log_results)
xlabel('Quantile');
ylabel(sprintf('Error at %d iterations',maxiter));
title(sprintf('m = %d, n = %d, s = %d',m,n,s),'FontSize',30);
legend_entries = arrayfun(@(value) sprintf('beta = %.1f',value), ...
    beta_values,'UniformOutput',false);
legend(legend_entries,'Location','NorthEast','Interpreter','none', ...
    'FontSize',18,'FontName','Times');
end
