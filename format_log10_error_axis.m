function format_log10_error_axis(ax,log_error)
%FORMAT_LOG10_ERROR_AXIS Show log10(error) values with 10^p tick labels.

finite_values = log_error(isfinite(log_error));
if isempty(finite_values)
    return
end
lower_exponent = floor(min(finite_values));
upper_exponent = ceil(max(finite_values));
if lower_exponent == upper_exponent
    lower_exponent = lower_exponent-1;
end
tick_step = max(1,ceil((upper_exponent-lower_exponent)/8));
tick_exponents = lower_exponent:tick_step:upper_exponent;
if tick_exponents(end) ~= upper_exponent
    tick_exponents(end+1) = upper_exponent;
end
tick_labels = arrayfun(@(p) sprintf('10^{%d}',p),tick_exponents, ...
    'UniformOutput',false);
set(ax,'YLim',[lower_exponent,upper_exponent], ...
    'YTick',tick_exponents,'YTickLabel',tick_labels, ...
    'TickLabelInterpreter','tex');
end
