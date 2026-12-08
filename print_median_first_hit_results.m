function print_median_first_hit_results(method_names,median_it, ...
    median_cpu,hit_count,target_error)
%PRINT_MEDIAN_FIRST_HIT_RESULTS Print IT and CPU medians to four decimals.

fprintf('\nMedian first-hit results at relative error %.0e:\n',target_error)
fprintf('%-36s %12s %12s %18s\n','Method','MedianIT', ...
    'MedianCPU','SuccessfulTrials')
for method_id = 1:numel(method_names)
    it_text = '--';
    cpu_text = '--';
    if isfinite(median_it(method_id))
        it_text = sprintf('%.4f',median_it(method_id));
    end
    if isfinite(median_cpu(method_id))
        cpu_text = sprintf('%.4f',median_cpu(method_id));
    end
    fprintf('%-36s %12s %12s %18d\n',method_names{method_id}, ...
        it_text,cpu_text,hit_count(method_id))
end
end
