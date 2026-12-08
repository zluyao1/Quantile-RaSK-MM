function [median_it,median_cpu,hit_count] = ...
    median_first_hit(error_history,time_history,target_error)
% For each trial, record the first iteration reaching target_error and the
% cumulative CPU time at that same iteration, then take trialwise medians.

num_repeats = size(error_history,2);
first_it = inf(num_repeats,1);
first_cpu = inf(num_repeats,1);

for trial = 1:num_repeats
    update = find(error_history(2:end,trial) < target_error,1,'first');
    if ~isempty(update)
        first_it(trial) = update;
        first_cpu(trial) = time_history(update+1,trial);
    end
end

hit_count = nnz(isfinite(first_it));
median_it = median(first_it);
median_cpu = median(first_cpu);

% If no more than half of the trials succeed, the censored median is "--".
if ~isfinite(median_it)
    median_it = NaN;
    median_cpu = NaN;
end
end
