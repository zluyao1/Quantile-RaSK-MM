function set_time_axis_ticks(ax,max_time)
%SET_TIME_AXIS_TICKS Use 0.5-second major ticks on a CPU-time axis.

if nargin < 1 || isempty(ax)
    ax = gca;
end
if nargin < 2 || isempty(max_time) || ~isfinite(max_time) || max_time <= 0
    max_time = 0.5;
end

upper_limit = max(0.5,0.5*ceil(max_time/0.5));
xlim(ax,[0,upper_limit]);
xticks(ax,0:0.5:upper_limit);
end
