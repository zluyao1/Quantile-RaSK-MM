function results = driver_exp1_betaq(n,maxiter,num_repeats)
%DRIVER_EXP1_BETAQ Run and display one beta-q matrix dimension at a time.
%   driver_exp1_betaq(2000) runs the original 500-by-2000 experiment.
%   driver_exp1_betaq(200)  runs the original 500-by-200 experiment.

if nargin < 1 || isempty(n), n = 2000; end
if nargin < 2 || isempty(maxiter), maxiter = 2000; end
if nargin < 3 || isempty(num_repeats), num_repeats = 10; end

validateattributes(n,{'numeric'},{'scalar','integer','positive'},mfilename,'n',1);
validateattributes(maxiter,{'numeric'},{'scalar','integer','positive'}, ...
    mfilename,'maxiter',2);
validateattributes(num_repeats,{'numeric'},{'scalar','integer','positive'}, ...
    mfilename,'num_repeats',3);

m = 500;
results = zeros(5,10);
for i = 1:10
    q = 0.1*i;
    for j = 1:5
        beta = 0.1*j;
        results(j,i) = exp1_betaq(q,beta,n,maxiter,num_repeats);
    end
end

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir), script_dir = pwd; end
data_file = fullfile(script_dir, ...
    sprintf('data_betaq_%d%d_%d.mat',m,n,maxiter));
save(data_file,'results');

% Display and save only the dimension computed by this call.
plot_exp1_betaq(n,maxiter);
end
