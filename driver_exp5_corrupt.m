clear;clc;

%% Section 5.3.2: corrupted Gaussian linear systems
% Modify all experiment parameters here.
m = 500;
n = 3000;
sp = 10;
gamma_values = [0.01,0.1];
beta = 0.2;
lambda = 1;
maxiter = 20000;
num_repeats = 50;
target_error = 1e-6;
q_baseline = 0.7;
q_mm = 0.8;
make_plots = true;

% The paper uses target_error = 1e-6 for underdetermined systems and
% target_error = 1e-4 for overdetermined systems.
data = exp5_corrupt(m,n,sp,gamma_values,beta,lambda,...
    maxiter,num_repeats,target_error,q_baseline,q_mm,make_plots);
