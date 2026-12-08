clear;clc;

%% Section 5.3.1: noisy Gaussian linear systems
% Modify all experiment parameters here.
m = 500;
n = 200;
sp = 10;
gamma_values = [0.01,0.1];
noiselev = 0.05;
lambda = 1;
maxiter = 20000;
num_repeats = 50;
target_error = 1e-1;
make_plots = true;

% Paper noise settings:
%   noiselev = 0.001 or 0.01: target_error = 1e-2
%   noiselev = 0.05:           target_error = 1e-1
data = exp5_noise(m,n,sp,gamma_values,noiselev,lambda,...
    maxiter,num_repeats,target_error,make_plots);
