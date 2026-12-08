clear;clc;
%ash219, Trefethen_300
data1 = load('flower_5_1.mat');
A = data1.Problem.A;
sp = 20;
lambda = 1;
maxiter = 30000;
num_repeats = 50;

data = exp4_suite_uncorrupt(A,sp,lambda, ...
    maxiter,num_repeats);
