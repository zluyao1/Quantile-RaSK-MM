clear;clc;

data1 = load('ash219.mat');
A = data1.Problem.A;
sp = 20;
beta = 0.2;
lambda = 1;
maxiter = 20000;
num_repeats = 5;
noiselev = 0;

data = exp4_suite_corrupt(A,sp,beta,lambda,maxiter, ...
    num_repeats,noiselev);
