function D = Bregman_distance(z,xhat,lambda)
    Sxhat = max(abs(z)-lambda,0).*sign(z);
    fz = 0.5*norm(Sxhat,2)^2;
    fxhat = lambda*norm(xhat,1) + 0.5*norm(xhat,2)^2;
    D = fz + fxhat - z'*xhat;
end