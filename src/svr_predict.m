function yhat = svr_predict(m, Z)
%SVR_PREDICT  f(x) = sum_i coef_i * K(x_i, x) - rho
d2 = sum(Z .^ 2, 2) + sum(m.Z .^ 2, 2)' - 2 * (Z * m.Z');
yhat = exp(-m.gamma * max(d2, 0)) * m.coef - m.rho;
end
