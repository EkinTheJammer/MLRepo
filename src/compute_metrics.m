function m = compute_metrics(y, yhat)
%COMPUTE_METRICS  MAE, RMSE and R^2 (errors in SOH percentage points).
e = y(:) - yhat(:);
m.MAE = mean(abs(e));
m.RMSE = sqrt(mean(e .^ 2));
m.R2 = 1 - sum(e .^ 2) / sum((y(:) - mean(y(:))) .^ 2);
end
