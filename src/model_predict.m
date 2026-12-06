function yhat = model_predict(mdl, X)
%MODEL_PREDICT  Predict SOH (%) for the rows of X.
switch mdl.kind
    case 'baseline'
        yhat = repmat(mdl.c, size(X, 1), 1);
    case 'linear'
        yhat = ((X - mdl.mu) ./ mdl.sd) * mdl.w + mdl.b;
    case 'svr'
        yhat = svr_predict(mdl.svr, (X - mdl.mu) ./ mdl.sd);
    case 'rf'
        yhat = rf_predict(mdl.rf, X);
end
end
