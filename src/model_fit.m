function mdl = model_fit(kind, p, X, y)
%MODEL_FIT  Train one model. kind: 'baseline' | 'linear' | 'svr' | 'rf'.
%   Scaling is fit here, on the training rows only.

mdl.kind = kind;
switch kind
    case 'baseline'                         % constant = mean training SOH
        mdl.c = mean(y);
    case {'linear', 'svr'}
        mdl.mu = mean(X, 1);
        mdl.sd = std(X, 1, 1);              % population std, like scikit-learn
        mdl.sd(mdl.sd == 0) = 1;
        Z = (X - mdl.mu) ./ mdl.sd;
        if strcmp(kind, 'linear')           % least squares on standardized inputs
            mdl.b = mean(y);
            mdl.w = (Z' * Z) \ (Z' * (y - mdl.b));
        else
            mdl.svr = svr_fit(Z, y, p.C, p.gamma, p.epsilon);
        end
    case 'rf'                               % trees need no scaling
        mdl.rf = rf_fit(X, y, p.nTrees, p.maxDepth, p.minLeaf, p.maxFeatures, 42);
    otherwise
        error('unknown model %s', kind);
end
end
