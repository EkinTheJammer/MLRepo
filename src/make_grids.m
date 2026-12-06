function grids = make_grids()
%MAKE_GRIDS  Hyper-parameter candidates, tuned on the validation cell.
%   grids{k} is a struct array of settings for model k (baseline, linear, svr, rf).
none = struct('C', NaN, 'gamma', NaN, 'epsilon', NaN, 'nTrees', NaN, ...
              'maxDepth', NaN, 'minLeaf', NaN, 'maxFeatures', NaN);
grids = cell(1, 4);
grids{1} = none;
grids{2} = none;

svr = none([]);
for C = [1 10 100 1000]
    for epsilon = [0.1 0.5 1.0]
        for gamma = [0.01 0.03 0.1 0.3 1.0]
            p = none; p.C = C; p.epsilon = epsilon; p.gamma = gamma;
            svr(end + 1) = p; %#ok<AGROW>
        end
    end
end
grids{3} = svr;                                  % 60 settings

rf = none([]);
for maxDepth = [0 4 8]                           % 0 = unlimited
    for maxFeatures = [1.0 0.6 -1]               % -1 = sqrt(number of features)
        for minLeaf = [1 3 5 10]
            p = none; p.nTrees = 300; p.maxDepth = maxDepth;
            p.maxFeatures = maxFeatures; p.minLeaf = minLeaf;
            rf(end + 1) = p; %#ok<AGROW>
        end
    end
end
grids{4} = rf;                                   % 36 settings
end
