function F = rf_fit(X, y, nTrees, maxDepth, minLeaf, maxFeatures, seed)
%RF_FIT  Random Forest regressor (no toolbox needed).
%   Bootstrap samples + CART regression trees with squared-error splits,
%   a random subset of features at every node and midpoint thresholds.
%   maxDepth = 0 means unlimited; maxFeatures = fraction of features, or -1 for sqrt.
%   Random numbers come from the Park-Miller "minimal standard" generator, which
%   is exact in double precision, so MATLAB and Octave give identical forests.

[n, d] = size(X);
y = y(:);
if maxFeatures < 0
    mtry = floor(sqrt(d));
else
    mtry = floor(maxFeatures * d);
end
mtry = max(mtry, 1);

F.trees = cell(nTrees, 1);
for t = 1:nTrees
    state = mod(seed * 1000003 + t, 2147483647);
    boot = zeros(n, 1);
    for k = 1:n
        [state, r] = rng_int(state, n);
        boot(k) = r + 1;
    end
    [F.trees{t}, ~] = grow_tree(X, y, boot, maxDepth, minLeaf, mtry, state);
end
end

% -------------------------------------------------------------------------
function [tree, state] = grow_tree(X, y, idx0, maxDepth, minLeaf, mtry, state)
d = size(X, 2);
cap = 2 * numel(idx0) + 1;
feat = zeros(cap, 1); thr = zeros(cap, 1);
left = zeros(cap, 1); right = zeros(cap, 1); value = zeros(cap, 1);
nNodes = 1;
stackIdx = {idx0}; stackNode = 1; stackDepth = 0;   % depth-first, iterative

while ~isempty(stackNode)
    idx = stackIdx{end}; node = stackNode(end); depth = stackDepth(end);
    stackIdx(end) = []; stackNode(end) = []; stackDepth(end) = [];

    yn = y(idx);
    m = numel(idx);
    s = sum(yn); ss = sum(yn .^ 2);
    value(node) = s / m;
    if (maxDepth > 0 && depth >= maxDepth) || m < 2 * minLeaf || m < 2 || ss - s * s / m <= 1e-12
        continue                                     % leaf
    end

    order = 1:d;                                     % random feature order
    for q = d:-1:2
        [state, r] = rng_int(state, q);
        tmp = order(q); order(q) = order(r + 1); order(r + 1) = tmp;
    end

    best = Inf; bestF = 0; bestThr = 0; tried = 0;
    for q = 1:d
        if tried >= mtry, break; end
        f = order(q);
        [xs, o] = sort(X(idx, f));
        if xs(1) == xs(end), continue; end           % constant here: does not count
        tried = tried + 1;
        ys = yn(o);
        ls = cumsum(ys); lss = cumsum(ys .^ 2);
        ls = ls(1:end - 1); lss = lss(1:end - 1);
        nl = (1:m - 1)'; nr = m - nl;
        sse = (lss - ls .^ 2 ./ nl) + ((ss - lss) - (s - ls) .^ 2 ./ nr);
        ok = xs(1:end - 1) < xs(2:end) & nl >= minLeaf & nr >= minLeaf;
        sse(~ok) = Inf;
        [b, k] = min(sse);
        if b < best
            best = b; bestF = f; bestThr = (xs(k) + xs(k + 1)) / 2;
        end
    end
    if bestF == 0, continue; end

    goLeft = X(idx, bestF) <= bestThr;
    L = nNodes + 1; R = nNodes + 2; nNodes = nNodes + 2;
    feat(node) = bestF; thr(node) = bestThr; left(node) = L; right(node) = R;
    stackIdx{end + 1} = idx(~goLeft); stackNode(end + 1) = R; stackDepth(end + 1) = depth + 1;
    stackIdx{end + 1} = idx(goLeft);  stackNode(end + 1) = L; stackDepth(end + 1) = depth + 1;
end
tree.feat = feat(1:nNodes); tree.thr = thr(1:nNodes);
tree.left = left(1:nNodes); tree.right = right(1:nNodes); tree.value = value(1:nNodes);
end

% -------------------------------------------------------------------------
function [state, r] = rng_int(state, n)
% Park-Miller minimal standard generator; r is uniform-ish in 0..n-1.
state = mod(16807 * state, 2147483647);
r = mod(state, n);
end
