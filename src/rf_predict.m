function yhat = rf_predict(F, X)
%RF_PREDICT  Average of all trees; each tree is walked for all rows at once.
n = size(X, 1);
yhat = zeros(n, 1);
for t = 1:numel(F.trees)
    T = F.trees{t};
    node = ones(n, 1);
    active = find(T.feat(node) > 0);
    while ~isempty(active)
        nd = node(active);
        xv = X(sub2ind(size(X), active, T.feat(nd)));
        goLeft = xv <= T.thr(nd);
        nxt = T.right(nd);
        nxt(goLeft) = T.left(nd(goLeft));
        node(active) = nxt;
        active = active(T.feat(nxt) > 0);
    end
    yhat = yhat + T.value(node);
end
yhat = yhat / numel(F.trees);
end
