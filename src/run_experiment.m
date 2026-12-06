function R = run_experiment(D, featMask, grids, kinds, names, split, tuningDir)
%RUN_EXPERIMENT  Tune on the validation cell, refit on train+val, test once.
%   D        data struct (cell, cycle, X, y)
%   featMask logical 1x5, which features to use
%   split    struct with fields train, val, test (cell arrays of cell names)
%   tuningDir  folder for the tuning tables, or '' to skip writing them

X = D.X(:, featMask);
tr = ismember(D.cell, split.train);
va = ismember(D.cell, split.val);
te = ismember(D.cell, split.test);
tv = tr | va;
R.pred = zeros(nnz(te), numel(kinds));

for k = 1:numel(kinds)
    cand = grids{k};
    rows = zeros(numel(cand), 3);
    bestIdx = 1;
    for c = 1:numel(cand)
        mdl = model_fit(kinds{k}, cand(c), X(tr, :), D.y(tr));
        m = compute_metrics(D.y(va), model_predict(mdl, X(va, :)));
        rows(c, :) = [m.MAE, m.RMSE, m.R2];
        if m.RMSE < rows(bestIdx, 2)               % select by validation RMSE
            bestIdx = c;
        end
    end
    R.best(k) = cand(bestIdx);
    R.val(k) = struct('MAE', rows(bestIdx, 1), 'RMSE', rows(bestIdx, 2), 'R2', rows(bestIdx, 3));
    if ~isempty(tuningDir) && numel(cand) > 1
        write_tuning(fullfile(tuningDir, ['tuning_' kinds{k} '.csv']), kinds{k}, cand, rows);
    end
    % refit on train + validation with the chosen setting, evaluate once on test
    mdl = model_fit(kinds{k}, cand(bestIdx), X(tv, :), D.y(tv));
    R.pred(:, k) = model_predict(mdl, X(te, :));
    R.test(k) = compute_metrics(D.y(te), R.pred(:, k));
    fprintf('  %-18s val RMSE %6.3f   test RMSE %6.3f\n', names{k}, R.val(k).RMSE, R.test(k).RMSE);
end
end

function write_tuning(path, kind, cand, rows)
fid = fopen(path, 'w');
if strcmp(kind, 'svr')
    fprintf(fid, 'C,epsilon,gamma,MAE,RMSE,R2\n');
    for c = 1:numel(cand)
        fprintf(fid, '%g,%g,%g,%.4f,%.4f,%.4f\n', cand(c).C, cand(c).epsilon, cand(c).gamma, rows(c, :));
    end
else
    fprintf(fid, 'max_depth,max_features,min_samples_leaf,n_estimators,MAE,RMSE,R2\n');
    for c = 1:numel(cand)
        fprintf(fid, '%s,%s,%d,%d,%.4f,%.4f,%.4f\n', depth_str(cand(c).maxDepth), ...
                maxf_str(cand(c).maxFeatures), cand(c).minLeaf, cand(c).nTrees, rows(c, :));
    end
end
fclose(fid);
end

function s = depth_str(v)
if v == 0, s = ''; else, s = sprintf('%d', v); end
end

function s = maxf_str(v)
if v < 0, s = 'sqrt'; else, s = sprintf('%g', v); end
end
