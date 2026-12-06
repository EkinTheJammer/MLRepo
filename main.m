%MAIN  Li-ion battery SOH estimation from a short discharge window.
%   COMP466 / ISE466, Fall 2026 - Kadir Tekdurmaz, Ekin Deniz Ozcan
%
%   Run:  open this folder in MATLAB and type   main
%   Reads data/B00xx.mat (NASA PCoE), writes results/*.csv and figures/*.png.
%   Core MATLAB only - no toolboxes needed. Also runs in GNU Octave.
%
%   Steps: load -> filter -> 5-min window features -> tune on B0007
%          -> refit on B0005-B0007 -> test ONCE on B0018 -> post-hoc checks
%          (leave-one-cell-out, no mean current, extra cells B0036/B0055/B0056)
%          -> learning curves. For the animated simulation run   demo

clear; clc;
t0 = tic;
root = fileparts(mfilename('fullpath'));
if isempty(root), root = pwd; end
addpath(fullfile(root, 'src'));
dataDir = fullfile(root, 'data');
resDir = fullfile(root, 'results');
figDir = fullfile(root, 'figures');
if ~exist(resDir, 'dir'), mkdir(resDir); end
if ~exist(figDir, 'dir'), mkdir(figDir); end

cfg.ratedCapacity = 2.0;      % Ah, NASA documentation (EOL at 1.4 Ah = 70 % SOH)
cfg.windowS = 300;            % first 5 minutes of the discharge
cfg.loadOnA = 0.5;            % |I| above this marks the start of the load step
cfg.minWindowSamples = 10;

cells = {'B0005', 'B0006', 'B0007', 'B0018'};
featNames = {'mean_voltage', 'voltage_drop', 'voltage_slope', 'mean_current', 'temp_rise'};
kinds = {'baseline', 'linear', 'svr', 'rf'};
names = {'Baseline (mean)', 'Linear Regression', 'SVR (RBF)', 'Random Forest'};
split.train = {'B0005', 'B0006'};
split.val = {'B0007'};
split.test = {'B0018'};

%% 1. Load, filter, extract features
D.cell = {}; D.cycle = []; D.X = []; D.y = []; D.cap = [];
fid = fopen(fullfile(resDir, 'filter_log.csv'), 'w');
fprintf(fid, 'cell,cycle,kept,reason\n');
fprintf('Cycles kept per cell:');
for c = 1:numel(cells)
    recs = load_cell(dataDir, cells{c});
    kept = 0;
    for k = 1:numel(recs)
        reason = check_cycle(recs(k), cfg);
        fprintf(fid, '%s,%d,%s,%s\n', cells{c}, recs(k).cycle, tf_str(isempty(reason)), reason);
        if isempty(reason)
            [x, s] = extract_features(recs(k), cfg);
            D.cell{end + 1, 1} = cells{c};
            D.cycle(end + 1, 1) = recs(k).cycle;
            D.X(end + 1, :) = x;
            D.y(end + 1, 1) = s;
            D.cap(end + 1, 1) = recs(k).capacity;
            kept = kept + 1;
        end
    end
    fprintf(' %s %d/%d', cells{c}, kept, numel(recs));
end
fprintf('\n');
fclose(fid);

fid = fopen(fullfile(resDir, 'features.csv'), 'w');
fprintf(fid, 'cell,cycle,%s,capacity,soh\n', strjoin(featNames, ','));
for i = 1:numel(D.y)
    fprintf(fid, '%s,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.6f,%.6f\n', D.cell{i}, D.cycle(i), D.X(i, :), D.cap(i), D.y(i));
end
fclose(fid);

%% 2. Main experiment: all five features
grids = make_grids();
fprintf('\nTuning on B0007, final test on B0018 (this takes a few minutes)...\n');
R = run_experiment(D, true(1, 5), grids, kinds, names, split, resDir);
write_metrics(fullfile(resDir, 'validation_metrics_B0007.csv'), names, R.val);
write_metrics(fullfile(resDir, 'test_metrics_B0018.csv'), names, R.test);

sv = R.best(3); rf = R.best(4);
if rf.maxDepth == 0, depthStr = 'null'; else, depthStr = sprintf('%d', rf.maxDepth); end
if rf.maxFeatures < 0, mfStr = '"sqrt"'; else, mfStr = sprintf('%g', rf.maxFeatures); end
fid = fopen(fullfile(resDir, 'best_hyperparameters.json'), 'w');
fprintf(fid, ['{\n  "Baseline (mean)": {},\n  "Linear Regression": {},\n' ...
              '  "SVR (RBF)": {"C": %g, "epsilon": %g, "gamma": %g},\n' ...
              '  "Random Forest": {"max_depth": %s, "max_features": %s, "min_samples_leaf": %d, "n_estimators": %d}\n}\n'], ...
        sv.C, sv.epsilon, sv.gamma, depthStr, mfStr, rf.minLeaf, rf.nTrees);
fclose(fid);

te = ismember(D.cell, split.test);
fid = fopen(fullfile(resDir, 'predictions_B0018.csv'), 'w');
fprintf(fid, 'cycle,soh,%s\n', strjoin(names, ','));
cyc = D.cycle(te); yte = D.y(te);
for i = 1:numel(yte)
    fprintf(fid, '%d,%.3f,%.3f,%.3f,%.3f,%.3f\n', cyc(i), yte(i), R.pred(i, :));
end
fclose(fid);

%% 3. Post-hoc: leave-one-cell-out with the chosen settings (not used for selection)
fprintf('\nLeave-one-cell-out check...\n');
loco = zeros(numel(cells), numel(kinds));
fid = fopen(fullfile(resDir, 'supp_leave_one_cell_out.csv'), 'w');
fprintf(fid, 'held_out,model,MAE,RMSE,R2\n');
for h = 1:numel(cells)
    out = strcmp(D.cell, cells{h});
    for k = 1:numel(kinds)
        mdl = model_fit(kinds{k}, R.best(k), D.X(~out, :), D.y(~out));
        m = compute_metrics(D.y(out), model_predict(mdl, D.X(out, :)));
        loco(h, k) = m.RMSE;
        fprintf(fid, '%s,%s,%.3f,%.3f,%.3f\n', cells{h}, names{k}, m.MAE, m.RMSE, m.R2);
    end
end
fclose(fid);

%% 4. Post-hoc: same pipeline without mean current
fprintf('\nSame pipeline without mean current...\n');
R2 = run_experiment(D, logical([1 1 1 0 1]), grids, kinds, names, split, '');
write_metrics(fullfile(resDir, 'supp_without_mean_current.csv'), names, R2.test);

%% 5. Post-hoc: extra cells that were never used before
%   B0036 = same conditions as training (24 C, 2 A); B0055/B0056 = 4 C (cold).
%   The final models (refit on B0005-B0007 with the chosen settings) are applied unchanged.
fprintf('\nExtra cells B0036, B0055, B0056...\n');
extra = {'B0036', 'B0055', 'B0056'};
extraCond = {'24 C, 2 A (same as training)', '4 C, 2 A (cold)', '4 C, 2 A (cold)'};
E = build_dataset(dataDir, extra, cfg);
tv = ismember(D.cell, [split.train split.val]);
final = cell(1, numel(kinds));
Epred = zeros(numel(E.y), numel(kinds));
for k = 1:numel(kinds)
    final{k} = model_fit(kinds{k}, R.best(k), D.X(tv, :), D.y(tv));
    Epred(:, k) = model_predict(final{k}, E.X);
end
extraRmse = zeros(numel(extra), numel(kinds));
fid = fopen(fullfile(resDir, 'supp_extra_cells.csv'), 'w');
fprintf(fid, 'cell,condition,cycles,soh_min,soh_max,model,MAE,RMSE,R2,bias\n');
for e = 1:numel(extra)
    m = strcmp(E.cell, extra{e});
    for k = 1:numel(kinds)
        s = compute_metrics(E.y(m), Epred(m, k));
        extraRmse(e, k) = s.RMSE;
        fprintf(fid, '%s,"%s",%d,%.1f,%.1f,%s,%.3f,%.3f,%.3f,%.3f\n', extra{e}, extraCond{e}, nnz(m), ...
                min(E.y(m)), max(E.y(m)), names{k}, s.MAE, s.RMSE, s.R2, mean(E.y(m) - Epred(m, k)));
    end
end
fclose(fid);
fid = fopen(fullfile(resDir, 'extra_predictions.csv'), 'w');
fprintf(fid, 'cell,cycle,soh,%s\n', strjoin(names, ','));
for i = 1:numel(E.y)
    fprintf(fid, '%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n', E.cell{i}, E.cycle(i), E.y(i), Epred(i, :));
end
fclose(fid);

%% 6. How the models learn (learning curves on the test cell)
fprintf('\nLearning curves...\n');
teX = D.X(te, :);
% (a) Random Forest: error as trees are added one by one
treeCounts = [1 2 3 5 10 20 50 100 200 300];
rfAll = final{4}.rf;
treePred = zeros(nnz(te), numel(treeCounts));
fid = fopen(fullfile(resDir, 'learning_curve_trees.csv'), 'w');
fprintf(fid, 'trees,MAE,RMSE,R2\n');
for i = 1:numel(treeCounts)
    G.trees = rfAll.trees(1:treeCounts(i));
    treePred(:, i) = rf_predict(G, teX);
    s = compute_metrics(yte, treePred(:, i));
    fprintf(fid, '%d,%.3f,%.3f,%.3f\n', treeCounts(i), s.MAE, s.RMSE, s.R2);
end
fclose(fid);
fid = fopen(fullfile(resDir, 'learning_trees_predictions.csv'), 'w');
fprintf(fid, 'cycle,soh%s\n', sprintf(',trees_%d', treeCounts));
for i = 1:numel(yte)
    fprintf(fid, '%d,%.3f%s\n', cyc(i), yte(i), sprintf(',%.3f', treePred(i, :)));
end
fclose(fid);
% (b) error as the amount of training data grows (every s-th training cycle)
strides = [32 16 8 4 2 1];
Xtv = D.X(tv, :); ytv = D.y(tv);
fid = fopen(fullfile(resDir, 'learning_curve_data.csv'), 'w');
fprintf(fid, 'train_cycles,%s\n', strjoin(names(2:end), ','));
for s = strides
    idx = 1:s:numel(ytv);
    fprintf(fid, '%d', numel(idx));
    for k = 2:numel(kinds)
        mdl = model_fit(kinds{k}, R.best(k), Xtv(idx, :), ytv(idx));
        r = compute_metrics(yte, model_predict(mdl, teX));
        fprintf(fid, ',%.3f', r.RMSE);
    end
    fprintf(fid, '\n');
end
fclose(fid);

%% 7. Summary
fprintf('\nBest SVR: C=%g epsilon=%g gamma=%g\n', sv.C, sv.epsilon, sv.gamma);
fprintf('Best RF : trees=%d max_depth=%s max_features=%s min_samples_leaf=%d\n', ...
        rf.nTrees, depthStr, strrep(mfStr, '"', ''), rf.minLeaf);
print_metrics('Validation (B0007):', names, R.val);
print_metrics('FINAL TEST (B0018):', names, R.test);
print_metrics('Supp. without mean current (B0018):', names, R2.test);
fprintf('\nSupp. leave-one-cell-out RMSE:\n  %-18s', 'model');
fprintf(' %7s', cells{:}); fprintf('\n');
for k = 1:numel(kinds)
    fprintf('  %-18s', names{k}); fprintf(' %7.2f', loco(:, k)); fprintf('\n');
end

fprintf('\nSupp. extra cells, RMSE (models from B0005-B0007, unchanged):\n  %-18s', 'model');
fprintf(' %7s', extra{:}); fprintf('\n');
for k = 1:numel(kinds)
    fprintf('  %-18s', names{k}); fprintf(' %7.2f', extraRmse(:, k)); fprintf('\n');
end

%% 8. Figures
try
    make_figures(D, R, names, split, figDir);
    fprintf('\nFigures written to %s\n', figDir);
catch err
    fprintf('\nFigures skipped: %s\n', err.message);
end
fprintf('Done in %.0f s. Results are in %s\n', toc(t0), resDir);
