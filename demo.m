%DEMO  Animated simulation for the presentation (run after or without main.m).
%
%   Part 1 - How the model learns
%       Random Forest trees are added one by one. After each step the forest
%       estimates the SOH of the unseen cell B0018, and the estimate moves
%       towards the measured SOH while the error (RMSE) drops.
%
%   Part 2 - Live estimation
%       The trained model reads only the first 5 minutes of each discharge of
%       B0018 and estimates its SOH, cycle by cycle, like a battery monitor.
%
%   Run:  demo        (about 1 minute). Core MATLAB only, no toolboxes.

clear; close all; clc
SPEED = 1;            % larger = faster animation (e.g. 3)
SAVE_GIF = false;     % true: also write figures/demo_learning.gif and figures/demo_live.gif

root = fileparts(mfilename('fullpath'));
if isempty(root), root = pwd; end
addpath(fullfile(root, 'src'));
dataDir = fullfile(root, 'data');
figDir = fullfile(root, 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
snapDir = getenv('SOH_DEMO_SNAP');     % only used for automatic testing
fast = ~isempty(snapDir);

cfg.ratedCapacity = 2.0; cfg.windowS = 300; cfg.loadOnA = 0.5; cfg.minWindowSamples = 10;
% Random Forest settings chosen by main.m on the validation cell B0007
p.nTrees = 300; p.maxDepth = 4; p.minLeaf = 10; p.maxFeatures = -1;

teal = [42 157 143] / 255; ink = [16 43 57] / 255; red = [209 73 91] / 255; grey = [0.75 0.75 0.75];

fprintf('Loading data and training the Random Forest on B0005, B0006, B0007 ...\n');
Dtr = build_dataset(dataDir, {'B0005', 'B0006', 'B0007'}, cfg);
Dte = build_dataset(dataDir, {'B0018'}, cfg);
recs = load_cell(dataDir, 'B0018');
mdl = model_fit('rf', p, Dtr.X, Dtr.y);
nT = numel(mdl.rf.trees);
n = numel(Dte.y);

% prediction of every single tree for every test cycle
treePred = zeros(n, nT);
for t = 1:nT
    G.trees = mdl.rf.trees(t);
    treePred(:, t) = rf_predict(G, Dte.X);
end
cumPred = cumsum(treePred, 2) ./ (1:nT);      % forest of the first t trees

%% Part 1 - how the model learns
fprintf('Part 1: adding trees one by one ...\n');
steps = unique([1:10, 12:2:20, 25:5:50, 60:10:100, 120:20:nT, nT]);
rmse = sqrt(mean((Dte.y - cumPred) .^ 2, 1));

f1 = figure('Name', 'How the model learns', 'Color', 'w', 'Position', [80 80 1200 520], ...
            'Visible', onoff(~fast));
ax1 = subplot(1, 2, 1); hold(ax1, 'on'); grid(ax1, 'on'); box(ax1, 'off');
plot(ax1, Dte.cycle, Dte.y, '-', 'Color', ink, 'LineWidth', 2.5);
hEst = plot(ax1, Dte.cycle, cumPred(:, 1), '-', 'Color', teal, 'LineWidth', 2);
xlabel(ax1, 'Discharge cycle of B0018 (never seen in training)'); ylabel(ax1, 'SOH (%)');
legend(ax1, {'Measured SOH', 'Random Forest estimate'}, 'Location', 'northeast');
ylim(ax1, [60 100]);
ax2 = subplot(1, 2, 2); hold(ax2, 'on'); grid(ax2, 'on'); box(ax2, 'off');
hErr = plot(ax2, 1, rmse(1), '-o', 'Color', teal, 'LineWidth', 2, 'MarkerFaceColor', teal, 'MarkerSize', 4);
set(ax2, 'XScale', 'log'); xlim(ax2, [1 nT]); ylim(ax2, [0 max(rmse) * 1.1]);
xlabel(ax2, 'Number of trees in the forest'); ylabel(ax2, 'RMSE on B0018 (pp)');
for s = 1:numel(steps)
    k = steps(s);
    set(hEst, 'YData', cumPred(:, k));
    set(hErr, 'XData', steps(1:s), 'YData', rmse(steps(1:s)));
    title(ax1, sprintf('%d tree(s)', k));
    title(ax2, sprintf('RMSE = %.2f pp', rmse(k)));
    show_frame(f1, fast, 0.12 / SPEED, SAVE_GIF, fullfile(figDir, 'demo_learning.gif'), s == 1);
    if fast && any(k == [1 5 nT]), print(f1, fullfile(snapDir, sprintf('learn_%03d.png', k)), '-dpng', '-r80'); end
end
if ~fast, pause(1.5); end

%% Part 2 - live estimation, cycle by cycle
fprintf('Part 2: live estimation on B0018 ...\n');
est = cumPred(:, end);
f2 = figure('Name', 'Live SOH estimation', 'Color', 'w', 'Position', [80 80 1200 650], ...
            'Visible', onoff(~fast));
axV = subplot(2, 2, 1); hold(axV, 'on'); grid(axV, 'on'); box(axV, 'off');
xlabel(axV, 'Time since load step (min)'); ylabel(axV, 'Voltage (V)');
xlim(axV, [0 5]); ylim(axV, [3.4 4.1]);
title(axV, 'Input: first 5 minutes of the discharge');
axB = subplot(2, 2, 2); hold(axB, 'on'); axis(axB, [0 10 0 10]); axis(axB, 'off');
axS = subplot(2, 1, 2); hold(axS, 'on'); grid(axS, 'on'); box(axS, 'off');
xlim(axS, [0 max(Dte.cycle) + 1]); ylim(axS, [60 100]);
xlabel(axS, 'Discharge cycle of B0018'); ylabel(axS, 'SOH (%)');
plot(axS, [0 max(Dte.cycle) + 1], [70 70], ':', 'Color', [0.4 0.4 0.4]);
text(2, 71.5, 'End of life (70 %)', 'Parent', axS, 'Color', [0.4 0.4 0.4]);
hMeas = plot(axS, NaN, NaN, '-', 'Color', ink, 'LineWidth', 2.5);
hPred = plot(axS, NaN, NaN, 'o', 'Color', teal, 'MarkerFaceColor', teal, 'MarkerSize', 4);
legend(axS, [hMeas hPred], {'Measured SOH', 'Estimated from 5 minutes'}, 'Location', 'northeast');

% battery drawing
rectangle('Parent', axB, 'Position', [1 1 3 7.5], 'LineWidth', 2.5, 'EdgeColor', ink);
rectangle('Parent', axB, 'Position', [2 8.5 1 0.5], 'FaceColor', ink, 'EdgeColor', ink);
hFill = rectangle('Parent', axB, 'Position', [1.15 1.15 2.7 0.1], 'FaceColor', teal, 'EdgeColor', 'none');
hTxt = text(5, 6.5, '', 'Parent', axB, 'FontSize', 15, 'Color', ink, 'VerticalAlignment', 'middle');
hErrTxt = text(5, 2.8, '', 'Parent', axB, 'FontSize', 13, 'Color', [0.35 0.35 0.35]);
hCur = [];

for i = 1:n
    r = recs(Dte.cycle(i));
    t0 = r.t(find(abs(r.I) > cfg.loadOnA, 1));
    w = r.t >= t0 & r.t <= t0 + cfg.windowS;
    if ~isempty(hCur), set(hCur, 'Color', grey, 'LineWidth', 0.8); end
    hCur = plot(axV, (r.t(w) - t0) / 60, r.V(w), '-', 'Color', red, 'LineWidth', 2.2);

    h = 7.2 * min(max((est(i) - 50) / 50, 0.02), 1);      % 50 % .. 100 % SOH fills the battery
    set(hFill, 'Position', [1.15 1.15 2.7 h]);
    set(hTxt, 'String', {sprintf('Cycle %d', Dte.cycle(i)), ...
                         sprintf('Estimated SOH: %.1f %%', est(i)), ...
                         sprintf('Measured SOH:  %.1f %%', Dte.y(i))});
    set(hErrTxt, 'String', sprintf('Error: %+.1f pp', est(i) - Dte.y(i)));
    set(hMeas, 'XData', Dte.cycle(1:i), 'YData', Dte.y(1:i));
    set(hPred, 'XData', Dte.cycle(1:i), 'YData', est(1:i));
    show_frame(f2, fast, 0.06 / SPEED, SAVE_GIF, fullfile(figDir, 'demo_live.gif'), i == 1);
    if fast && any(i == [1 60 n]), print(f2, fullfile(snapDir, sprintf('live_%03d.png', i)), '-dpng', '-r80'); end
end
fprintf('Done. Final RMSE on B0018 with %d trees: %.2f pp\n', nT, rmse(end));
