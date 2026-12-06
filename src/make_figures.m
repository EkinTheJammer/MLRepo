function make_figures(D, R, names, split, figDir)
%MAKE_FIGURES  SOH curves, measured vs predicted, residuals and test errors.
cells = {'B0005', 'B0006', 'B0007', 'B0018'};
roles = {'train', 'train', 'validation', 'test'};
cellCol = [42 157 143; 123 94 167; 233 162 59; 209 73 91] / 255;
modelCol = [138 138 138; 233 162 59; 123 94 167; 42 157 143] / 255;
ink = [16 43 57] / 255;

% 1. SOH over cycles, all cells
f = figure('Visible', 'off', 'Position', [100 100 900 450]);
hold on
for c = 1:4
    m = strcmp(D.cell, cells{c});
    plot(D.cycle(m), D.y(m), 'LineWidth', 1.8, 'Color', cellCol(c, :), ...
         'DisplayName', sprintf('%s (%s)', cells{c}, roles{c}));
end
plot([0 170], [70 70], ':', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
text(2, 68.5, 'EOL (70 % SOH)', 'Color', [0.4 0.4 0.4]);
xlabel('Discharge cycle'); ylabel('SOH (%)'); grid on; box off
legend('Location', 'northeast');
save_png(f, fullfile(figDir, '01_soh_vs_cycle.png'));

% 2. Measured vs predicted on the test cell
te = ismember(D.cell, split.test);
cyc = D.cycle(te); y = D.y(te);
f = figure('Visible', 'off', 'Position', [100 100 950 480]);
hold on
plot(cyc, y, 'LineWidth', 2.5, 'Color', ink, 'DisplayName', 'Measured SOH');
for k = 1:numel(names)
    style = '-'; if k == 1, style = '--'; end
    plot(cyc, R.pred(:, k), style, 'LineWidth', 1.6, 'Color', modelCol(k, :), 'DisplayName', names{k});
end
xlabel('Discharge cycle (B0018)'); ylabel('SOH (%)'); grid on; box off
legend('Location', 'northeast');
save_png(f, fullfile(figDir, '03_test_B0018_predictions.png'));

% 3. Residuals
f = figure('Visible', 'off', 'Position', [100 100 1200 360]);
for k = 2:numel(names)
    subplot(1, 3, k - 1);
    plot(cyc, y - R.pred(:, k), '.', 'MarkerSize', 10, 'Color', modelCol(k, :));
    hold on; plot([0 max(cyc)], [0 0], 'Color', [0.4 0.4 0.4]);
    title(names{k}); xlabel('Discharge cycle (B0018)'); grid on; box off
    if k == 2, ylabel('Residual y - yhat (pp)'); end
end
save_png(f, fullfile(figDir, '04_test_residuals.png'));

% 4. Test errors
f = figure('Visible', 'off', 'Position', [100 100 850 420]);
vals = [[R.test.MAE]' [R.test.RMSE]'];
b = bar(vals);
set(b(1), 'FaceColor', [42 157 143] / 255); set(b(2), 'FaceColor', ink);
set(gca, 'XTickLabel', names);
ylabel('Error on B0018 (pp)'); legend({'MAE', 'RMSE'}); grid on; box off
save_png(f, fullfile(figDir, '05_test_metrics.png'));
end

function save_png(f, path)
print(f, path, '-dpng', '-r150');
close(f);
end
