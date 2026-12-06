function print_metrics(title, names, M)
%PRINT_METRICS  Metrics table in the Command Window.
fprintf('\n%s\n  %-18s %7s %7s %7s\n', title, 'model', 'MAE', 'RMSE', 'R2');
for k = 1:numel(names)
    fprintf('  %-18s %7.3f %7.3f %7.3f\n', names{k}, M(k).MAE, M(k).RMSE, M(k).R2);
end
end
