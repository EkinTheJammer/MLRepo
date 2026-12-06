function write_metrics(path, names, M)
%WRITE_METRICS  One row per model: model,MAE,RMSE,R2
fid = fopen(path, 'w');
fprintf(fid, 'model,MAE,RMSE,R2\n');
for k = 1:numel(names)
    fprintf(fid, '%s,%.3f,%.3f,%.3f\n', names{k}, M(k).MAE, M(k).RMSE, M(k).R2);
end
fclose(fid);
end
