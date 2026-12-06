function recs = load_cell(dataDir, cellName)
%LOAD_CELL  Read one NASA PCoE battery file and return its discharge records.
%   recs(k) has fields: cycle (1-based discharge index), t, V, I, T (column
%   vectors) and capacity (Ah, used only for the target).

S = load(fullfile(dataDir, [cellName '.mat']));
cyc = S.(cellName).cycle;

recs = struct('cycle', {}, 't', {}, 'V', {}, 'I', {}, 'T', {}, 'capacity', {});
k = 0;
for c = 1:numel(cyc)
    if ~strcmp(cyc(c).type, 'discharge')
        continue
    end
    k = k + 1;
    d = cyc(c).data;
    recs(k).cycle = k;
    recs(k).t = double(d.Time(:));
    recs(k).V = double(d.Voltage_measured(:));
    recs(k).I = double(d.Current_measured(:));
    recs(k).T = double(d.Temperature_measured(:));
    recs(k).capacity = double(d.Capacity(1));
end
end
