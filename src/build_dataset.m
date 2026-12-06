function D = build_dataset(dataDir, cells, cfg)
%BUILD_DATASET  Load cells, apply the filter, return features and SOH.
%   D.cell (cellstr), D.cycle, D.X (n x 5), D.y (SOH %), D.cap (Ah)
D.cell = {}; D.cycle = []; D.X = []; D.y = []; D.cap = [];
for c = 1:numel(cells)
    recs = load_cell(dataDir, cells{c});
    for k = 1:numel(recs)
        if isempty(check_cycle(recs(k), cfg))
            [x, s] = extract_features(recs(k), cfg);
            D.cell{end + 1, 1} = cells{c};
            D.cycle(end + 1, 1) = recs(k).cycle;
            D.X(end + 1, :) = x;
            D.y(end + 1, 1) = s;
            D.cap(end + 1, 1) = recs(k).capacity;
        end
    end
end
end
