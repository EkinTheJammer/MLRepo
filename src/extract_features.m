function [x, soh] = extract_features(r, cfg)
%EXTRACT_FEATURES  Five features from the first 5 minutes after the load step.
%   x = [mean voltage (V), voltage drop (V), voltage slope (V/min),
%        mean current (A), temperature rise (degC)]
%   soh = 100 * capacity / rated capacity   (target only, never an input)

t0 = r.t(find(abs(r.I) > cfg.loadOnA, 1));
w = r.t >= t0 & r.t <= t0 + cfg.windowS;
tw = r.t(w) - t0;
Vw = r.V(w);
Iw = r.I(w);
Tw = r.T(w);

n = numel(tw);                                   % least-squares slope of V(t)
slope = (n * sum(tw .* Vw) - sum(tw) * sum(Vw)) / (n * sum(tw .^ 2) - sum(tw) ^ 2);

x = [mean(Vw), Vw(1) - Vw(end), slope * 60, mean(abs(Iw)), Tw(end) - Tw(1)];
soh = 100 * r.capacity / cfg.ratedCapacity;
end
