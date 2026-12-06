function reason = check_cycle(r, cfg)
%CHECK_CYCLE  Return '' if the discharge record is valid, else the reason it is dropped.
%   The same rule is applied to every cell.

reason = '';
if ~isfinite(r.capacity) || r.capacity <= 0 || r.capacity > 1.5 * cfg.ratedCapacity
    reason = 'bad capacity'; return
end
if numel(r.t) < 2 || any(diff(r.t) <= 0)
    reason = 'time not increasing'; return
end
on = find(abs(r.I) > cfg.loadOnA, 1);
if isempty(on)
    reason = 'no load step'; return
end
t0 = r.t(on);
if r.t(end) - t0 < cfg.windowS
    reason = 'shorter than window'; return
end
w = r.t >= t0 & r.t <= t0 + cfg.windowS;
if nnz(w) < cfg.minWindowSamples
    reason = 'too few samples in window'; return
end
iMean = mean(abs(r.I(w)));
if iMean < 1.8 || iMean > 2.2          % all four cells use a 2 A CC discharge
    reason = 'current not ~2 A'; return
end
end
