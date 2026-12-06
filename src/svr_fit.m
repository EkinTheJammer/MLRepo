function m = svr_fit(Z, y, C, gamma, epsilon)
%SVR_FIT  epsilon-SVR with an RBF kernel, trained by SMO (no toolbox needed).
%   Follows the libsvm formulation with second-order working-set selection
%   (Fan, Chen & Lin, 2005). Dual with 2l variables a = [alpha+; alpha-]:
%       min 0.5 a'Qa + p'a   s.t.  y'a = 0,  0 <= a <= C
%   y = [+1..; -1..],  p = [eps - y; eps + y],  Q = (y*y') .* K.

tol = 1e-3;            % stopping tolerance (libsvm / scikit-learn default)
tau = 1e-12;
maxIter = 1e7;

l = size(Z, 1);
y = y(:);
K = rbf_kernel(Z, Z, gamma);
KK = [K K; K K];
ys = [ones(l, 1); -ones(l, 1)];
Q = (ys * ys') .* KK;
Kd = diag(KK);

a = zeros(2 * l, 1);
G = [epsilon - y; epsilon + y];          % gradient at a = 0

for iter = 1:maxIter
    % --- i: most violating index in I_up
    up  = (ys == 1 & a < C) | (ys == -1 & a > 0);
    low = (ys == 1 & a > 0) | (ys == -1 & a < C);
    v = -ys .* G;
    v(~up) = -Inf;
    [Gmax, i] = max(v);
    % --- j: second-order rule over I_low
    w = ys .* G;
    w(~low) = -Inf;
    Gmax2 = max(w);
    if ~isfinite(Gmax) || Gmax + Gmax2 < tol
        break
    end
    gd = Gmax + w;
    quad = Kd(i) + Kd - 2 * KK(:, i);
    quad(quad <= 0) = tau;
    obj = -(gd .^ 2) ./ quad;
    obj(~(low & gd > 0)) = Inf;
    [objMin, j] = min(obj);
    if ~isfinite(objMin)
        break
    end

    % --- analytic update of a(i), a(j) (libsvm)
    ai = a(i); aj = a(j);
    if ys(i) ~= ys(j)
        qc = Kd(i) + Kd(j) + 2 * Q(i, j);
        if qc <= 0, qc = tau; end
        delta = (-G(i) - G(j)) / qc;
        diffA = a(i) - a(j);
        a(i) = a(i) + delta;
        a(j) = a(j) + delta;
        if diffA > 0
            if a(j) < 0, a(j) = 0; a(i) = diffA; end
            if a(i) > C, a(i) = C; a(j) = C - diffA; end
        else
            if a(i) < 0, a(i) = 0; a(j) = -diffA; end
            if a(j) > C, a(j) = C; a(i) = C + diffA; end
        end
    else
        qc = Kd(i) + Kd(j) - 2 * Q(i, j);
        if qc <= 0, qc = tau; end
        delta = (G(i) - G(j)) / qc;
        s = a(i) + a(j);
        a(i) = a(i) - delta;
        a(j) = a(j) + delta;
        if s > C
            if a(i) > C, a(i) = C; a(j) = s - C; end
            if a(j) > C, a(j) = C; a(i) = s - C; end
        else
            if a(j) < 0, a(j) = 0; a(i) = s; end
            if a(i) < 0, a(i) = 0; a(j) = s; end
        end
    end
    G = G + Q(:, i) * (a(i) - ai) + Q(:, j) * (a(j) - aj);
end
if iter == maxIter
    warning('SVR reached the iteration limit');
end

% --- bias (libsvm calculate_rho)
yG = ys .* G;
atUpper = a >= C;
atLower = a <= 0;
free = ~atUpper & ~atLower;
if any(free)
    rho = mean(yG(free));
else
    ubSet = (atUpper & ys == -1) | (atLower & ys == 1);
    lbSet = (atUpper & ys == 1) | (atLower & ys == -1);
    rho = (min(yG(ubSet)) + max(yG(lbSet))) / 2;
end

m.Z = Z;
m.gamma = gamma;
m.coef = a(1:l) - a(l + 1:end);
m.rho = rho;
end

function K = rbf_kernel(A, B, gamma)
d2 = sum(A .^ 2, 2) + sum(B .^ 2, 2)' - 2 * (A * B');
K = exp(-gamma * max(d2, 0));
end
