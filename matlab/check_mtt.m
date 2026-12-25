function check_mtt
% Independent base-MATLAB checks of the tracking building blocks.
rng(11);
ok = true;

% 1. Riccati steady-state gain = closed-form alpha-beta (Kalata)
cases = [1 0.1 1; 0.5 2 0.3; 2 0.01 4];
for c = 1:size(cases,1)
    T = cases(c,1); q = cases(c,2); r = cases(c,3);
    F = [1 T; 0 1]; G = [T^2/2; T]; Q = q*(G*G'); H = [1 0]; P = 1e3*eye(2);
    for k = 1:2000
        Pp = F*P*F' + Q; S = H*Pp*H' + r; K = Pp*H'/S; P = (eye(2)-K*H)*Pp;
    end
    lam = sqrt(q)*T^2/sqrt(r); s = sqrt(lam^2+8*lam);
    a = -(lam^2+8*lam-(lam+4)*s)/8; b = (lam^2+4*lam-lam*s)/4;
    e = max(abs(K' - [a b/T]));
    ok = report(sprintf('Riccati = alpha-beta (T=%g q=%g r=%g)', T, q, r), e < 1e-9, e) && ok;
end

% 2. Kalman NEES / NIS
[F, Q, H] = cvmodel(1, 0.1); R = eye(2); nees = []; nis = [];
for run = 1:300
    x = [0;1;0;1]; xh = x + randn(4,1); P = eye(4);
    for k = 1:30
        G1 = [0.5; 1]*sqrt(0.1); x = F*x + [G1*randn; G1*randn];
        xh = F*xh; P = F*P*F' + Q;
        z = H*x + randn(2,1); nu = z - H*xh; S = H*P*H' + R; K = P*H'/S;
        xh = xh + K*nu; P = (eye(4)-K*H)*P*(eye(4)-K*H)' + K*R*K';
        e = x - xh; nees(end+1) = e'/P*e; nis(end+1) = nu'/S*nu; %#ok<AGROW>
    end
end
ok = report(sprintf('mean NEES %.3f (4), NIS %.3f (2)', mean(nees), mean(nis)), ...
    abs(mean(nees)-4) < 0.15 && abs(mean(nis)-2) < 0.1, 0) && ok;

% 3. matchpairs (base MATLAB) = exhaustive assignment on square matrices
worst = 0;
for t = 1:200
    n = randi(6); C = 10*rand(n);
    M = matchpairs(C, 1e9); got = sum(C(sub2ind(size(C), M(:,1), M(:,2))));
    pp = perms(1:n); best = inf;
    for i = 1:size(pp,1), best = min(best, sum(C(sub2ind([n n], 1:n, pp(i,:))))); end
    worst = max(worst, abs(got - best));
end
ok = report('matchpairs = brute-force assignment', worst < 1e-9, worst) && ok;

% 4. GOSPA via assignment = exhaustive partial assignment
worst = 0;
for t = 1:200
    X = 25*rand(randi([0 4]), 2); Y = 25*rand(randi([0 4]), 2);
    if size(X,1) + size(Y,1) == 0, continue; end
    worst = max(worst, abs(gospa_assign(X, Y, 10, 2) - gospa_brute(X, Y, 10, 2)));
end
ok = report('GOSPA (assignment) = GOSPA (exhaustive)', worst < 1e-9, worst) && ok;
e = abs(gospa_assign([0 0], zeros(0,2), 10, 2) - 10/sqrt(2));
ok = report('GOSPA one miss = c / 2^(1/p)', e < 1e-12, e) && ok;

% 5. PDAF -> Kalman when clutter vanishes and Pd = 1
x = [1;0.5;-2;0.3]; P = diag([2 1 2 1]); z = [1.7;-1.2];
S = H*P*H' + R; K = P*H'/S; nu = z - H*x;
xk = x + K*nu; Pk = (eye(4)-K*H)*P*(eye(4)-K*H)' + K*R*K';
Lz = 1*mvn(nu, S)/1e-12; b1 = Lz/(1 - 1*1 + Lz); b0 = 0/(Lz);
xp = x + K*(b1*nu); Pp = b0*P + (1-b0)*(P - K*S*K') + K*(b1*(nu*nu') - (b1*nu)*(b1*nu)')*K';
e = max([abs(xp-xk); abs(Pp(:)-Pk(:))]);
ok = report('PDAF = Kalman (Pd = 1, no clutter)', e < 1e-8, e) && ok;

% 6. JPDA two targets, two measurements: enumeration = closed form
lik = [0.05 0.02; 0.01 0.04]; Pd = 0.9; PG = 0.99; lam = 0.01;
a = Pd/lam; m = 1 - Pd*PG;
% events written out by hand: [target1 target2], 0 = missed
E = [0 0; 1 0; 2 0; 0 1; 0 2; 1 2; 2 1];
w = zeros(size(E,1),1);
for i = 1:size(E,1)
    w(i) = 1;
    for t = 1:2
        if E(i,t) == 0, w(i) = w(i)*m; else, w(i) = w(i)*a*lik(t,E(i,t)); end
    end
end
w = w/sum(w);
beta = zeros(2,3);
for i = 1:size(E,1)
    for t = 1:2
        col = E(i,t); if col == 0, col = 3; end
        beta(t,col) = beta(t,col) + w(i);
    end
end
% independent route: recursive enumeration over all feasible events
beta2 = jpda_enum(lik, Pd, PG, lam);
e = max(abs(beta(:) - beta2(:)));
ok = report('JPDA marginals: hand events = enumeration', e < 1e-14, e) && ok;

% 7. M-of-N confirmation probability = binomial tail
for c = [2 3 0.9; 3 5 0.7]'
    M = c(1); N = c(2); p = c(3); n = 60000;
    hits = cumsum(rand(n, N) < p, 2); conf = mean(any(hits >= M, 2));
    want = 0; for k = M:N, want = want + nchoosek(N,k)*p^k*(1-p)^(N-k); end
    ok = report(sprintf('%d-of-%d, Pd %.1f: %.4f vs %.4f', M, N, p, conf, want), ...
        abs(conf - want) < 4*sqrt(want*(1-want)/n) + 1e-4, abs(conf-want)) && ok;
end

if ok, disp('ALL PASS'); else, error('check_mtt failed'); end
end

function [F, Q, H] = cvmodel(T, q)
F1 = [1 T; 0 1]; G = [T^2/2; T]; Q1 = q*(G*G');
F = blkdiag(F1, F1); Q = blkdiag(Q1, Q1); H = [1 0 0 0; 0 0 1 0];
end

function p = mvn(nu, S)
p = exp(-0.5*nu'/S*nu)/sqrt((2*pi)^numel(nu)*det(S));
end

function d = gospa_assign(X, Y, c, p)
nx = size(X,1); ny = size(Y,1); N = nx + ny;
C = zeros(N);
for i = 1:nx, for j = 1:ny, C(i,j) = min(norm(X(i,:)-Y(j,:)), c)^p; end, end
C(1:nx, ny+1:end) = c^p/2; C(nx+1:end, 1:ny) = c^p/2;
M = matchpairs(C, 1e9);
d = sum(C(sub2ind([N N], M(:,1), M(:,2))))^(1/p);
end

function d = gospa_brute(X, Y, c, p)
nx = size(X,1); ny = size(Y,1);
best = rec(1, false(1,ny), 0, 0, inf);
d = best^(1/p);
    function best = rec(i, used, acc, nass, best)
        if i > nx
            best = min(best, acc + c^p/2*(nx + ny - 2*nass)); return
        end
        best = rec(i+1, used, acc, nass, best);
        for j = 1:ny
            dd = norm(X(i,:) - Y(j,:));
            if ~used(j) && dd < c
                u = used; u(j) = true;
                best = rec(i+1, u, acc + dd^p, nass+1, best);
            end
        end
    end
end

function beta = jpda_enum(lik, Pd, PG, lam)
[T, m] = size(lik); beta = zeros(T, m+1); tot = 0;
ev = zeros(1, T);
go(1, false(1,m));
beta = beta/tot;
    function go(t, used)
        if t > T
            w = 1;
            for k = 1:T
                if ev(k) == 0, w = w*(1-Pd*PG); else, w = w*Pd*lik(k,ev(k))/lam; end
            end
            tot = tot + w;
            for k = 1:T
                col = ev(k); if col == 0, col = m+1; end
                beta(k,col) = beta(k,col) + w;
            end
            return
        end
        ev(t) = 0; go(t+1, used);
        for j = 1:m
            if ~used(j)
                ev(t) = j; u = used; u(j) = true; go(t+1, u);
            end
        end
        ev(t) = 0;
    end
end

function ok = report(name, pass, err)
if pass, s = 'PASS'; else, s = 'FAIL'; end
fprintf('%-55s %s  (%.3g)\n', name, s, err);
ok = pass;
end
