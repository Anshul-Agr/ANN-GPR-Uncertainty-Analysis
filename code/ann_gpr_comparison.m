%% =========================================================
% ANN + GPR Modeling with Monte Carlo Uncertainty Analysis
% =========================================================

clear; clc; close all;
rng('default')

%% ---------------------------------------------------------
% Load Data
% ---------------------------------------------------------
load('input.mat')   % input: [N × d]
load('mrr.mat')     % mrr:   [N × 1]

x = input';   % [d × N]
t = mrr';     % [1 × N]

%% ---------------------------------------------------------
% ANN MODEL
% ---------------------------------------------------------
trainFcn = 'trainlm';
hiddenLayerSize = 16;

net = fitnet(hiddenLayerSize,trainFcn);
net.input.processFcns  = {'removeconstantrows','mapminmax'};
net.output.processFcns = {'removeconstantrows','mapminmax'};

net.divideFcn = 'dividerand';
net.divideMode = 'sample';
net.divideParam.trainRatio = 0.70;
net.divideParam.valRatio   = 0.15;
net.divideParam.testRatio  = 0.15;

net.performFcn = 'mse';

[net,tr] = train(net,x,t);

y_ann = net(x);
MSE_ANN = perform(net,t,y_ann);

fprintf('ANN MSE = %.6f\n', MSE_ANN);

%% ---------------------------------------------------------
% GPR MODEL
% ---------------------------------------------------------
X_gpr = x';   % [N × d]
Y_gpr = t';   % [N × 1]

gprModel = fitrgp( ...
    X_gpr, Y_gpr, ...
    'KernelFunction','ardsquaredexponential', ...
    'Standardize',true);

[y_gpr_mean, y_gpr_std] = predict(gprModel, X_gpr);

MSE_GPR = mean((Y_gpr - y_gpr_mean).^2);
R2_GPR  = 1 - sum((Y_gpr - y_gpr_mean).^2) / sum((Y_gpr - mean(Y_gpr)).^2);

fprintf('GPR MSE = %.6f | R^2 = %.4f\n', MSE_GPR, R2_GPR);

%% ==========================================================
% FIGURE 5: Percentage Error PDF (Model Comparison)
% ==========================================================

Err_ANN = 100 * (y_ann - t) ./ t;
Err_GPR = 100 * (y_gpr_mean' - t) ./ t;

figure; hold on; box on
[fA,xA] = ksdensity(Err_ANN);
[fG,xG] = ksdensity(Err_GPR);

plot(xA,fA,'LineWidth',2)
plot(xG,fG,'--','LineWidth',2)

xlabel('Percentage Error (%)')
ylabel('Probability Density')
legend('ANN','GPR','Location','best')
title('Figure 5: Percentage Error Distribution')
grid on


%% ---------------------------------------------------------
% Experimental Bounds
% ---------------------------------------------------------
x_min  = min(x,[],2);
x_max  = max(x,[],2);
x_mean = mean(x,2);

%% ---------------------------------------------------------
% Monte Carlo Simulation
% ---------------------------------------------------------
numMC = 10000;
uncertaintyLevels = [0.01 0.03 0.05];

MC_results = struct();

for u = 1:length(uncertaintyLevels)

    delta = uncertaintyLevels(u);

    % Heteroscedastic additive Gaussian noise
    X_MC = repmat(x_mean,1,numMC) + ...
           delta .* repmat(x_mean,1,numMC) .* randn(size(x,1),numMC);

    % Enforce bounds
    for i = 1:size(X_MC,1)
        X_MC(i,X_MC(i,:) < x_min(i)) = x_min(i);
        X_MC(i,X_MC(i,:) > x_max(i)) = x_max(i);
    end

        % ANN prediction
Y_MC_ANN = net(X_MC);

% GPR prediction
[Y_MC_GPR, Y_MC_GPR_std] = predict(gprModel, X_MC');

% Store results (IMPORTANT)
MC_results(u).uncertainty   = delta;
MC_results(u).Y_MC_ANN      = Y_MC_ANN;
MC_results(u).Y_MC_GPR      = Y_MC_GPR';
MC_results(u).Y_MC_GPR_std  = Y_MC_GPR_std';


end

nU = length(uncertaintyLevels);

% --- Predefine all variables to be saved (safety) ---
mean_ANN = zeros(1,nU);
std_ANN  = zeros(1,nU);
CV_ANN   = zeros(1,nU);
Robustness_ANN = zeros(1,nU);

mean_GPR = zeros(1,nU);
std_GPR  = zeros(1,nU);
CV_GPR   = zeros(1,nU);
Robustness_GPR = zeros(1,nU);

skew_ANN = zeros(1,nU);
kurt_ANN = zeros(1,nU);
skew_GPR = zeros(1,nU);
kurt_GPR = zeros(1,nU);

CI_ANN = zeros(nU,2);
CI_GPR = zeros(nU,2);


%% ---------------------------------------------------------
% Statistical Post-processing
% ---------------------------------------------------------
for u = 1:length(uncertaintyLevels)

    mean_ANN(u) = mean(MC_results(u).Y_MC_ANN);
    std_ANN(u)  = std(MC_results(u).Y_MC_ANN);

    mean_GPR(u) = mean(MC_results(u).Y_MC_GPR);
    std_GPR(u)  = std(MC_results(u).Y_MC_GPR);

    skew_ANN(u) = skewness(MC_results(u).Y_MC_ANN);
    kurt_ANN(u) = kurtosis(MC_results(u).Y_MC_ANN);

    skew_GPR(u) = skewness(MC_results(u).Y_MC_GPR);
    kurt_GPR(u) = kurtosis(MC_results(u).Y_MC_GPR);

    CI_ANN(u,:) = prctile(MC_results(u).Y_MC_ANN,[2.5 97.5]);
    CI_GPR(u,:) = prctile(MC_results(u).Y_MC_GPR,[2.5 97.5]);
end

CV_ANN = std_ANN ./ mean_ANN;
CV_GPR = std_GPR ./ mean_GPR;

Robustness_ANN = mean_ANN ./ std_ANN;
Robustness_GPR = mean_GPR ./ std_GPR;


%% ==========================================================
% Expected Loss under Uncertainty
% ==========================================================

EL_ANN = zeros(1,nU);
EL_GPR = zeros(1,nU);

for u = 1:nU

    % ---------- ANN ----------
    Y_ann = MC_results(u).Y_MC_ANN;
    mu_ann = mean_ANN(u);
    var_ann = var(Y_ann);

    % Bias^2 + Variance
    EL_ANN(u) = mean((Y_ann - mu_ann).^2) + var_ann;

    % ---------- GPR ----------
    Y_gpr = MC_results(u).Y_MC_GPR;
    mu_gpr = mean_GPR(u);
    var_gpr = var(Y_gpr);

    % Include predictive variance from GPR
    sigma2_gpr = mean(MC_results(u).Y_MC_GPR_std.^2);

    EL_GPR(u) = mean((Y_gpr - mu_gpr).^2) + sigma2_gpr;

end

%% ---------------------------------------------------------
% Expected Loss Ratio (GPR vs ANN)
% ---------------------------------------------------------

ExpectedLossRatio = EL_GPR ./ EL_ANN;

LossTable = table( ...
    uncertaintyLevels'*100, ...
    EL_ANN', ...
    EL_GPR', ...
    ExpectedLossRatio', ...
    'VariableNames',{'Uncertainty_%','EL_ANN','EL_GPR','EL_Ratio_GPR_to_ANN'});

disp('--- Expected Loss Comparison ---')
disp(LossTable)

figure;
plot(uncertaintyLevels*100, ExpectedLossRatio, '-d', ...
     'LineWidth',2,'MarkerSize',8);
xlabel('Input Uncertainty (%)')
ylabel('Expected Loss Ratio (GPR / ANN)')
title('Relative Risk Amplification under Uncertainty')
grid on

%% Display Expected Loss
ExpectedLossTable = table( ...
    uncertaintyLevels'*100, ...
    EL_ANN', EL_GPR', ...
    'VariableNames',{'Uncertainty_%','EL_ANN','EL_GPR'});

disp('--- Expected Loss Comparison ---')
disp(ExpectedLossTable)

%% Plot Expected Loss
figure;
plot(uncertaintyLevels*100, EL_ANN,'-o','LineWidth',2); hold on
plot(uncertaintyLevels*100, EL_GPR,'--s','LineWidth',2)
xlabel('Input Uncertainty (%)')
ylabel('Expected Loss')
legend('ANN','GPR','Location','best')
grid on
title('Expected Loss under Input Uncertainty')


%% ==========================================================
% Failure Probability Analysis
% ==========================================================

% Deterministic prediction at mean operating point
y_det_ANN = net(x_mean);
[y_det_GPR, ~] = predict(gprModel, x_mean');

% Failure threshold (10% performance drop)
FailureThreshold = 0.9 * mean([y_det_ANN, y_det_GPR]);

Pf_ANN = zeros(1,nU);
Pf_GPR = zeros(1,nU);

for u = 1:nU

    % ANN failure probability
    Pf_ANN(u) = mean(MC_results(u).Y_MC_ANN < FailureThreshold);

    % GPR failure probability
    Pf_GPR(u) = mean(MC_results(u).Y_MC_GPR < FailureThreshold);

end

%% Display Failure Probability
FailureTable = table( ...
    uncertaintyLevels'*100, ...
    Pf_ANN', Pf_GPR', ...
    'VariableNames',{'Uncertainty_%','Pf_ANN','Pf_GPR'});

disp('--- Failure Probability Comparison ---')
disp(FailureTable)

%% Plot Failure Probability
figure;
plot(uncertaintyLevels*100, Pf_ANN,'-o','LineWidth',2); hold on
plot(uncertaintyLevels*100, Pf_GPR,'--s','LineWidth',2)
xlabel('Input Uncertainty (%)')
ylabel('Failure Probability')
legend('ANN','GPR','Location','northwest')
grid on
title('Failure Probability under Input Uncertainty')

% ==========================================================
% Friedman and Nemenyi Statistical Tests
% ==========================================================

% Use Expected Loss as comparison metric
% Rows: uncertainty levels
% Columns: models (ANN, GPR)

FriedmanData = [ ...
    EL_ANN(1) EL_GPR(1);
    EL_ANN(2) EL_GPR(2);
    EL_ANN(3) EL_GPR(3)];

% Friedman test
[p_friedman, tbl, stats] = friedman(FriedmanData, 1, 'off');

fprintf('\n--- Friedman Test (Expected Loss) ---\n');
fprintf('p-value = %.6f\n', p_friedman);

% Nemenyi post-hoc test (only if Friedman is significant)
if p_friedman < 0.05
    fprintf('\n--- Nemenyi Post-hoc Test ---\n');

    nemenyiResults = multcompare(stats,'CType','nemenyi');

    NemenyiTable = array2table(nemenyiResults, ...
        'VariableNames',{'Model_i','Model_j','LowerCI','MeanDiff','UpperCI','pValue'});

    disp(NemenyiTable)
else
    disp('No significant difference found by Friedman test.');
end

%% ---------------------------------------------------------
% Cohen's d (Effect Size between uncertainty levels)
% ---------------------------------------------------------
pairs = [1 2; 2 3];

for k = 1:size(pairs,1)
    i = pairs(k,1);
    j = pairs(k,2);

    sp_ANN = sqrt((std_ANN(i)^2 + std_ANN(j)^2)/2);
    sp_GPR = sqrt((std_GPR(i)^2 + std_GPR(j)^2)/2);

    Cohen_ANN(k) = abs(mean_ANN(i) - mean_ANN(j)) / sp_ANN;
    Cohen_GPR(k) = abs(mean_GPR(i) - mean_GPR(j)) / sp_GPR;
end
CohenTable = table( ...
    {'±1% vs ±3%'; '±3% vs ±5%'}, ...
    Cohen_ANN', Cohen_GPR', ...
    'VariableNames',{'Comparison','Cohen_d_ANN','Cohen_d_GPR'});

disp('--- Cohen''s d Effect Size ---')
disp(CohenTable)

%% ---------------------------------------------------------
% Results Tables
% ---------------------------------------------------------
ComparisonTable = table( ...
    uncertaintyLevels', ...
    mean_ANN', mean_GPR', ...
    std_ANN', std_GPR', ...
    CV_ANN', CV_GPR', ...
    Robustness_ANN', Robustness_GPR', ...
    'VariableNames',{ ...
    'Uncertainty', ...
    'Mean_ANN','Mean_GPR', ...
    'Std_ANN','Std_GPR', ...
    'CV_ANN','CV_GPR', ...
    'Robustness_ANN','Robustness_GPR'});

fprintf('\n--- ANN vs GPR Statistical Comparison ---\n');
ComparisonTable



%% ---------------------------------------------------------
% Probability Density Comparison Plot
% ---------------------------------------------------------
figure; hold on; box on
colors = lines(length(uncertaintyLevels));

for u = 1:length(uncertaintyLevels)
    [fA,xA] = ksdensity(MC_results(u).Y_MC_ANN);
    plot(xA,fA,'-','LineWidth',2,'Color',colors(u,:))

    [fG,xG] = ksdensity(MC_results(u).Y_MC_GPR);
    plot(xG,fG,'--','LineWidth',2,'Color',colors(u,:))
end

xlabel('MRR')
ylabel('Probability Density')
title('Monte Carlo Output Distributions: ANN vs GPR')
legend('ANN 1%','GPR 1%','ANN 3%','GPR 3%','ANN 5%','GPR 5%')
grid on

%% ---------------------------------------------------------
% Robustness Plots
% ---------------------------------------------------------
figure;
plot(uncertaintyLevels*100, Robustness_ANN,'-o','LineWidth',2); hold on
plot(uncertaintyLevels*100, Robustness_GPR,'--s','LineWidth',2)
xlabel('Input Uncertainty (%)')
ylabel('Robustness Index (Mean / Std)')
legend('ANN','GPR')
grid on
title('Robustness Comparison')

figure;
plot(uncertaintyLevels*100, CV_ANN,'-o','LineWidth',2); hold on
plot(uncertaintyLevels*100, CV_GPR,'--s','LineWidth',2)
xlabel('Input Uncertainty (%)')
ylabel('Coefficient of Variation')
legend('ANN','GPR')
grid on
title('Relative Variability')

%% ---------------------------------------------------------
% Save Results
% ---------------------------------------------------------

save('ANN_GPR_MC_results.mat', ...
     'MC_results', ...
     'mean_ANN','std_ANN','CV_ANN','Robustness_ANN', ...
     'mean_GPR','std_GPR','CV_GPR','Robustness_GPR')


disp('=== Analysis Complete ===')