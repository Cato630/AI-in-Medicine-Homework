% Load data
data = readtable('hw4p2.csv');

folds = unique(data.Folds);

% Initialize metrics
SE_all  = zeros(length(folds),1);
SAE_all = zeros(length(folds),1);
SSE_all = zeros(length(folds),1);
MSE_all = zeros(length(folds),1);

for i = 1:length(folds)
    % Split into train and test
    trainData = data(data.Folds ~= folds(i), :);
    testData  = data(data.Folds == folds(i), :);

    % Design matrices
    X_train = [ones(height(trainData),1), trainData.Age, trainData.BMI];
    y_train = trainData.SBP;

    X_test = [ones(height(testData),1), testData.Age, testData.BMI];
    y_test = testData.SBP;

    % Fit regression (least squares)
    beta = (X_train' * X_train) \ (X_train' * y_train);

    % Predictions
    y_pred = X_test * beta;

    % Errors
    errors = y_test - y_pred;

    % Metrics for this fold
    SE_all(i)  = sum(errors);
    SAE_all(i) = sum(abs(errors));
    SSE_all(i) = sum(errors.^2);
    MSE_all(i) = mean(errors.^2);

    % Show results for this fold
    fprintf('\nFold %d Results:\n', folds(i));
    fprintf('  Coefficients: β0 = %.4f, β1 = %.4f, β2 = %.4f\n', beta(1), beta(2), beta(3));
    fprintf('  Sum of Errors (SE): %.4f\n', SE_all(i));
    fprintf('  Sum of Absolute Errors (SAE): %.4f\n', SAE_all(i));
    fprintf('  Sum of Squared Errors (SSE): %.4f\n', SSE_all(i));
    fprintf('  Mean Squared Error (MSE): %.4f\n', MSE_all(i));
end

% Average metrics across folds
SE  = mean(SE_all);
SAE = mean(SAE_all);
SSE = mean(SSE_all);
MSE = mean(MSE_all);

fprintf('\nCross-Validation Results:\n');
fprintf('Average Sum of Errors (SE): %.4f\n', SE);
fprintf('Average Sum of Absolute Errors (SAE): %.4f\n', SAE);
fprintf('Average Sum of Squared Errors (SSE): %.4f\n', SSE);
fprintf('Average Mean Squared Error (MSE): %.4f\n', MSE);
