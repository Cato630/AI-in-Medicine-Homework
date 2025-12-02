
% Load dataset
data = readtable('hw5p1.csv');

% Features: Age, BMI, SBP
X = data{:, {'Age', 'BMI', 'SBP'}};

% Labels: Condition (0 = no condition, 1 = condition)
Y = data.Condition;

% Create KNN classifier (k=3)
Mdl = fitcknn(X, Y, 'NumNeighbors', 3);

% Perform 5-fold cross-validation
cvMdl = crossval(Mdl, 'KFold', 5);

% Predict labels for each fold
predictedLabels = kfoldPredict(cvMdl);

% Compute overall accuracy
overallAccuracy = sum(predictedLabels == Y) / numel(Y);
fprintf('Overall 5-Fold Cross-Validation Accuracy: %.2f%%\n', overallAccuracy*100);

% ------------------------
% Per-fold accuracy
% ------------------------
numFolds = cvMdl.KFold;
fprintf('\nPer-Fold Accuracy:\n');
for k = 1:numFolds
    % Indices for test data in fold k
    testIdx = cvMdl.Partition.test(k);
    
    % Accuracy for this fold
    foldAccuracy = sum(predictedLabels(testIdx) == Y(testIdx)) / sum(testIdx);
    fprintf('  Fold %d: %.2f%%\n', k, foldAccuracy*100);
end

