% Load the dataset
data = readtable('GCL.csv');

% Separate features and labels
X = data{:, 1:27};   % Columns A:AA
Y = data{:, 28};     % Column AB (labels: 0, 1, or 2)

% Train KNN (k=3)
Mdl = fitcknn(X, Y, 'NumNeighbors', 3);

% 5-fold cross-validation
cvMdl = crossval(Mdl, 'KFold', 5);
predicted = kfoldPredict(cvMdl);

% Confusion matrix
confMat = confusionmat(Y, predicted);

% Compute overall accuracy
accuracy = sum(diag(confMat)) / sum(confMat(:));

% Compute per-class sensitivity and specificity
nClasses = size(confMat, 1);
sensitivity = zeros(nClasses, 1);
specificity = zeros(nClasses, 1);

for i = 1:nClasses
    TP = confMat(i,i);
    FN = sum(confMat(i,:)) - TP;
    FP = sum(confMat(:,i)) - TP;
    TN = sum(confMat(:)) - TP - FN - FP;
    sensitivity(i) = TP / (TP + FN);
    specificity(i) = TN / (TN + FP);
end

% Display results
fprintf('KNN (k = 3) Multiclass Results:\n');
fprintf('----------------------------------\n');
fprintf('Accuracy: %.2f%%\n', accuracy * 100);
for i = 1:nClasses
    fprintf('Class %d - Sensitivity: %.2f%% | Specificity: %.2f%%\n', ...
        i-1, sensitivity(i) * 100, specificity(i) * 100);
end
