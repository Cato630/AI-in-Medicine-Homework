% Load dataset
data = readtable('GCL.csv');

% Separate features (columns A–AA) and labels (column AB)
X = data{:, 1:27};   % Features
Y = data{:, 28};     % Labels (0, 1, or 2)

% Train KNN with k = 5
Mdl = fitcknn(X, Y, 'NumNeighbors', 5);

% Perform 5-fold cross-validation for evaluation
cvMdl = crossval(Mdl, 'KFold', 5);
predicted = kfoldPredict(cvMdl);

% Calculate the confusion matrix
confMat = confusionmat(Y, predicted);

% Display results
disp('Confusion Matrix (K = 5):');
disp(array2table(confMat, ...
    'VariableNames', strcat("Pred_", string(unique(Y))), ...
    'RowNames', strcat("True_", string(unique(Y)))));

% Compute accuracy
accuracy = sum(diag(confMat)) / sum(confMat(:));
fprintf('Overall Accuracy: %.2f%%\n', accuracy * 100);
