% Load data
data = readtable('hw4p1.csv');

Age = data.Age;
BMI = data.BMI;
SBP = data.SBP;

% Design matrix (include intercept term)
X = [ones(length(Age),1), Age, BMI];

% Estimate regression coefficients using least squares
beta = (X' * X) \ (X' * SBP);

% Predictions
y_pred = X * beta;

% Errors
errors = SBP - y_pred;

% Metrics
SE  = sum(errors);
SAE = sum(abs(errors));
SSE = sum(errors.^2);
MSE = mean(errors.^2);

% Display results
fprintf('Estimated Coefficients (beta):\n');
disp(beta);

fprintf('Sum of Errors (SE): %.4f\n', SE);
fprintf('Sum of Absolute Errors (SAE): %.4f\n', SAE);
fprintf('Sum of Squared Errors (SSE): %.4f\n', SSE);
fprintf('Mean Squared Error (MSE): %.4f\n', MSE);
