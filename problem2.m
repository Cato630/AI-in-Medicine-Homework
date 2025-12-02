% Load data
data = readmatrix("Problem2patientdata.csv");  

Age = data(:,2);
BMI = data(:,3);
Exercise = data(:,4);
FBS = data(:,5);

% Design matrix with intercept
X = [ones(size(Age)), Age, BMI, Exercise];

% Normal equation: beta = (X'X)^(-1) X'Y
beta = inv(X' * X) * (X' * FBS);

% Show coefficients
fprintf("FBS = %.2f + %.2f*Age + %.2f*BMI + %.2f*Exercise\n", ...
    beta(1), beta(2), beta(3), beta(4));

% Predictions
predicted_FBS = X * beta;

% Compare actual vs predicted (first 10 rows)
disp(table(FBS(1:30), predicted_FBS(1:30)));
