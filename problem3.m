% Logistic Regression Probability Prediction

% Coefficients
beta0 = -8;
beta1 = 0.07;
beta2 = 0.15;
beta3 = -0.2;

% Patient data
Age = 50;                % years
BMI = 28;                % kg/m^2
Exercise = 3;            % hours per week

% Step 1: Compute linear combination
z = beta0 + beta1*Age + beta2*BMI + beta3*Exercise;

% Step 2: Apply logistic function
p = 1 / (1 + exp(-z));

% Display results
fprintf("Log-odds (z) = %.4f\n", z);
fprintf("Predicted probability of diabetes = %.4f (%.2f%%)\n", p, p*100);
