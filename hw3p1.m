"Risk Score=β0+β1×Age+β2×Cholesterol Level+β3×Smoking Status"

% Define the coefficients
beta0 = -5; % Intercept
beta1 = 0.1; % Coefficient for Age
beta2 = 0.05; % Coefficient for Cholesterol Level
beta3 = 2; % Coefficient for Smoking Status
age = 55;
cholesterol = 220;
smokingStatus = 1; % 1 for smoker, 0 for non-smoker
riskScore = beta0 + beta1 * age + beta2 * cholesterol + beta3 * smokingStatus;
disp(['Calculated Risk Score: ', num2str(riskScore)])
