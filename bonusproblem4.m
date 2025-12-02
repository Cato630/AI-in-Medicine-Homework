% Logistic Regression on CSV Data
% Model: log(p/(1-p)) = β0 + β1*Age + β2*BMI + β3*Physical Activity

% Step 1: Load the data
data = readtable('patients_data.csv');

% Step 2: Define predictors
X = [data.Age, data.BMI, data.Physical_Activity];

% Step 3: Define response variable (0/1)
y = data.Hypertension;

% Step 4: Fit logistic regression
% mnrfit expects 1/2 for binary response, so add 1
B = mnrfit(X, y+1);

% Step 5: Compute predicted probabilities for all patients
p_all = mnrval(B, X);

% Step 6: Create output table with actual vs predicted
outputTable = table(data.Patient, data.Age, data.BMI, data.Physical_Activity, ...
    y, p_all(:,2), 'VariableNames', ...
    {'Patient','Age','BMI','Activity','Actual','PredictedProb'});

% Step 7: Display results
disp(outputTable);

% Step 8 (optional): Save results to CSV
writetable(outputTable, 'predicted_probabilities.csv');
