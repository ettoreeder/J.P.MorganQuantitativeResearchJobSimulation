import numpy as np
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import scipy.optimize as scopt

### Task 3
# Import data
data = np.genfromtxt('JPMorganTest/Task3/data.txt', delimiter=',', dtype=str)[1:, :].T
customer_id,credit_lines_outstanding,loan_amt_outstanding,total_debt_outstanding,income,years_employed,fico_score,default = data

# Convert relevant columns to float for plotting
credit_lines_outstanding = credit_lines_outstanding.astype(float)
loan_amt_outstanding = loan_amt_outstanding.astype(float)
total_debt_outstanding = total_debt_outstanding.astype(float)
income = income.astype(float)
years_employed = years_employed.astype(float)
fico_score = fico_score.astype(float)
default = default.astype(int)

### Use partial linear regression (PLS), as its a supervised machine learning method aiming to maximize the covariance of the input and target data by transforming the data into an optimized space.

# Prepare features and target
X = np.column_stack([
    credit_lines_outstanding,
    loan_amt_outstanding,
    total_debt_outstanding,
    income,
    years_employed,
    fico_score
])
y = default

# Split data
fracTrain = 0.8
fracTest = 1 - fracTrain

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=fracTrain, random_state=42)

# Function to perform cross-validation: Tool to avoid overfitting
def crossValidation(X, Y, nComponents):
    nGroups = 5
    if X.shape[0] != Y.shape[0]:
        raise ValueError("Shapes of X and Y do not match.")
    
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    predictedYList = []
    trueYList = []
    for i in range(nGroups):
        testIndices = indices[i::nGroups]
        trainIndices = np.setdiff1d(indices, testIndices)

        pls = PLSRegression(n_components=nComponents)

        X_train, X_test = X[trainIndices], X[testIndices]
        Y_train, Y_test = Y[trainIndices], Y[testIndices]

        pls.fit(X_train, Y_train)
        Y_pred = pls.predict(X_test)

        predictedYList.append(Y_pred)
        trueYList.append(Y_test)

    predictedY = np.array(predictedYList)
    trueY = np.array(trueYList)

    return predictedY, trueY

# Calculate accuracy metrics
def accuracy(Y_true, Y_pred):
    if Y_true.shape != Y_pred.shape:
        raise ValueError("Shapes of true and predicted values do not match.")
    
    unique_values = np.unique(Y_true)
    Y_pred_rounded = np.array([[unique_values[np.argmin(np.abs(unique_values - p))] for p in pred] for pred in Y_pred])
    absoluteMatches = np.array(np.all(Y_true == Y_pred_rounded, axis=1), dtype=int)
    absoluteMatchesPercent = np.mean(absoluteMatches)*100

    matches = np.isclose(Y_true, Y_pred, atol=2)
    matchesPercent = np.mean(matches)*100

    stdFromTarget = np.sqrt(np.mean(np.square(Y_true - Y_pred).flatten()))
    std = np.std(Y_pred.flatten(), axis=0)

    return absoluteMatchesPercent, matchesPercent, stdFromTarget, std

stdFromTarget_list = []
stdErrors_list = []
n_TcomponentsList = list(range(1, 7))
for n_Tcomponents in n_TcomponentsList:
    predictedY, trueY = crossValidation(X_train, y_train, n_Tcomponents)
    absoluteMatchesPercent, matchesPercent, stdFromTarget, stdError = accuracy(trueY, predictedY)
    stdFromTarget_list.append(stdFromTarget)
    stdErrors_list.append(stdError)

# Trade-off between highest accuracy (stdFromTarget_list) of predicted values and lowest overfitting (stdErrors_list)
idealCurve = (np.array(stdFromTarget_list) + np.array(stdErrors_list))/2
best_n_Tcomponents = n_TcomponentsList[np.argmin(idealCurve)]

# Fit PLS regression
pls = PLSRegression(n_components=best_n_Tcomponents)
pls.fit(X_train, y_train)

# Predict
y_pred = pls.predict(X_test)

def visualizeAccuracyMetrics():
    # Visualize accuracy metrics
    fig, axs = plt.subplots(2, 1, figsize=(10, 8))
    axs[0].hist(y_test-y_pred, bins=100, alpha=0.5)
    axs[0].set_ylim(*axs[0].get_ylim())
    axs[0].vlines([-.5,.5], *axs[0].get_ylim(), color='red', linestyle='--')
    axs[1].hist(np.round(y_test-y_pred, 0), bins=100, alpha=0.5)
    axs[0].set_title('Histogram of Differences (Expected - Predicted) of test run, std: {:.2f} %'.format(np.std(y_test-y_pred)*100))
    axs[1].set_title(f'Histogram of Rounded Differences (Expected - Predicted) of test run, {np.sum(np.round(y_test-y_pred, 0)!=0)/2000*100:.2f} % off')
    axs[0].set_xlabel('Difference')
    axs[1].set_xlabel('Rounded Difference')
    axs[0].set_ylabel('Occurrence')
    axs[1].set_ylabel('Occurrence')
    axs[1].set_yscale('log')
    axs[0].set_xlim(-.7, .7)
    axs[0].set_xticks(np.arange(-.6, .7, 0.1))
    axs[1].set_xticks(np.arange(-1, 1.1, 1.))

    fig.tight_layout()
    # fig.savefig('JPMorganTest/Task3/plots/hist.svg')
    plt.show()

def expectedLoss(credit_lines_outstanding, loan_amt_outstanding, total_debt_outstanding, income, years_employed, fico_score):
    PD = pls.predict(np.array([credit_lines_outstanding, loan_amt_outstanding, total_debt_outstanding, income, years_employed, fico_score]).reshape(1, -1)).flatten()[0]
    PD = np.clip(PD, 0, 1)
    recoveryRate = .1
    expected_loss = PD * recoveryRate * loan_amt_outstanding

    return expected_loss

if __name__ == '__main__':
    # visualizeAccuracyMetrics()
    params1 = [0,5221.545193,3915.471226,78039.38546,5,605] # no default
    params2 = [5,1958.928726,8228.75252,26648.43525,2,572] # default
    print('Expected loss for params1:', expectedLoss(*params1))
    print('Expected loss for params2:', expectedLoss(*params2))