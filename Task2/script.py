import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from calendar import monthrange

### Task 1
startMonths = 10 + 12 * 20  # October 2020

def dateToMonths(dates: np.ndarray) -> np.ndarray:
    '''
    Convert a numpy array of dates in the format 'MM/DD/YY' to the number of months since Oct 2020.
    '''
    months = np.array([int(date.split('/')[0]) for date in dates])
    years = np.array([int(date.split('/')[2]) for date in dates])
    monthsNum = months + 12 * years
    monthsNum -= startMonths
    return monthsNum

def monthsToDate(monthsNum: np.ndarray) -> np.ndarray:
    '''
    Convert a numpy array of the number of months since Oct 2020 to a date in the format 'MM/DD/YY'.
    '''
    monthsNum += startMonths
    years = monthsNum // 12
    months = monthsNum % 12
    months = np.where(months == 0, 12, months)  # Adjust for December
    # Calculate the last day of each month
    days = [monthrange(2000 + year, month)[1] for month, year in zip(months, years)]
    return np.array([f'{month:02d}/{day:02d}/{year}' for month, year, day in zip(months, years, days)])

# Import data
data = np.genfromtxt('JPMorganTest/Task 1/data.txt', delimiter=',', dtype=str)
dates = dateToMonths(data[1:, 0])
prices = data[1:, 1].astype(float)

# Hypothesis: prices can be modeled as a combination of a sine wave and a linear trend
def fit_fct(x, a, b, c, d, e):
    return a * np.sin(b * x + c) + d * x + e

# Estimate the parameters a, b, c, d, e for fit_fct
fit = curve_fit(fit_fct, dates, prices, p0=[1, .5, 1, 1, 1])
# print(f'Fit parameters: {fit[0]}')

# New data according to the model
x_fit = np.linspace(min(dates), max(dates), 1000)
y_fit = fit_fct(x_fit, *fit[0])

# Function to get price for a specific date
def priceFunctionDate(date: str) -> float:
    '''
    input: date in the format 'MM/DD/YY'
    output: (date_num, price) where date_num is the data in months from Oct 2020
    '''
    month = int(date.split('/')[0])
    year = int(date.split('/')[2])
    date_num = month + 12 * year
    date_num -= startMonths
    return date_num, fit_fct(date_num, *fit[0])

# Visualization
def visualizeData():
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(dates, prices, '.', label='data')
    ax.plot(x_fit, y_fit, label='fit', linestyle='-')
    ax.set_xticks(np.arange(len(dates)))
    labels = monthsToDate(dates)
    ax.set_xticklabels(labels, rotation=90)
    ax.set_xlabel('Dates')
    ax.set_ylabel('Price in au')
    ax.legend()
    fig.tight_layout()
    fig.savefig('JPMorganTest/Task 1/plots/plot.png')
    plt.show()

### Task 2
def priceFunctionMonth(month: int) -> float:
    '''
    input: month as months since Oct 2020 as an integer
    output: (date_num, price) where date_num is the data in months from Oct 2020
    '''
    return fit_fct(month, *fit[0])

def contractPricing(injectionDates: list, withdrawalDates: list, injectionVolumes: list, withdrawalVolumes: list, injectionWithdrawalFee: float, maxVolume: float, storageCost: float):
    '''
    input:  injectionDates: list of injection dates in 'MM/DD/YY' format
            withdrawalDates: list of withdrawal dates in 'MM/DD/YY' format
            injectionVolumes: list of injection volumes in million units
            withdrawalVolumes: list of withdrawal volumes in million units
            injectionWithdrawalFee: float in million dollars per million units
            maxVolume: float in million units
            storageCost: float in million dollars per month and million units
    output: totalCost: float in million dollars
    '''
    injectionVolumes = np.array(injectionVolumes)
    withdrawalVolumes = np.array(withdrawalVolumes)

    # Validate inputs
    if len(injectionDates) != len(injectionVolumes) and len(withdrawalDates) != len(withdrawalVolumes):
        raise ValueError("Lengths of injection and withdrawal dates/volumes must match.")
    if sum(abs(injectionVolumes)) != sum(abs(withdrawalVolumes)):
        raise ValueError("Total injection volume must equal total withdrawal volume.")

    # Create list of all dates in months from October 2020 and volumes, both sorted by date
    datesAll = np.append(dateToMonths(np.array(injectionDates)),dateToMonths(np.array(withdrawalDates)))
    datesArgs = np.argsort(datesAll)
    volumesAll = np.append(injectionVolumes, -np.abs(withdrawalVolumes))
    monthsAllSorted = datesAll[datesArgs]
    volumesAllSorted = volumesAll[datesArgs]

    # Validate cumulative volumes
    if np.any(np.cumsum(volumesAllSorted) < 0) or np.any(np.cumsum(volumesAllSorted) > maxVolume):
        raise ValueError("Cumulative volume cannot be negative or exceed maximum limit.")

    # Calculate the total cost for each contract
    value = 0.0
    volume = 0.0
    startMonth = monthsAllSorted[0]
    for idx, month in enumerate(monthsAllSorted):
        # Calculate current volume
        previousVolume = volume
        volume += volumesAllSorted[idx]

        # Calculate the cost for this contract
        storageTimeperiod = month - 1 - monthsAllSorted[idx - 1] if month != startMonth else 0
        cost = injectionWithdrawalFee * abs(volumesAllSorted[idx]) + storageCost * previousVolume * storageTimeperiod
        value += -volumesAllSorted[idx]*priceFunctionMonth(month) - cost

        print(month, volumesAllSorted[idx], priceFunctionMonth(month), cost, storageTimeperiod)

    return value

if __name__ == '__main__':
    print(contractPricing(
        injectionDates=['12/31/20', '01/31/22', '12/31/18'],
        withdrawalDates=['07/31/21', '08/31/23', '07/31/19'],
        injectionVolumes=[100, 200, 50],
        withdrawalVolumes=[100, 200, 50],
        injectionWithdrawalFee=0.05,
        maxVolume=500,
        storageCost=0.1
    ))