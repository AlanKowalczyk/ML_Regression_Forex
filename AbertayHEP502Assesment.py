"""
Created on 26 Jan 2024
Last modification 26 Feb 2024 by AK

@author Alan Kowalczyk
"""


import yfinance as yf
import pandas as pd
import pandas_ta as ta
import matplotlib.pyplot as plt
import datetime as dt
import time
import os
import warnings
from sklearn.linear_model import LinearRegression, ElasticNet, Ridge, Lasso, HuberRegressor, LogisticRegression
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, AdaBoostRegressor, BaggingRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBRegressor
import kaggle
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# Ignore all warnings
warnings.filterwarnings("ignore")
#file downloaded from https://www.kaggle.com/datasets/fadysamy1/eurusd-1hforx
file_name = 'EURUSD_1HFORX.csv'


def get_data(file_name):
    """
    get_data - a function which is responsible for getting data from yahoo finance and from file downloaded from kaggle (if no file, then function downloading it via API)
    input:
        file_name - an str - name of file with data
    output:
        df - a dataframe - concactenated data frame from file and from yfinance
    """

    try: 
        if os.path.exists(file_name):
            dff = pd.read_csv(file_name)  
        else: 
            # Get the directory of the current Python script
            current_directory = os.path.dirname(os.path.realpath(__file__))
            #download data from kaggle via API
            kaggle.api.dataset_download_files("fadysamy1/eurusd-1hforx", path = current_directory, unzip = True)
            #read data from file from kaggle
            dff = get_data(file_name)
        
        number_of_rows = len(dff) + 1 #adding 1 as header is not counted in data frame
        print(f"There is a total of {number_of_rows} rows in {file_name}.")
        #creating 'Datetime' from columns 'Date' and 'Time' 
        dff['Datetime'] = pd.to_datetime(dff['DATE'] + ' ' + dff['TIME'])
        #creating dataframe with 2 columns datetime and close
        cols = list(dff.columns.values)
        dff = dff[[cols[-1]] + [cols[6]]]

        #data from yahoo finance
        # Calculate 729 days before today as only 730 days can be downlowaded from yfinance (forex) for 1h timeframe
        start_date = today_date - dt.timedelta(days = 729)
        dfy = yf.download("EURUSD=X", start = start_date, end = today_date, interval = "1h")  
        number_of_rows_2 = len(dfy)
        print(f"There is a total of {number_of_rows_2} rows in downloaded data from yfinance.")
        
        #dropping +00:00 format from yahoo and creating datetime in format matching datetime from file
        dfy.reset_index(inplace = True)
        dfy['Datetime'] = pd.to_datetime(dfy['Datetime'], utc = True).dt.tz_localize(None) 
        #creating dataframe with 2 columns datetime and close
        cols2 = list(dfy.columns.values)
        dfy = dfy[[cols2[0]] + [cols2[4]]]
        #concactenate both datasets
        df = pd.concat([dff, dfy])
        #sort data after contactenating
        df = df.sort_values(by = ['Datetime'])
        #eliminate duplicate datetime (as yfinance and csv file overlap in 2022/2023)
        df = df[~df.duplicated(subset = ['Datetime'], keep = "first")]## ~ is equivalent of !/(not)
        df.reset_index(drop = True, inplace = True)
        #save data frame to csv
        df.to_csv(f"EURUSD_2000_2024_version_{today_date}.csv", index = False)
        
        return df
    
    except FileNotFoundError:
        print(f"There is no such file: {file_name}, check directory and spelling.")
    except Exception as e:
        print(f"An error occurred during data download from Yahoo Finance: {e}")


def info(df):
    """ 
    info - function which is printing information about df (needed for pre-processing of data)
    input:
        df - a dataframe - dataframe with data
    output:
        none
    """
    #droping rows with missind data (NaN)
    df.dropna(inplace = True)
    #printing head and tail of data for visual checking of df
    print(df.head())
    print(df.tail())
    
    #print more info about df 
    print(df.info())
    print(df.describe())
    
    #checking for outliers
    #get a row when occur max value in Close proce
    print(f"max_close = {df.loc[df['Close'].idxmax()]}")
    #get a row when occur min value in Close, as this was not specified in df.describe()
    print(f"min_close = {df.loc[df['Close'].idxmin()]}")
    #creating a plot for visual checks of data
    if not isinstance(df.index, pd.DatetimeIndex):  # Check if index is already DatetimeIndex
        df.set_index(['Datetime'], inplace = True)
    df['Close'].plot(label = "Close Price")
    plt.xlabel("Date")
    plt.ylabel("Price in USD")
    plt.title("EURUSD close bar price all data")
    plt.legend()
    plt.show()


def get_features(df):
    """ 
    get_features - a function which is creating features and adding them to df
    input:
        df - a dataframe - dataframe from which we use data to create features
    output:
        df - a dataframe - dataframe whit additional features
    """
    #adding Simple Moving Acerages based on last 20 and 50 close prices
    df.ta.sma(length = 20, append = True)
    df.ta.sma(length = 50, append = True)
    #adding Moving Average Convergence Divergence
    df.ta.macd(append = True)
    #adding Relative Strengh Index (base=14)
    df.ta.rsi(append = True)
    #adding bollinger bands(20.2)
    df.ta.bbands(append = True)
    
    return df


def split(df):
    """ 
    function which is responsible for splitting and scalling data
    input:
        df - a dataframe - data frame for split
    output:
        X_train, y_train, X_test, y_test, data_test - dataframes - splited and scalled data for training and testing
    """
    #split data 80% train 20% test
    split_par = int(0.8 * len(df))
    data_train = df.iloc[:split_par]
    data_test = df.iloc[split_par:]

    # Define X_train and y_train
    X_train = data_train.drop("Close", axis = "columns")
    y_train = data_train.Close

    # Define X_test and y_test
    X_test = data_test.drop("Close", axis = "columns")
    y_test = data_test.Close
    
    scaler = StandardScaler()

    #fit the scaler in training features
    scaler.fit(X_train)

    #Rescale both sets using the trained scaler
    X_train = scaler.transform(X_train)           
    X_test = scaler.transform(X_test)
     
    return X_train, y_train, X_test, y_test, data_test


def get_parameters_from_json(file_name):   ########write it shorter
    """
    get_parameters_from_json - function to load the best parameters from a JSON file
    input:
        file_name - an str - name of the JSON file to load
    output:
        loaded_parameters - a dict - dictionary containing regressors objects with their respective parameters
    """
    loaded_parameters = {}
    with open(file_name, 'r') as file:
        serialized_parameters = json.load(file)
    for reg_name, params in serialized_parameters.items():
        if reg_name == "Linear Regression":
            regressor = LinearRegression(**params)
        elif reg_name == "Elastic Net":
            regressor = ElasticNet(**params)
        elif reg_name == "Ridge Regression":
            regressor = Ridge(**params)
        elif reg_name == "Lasso Regression":
            regressor = Lasso(**params)
        elif reg_name == "Huber Regression":
            regressor = HuberRegressor(**params)
        elif reg_name == "MLP Regressor":
            regressor = MLPRegressor(**params)
        elif reg_name == "k-NN Regressor":
            regressor = KNeighborsRegressor(**params)
        elif reg_name == "Extra Tree Regressor": 
            regressor = ExtraTreesRegressor(**params)
        elif reg_name == "Random Forest Regressor":
            regressor = RandomForestRegressor(**params)
        elif reg_name == "Gradient Boosting Regressor":
            regressor = GradientBoostingRegressor(**params)
        elif reg_name == "Support Vector Regressor": 
            regressor = SVR(**params)
        elif reg_name == "AdaBoost Regressor":
            regressor = AdaBoostRegressor(**params)
        elif reg_name == "XGBoost Regressor":
            regressor = XGBRegressor(**params)
        elif reg_name == "Bagging Regressor":
            regressor = BaggingRegressor(**params)
        else:
            raise ValueError(f"Unknown regressor type: {reg_name}")
        loaded_parameters[reg_name] = regressor
        
    return loaded_parameters


def calculate_params(regressor, reg_name):
    """ 
    calculate_params - function which is looking for best parameters for performing regression
    input:
        regressor - an actual regressor model to be train
        reg_name - an str - a regressor name
    output:
        a regressor with best parameters founded
    """
    start_time_param = time.time()
    # Define the parameter grid for each regressor
    param_grid = {
    "Linear Regression": {},
    "Elastic Net": {"alpha": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]},
    "Ridge Regression": {"alpha": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]},
    "Lasso Regression": {"alpha": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]},
    "Huber Regression": {"epsilon": [1.0, 1.5, 2.0], "alpha": [0.0001, 0.001, 0.01]},
    "MLP Regressor": {"hidden_layer_sizes": [(50, 50), (100, 100), (100, 50)], "alpha": [0.0001, 0.001, 0.01]},
    "k-NN Regressor": {"n_neighbors": [1, 2, 3, 5, 7, 10]},
    "Extra Tree Regressor": {"n_estimators": [50, 100, 200]},
    "Random Forest Regressor": {"n_estimators": [50, 100, 200]},
    "Gradient Boosting Regressor": {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 0.2]},
    "Support Vector Regressor": {"C": [0.1, 1, 10], "gamma": [1, 0.1, 0.01]},
    "AdaBoost Regressor": {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 0.2]},
    "XGBoost Regressor": {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 0.2], "max_depth": [3, 4, 5]},
    "Bagging Regressor": {"n_estimators": [10, 50, 100]}
    }
    
    #finding best parameters for regressors by R_square
    clf = GridSearchCV(regressor, param_grid[reg_name], scoring = "r2", cv =  3)
    clf.fit(X_train, y_train)
    end_time_param = time.time() - start_time_param
    print(f"Best parameters for {reg_name}: {clf.best_params_} found in {end_time_param} [s]")
    
    return  clf.best_estimator_


def save_parameters_to_json(parameters, file_name):
    """
    save_parameters_to_json - function to save the best parameters to a JSON file
    input:
        parameters - a dict - dictionary containing the best regressor objects with their respective parameters
        file_name - a str - name of the JSON file to save
    output:
        none
    """
    serialized_parameters = {}
    for reg_name, regressor in parameters.items():
        serialized_parameters[reg_name] = regressor.get_params()
    with open(file_name, 'w') as file:
        json.dump(serialized_parameters, file)


def regressor_model(regressor, reg_name):
    """ 
    regressor_model - function which is training all models and evaluate them
    input:
        regressor - an actual regressor model to be train
        reg_name - an str - a regressor name
    Output:
        metadata - a dict - predictions made by model and evaluation of this model, as well as regressor name
    """
    start_time = time.time()
    
    #Train model
    regressor.fit(X_train, y_train)
    
    #Make predictions
    predictions = regressor.predict(X_test)
    end_time = time.time() - start_time
    
    #evaluation of model
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    #for XGBoost label on plot will be just name, without parameters used for calculation
    plot(predictions, reg_name) if reg_name == "XGBoost Regressor" else plot(predictions, regressor)

    metadata = {"Model name": reg_name, "Model": regressor, "MSE": f"{mse:.8f}", "RMSE": rmse, "MAE": mae, "R2": r2, "Time": end_time, "predictions": predictions}
    
    return metadata
    
    
def plot(predictions, reg_name): 
    """ 
    function which is responsible for plotting predictions agains actual data
    input:
        predictions - a numpy.ndarray -  predicted y values
        reg_name - a str - regressor name with actual parameters used for calculation
    output:
        none
    """
    #plotting data
    dates = data_test.index.values
    dates_index = pd.to_datetime(dates)
    start_index = dt.datetime(2024, 2, 19, 0, 0)
    end_index = dt.datetime(2024, 2, 23, 22, 0)
    start_index = dates_index.get_loc(start_index)
    end_index = dates_index.get_loc(end_index)
    
    fig, axs = plt.subplots(2, 1, figsize = (10, 8))  # 2 rows, 1 column, and figsize10,8 to show x-labels
    plt.subplots_adjust(hspace=0.5)
    
    # plot the entire range of data in the first subplot
    axs[0].plot(dates, y_test, color="green", label="Actual data")
    axs[0].plot(dates, predictions, color="red", label=f"Predicted by {reg_name}")
    axs[0].set_xlabel("Date")
    axs[0].set_ylabel("Price in USD")
    axs[0].legend()
    axs[0].set_title("Test on whole datarange")

    # plot the last week of data in the second subplot
    axs[1].plot(dates[start_index:end_index], y_test[start_index:end_index], color="green", label="Actual data")
    axs[1].plot(dates[start_index:end_index], predictions[start_index:end_index], color="red", label=f"Predicted by {reg_name}")
    axs[1].set_xlabel("Date")
    axs[1].set_ylabel("Price in USD")
    axs[1].set_title("Test on last week data only")
    axs[1].legend()
    
    plt.show()
    
    
def get_labels(df):
    """ 
    get_labels - function which is responsible for features engineering and creation of labels for classification
    input:
        df - a dataframe - a dataframe cointains two columns, datetime and close proce
    output:
        df - a dataframe - dataframe with additional features and labels
    """
    #adding Simple Moving Acerages based on last 5 and 15 close prices
    df.ta.sma(length = 5, append = True)
    df.ta.sma(length = 15, append = True)
    #adding Relative Strengh Index (14)
    df.ta.rsi(append = True)
    #adding label
    df['Label'] = "hold"
    df.loc[df['SMA_5'] > df['SMA_15'], 'Label'] = "buy"
    df.loc[df['SMA_5'] < df['SMA_15'], 'Label'] = "sell"
    
    return df


def split_c(df):
    """ 
    slit_c - a function which is responsible for splitting data for classication
    input:
        df - a dataframe - data frame for split
    output:
        X_train, y_train, X_test, y_test, data_test - dataframes - splited data for training and testing in classification
    """
    #split data 80% train 20% test
    split_par = int(0.8 * len(df))
    data_train = df.iloc[:split_par]
    data_test = df.iloc[split_par:]

    # Define X_train and y_train
    X_train = data_train.drop("Label", axis = "columns")
    y_train = data_train.Label

    # Define X_test and y_test
    X_test = data_test.drop("Label", axis = "columns")
    y_test = data_test.Label
     
    return X_train, y_train, X_test, y_test, data_test


def classifier_model(classifier, class_name):
    """ 
    classifier_model - function which is training all models and evaluate them
    input:
        classifier - an actual classifier model to be train
        class_name - an str - a classifier name
    Output:
        metadata - a dict - predictions made by model and evaluation of this model, as well as classifier name
    """
    start_time = time.time()
    
    #Train model
    classifier.fit(X_train_c, y_train_c)
    
    #Make predictions
    predictions = classifier.predict(X_test_c)
    end_time = time.time() - start_time
    
    #Evaluate model
    accuracy = accuracy_score(y_test_c, predictions)
    precision = precision_score(y_test_c, predictions, average='weighted')
    recall = recall_score(y_test_c, predictions, average='weighted')
    f1 = f1_score(y_test_c, predictions, average='weighted')
    
    metadata = {"Model name": class_name, "Model": classifier, "Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1 score": f1, "Time": end_time, "predictions": predictions}
    
    return metadata
    
    
########################################################## reading data from file part (end of declaration of functions)
 
       
today_date = dt.date.today()
#read data from file created today (history up to yesterday)
if os.path.exists(f"EURUSD_2000_2024_version_{today_date}.csv"):
    df = pd.read_csv(f"EURUSD_2000_2024_version_{today_date}.csv")
    df2 = pd.read_csv(f"EURUSD_2000_2024_version_{today_date}.csv")
    #changing column 'datetime' to datetime format 
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df2['Datetime'] = pd.to_datetime(df['Datetime'])
    df.reset_index(drop = True, inplace = True)
    df2.reset_index(drop = True, inplace = True)
else:  
    #getting data from yfinance and from file downloaded from kaggle
    df = get_data(file_name)
    df2 = get_data(file_name)
    df.reset_index(drop = True, inplace = True)
    df2.reset_index(drop = True, inplace = True)
    
#################################################################    Regression part


#Feature engineering for regressions
dfr = get_features(df)

#getting info about outliers, head, tail, NaN, number of columns, numbers of rows, min and max values and plot data for visual inspection for regressions
info(dfr)

#split and define data for training and testing in regressions
X_train, y_train, X_test, y_test, data_test = split(dfr)

#dictionary of regressors   ##make function... shorter code
regressors = {
    "Linear Regression": LinearRegression(),
    "Elastic Net": ElasticNet(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(),
    "Huber Regression": HuberRegressor() ,
    "MLP Regressor": MLPRegressor(),
    "k-NN Regressor": KNeighborsRegressor(),
    "Extra Tree Regressor": ExtraTreesRegressor(),
    "Random Forest Regressor": RandomForestRegressor(),
    "Gradient Boosting Regressor": GradientBoostingRegressor(),
    "Support Vector Regressor": SVR(),
    "AdaBoost Regressor": AdaBoostRegressor(),
    "XGBoost Regressor": XGBRegressor(),
    "Bagging Regressor": BaggingRegressor()
}

# Define the file name with today's date for best parameters calculated today for regressors
file_best = f"best_parameters_{today_date}.json"

if os.path.exists(file_best):
    # Read the data back from the file if today was already calculated best params
    best_parameters = get_parameters_from_json(file_best)
else:
    # Iterate over regressors and perform grid search to find best params
    best_parameters = {}
    for reg_name, regressor in regressors.items():
        best_parameters[reg_name] = calculate_params(regressor, reg_name)
    #save best parameters to file
    save_parameters_to_json(best_parameters, file_best)

# Train each model using the best parameters regression part
results = []
for reg_name, regressor in best_parameters.items():
    results.append(regressor_model(regressor, reg_name))

#printing results of evaluation of regressors
cols = ['Model name', 'MSE', 'RMSE', 'MAE', 'R2', 'Time']
results = pd.DataFrame(results)
print(results[cols].sort_values(by = "R2", ascending = False))


#############################################################        Classification part


#Feature engineering and creating labels for classification
dfc = get_labels(df2)

#getting info about outliers, head, tail, NaN, number of columns, numbers of rows, min and max values and plot data for visual inspection for classification
info(dfc)

#split and define data for training and testing in clasification
X_train_c, y_train_c, X_test_c, y_test_c, data_test_c = split_c(dfc)

#dictionary of classifiers #######make fuctoin, shorter code
classifiers = {
    "Logistic Regressor": LogisticRegression(),
    "Decission Tree Classifier": DecisionTreeClassifier(),
    "Random Forest Classifier": RandomForestClassifier(),
    "k-NN Classifier": KNeighborsClassifier(),
    "Support Vector Classifier": SVC(),
    "MLP Classifier": MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000)
}

#train and evaluate each classifier model
results_c = []
for class_name, classifier in classifiers.items():
    results_c.append(classifier_model(classifier, class_name))

#printing results of evaluation of classifiers
cols = ['Model name', 'Accuracy', 'Precision', 'Recall', 'F1 score', 'Time']
results_c = pd.DataFrame(results_c)
print(results_c[cols].sort_values(by = "F1 score", ascending = False))
