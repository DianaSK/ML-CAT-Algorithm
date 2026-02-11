import pandas as pd
from joblib import Parallel, delayed
from dataFunctions import *
from model import *
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR


import time



def choose_next_wordp(sample, remained, selected, scores, df, ):
    '''

    given a list of selected, and remained words
    next word <- the word that gives the highest accuracy on a set of words that are similar to
                words used by the sample thus far in scores values
    '''

    size = len(df) * 0.6 # similar samples set size
    test_size = int(size * 0.3)
    train_size = int(size * 0.7)

    included = True # flag=True: test set included in train set.


    ####initiatings
    current_set, current_scores = list(selected),list(scores)

    # Train & Test
    X = get_features_DataFrame(df, current_set)
    _test, test_label, test_indexes, _train, train_label, train_indexes, neighbors_Dist = train_test_closest_samples(X, current_scores, test_size,
                                                                                      train_size, included)
    from joblib import Parallel, delayed, parallel_backend

    with parallel_backend('threading'):
        results = Parallel(n_jobs=-1)(
            delayed(parallel_choose_next_word)(word, selected, df, _test, _train, test_indexes, train_indexes,
                                               train_label, test_label, neighbors_Dist) for word in remained)

    mse, next_word, reg, neigh_acc = min(results)


    return neigh_acc, mse, next_word,reg

def parallel_choose_next_word(word, selected, df,_test,_train,test_indexes,train_indexes,train_label,test_label,neighbors_Dist):

    current_set = list(selected)  # selected.copy() #Current working set if we choose to add "word" to selected set.
    current_set.append(word)

    test = _test.copy()
    train = _train.copy()

    test[df.columns[word - 1]] = df.iloc[test_indexes, word - 1]
    train[df.columns[word - 1]] = df.iloc[train_indexes, word - 1]
    if label== 'produced':
        if model =='RF':
            reg = RandomForestRegressor(bootstrap=True, max_depth=10, max_features='log2', min_samples_leaf=1, min_samples_split=2,n_estimators=300)
        elif model=='SVR':
            reg = SVR (C=100, epsilon=0.5, gamma='auto', kernel='rbf')
        else:
            from sklearn.tree import DecisionTreeRegressor
            reg = DecisionTreeRegressor( max_depth=7, max_features='log2', min_samples_leaf=1, min_samples_split=2)

    else:
        if model =='RF':
            reg = RandomForestRegressor(bootstrap=True, max_depth=None, max_features='log2', min_samples_leaf=1, min_samples_split=2,n_estimators=200)
        elif model == 'SVR':
            reg = SVR (C=10, epsilon=0.5, gamma='scale', kernel='rbf')
        else:
            from sklearn.tree import DecisionTreeRegressor
            reg = DecisionTreeRegressor(max_depth=7, max_features='log2', min_samples_leaf=1, min_samples_split=2)

    reg.fit(train, train_label)

    test_set_pred = reg.predict(test)
    test_set_label = test_label

    mar_acc = Margin_Accuracy(test_set_label, test_set_pred, margin=40)
    next_word = word

    mse = ((test_set_pred-test_set_label)**2).mean()

    return mse, next_word, reg,mar_acc



######### Call and build the model
import warnings
warnings.filterwarnings("ignore")
start = time.time()

model = 'SVR' # choose ML model: "SVR" or "RF"
label = 'produced' # choose label: "produced" or "understood"
path = '...' # define path to datasets directory

# read and define the initial word/s
if label=='produced':
    df = pd.read_csv(f'{path}---Words {label.capitalize()}.csv',encoding="ISO-8859-8", index_col=0)
    initial_words = [1]
else:
    df = pd.read_csv(f'{path}---Words {label.capitalize()}.csv',encoding="ISO-8859-8", index_col=0)
    initial_words = [2]


# choose the name of the results file
fileName = f'MLCAT {model} - {label}'

# run the MLCAT algorithm
LOO_MLCAT(df, initial_words,choose_next_wordp, fileName, indexes=[])

print('Time:', (time.time()-start)/60.0)
print("End")