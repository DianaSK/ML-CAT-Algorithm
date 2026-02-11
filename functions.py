import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from scipy import stats
from matplotlib import pyplot as plt
from collections import Counter

def Margin_Accuracy (label, predicted, margin):
    label = np.array(label)
    predicted = np.array(predicted)
    A = predicted - label
    B = np.where(abs(A) <= margin, 1, 0)
    x = np.mean(B)
    return x

def dist_Accuracy (label, predicted):
    label = np.array(label)
    predicted = np.array(predicted)
    A = abs(predicted - label)
    B = 1 - A/423
    x = np.mean(B)
    return x

def MSE_Accuracy (label, predicted):
    label = np.array(label)
    predicted = np.array(predicted)
    A = abs(predicted - label)**2
    # plt.figure()
    # plt.hist(abs(predicted - label))#,[*range(10, 100,10)])
    B = 1 - A/(423**1.5)
    x = np.mean(B)
    return x, np.mean(abs(predicted - label))

def CorrCoef (label, predicted):
    label = np.array(label)
    predicted = np.array(predicted)
    c_label = pd.Series(label.flatten())
    c_predicted = pd.Series(predicted.flatten())
    corr = c_label.corr(c_predicted)
    return corr

def mean_confidence_interval(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a.flatten())
    m = a.mean()
    se = stats.sem(a, axis=None)
    h = se * stats.t.ppf((1 + confidence) / 2., n-1)
    return m, m-h, m+h

def CalcConfidence(forest, X_test):
    for tree in forest:
        var_tree = tree.tree_.impurity[tree.apply([X_test])]

    pred = np.array([tree.predict([X_test]) for tree in forest]).T
    mean = pred.mean(axis=1)
    var = pred.var(axis=1)
    return var

def MajorityPrediction(forest, X_test):
    pred = np.array([tree.predict([X_test]) for tree in forest]).T

    pred = np.round(np.array(pred)).tolist()[0]

    c = Counter(pred)
    value, count = c.most_common()[0]
    num = 0
    value = 0
    for i in range(len(c)):
        if c.most_common()[i][1] == count:
            value += c.most_common()[i][0]
            num += 1
        else:
            break
    prediction = value / num
    return prediction

def MedianPrediction(forest, X_test):
    pred = np.array([tree.predict([X_test]) for tree in forest]).T
    return np.median(pred)

def TenMajorityPrediction(forest, X_test):
    pred = np.array([tree.predict([X_test]) for tree in forest]).T
    round10pred = np.round(pred/10)*10
    round10pred = np.round(np.array(round10pred)).tolist()[0]
    # pred = np.round(np.array(pred)).tolist()[0]
    c = Counter(round10pred)
    value, count = c.most_common()[0]
    pred = pred-value
    preds = pred[abs(pred)<=5]
    return value+np.mean(preds)



def forest_preds_std(forest, X_test):
    preds = np.array([tree.predict(X_test) for tree in forest]).T
    return np.std(preds)
