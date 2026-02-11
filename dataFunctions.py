import numpy as np
import pandas as pd

def get_features_DataFrame(df, features,numOfLabels=1):
    '''
    given a data frame and a list of features (numbers that illustrate its position(index)), the function returns
    the scores of the features in all samples.
    features = [2,1,4]
    return val->list of the scores of second, first, and fourth feature of each sample in the data frame.
    '''
    dataFrame = df.copy()
    Labels_col = np.arange(len(df.columns) - numOfLabels,len(df.columns))
    features = np.array(features) - 1
    features = np.append(features, Labels_col)
    dataFrame = dataFrame.iloc[:, features]
    return dataFrame

def train_test_closest_samples(df, scores, test_size, train_size, included=False):
    '''
    given a data frame, list of features, scores ,and number. the function will return the closest "number" samples
    according to the scores of the features and their distance from the given scores (MSE).

    Parameters:
        included: is the test samples included in the train samples?

    Return Values:
        test - scores of closest samples (of size test_size).
        test_label - labels of closest samples.
        train - scores of closest train_size samples (include / don't the test set).
        train_label - labels of the train samples.
    '''

    scores_df = df.copy()
    # label = scores_df['Words Understood']
    label = scores_df[scores_df.columns[-1]]
    # scores_df = scores_df.drop(['Words Understood'], axis=1)
    scores_df = scores_df.drop([scores_df.columns[-1]], axis=1)

    # calculate MSE between scores of given sample and the rest.
    MSEs = []
    for i in range(0, len(df)):
        row = (scores_df.iloc[i]).to_numpy()
        MSEs.append([i, sum((row - scores) ** 2)])

    # Sort according to MSE key
    MSEs.sort(key=lambda x: x[1])
    MSEs = pd.DataFrame(MSEs)

    close_indexes = range(test_size)
    if included:
        other = range(train_size+test_size)
    else:
        other = range(test_size, train_size+test_size)

    test_indexes = MSEs.iloc[close_indexes, 0]  # MSE indexes
    test_indexes = test_indexes.values  # indexes in data frame
    test_scores = scores_df.iloc[test_indexes, :]
    test_label = label.iloc[test_indexes]
    neighbors_MSE = MSEs.iloc[close_indexes, 1]

    train_indexes = MSEs.iloc[other, 0]
    train_indexes = train_indexes.values
    train_scores = scores_df.iloc[train_indexes, :]
    train_label = label.iloc[train_indexes]

    return test_scores, test_label, test_indexes, train_scores, train_label,train_indexes, neighbors_MSE


def train_test_closest_samples_2l(df, scores, test_size, train_size, included=False):
    '''
    given a data frame, list of features, scores ,and number. the function will return the closest "number" samples
    according to the scores of the features and their distance from the given scores (MSE).

    Parameters:
        included: is the test samples included in the train samples?

    Return Values:
        test - scores of closest samples (of size test_size).
        test_label - labels of closest samples.
        train - scores of closest train_size samples (include / don't the test set).
        train_label - labels of the train samples.
    '''

    scores_df = df.copy()
    labels= scores_df.columns[-2:]
    label = scores_df[labels]
    scores_df = scores_df.drop(labels, axis=1)

    # calculate MSE between scores of given sample and the rest.
    MSEs = []
    for i in range(0, len(df)):
        row = (scores_df.iloc[i]).to_numpy()
        if np.shape(row)[0]==3:
            print("")
        MSEs.append([i, sum((row - scores) ** 2)])

    # Sort according to MSE key
    MSEs.sort(key=lambda x: x[1])
    MSEs = pd.DataFrame(MSEs)

    close_indexes = range(test_size)
    if included:
        other = range(train_size)
    else:
        other = range(test_size, train_size)

    test_indexes = MSEs.iloc[close_indexes, 0]  # MSE indexes
    test_indexes = test_indexes.values  # indexes in data frame
    test_scores = scores_df.iloc[test_indexes, :]
    test_label = label.iloc[test_indexes]
    neighbors_MSE = MSEs.iloc[close_indexes, 1]

    train_indexes = MSEs.iloc[other, 0]
    train_indexes = train_indexes.values
    train_scores = scores_df.iloc[train_indexes, :]
    train_label = label.iloc[train_indexes]

    return test_scores, test_label, train_scores, train_label, neighbors_MSE

#_____________Other Function__________________
def test_fifty_closest_samples(df, scores, included=False):
    '''
    -> the test is the closest min set.
        * MSE is the scores MSE (we don't use the label)- (MSE = distance)
        1. from MSE <= 0: 
        2. add samples with MSE = 0 
        3. if the size of test set is bigger than a 50 (~5%), end.
        4. otherwise, redo with MSE++.
    '''

    scores_df = df.copy()
    label = scores_df['Words Understood']
    scores_df = scores_df.drop(['Words Understood'], axis=1)

    # calculate MSE between scores of given sample and the rest.
    MSEs = []
    for i in range(0, len(df)):
        row = (scores_df.iloc[i]).to_numpy()
        MSEs.append([i, sum((row - scores) ** 2)])

    # Sort according to MSE key
    MSEs.sort(key=lambda x: x[1])
    MSEs = pd.DataFrame(MSEs)

    mseTH=0
    test_indexes = [row[0] for index, row in MSEs.iterrows() if row[1]<=mseTH]
    neighbors_MSE = [row[1] for index, row in MSEs.iterrows() if row[1] <= mseTH]

    while len(test_indexes)<50:
        mseTH+=1
        test_indexes = [row[0] for index, row in MSEs.iterrows() if row[1] <= mseTH]
        neighbors_MSE = [row[1] for index, row in MSEs.iterrows() if row[1] <= mseTH]
    test_scores = scores_df.iloc[test_indexes, :]
    test_label = label.iloc[test_indexes]

    if included:
        train_indexes = range(min(len(test_indexes)*4, 1092))
    else:
        train_indexes = range(len(test_indexes), min(len(test_indexes)*5,1092))


    train_indexes = MSEs.iloc[train_indexes, 0]
    train_indexes = train_indexes.values
    train_scores = scores_df.iloc[train_indexes, :]
    train_label = label.iloc[train_indexes]

    return test_scores, test_label, train_scores, train_label, neighbors_MSE

def get_data_with_same_prefix(df, fixed_features, unfixed_features, scores):
    '''
    given a data frame the function go through the data and return the samples that
    have the same scores of the fixed features and their unfixed features too.
    for example:
        fixed = [1,2,6]
        unfixed = [3]
        scores = [2,0,1]
        return value -> all the samples that the scores of features 1,2,6 is 2,0,1 respectively
                        and the score of the third feature too [2,0,1,the score of feature 3]
    '''

    feature_vectors = []
    labels = []

    for i in range(0, len(df)):
        sample = (df.copy()).iloc[i]
        sample_Lable = sample[-1]
        # sample = sample.pop()

        sample_features_scores = []
        counter = 0
        for ix, feature in enumerate(fixed_features):
            if sample[feature-1] == scores[ix]:
                counter+=1
                if counter == len(fixed_features):
                    sample_features_scores = scores.copy()

                    for element in unfixed_features:
                        sample_features_scores.append(sample[element-1])

                elif ix + 1 == len(features):
                    sample_features_scores = []
            else:
                sample_features_scores = []
                counter = 0

        if sample_features_scores:
            labels.append(sample_Lable)
            feature_vectors.append(sample_features_scores.copy())

    return feature_vectors, labels

def get_data_by_features(df, features):
    '''
    given a data frame and a list of features (numbers that illustrate its position(index)), the function returns
    the scores of the features in all samples.
    features = [2,1,4]
    return val->list of the scores of second, first, and fourth feature of each sample in the data frame.
    '''

    feature_vectors = []
    labels = []

    for i in range(0, len(df)):
        sample = (df.copy()).iloc[i]
        sample_Lable = sample[-1]
        # sample = sample.pop()

        sample_features_scores = []

        for feature in features:
            sample_features_scores.append(sample[int(feature)-1])

        if sample_features_scores:
            labels.append(sample_Lable)
            feature_vectors.append(sample_features_scores.copy())

    return feature_vectors, labels

def get_closest_samples(df, scores, number):
    '''
    given a data frame, list of features, scores ,and number. the function will return the closest "number" samples
    according to the scores of the features and their distance from the given scores (MSE).
    '''
    scores_df = df.copy()
    label = scores_df['Words Understood']
    scores_df = scores_df.drop(['Words Understood'], axis=1)

    # dataFrame = dataFrame.drop([1], axis=0)
    # noise_comps = noise_comps.astype(int)
    # noise_comps = noise_comps - 1
    # df_noice_comps = melodic_df.iloc[noise_comps, :]

    MSEs = []
    for i in range(0, len(df)):
        row = (scores_df.iloc[i]).to_numpy()
        MSEs.append([i, sum((row-scores)**2)])

    MSEs.sort(key=lambda x: x[1])
    MSEs  = pd.DataFrame(MSEs)
    data_indexes = MSEs.iloc[:number, 0]
    data_indexes = data_indexes.values
    scores_df = scores_df.iloc[data_indexes, :]
    label = label.iloc[data_indexes]

    return  scores_df, label

def drop_closest_samples(df, scores, number):
    '''
    given a data frame, list of features, scores ,and number. the function will return the closet "number" samples
    according to the scores of the features and their distance from the given scores (MSE).
    '''
    scores_df = df.copy()
    label = scores_df['Words Understood']
    scores_df = scores_df.drop(['Words Understood'], axis=1)

    # dataFrame = dataFrame.drop([1], axis=0)
    # noise_comps = noise_comps.astype(int)
    # noise_comps = noise_comps - 1
    # df_noice_comps = melodic_df.iloc[noise_comps, :]

    MSEs = []
    for i in range(0, len(df)):
        row = (scores_df.iloc[i]).to_numpy()
        MSEs.append([i, sum((row-scores)**2)])

    MSEs.sort(key=lambda x: x[1])
    MSEs  = pd.DataFrame(MSEs)
    data_indexes = MSEs.iloc[number:, 0]
    data_indexes = data_indexes.values
    scores_df = scores_df.iloc[data_indexes, :]
    label = label.iloc[data_indexes]

    return  scores_df, label

def random_closest_samples(df, scores, test_size):
    '''
    given a data frame, list of features, scores ,and number. the function will return the closest "number" samples
    according to the scores of the features and their distance from the given scores (MSE).
    '''
    scores_df = df.copy()
    label = scores_df['Words Understood']
    scores_df = scores_df.drop(['Words Understood'], axis=1)

    MSEs = []
    for i in range(0, len(df)):
        row = (scores_df.iloc[i]).to_numpy()
        MSEs.append([i, sum((row-scores)**2)])

    MSEs.sort(key=lambda x: x[1])  # Sort according to MSE key
    MSEs  = pd.DataFrame(MSEs)

    import random
    close_indexes = random.sample(range(test_size * 2), test_size)

    other = [x for x in range(4 * test_size) if not(x in close_indexes)]

    # number - test, 3*number - train

    close_data_indexes = MSEs.iloc[close_indexes, 0]
    close_data_indexes = close_data_indexes.values
    close_scores_df = scores_df.iloc[close_data_indexes, :]
    close_label = label.iloc[close_data_indexes]
    data_indexes = MSEs.iloc[other, 0]
    data_indexes = data_indexes.values
    scores_df = scores_df.iloc[data_indexes, :]
    label = label.iloc[data_indexes]
    return  close_scores_df, close_label, scores_df, label