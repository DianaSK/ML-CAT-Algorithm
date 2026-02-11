from functions import *
import pandas as pd


def LOO_MLCAT(df, initial_words,nw_func_name, nw_file_name, indexes=[]):
    '''
    :param df:
        the model assumes that the data:
        feature1    feature2    ...    featureK     Label(actual score)
        ...                     <sample1>                   ....
        ...                     <sample2>                   ....
                                ...
        ...                     <sampleN>                   ....
    :param initial_words: a list of words (ranged from 1 to number of features).
    :param nw_func_name: function that selects the next word to be administered.
    :param nw_file_name: the name of the results file.
    :param indexes: [] - the algorithm applies LOO over the whole dataset samples.
                    Otherwise, applies LOO over the indexes samples only.
    :return: saves a file of the MLCAT algorithm results.
    '''

    #Results Dataframe
    header = ['index', 'Label', 'Prediction', 'MAE','Predictions', 'MSEs', 'Selected_words', 'Total_num_of_words'
        ,'Neighbors_MSE', 'Test_ACC']
    results_df = pd.DataFrame(index=range(len(df)), columns=header, data=[])

    num_of_words = len(df.columns) - 1

    if len(indexes)==0:
        index = df.index.tolist()
    else:
        index = indexes[indexes.columns[0]].tolist()

    for i,iter in enumerate(index):

        current_df = df.copy()
        print('-------------------------------------------------------')
        print('Sample: ', iter) # sample index

        selected_words = []
        selected_words.extend(initial_words)# the first one or two tasks has been chosen manually
        remained_words = [word for word in range(1, num_of_words+1) if word not in initial_words]

        sample = current_df.loc[iter]
        current_df = current_df.drop(index=iter, axis=0)
        scores = [float(sample[word - 1]) for word in selected_words]

        neighbors_acc_list = []
        sample_acc_list = []
        prediction_MSEs = []
        prediction_list = []
        neighbors_MSE_list = []
        # neighbors_mean_pred_list=[]
        # neighbors_Dist_list = []
        # tree_std_list =  []

        while len(selected_words) < (num_of_words):

            neigh_acc, neigh_mse, next_word, reg = nw_func_name(sample, remained_words, selected_words, scores, current_df)

            selected_words.append(next_word)
            remained_words.remove(next_word)
            scores.append(float(sample[next_word - 1]))

            prediction = reg.predict([scores])[0]
            prediction_list.append(prediction)
            prediction_list.append((prediction-sample[-1])**2)

            neighbors_acc_list.append(neigh_acc)
            neighbors_MSE_list.append(neigh_mse)
            sample_acc_list.append(Margin_Accuracy(prediction, sample[-1], 40))  # +-10% - select desirable margin

        #save Results
        results_df.at[i, 'index'] = iter
        results_df.at[i, 'Label'] = sample[-1]
        results_df.at[i, 'Prediction'] = prediction
        results_df.at[i, 'MAE'] = abs(sample[-1] - prediction)

        results_df.at[i, 'Predictions'] = ', '.join([str(x) for x in prediction_list])
        results_df.at[i, 'MSEs'] = ', '.join([str(x) for x in prediction_MSEs])
        results_df.at[i, 'Neighbors_MSE'] = ', '.join([str(x) for x in neighbors_MSE_list])
        results_df.at[i, 'Test_ACC'] = ', '.join([str(x) for x in neighbors_acc_list])
        results_df.at[i, 'Sample_ACC'] = ', '.join([str(x) for x in sample_acc_list])

        results_df.at[i, 'Selected_words'] = ', '.join([str(x) for x in selected_words])
        results_df.at[i, 'Total_num_of_words'] = len(selected_words)

        results_df.to_csv(nw_file_name + '.csv')
