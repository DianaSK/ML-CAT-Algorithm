# ML-CAT-Algorithm
A machine learning based algorithm to shorten a sequential test adaptively.


## Dataset preperation:
make sure the dataset has the following structure:  

feature1    feature2    ...    featureK     Label(actual score)   
        ...                     sample1                   ....     
        ...                     sample2                   ....    
                                ...
        ...                     sampleN                   ....    

## Parameters:
1) margin: "model.py" file - line 71 
2) stopping criteria: "model.py" file - line 57
3) similar samples set size + split ratio: "caller.py" file - lines 22 to 24
4) ML models + parameters: "caller.py" file - lines 58 to 74

## calling the MLCAT algorithm:
LOO_MLCAT(df, initial_words,choose_next_wordp, fileName, indexes=[])