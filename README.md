# ML-CAT
This code implements the ML-CAT model used in:    

**Title:** ML-CAT: Machine Learning–Based Computerized Adaptive Test  
**Authors:** Diana Saker, Haya Salameh, Hila Gendler-Shalev, and Hagit Hel-Or  

**Affiliations:**  
- Diana Saker, Hagit Hel-Or, and Haya Salameh — Department of Computer Science, University of Haifa, Israel  
- Haya Salameh — also with the Department of Cognitive Science, University of Haifa, Israel  
- Hila Gendler-Shalev — Department of Communication Sciences and Disorders, University of Haifa, Israel  

**Contact Emails:**  
- Diana Saker: [dianasaker4@gmail.com](mailto:dianasaker4@gmail.com)  
- Hagit Hel-Or: [hagit@cs.haifa.ac.il](mailto:hagit@cs.haifa.ac.il)  
- Haya Salameh: [haya.salami@gmail.com](mailto:haya.salami@gmail.com)  
- Hila Gendler-Shalev: [hilags2@gmail.com](mailto:hilags2@gmail.com)  

**Funding:** This work was supported in part by the University of Haifa Data Science Research Center.

**Journal:** Journal Of Biomedical & Health Informatics From IEEE EMBS, 2025  
---

## Abstract

Early identification of infants and toddlers at risk for developmental disorders can improve the efficiency of early intervention programs and reduce healthcare costs. The MacArthur-Bates Communicative Development Inventory (MB-CDI) is a standardized tool for assessing children’s early lexical development. However, due to its long list of words, administration is time-consuming and often limiting.  

In this paper, we use machine learning together with a computerized adaptive testing approach (ML-CAT) to shorten the MB-CDI by adapting the sequence of words to the subject's responses. ML-CAT can reliably predict the final score of the H-MB-CDI with as few as 10 words on average while maintaining 94–96% accuracy.  

ML-CAT outperforms existing approaches, including fixed non-adaptive methods and statistical models based on Item Response Theory (IRT). Results are also provided for five different languages. Most importantly, ML-CAT outperforms IRT-based methods when handling atypical talkers (outliers).  

The ML-CAT enables more efficient lexical development assessment, allowing for wider and repeated screening in the community. Additionally, due to its shorter length, assessment is expected to be less of a burden on the subject or her caregiver and consequently more reliable.

---
For supplementary materials of the paper see: git@github.com:DianaSK/ML-CAT_CDI_supplementary-materials.git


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
