import math
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from nltk.corpus import stopwords
import nltk

class MNB:

    def __init__(self, class1_corpus:list, class2_corpus:list, class3_corpus:list, categories:list, analyzer="count", min_df=5, ngram_range=(1,2)):
        """
        Generates a multinomial Naive Bayes model based on text data.
        
        :param self: MNB object
        :param class1_corpus: preprocessed text samples as strings for class 1
        :type class1_corpus: list
        :param class2_corpus: preprocessed text samples as strings for class 2
        :type class2_corpus: list
        :param class3_corpus: preprocessed text samples as strings for class 3
        :type class3_corpus: list
        :param categories: labels for each class as strings
        :type categories: list
        :param analyzer: "count" or "tfidf" scikit-learn as a vectorizer
        :param min_df: min_df of scikit-learn vectorizer
        :type mind_df: int
        :param ngram_range: ngram_range of scikit-learn vectorizer
        """

        self.categories = categories 

        n_class1 = len(class1_corpus)
        n_class2 = len(class2_corpus)
        n_class3 = len(class3_corpus)

        self.corpus = class1_corpus + class2_corpus + class3_corpus
        self.y = [self.categories[0]] * n_class1 + [self.categories[1]] * n_class2 + [self.categories[2]] * n_class3

        # calculate priors
        self.p_class1 = n_class1 / len(self.corpus)
        self.p_class2 = n_class2 / len(self.corpus)
        self.p_class3 = n_class3 / len(self.corpus)

        # set vectorizer
        if analyzer == "count":
            self.vectorizer = CountVectorizer(
                analyzer='word',
                min_df=min_df,
                ngram_range=ngram_range
            )
        elif analyzer == "tfidf":
            self.vectorizer = TfidfVectorizer(
                analyzer="word",
                min_df=min_df,
                ngram_range=ngram_range
            )

        X = self.vectorizer.fit_transform(self.corpus).toarray()

        X_class1 = X[:n_class1]
        X_class2 = X[n_class1:n_class1+n_class2]
        X_class3 = X[n_class1+n_class2:]

        self.n = len(X[0]) # vocabulary

        # get N_yi and N_y
        self.class1_word_counts, self.class1_total_words = self.words(X_class1, self.n)
        self.class2_word_counts, self.class2_total_words = self.words(X_class2, self.n)
        self.class3_word_counts, self.class3_total_words = self.words(X_class3, self.n)



    def words(self, X_class, n):
        """
        Returns list of how often each features of the vocabulary occurs within the class corpus.
        Returns total amount of words in the class corpus. 
        
        :param self: MNB object
        :param X_class: list of class corpus
        :param n: size of vocabulary
        """

        word_counts = [0] * n
        total_words = 0

        for doc in X_class:
            for i, c in enumerate(doc):
                word_counts[i] += c
                total_words += c

        return word_counts, total_words #Achtung, die einzelnen Einträge sind numpy floats
    

    def classify_sample(self, sample:str):
        """
        Classifies a sample and returns list containing the estimates of the log posterior probabilities for each class and the prediction.
        The prediction is the class with the highest estimate.
        
        :param self: MNB object
        :param sample: preprocssed sample
        :type sample: str
        """
        #new_sample = self.read_and_preprocess_new_sample(sample_file_name)

        X_sample = self.vectorizer.transform([sample]).toarray()[0]

        # evidence
        p_log_sample_given_class1 = 0.0
        p_log_sample_given_class2 = 0.0
        p_log_sample_given_class3 = 0.0

        alpha = 0.1

        # calculate posterior for each feature x_i in sample
        for i, count in enumerate(X_sample):
            if count > 0:

                prob1 = (self.class1_word_counts[i] + alpha) / (self.class1_total_words + alpha * self.n)
                p_log_sample_given_class1 += count * math.log(prob1)

                prob2 = (self.class2_word_counts[i] + alpha) / (self.class2_total_words + alpha * self.n)
                p_log_sample_given_class2 += count * math.log(prob2)

                prob3 = (self.class3_word_counts[i] + alpha) / (self.class3_total_words + alpha * self.n)
                p_log_sample_given_class3 += count * math.log(prob3)

        # posterior probabilites
        p_log_class1_given_sample = math.log(self.p_class1) + p_log_sample_given_class1
        p_log_class2_given_sample = math.log(self.p_class2) + p_log_sample_given_class2
        p_log_class3_given_sample = math.log(self.p_class3) + p_log_sample_given_class3

        prediction = self.categories[np.argmax([p_log_class1_given_sample, p_log_class2_given_sample, p_log_class3_given_sample])]

        return [float(p_log_class1_given_sample), float(p_log_class2_given_sample), float(p_log_class3_given_sample), prediction]


    def most_important_features(self, remove_stopwords=False):
        """
        Returns a list for each class contaning all features ordered by importance in descending order. 
        Importance is measured as counts or tf-idf in the class corpus dependent on the used vectorizer. 
        
        :param self: MNB object
        :param remove_stopwords: if True stop words are excluded in unigrams
        """
        # get indeces of class_word_counts element size in ascending order
        index_imp_features_class1 = [b[0] for b in sorted(enumerate(self.class1_word_counts),key=lambda i:i[1])]
        index_imp_features_class2 = [c[0] for c in sorted(enumerate(self.class2_word_counts),key=lambda i:i[1])] 
        index_imp_features_class3 = [d[0] for d in sorted(enumerate(self.class3_word_counts),key=lambda i:i[1])]

        feature_names = self.vectorizer.get_feature_names_out()

        most_imp_features_class1 = []
        most_imp_features_class2 = []
        most_imp_features_class3 = []

        for i in range(len(index_imp_features_class1)-1, -1, -1):
            #class1
            counts1 = self.class1_word_counts[index_imp_features_class1[i]]
            feature_name1 = feature_names[index_imp_features_class1[i]]
            most_imp_features_class1.append((feature_name1, round(float(counts1),2)))

            #class2
            counts2 = self.class2_word_counts[index_imp_features_class2[i]]
            feature_name2 = feature_names[index_imp_features_class2[i]]
            most_imp_features_class2.append((feature_name2, round(float(counts2),2)))

            #class3
            counts3 = self.class3_word_counts[index_imp_features_class3[i]]
            feature_name3 = feature_names[index_imp_features_class3[i]]
            most_imp_features_class3.append((feature_name3, round(float(counts3),2)))

        if remove_stopwords == True:
            
            nltk.download('stopwords')

            stop_words = stopwords.words('english')

            for i in range(len(most_imp_features_class1)-1, -1, -1):

                feature1 = most_imp_features_class1[i][0]
                if len(feature1.split()) == 1:
                    if feature1 in stop_words:
                        most_imp_features_class1.pop(i)

                feature2 = most_imp_features_class2[i][0]
                if len(feature2.split()) == 1:
                    if feature2 in stop_words:
                        most_imp_features_class2.pop(i)

                feature3 = most_imp_features_class3[i][0]
                if len(feature3.split()) == 1:
                    if feature3 in stop_words:
                        most_imp_features_class3.pop(i)

        return most_imp_features_class1, most_imp_features_class2, most_imp_features_class3