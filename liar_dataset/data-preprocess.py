import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('stopwords')
nltk.download('wordnet')

#to initialise the components
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

#function to preprocess the data - in case any steps were missed during cleaning as well!!
def preprocess_text(text):
    text = text.lower()  #convert to lower case
    text = text.translate(str.maketrans('', '', string.punctuation))  #remove punctuation
    tokens = text.split()   #to tokenize the text - needs checking. 
    tokens = [word for word in tokens if word not in stop_words and word.isalpha()]  #to remove non alphabetic chars and stopwords
    lemmatized = [lemmatizer.lemmatize(word) for word in tokens]  #extract root word from word. eg: run from running 
    return ' '.join(lemmatized) #add the lemmatized word back 

#load datasets
train_df = pd.read_csv('cleaned_liar_train.csv')
val_df = pd.read_csv('cleaned_liar_valid.csv')
test_df = pd.read_csv('cleaned_liar_test.csv')

#to apply preprocessing to the data
train_df['processed_text'] = train_df['statement'].apply(preprocess_text)
val_df['processed_text'] = val_df['statement'].apply(preprocess_text)
test_df['processed_text'] = test_df['statement'].apply(preprocess_text)

#to vectorize the words
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_df['processed_text'])
X_val = vectorizer.transform(val_df['processed_text'])
X_test = vectorizer.transform(test_df['processed_text'])

#get output shapes
print("Train shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)