import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

#download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

#cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

#column names
columns = [
    "id", "label", "statement", "subject", "speaker", "job_title", "state_info",
    "party_affiliation", "barely_true_counts", "false_counts", "half_true_counts",
    "mostly_true_counts", "pants_on_fire_counts", "context"
]

#clean a dataset split
def clean_split(file_path, output_path):
    df = pd.read_csv(file_path, sep='\t', header=None, names=columns)
    
    #to fill missing values
    for col in ['statement', 'subject', 'speaker', 'job_title', 'state_info', 'party_affiliation', 'context']:
        df[col] = df[col].fillna('unknown').astype(str)
    
    #clean text
    df['clean_statement'] = df['statement'].apply(clean_text)
    df['clean_subject'] = df['subject'].apply(clean_text)
    df['clean_speaker'] = df['speaker'].apply(clean_text)
    df['clean_job_title'] = df['job_title'].apply(clean_text)
    df['clean_state_info'] = df['state_info'].apply(clean_text)
    df['clean_party_affiliation'] = df['party_affiliation'].apply(clean_text)
    df['clean_context'] = df['context'].apply(clean_text)

    #save cleaned version
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")

#clean all three
clean_split('train.tsv', 'cleaned_liar_train.csv')
clean_split('valid.tsv', 'cleaned_liar_valid.csv')
clean_split('test.tsv',  'cleaned_liar_test.csv')
