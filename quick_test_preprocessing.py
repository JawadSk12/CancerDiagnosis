import time
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords


def clean_text_series(s):
    s = s.fillna('').astype(str)
    s = s.str.replace('[^a-zA-Z0-9\\n]', ' ', regex=True)
    s = s.str.replace(r'\\s+', ' ', regex=True)
    s = s.str.lower().str.strip()
    return s

try:
    stop_words = set(stopwords.words('english'))
    stop_words = list(stop_words)
except Exception:
    stop_words = 'english'

# Load small sample
data = pd.read_csv('training_variants_balanced.csv')
data_text = pd.read_csv('training_text_balanced.csv', sep='\t', names=["ID", "TEXT"], skiprows=1)
df = pd.concat([data, data_text], axis=1)

# Fill missing text
df.loc[df['TEXT'].isnull(), 'TEXT'] = df['Gene'] + ' ' + df['Variation']

sample = df.head(200).copy()
print('Loaded sample rows:', len(sample))

sample['TEXT'] = clean_text_series(sample['TEXT'])

print('First cleaned text sample:', sample['TEXT'].iloc[0][:200])

tfidf = TfidfVectorizer(min_df=3, max_features=10000, stop_words=stop_words)

t0 = time.time()
X = tfidf.fit_transform(sample['TEXT'])
print('TF-IDF shape:', X.shape)
print('Time taken (s):', time.time() - t0)
print('Done')
