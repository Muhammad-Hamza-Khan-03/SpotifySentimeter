# SpotifySentimeter: song lyrics sentiment analysis with Spotify API, Genius, VADER and a Keras classifier

SpotifySentimeter collects songs from Spotify playlists, fetches their lyrics, labels each song as positive, negative or neutral with the VADER sentiment analyzer, and then trains logistic regression and small neural network classifiers on TF-IDF and bigram features to predict those labels from lyrics. It is a set of Jupyter notebooks covering data collection, cleaning, exploratory analysis and NLP modelling. It is a personal learning project; the results below include an honest baseline comparison.

**Topics:** natural language processing · NLP · sentiment analysis · VADER · NLTK · TF-IDF · text classification · TensorFlow Keras · scikit-learn · Spotify Web API · Spotipy · Genius API · web scraping · Selenium · pandas · data visualisation · Jupyter

## What the notebooks do

| Notebook | Steps |
|---|---|
| `Scrapping the Music Content.ipynb` | Reads playlists with the Spotify Web API (Spotipy), collects track IDs, titles, artists, release years, durations and audio features; fetches lyrics with the Genius API (`lyricsgenius`) and falls back to Selenium search when Genius has no match |
| `Data Processing.ipynb` | Merges playlists, tracks and lyrics; cleans lyrics with regex and NLTK tokenisation and stop-word removal; plots durations, release years, top artists and word clouds; writes `processed_data.csv` |
| `Sentimental_labels.ipynb` | Labels each song with VADER's compound score (≥ 0.05 positive, ≤ −0.05 negative, otherwise neutral); trains logistic regression and a Keras dense network on TF-IDF and bigram features; reports accuracy and confusion matrices |

## Pipeline

```mermaid
flowchart LR
  pl["Spotify Web API<br/>playlists, tracks"] --> tracks[("Spotify_Tracks_Data.csv")]
  tracks --> genius["Genius API<br/>lyrics"]
  genius -->|not found| sel["Selenium search"]
  genius --> lyr[("Spotify_song_with_lyrics.csv")]
  sel --> lyr
  lyr --> clean["Merge, clean, tokenise<br/>NLTK"] --> proc[("processed_data.csv<br/>1,006 songs")]
  proc --> vader["VADER labels<br/>positive / negative / neutral"]
  vader --> feats["TF-IDF and bigram features"]
  feats --> lr["Logistic regression"]
  feats --> ann["Keras dense network"]
```

## Results

1,006 songs after cleaning: 599 positive, 395 negative, 12 neutral.

| Model | Features | Accuracy |
|---|---|---:|
| Always predict "positive" (baseline) | none | about 62% |
| Logistic regression | TF-IDF | 62% |
| Logistic regression | Bigrams | 63% |
| Keras dense network | TF-IDF | 73.5% |
| Keras dense network | Bigrams | 65% |

## What to learn from the results

- **Compare with a baseline first.** Logistic regression scored 62%, which equals always guessing "positive"; its classification report shows it predicted no negative songs. Only the TF-IDF network beat the baseline.
- **The labels come from VADER, not people.** The classifiers learn to imitate VADER, so their accuracy measures agreement with VADER, not true song mood. VADER was built for short social media text, and long lyrics with slang and irony are hard for it.
- **The network setup needs a fix.** It has three softmax outputs but is trained with `binary_crossentropy`. For integer labels and three classes, use `sparse_categorical_crossentropy`.
- **Small data.** About 1,000 songs, with a 20 to 40% test split, means scores move several points between runs.

## Tech stack

| Area | Tools |
|---|---|
| Data collection | Spotipy (Spotify Web API), lyricsgenius (Genius API), Selenium, BeautifulSoup, requests |
| Processing | pandas, NumPy, NLTK, regex, langdetect |
| Sentiment labels | VADER (NLTK `SentimentIntensityAnalyzer`) |
| Modelling | scikit-learn (TF-IDF, CountVectorizer, LogisticRegression), TensorFlow Keras |
| Visualisation | Matplotlib, seaborn, Plotly, WordCloud |

## Run it

```bash
git clone https://github.com/Muhammad-Hamza-Khan-03/SpotifySentimeter.git
cd SpotifySentimeter
pip install -r requirements.txt jupyter
jupyter notebook
```

The CSV files are included, so you can start from `Data Processing.ipynb` or `Sentimental_labels.ipynb` without any API keys. To re-collect data, create `env.py` with `CLIENT_ID` and `CLIENT_SECRET` from the Spotify developer dashboard, add a Genius API token in the scraping notebook, and install Chrome for the Selenium fallback.

## Data files

| File | Contents |
|---|---|
| `Spotify_playlist_data.csv` | Playlist URIs and names |
| `Spotify_Tracks_Ids.csv` | Track IDs collected from the playlists |
| `Spotify_Tracks_Data.csv` | Title, artist, release year, duration per track |
| `spotify_track_details.csv` | Popularity and audio features (danceability, energy, valence, tempo and others) |
| `Spotify_song_with_lyrics.csv` | Raw lyrics per song |
| `processed_data.csv` | Cleaned, merged data used for modelling |

## What this project shows

- Collecting data from two APIs plus a scraping fallback, and merging it into one table.
- Text cleaning, rule-based sentiment labelling and supervised text classification.
- Reading model results against a baseline instead of trusting raw accuracy.

## Author

Muhammad Hamza Khan, Full-Stack AI Engineer, Lahore, Pakistan · [Portfolio](https://muhammadhamzakhan.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/) · [GitHub](https://github.com/Muhammad-Hamza-Khan-03)
