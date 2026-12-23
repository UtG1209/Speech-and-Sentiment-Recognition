# Speech and sentiment recognition

Two small projects: one hears a spoken word and says which it was, the other reads a tweet and says whether it is positive, neutral or negative.

## Speech

The network works on the raw sound wave, with no spectrogram in between.

```mermaid
flowchart LR
  Voice["One second<br/>of speech"] --> Sample["Resample<br/>to 8 kHz"]
  Sample --> Conv["Four filter layers<br/>1D convolutions"]
  Conv --> Dense["Two dense layers"]
  Dense --> Word["One of 8 words"]
```

It knows *bed, bird, cat, dog, down, eight, five* and *four*. It was trained on 10,448 clips and gets about **90%** right on 2,613 clips it did not train on.

`VoiceRecord&Recognize.ipynb` records one second from your microphone and guesses the word.

## Sentiment

```mermaid
flowchart LR
  Tweet["Tweet"] --> Clean["Clean the text"]
  Clean --> Tfidf["Weigh the words<br/>TF-IDF"]
  Tfidf --> Forest["Random forest<br/>200 trees"]
  Forest --> Mood["Positive, neutral<br/>or negative"]
```

It learns from about 14,600 tweets to US airlines and is right **76%** of the time on tweets it did not train on.

## Run it

```bash
pip install librosa tensorflow keras scikit-learn pandas nltk sounddevice soundfile jupyter
python -c "import nltk; nltk.download('stopwords')"
```

| Notebook | What it needs |
| --- | --- |
| `SpeechRecognition.ipynb` | The [TensorFlow speech commands data](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/data) in a `train/` folder |
| `VoiceRecord&Recognize.ipynb` | A microphone, and the model saved by the first notebook |
| `EmotionAnalysis.ipynb` | Nothing more, `twitterNews.csv` is included |
