# Week 1: Text Processing, Tokenization and N-gram Language Models
SAMPLE CONTENT FOR TESTING. Replace the files in this folder with the real course material.

## Tokenization
Tokenization splits raw text into units called tokens. Word-level tokenization splits on whitespace and punctuation, but it produces a very large vocabulary and cannot handle words that were not seen in training (out-of-vocabulary words). Subword tokenization, such as Byte-Pair Encoding (BPE) and WordPiece, splits rare words into smaller pieces. For example, the word "unhappiness" can become "un", "happi" and "ness". BPE starts from characters and repeatedly merges the most frequent adjacent pair of symbols until the vocabulary reaches a target size.

## Normalization
Common normalization steps are lowercasing, removing punctuation, stemming and lemmatization. Stemming cuts word endings with rules, so "studies" may become "studi". Lemmatization uses a dictionary and part of speech to return the real base form, so "studies" becomes "study". For Arabic, normalization often removes diacritics (tashkeel) and unifies letter forms such as different forms of alef.

## N-gram language models
A language model assigns a probability to a sequence of words. An n-gram model approximates the probability of a word using only the previous n-1 words: P(w_i | w_1 ... w_{i-1}) is approximated by P(w_i | w_{i-n+1} ... w_{i-1}). A bigram model uses one previous word and a trigram model uses two. Probabilities are estimated from counts: P(w_i | w_{i-1}) = count(w_{i-1}, w_i) / count(w_{i-1}).

## Smoothing and perplexity
Unseen n-grams would get probability zero. Add-one (Laplace) smoothing adds 1 to every count so no probability is zero. Better methods include Kneser-Ney smoothing. Perplexity measures how well a language model predicts a test set; it is the inverse probability of the test set normalized by the number of words. Lower perplexity means a better model.
