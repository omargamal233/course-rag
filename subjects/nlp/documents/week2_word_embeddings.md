# Week 2: Word Embeddings
SAMPLE CONTENT FOR TESTING. Replace the files in this folder with the real course material.

## From sparse to dense vectors
A one-hot vector represents a word as a very long vector with a single 1. It is sparse, and it contains no information about similarity: every pair of different words is equally distant. Word embeddings are short, dense vectors (typically 50 to 300 dimensions) in which words with similar meanings are close to each other. They follow the distributional hypothesis: words that appear in similar contexts have similar meanings.

## Word2Vec
Word2Vec learns embeddings with a shallow neural network. The Continuous Bag of Words (CBOW) model predicts a target word from its surrounding context words. The Skip-gram model does the opposite: it predicts the context words from a target word. Skip-gram works better for rare words, while CBOW is faster. Negative sampling makes training efficient by updating the weights for only a few randomly chosen negative examples instead of the whole vocabulary.

## GloVe and FastText
GloVe builds embeddings from global word co-occurrence statistics of the whole corpus. FastText represents each word as a bag of character n-grams, so it can build a vector for an out-of-vocabulary word and works well for morphologically rich languages such as Arabic.

## Cosine similarity
The similarity of two embeddings is usually measured with cosine similarity: cos(a, b) = (a . b) / (|a| |b|). Its value is between -1 and 1, and a higher value means more similar directions. Famous analogy examples show that vector("king") - vector("man") + vector("woman") is close to vector("queen").

## Limitation
Static embeddings give one vector per word, so they cannot separate the different meanings of a word such as "bank" (river bank and financial bank). Contextual embeddings solve this problem.
