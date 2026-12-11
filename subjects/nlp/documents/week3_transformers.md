# Week 3: Attention and Transformers
SAMPLE CONTENT FOR TESTING. Replace the files in this folder with the real course material.

## Why attention
Recurrent networks (RNNs and LSTMs) process words one at a time, which is slow to train and makes long-range dependencies hard to learn. Attention lets each position look directly at all other positions in the sequence.

## Scaled dot-product attention
Each token is projected into a query (Q), a key (K) and a value (V) vector. Attention is computed as softmax(Q K^T / sqrt(d_k)) V. The division by the square root of d_k keeps the dot products from growing too large, which would push the softmax into regions with very small gradients. Multi-head attention runs several attention functions in parallel with different learned projections, so the model can focus on different relations at the same time.

## The Transformer architecture
The original Transformer has an encoder and a decoder. Each layer contains multi-head attention, a feed-forward network, residual connections and layer normalization. Because attention has no notion of order, positional encodings are added to the input embeddings. In the decoder, masked self-attention prevents a position from seeing future words.

## BERT and GPT
BERT is an encoder-only model pre-trained with masked language modelling (predicting hidden words) and next-sentence prediction; it is used for classification, tagging and question answering after fine-tuning. GPT is a decoder-only model trained to predict the next token, and it is used for text generation. Fine-tuning adapts a pre-trained model to a task with a small labelled dataset.

## Evaluation
BLEU compares machine translation output with reference translations using n-gram overlap. ROUGE is commonly used for summarization. For classification, precision, recall and F1-score are used.
