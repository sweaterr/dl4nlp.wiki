This set of notes begins by introducing the concept of Natural Language Processing (NLP) and the problems NLP faces today. We then move forward to discuss the concept of representing words as numeric vectors. Lastly, we discuss popular approaches to designing word vectors.

## 1. Introduction to Natural Language Processing
We begin with a general discussion of what is NLP. The goal of NLP is to be able to design algorithms to allow computers to "understand" natural language in order to perform some task. Example tasks come in varying level of difficulty:

Easy
* Spell Checking
* Keyword Search
* Finding Synonyms
Medium
* Parsing information from websites, documents, etc.
Hard
* Machine Translation (e.g. Translate Chinese text to English)
* Semantic Analysis (What is the meaning of query statement?)
* Coreference (e.g. What does "he" or "it" refer to given a document?)
* Question Answering (e.g. Answering Jeopardy questions).

The first and arguably most important common denominator across all NLP tasks is how we represent words as input to any and all of our models. Much of the earlier NLP work that we will not cover treats words as atomic symbols. To perform well on most NLP tasks we first need to have some notion of similarity and difference between words. With word vectors, we can quite easily encode this ability in the vectors themselves (using distance measures such as Jaccard, Cosine, Euclidean, etc).

## 2 Word Vectors
There are an estimated 13 million tokens for the English language but are they all completely unrelated? Feline to cat, hotel to motel? I think not. Thus, we want to encode word tokens each into some vector that represents a point in some sort of "word" space. This is paramount for a number of reasons but the most intuitive reason is that perhaps there actually exists some N-dimensional space (such that N  13 million) that is sufficient to encode all semantics of our language. Each dimension would encode some meaning that we transfer using speech. For instance, semantic dimensions might indicate tense (past vs. present vs. future), count (singular vs. plural), and gender (masculine vs. feminine).

So let’s dive into our first word vector and arguably the most simple, the one-hot vector: Represent every word as an R|V|×1 vector with all 0s and one 1 at the index of that word in the sorted english language. In this notation, |V| is the size of our vocabulary. Word vectors in this type of encoding would appear as the following:
![image](https://cloud.githubusercontent.com/assets/1518919/14956111/0c83e042-10b9-11e6-99a8-da92b70e4aca.png)

We represent each word as a completely independent entity. As we previously discussed, this word representation does not give us directly any notion of similarity. For instance,

![image](https://cloud.githubusercontent.com/assets/1518919/14956142/2ef9e464-10b9-11e6-9829-f48db7d71f3a.png)

So maybe we can try to reduce the size of this space from R|V| to something smaller and thus find a subspace that encodes the relationships between words.

## 3 SVD Based Methods
For this class of methods to find word embeddings (otherwise known as word vectors), we first loop over a massive dataset and accumulate word co-occurrence counts in some form of a matrix X, and then perform Singular Value Decomposition on X to get a USVT decomposition. We then use the rows of U as the word embeddings for all words in our dictionary. Let us discuss a few choices of X.

### 3.1 Word-Document Matrix
As our first attempt, we make the bold conjecture that words that are related will often appear in the same documents. For instance, "banks", "bonds", "stocks", "money", etc. are probably likely to appear together. But "banks", "octopus", "banana", and "hockey" would probably not consistently appear together. We use this fact to build a word-document matrix, X in the following manner: Loop over billions of documents and for each time word i appears in document j, we add one to entry Xij. This is obviously a very large matrix (R|V|×M) and it scales with the number of documents (M). So perhaps we can try something better.

### 3.2 Window based Co-occurrence Matrix
The same kind of logic applies here however, the matrix X stores co-occurrences of words thereby becoming an affinity matrix. In this method we count the number of times each word appears inside a window of a particular size around the word of interest. We calculate this count for all the words in corpus. We display an example below. Let our corpus contain just three sentences and the window size be 1:

1. I enjoy flying.
2. I like NLP.
3. I like deep learning.

The resulting counts matrix will then be:
![image](https://cloud.githubusercontent.com/assets/1518919/14956342/3d5f6a5a-10ba-11e6-876d-3eeed76df75b.png)

We now perform SVD on X, observe the singular values (the diagonal entries in the resulting S matrix), and cut them off at some index k based on the desired percentage variance captured:
![image](https://cloud.githubusercontent.com/assets/1518919/14956364/504c4160-10ba-11e6-9c68-8202b6ac2580.png)

We then take the submatrix of U1:|V|,1:k to be our word embedding matrix. This would thus give us a k dimensional representation of every word in the vocabulary.

![image](https://cloud.githubusercontent.com/assets/1518919/14956429/afdb66ce-10ba-11e6-89ea-1a2f95b1cee7.png)

Both of these methods give us word vectors that are more than sufficient to encode semantic and syntactic (part of speech) information but are associated with many other problems:
* The dimensions of the matrix change very often (new words are
added very frequently and corpus changes in size).
* The matrix is extremely sparse since most words do not co-occur.
* The matrix is very high dimensional in general (≈ 106 × 106)
* Quadratic cost to train (i.e. to perform SVD)
* Requires the incorporation of some hacks on X to account for the drastic imbalance in word frequency 
Some solutions to exist to resolve some of the issues discussed above:
* Ignore function words such as "the", "he", "has", etc.
* Apply a ramp window – i.e. weight the co-occurrence count based
on distance between the words in the document.
* Use Pearson correlation and set negative counts to 0 instead of
using just raw count.
As we see in the next section, iteration based methods solve many
of these issues in a far more elegant manner.

## 4 Iteration Based Methods
Let us step back and try a new approach. Instead of computing and storing global information about some huge dataset (which might be billions of sentences), we can try to create a model that will be able to learn one iteration at a time and eventually be able to encode the probability of a word given its context. 

> Context of a word: The context of a word is the set of C surrounding words. For instance, the C = 2 context 
> of the word "fox" in the sentence "The quick brown fox jumped over the lazy dog" is {"quick", "brown", 
> "jumped", "over"}.

We can set up this probabilistic model of known and unknown parameters and take one training example at a time in order to learn just a little bit of information for the unknown parameters based on the input, the output of the model, and the desired output of the model.

At every iteration we run our model, evaluate the errors, and follow an update rule that has some notion of penalizing the model parameters that caused the error. This idea is a very old one dating back to 1986. We call this method "backpropagating" the errors (see Learning representations by back-propagating errors. David E. Rumelhart, Geoffrey E. Hinton, and Ronald J.Williams (1988).)

### 4.1 Language Models (Unigrams, Bigrams, etc.)
First, we need to create such a model that will assign a probability to
a sequence of tokens. Let us start with an example:
```
"The cat jumped over the puddle."
```
A good language model will give this sentence a high probability
because this is a completely valid sentence, syntactically and semantically.
Similarly, the sentence "stock boil fish is toy" should have a very
low probability because it makes no sense. Mathematically, we can
call this probability on any given sequence of n words:

![image](https://cloud.githubusercontent.com/assets/1518919/14957013/e024dcea-10bd-11e6-8ca6-f585ffe4be94.png)

We can take the unary language model approach and break apart this probability by assuming the word occurrences are completely independent:

![image](https://cloud.githubusercontent.com/assets/1518919/14957017/e6700660-10bd-11e6-95b8-845adf60ca6b.png)

However, we know this is a bit ludicrous because we know the next word is highly contingent upon the previous sequence of words. And the silly sentence example might actually score highly. So perhaps we let the probability of the sequence depend on the pairwise probability of a word in the sequence and the word next to it. We call this the bigram model and represent it as:

![image](https://cloud.githubusercontent.com/assets/1518919/14957034/048d7be6-10be-11e6-8f56-b69a3d9fba1b.png)

Again this is certainly a bit naive since we are only concerning
ourselves with pairs of neighboring words rather than evaluating a
whole sentence, but as we will see, this representation gets us pretty
far along. Note in the Word-Word Matrix with a context of size 1, we
basically can learn these pairwise probabilities. But again, this would
require computing and storing global information about a massive
dataset.

Now that we understand how we can think about a sequence of
tokens having a probability, let us observe some example models that
could learn these probabilities.

## 4.2 Continuous Bag of Words Model (CBOW)

One approach is to treat {"The", "cat", ’over", "the’, "puddle"} as a
context and from these words, be able to predict or generate the
center word "jumped". This type of model we call a Continuous Bag
of Words (CBOW) Model.

Let’s discuss the CBOW Model above in greater detail. First, we
set up our known parameters. Let the known parameters in our
model be the sentence represented by one-hot word vectors. The
input one hot vectors or context we will represent with an x
(c). And the output as y (c) and in the CBOW model, since we only have one
output, so we just call this y which is the one hot vector of the known
center word. Now let’s define our unknowns in our model.

