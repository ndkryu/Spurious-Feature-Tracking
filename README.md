# Investigating spurious feature evolution across training

## Motivation

The question that started this project was "How do interpreatble features emerge and change during training?"

The relevance of this question is inherently tied to the usefullness of the linear representation hypothesis, which has gotten strong supporting evidence in the face of Sparse Autoencoders. I then specified my question to be: 

### "What happens to the linear features when the classifier objective is strongly correlated with a different 'spurious' feature?"

Different scenarios are imaginable, like one feature splitting into several, or absorbing another feature, or the old feature becoming obsolete while giving rise to a new one, or something entirely different. Understanding this could, potentially, make knowledge editing more tractable using tools like crosscoders or SAEs to track feature development. 

## Methodology 

In order to control the strength of the correlation and to minimise the amount of variables in the experiment, I designed the following toy task: 

### Experiment 

(See the code in `Analysis.ipynb`)

A CNN is trained on a custom dataset of different-coloured shapes (shapes: [rectangle, circle, triangle, star], colours: [blue, green, yellow, red]), where the classifier objective is *SHAPE*. The *RECTANGLE* class is imbalanced (imbalance is a free parameter) with 95% of the rectangles seen are *BLUE*, while the rest is uniformly distributed across the remaining three colours. 

I then fit linear probes to judge whether the model relies on the colour shortcut in the earlier stages at all. A crosscoder (following [Bayazit et. al, 2026](https://arxiv.org/pdf/2509.05291)) is then trained across multiple checkpoints of the same model, allowing a direct comparison of unique and shared features at different training stages.

(Everything after this point is TODO)

The features must be interpreted e.g. using contrastive pairs, in order to find candidates for shape- and colour-specific (and/or mixed) features and track them through model checkpoints. A model trained on a balanced dataset serves as reference behaviour.

### Replication

All model weights are in the `weights` folder and the datasets are in `datasets.zip`. The current setup already unzips and imports everything, so you do not need to change any code manually. 

Status: WIP 