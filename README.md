# Investigating Spurious Features in a small ResNet

This notebook is a work in project aiming to investigate the emergence and behaviour of interpretable features in a toy ResNet
model. 

The self-made dataset consists of 64x64 images of 4 shapes: rectangle, triangle, circle and star (see the coloured_shapes folder).
The images are then augmented to have 4 colours: blue, red, yellow and green.

There will be 3 datasets investigated: 
- An imbalanced dataset where 95% of rectangles are blue and the other 5% evenly distributed among the 3 other colours (the rest of the shapes are evenly distributed among the 4 colours)
- An imbalanced dataset where 50% of rectangles are blue and the rest distributed uniformly among the 3 other colours
- A balanced dataset where all shapes are evenly distributed among all colours

Currently just the 95%-imbalanced dataset is being analysed, with plans to train another 2 models on the other 2 datasets, 
in order to compare feature behaviour.

The null hypothesis is that spurious features and exploitation of them by the model are NOT identifiable through mechanistic
interpretability methods like linear probes and Sparse Autoencoders (SAEs).

The alternative hypothesis is that spurious feature presence and exploitation of it by the model ARE identifiable through mech 
interp methods. 

Status: WIP 

Last update: 05.12.26
