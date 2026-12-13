# Implementation notes

## Some issues with the current iteration of `t_pca`

The particular loss function that we've implemented tends to get lost in local minima, which is not the best thing. I should try figure out why it's doing this. I was doing most of the experiments in the REPL which is probably the worst place to do these sorts of experiments so I've switched to writing scripts again. 

## After some edits

New lesson learnt: on simpler problems the optimiser used is actually quite important for some reason. I don't know how to explain it or why it happens, but here's an example: I'm attempting to minimise the following function:

$$\mathbb{E}_{v\sim p_\text{data}}[v^T(I_n - x^Tx)v]$$

where $x\column\mathbb{R}^n\to\mathbb{R}^m$ is constrainted to be column-orthonormal. I don't know if there's a closed-form expression minimising this, but doesn't matter. The real problem is that in actuality when using Adam along with the QR orthogonalisation reduction on hyperparameter beta = (0.99, 0.995), no matter how I tune alpha or use any other scheduler, the final result is bound to be $(\pm\sqrt{n}^{-1})_{i=1}^n$ for absolutely no reason (setting the hidden dimension size to be $1$ say; other dimension sizes also give horrible results). However replacing Adam with SGD allows us to get much better results for absolutely no reason, and in fact it learns the right $x$ up to rotation.

## Hyperparameter tuning with SGD + QR projection

On a single run I got lucky with a damn good training loss, and I thought that would be the end of my hell. Unfortunately rerunning the run a day later would return much much worse results, and I don't know why. In fact I can't even explain how the first run succeeded, or why the next few runs all started converging to the wrong training loss. I tried tuning hyperparameters but to no avail. Maybe it's the fact that $O(k, n)$ is a bad manifold to optimise over using SGD? But if we're using the custom that it's a $k\times n$ matrix that's column-orthogonal, then this damn manifold is left-invariant over $O(k)$ and right-invariant over $O(n)$, surely it can't be that trash. Our function here is right-invariant over $O(n)$, maybe it's this that's causing the gradient to go wonky?

## Gradient norm sizes

These are huge. I don't even know how. God, $x$ is of dimension $100\times10$, and YET the norms are often on the order of $10^9$; this *has* to force individual gradient element sizes of order $\sim 1000$. But the elements of $x$ are on the order of $\sim1$, no? 
