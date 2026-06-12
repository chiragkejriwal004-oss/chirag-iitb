# CNN Assignment Lab 8 Analysis Answers

## Section 1: NumPy Analysis Questions

### 1. Why does the Laplacian kernel highlight edges?
The Laplacian kernel calculates the second spatial derivative of image intensity[cite: 35]. In uniform, flat areas where neighboring pixels have identical values, the positive center cancels out completely with the negative surrounding pixels, resulting in zero (black). At a sharp intensity transition (an edge), the differences do not cancel out, yielding a high positive or negative magnitude that clearly maps out the edge boundaries.

### 2. What is the effect of increasing stride in convolution? In pooling?
* **In Convolution:** An increased stride causes the kernel to hop over pixels rather than sliding smoothly[cite: 16, 18]. This reduces the spatial resolution of the output feature map while risking the loss of fine, pixel-level features[cite: 36].
* **In Pooling:** Increasing the stride downsamples the feature activation maps aggressively[cite: 36]. It reduces downstream computational overhead but strips away exact spatial/localization structures.

### 3. How does max pooling help in achieving translation invariance?
Max pooling selects the maximum activation value within a localized window[cite: 61, 62]. If an input feature shifts slightly by a few pixels (translation), it will most likely still fall inside that same pooling window. Because the absolute maximum within that zone remains unchanged, the downstream output is identical, successfully providing local translation invariance[cite: 37, 63].

### 4. What would happen if we remove padding when using large kernels?
Without padding, processing an image with a large kernel causes rapid spatial shrinkage at every step. More critically, pixels located near the borders and corners are visited fewer times by the sliding window compared to central pixels, leading to severe loss of boundary feature data and an unviable reduction in dimension size over deep network blocks[cite: 38].

---

## Section 2: PyTorch Architecture Questions

### 1. How much does Batch Normalization help?
Batch Normalization provides immense optimization support[cite: 120]. By actively re-centering and scaling activations across mini-batches, it counteracts internal covariate shift[cite: 52, 56, 126]. This stabilizes gradient trajectories, allows you to confidently use much higher learning rates, acts as a subtle regularizer, and noticeably accelerates overall training convergence speed[cite: 54, 55, 126].

### 2. Why does a plain deeper network sometimes perform worse?
As standard plain neural architectures scale deeper, they suffer from the vanishing or exploding gradient problem during backpropagation[cite: 111, 121]. When error gradients are multiplied continuously backward through dozens of unshielded layers, the signal diminishes exponentially before reaching the earliest layers. This results in optimization degradation where training accuracy plateaus or completely drops.

### 3. How do skip connections help in training deeper networks?
Skip connections explicitly reshape a standard block to learn residual mappings: $y = F(x) + x$[cite: 67, 68]. By formulating the block this way, they construct an unobstructed, uninterrupted highway for information flow[cite: 69]. During backpropagation, gradients copy directly back through the identity routing ($+x$) without getting diminished by layer weights, allowing ultra-deep networks to optimize fluidly without performance degradation[cite: 70, 71, 122, 124].
