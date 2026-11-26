# Architecture

### Revised classifier

The main implementation is [`ImprovedClassifier`](../improved_model.py). It preserves the complete pretrained ResNet50 image path and adds clinically weighted U-Net features after ResNet's second residual stage.

```mermaid
flowchart TD
    I[RGB clinical photograph] --> U[U-Net-style contracting encoder]
    U --> E1[Image expert: dilation 1]
    U --> E2[Image expert: dilation 2]
    U --> E3[Image expert: dilation 3]
    C[Age, region and four symptoms] --> P[Saved clinical preprocessing]
    P --> R[MLP and softmax: three expert weights]
    E1 --> G[Weighted feature sum]
    E2 --> G
    E3 --> G
    R --> G
    I --> B[Pretrained ResNet50 stem and layers 1-2]
    B --> F[Add image features and guided features]
    G --> F
    F --> H[ResNet layers 3-4 and global average pooling]
    H --> O[Dropout and three-class linear head]
    O --> Y[SCC / SEK / NEV probabilities]
```

For an input image `x` and encoded clinical vector `c`, the computation is:

```text
u = UEncoder(x)
alpha = softmax(ClinicalMLP(c))
g = alpha[0] * Expert1(u) + alpha[1] * Expert2(u) + alpha[2] * Expert3(u)
f = ResNetLayer2(ResNetLayer1(ResNetStem(x))) + g
logits = Head(GlobalAveragePool(ResNetLayer4(ResNetLayer3(f))))
probabilities = softmax(logits)
```

| Component | Implementation | Shape at 224px input, excluding batch |
|---|---|---|
| Contracting encoder | Four double-convolution stages with widths 16, 32, 64, 128; three 2×2 max pools | 128 × 28 × 28 |
| Each image expert | Dilated 3×3 convolution, 128→64; batch norm; ReLU; 1×1 convolution, 64→512 | 512 × 28 × 28 |
| Clinical router | Clinical dimension→32→3, ReLU, dropout 0.1, softmax | 3 weights summing to 1 |
| Pretrained image branch | ResNet50 RGB stem, layer1, layer2 | 512 × 28 × 28 |
| Feature fusion | Elementwise addition of the image branch and weighted expert output | 512 × 28 × 28 |
| Classification body | ResNet layer3 and layer4 | 2048 × 7 × 7 |
| Head | Global average pooling, dropout 0.3, linear 2048→3 | 3 logits |

At 320px, fusion occurs at 40×40 and the last residual feature map is 10×10. Global pooling allows the same classifier to operate at both resolutions. The final convolution of each expert starts with small weights (standard deviation 0.001), so the new feature branch initially introduces only a small perturbation to pretrained image features.

**The U-Net component is a custom contracting-path feature extractor.** It has no decoder, segmentation mask output or segmentation supervision. Expert branches are not assigned to particular disease labels. Clinical values influence their weights; they are not concatenated directly with pixels. Routing weights are not validated explanations of a diagnosis.

### Original architecture and design changes

The original [`GuidedClassifier`](../model.py) sends the weighted 128-channel U-Net features through a 1×1 adapter to 64 channels, replaces the ResNet RGB stem with identities, and uses all four residual stages for classification. Although its residual blocks are pretrained, they receive newly initialized encoder features instead of the original image-stem distribution.

The revised architecture preserves that pretrained image path and adds the clinical branch as a residual feature contribution. This is the architectural adaptation, alongside clinical routing, selective data preparation and the experiment protocol. U-Net and ResNet themselves are established methods. The results do not isolate the causal benefit of routing because no separately trained image-only ablation was completed.
