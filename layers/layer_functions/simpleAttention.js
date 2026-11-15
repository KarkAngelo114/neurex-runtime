const { CoreSimpleAttention } = require('../../core/bindings');

const feedforward = (data) => {
    const layerData = data.layerData;
    const input = data.input;
    const weights = layerData.weights;
    const biases = layerData.biases;

    const { embedDim, dkRoot, seqLen, useCausalMasking } = layerData;

    const {X, Q, K, V, S, output} = CoreSimpleAttention(input, weights, biases, embedDim, seqLen, dkRoot, useCausalMasking);

    layerData.cache = {
        X: X,
        Q: Q, 
        K: K, 
        V: V,
        S: S
    };

    if (output.some(v => Number.isNaN(v))) throw new Error("[ERROR]---- output array has NaNs (Simple Attention during feed forward)");

    return {
        outputs: output,
        z_values: output,
    };
}


module.exports = {
    feedforward,
}
