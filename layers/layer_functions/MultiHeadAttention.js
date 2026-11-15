const { CoreMultiHeadAttention} = require('../../core/bindings/entry');
const errFlags = require('../../err_flags');

const feedforward = (data) => {

    const layerData = data.layerData;
    const input = data.input;

    const {embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking, weights, biases} = layerData;

    const {Q, K, V, mhaOutput, S_perHead, finalOutput} = CoreMultiHeadAttention(input, weights, biases,  embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking);

    layerData.cache = {
        X: input,
        Q: Q, 
        K: K, 
        V: V,
        mhaOutput: mhaOutput,
        S_perHead: S_perHead
    };

    if (finalOutput.some(v => Number.isNaN(v))) {
        console.error("[ERROR] output array has NaNs (Multi-Head Attention during feed forward)");
        throw new Error(errFlags.NAN_ERR);
    }

    return {
        outputs: finalOutput,
        z_values: finalOutput,
    };
}

module.exports = {
    feedforward,
}
