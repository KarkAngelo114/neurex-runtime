const { computeLayerNorm } = require("../../core/bindings/entry");
const errFlags = require('../../err_flags');

const feedforward = (data) => {
    const input = data.input;
    const layerData = data.layerData;
    const weights = layerData.weights;
    const biases = layerData.biases;

    const eps = layerData.eps || 1e-5;
    const D = input.length;

    const outputs = computeLayerNorm(input, weights, biases, D, eps);

    if (outputs.some(v => Number.isNaN(v))) {
        console.error("NaN detected after normalization operation on layerNorm");
        throw new Error(errFlags.NAN_ERR);
    }

    layerData.cache = {
        X: input
    }

    return { 
        outputs: outputs, 
        z_values: outputs, 
    };
};

module.exports = {
    feedforward
}