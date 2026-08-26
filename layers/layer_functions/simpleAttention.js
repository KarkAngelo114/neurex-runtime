const { CoreAttention } = require('../../core/bindings');

/**
 * The feedforward logic of this layer
 * @param {Float32Array} input input features 
 * @param {Object} current_layer current layer object coonfiguration
 * @param {Number} pointer a pointer to be used for getting the corresponding weights and biases
 * @returns {{ outputs: Float32Array, z_values: Float32Array, incrementor_value: Number }}
 */
const feedforward = (input, current_layer, pointer) => {
    const output = CoreAttention(input, current_layer, pointer);

    if (output.some(v => Number.isNaN(v))) throw new Error("[ERROR]---- output array has NaNs (Simple Attention during feed forward)");

    return {
        outputs: output,
        z_values: output,
        incrementor_value: 1
    };
}

module.exports = {
    feedforward,
}
