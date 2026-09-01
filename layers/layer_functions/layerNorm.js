const { computeLayerNorm } = require("../../core/bindings/entry");


const feedforward = (input, current_layer, pointer) => {
    const eps = current_layer.eps || 1e-5;
    const D = input.length;

    const outputs = computeLayerNorm(input, D, eps, pointer);

    return { outputs, z_values: outputs, incrementor_value: 1 };
};


module.exports = {
    feedforward
}