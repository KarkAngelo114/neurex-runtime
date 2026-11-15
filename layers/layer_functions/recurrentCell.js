const bindings = require('../../core/bindings');
const errFlag = require('../../err_flags');
const { recurrentForward } = bindings;

/**
 * Forward pass over the whole sequence in one native call.
 */
const feedforward = (data) => {
    const { layerData } = data;
    const seqLen = layerData.seqLen || 1;
    const activationFuncString = layerData.activation_function.name;
    const weights = layerData.weights;
    const biases = layerData.biases;

    const { activatedOutput, z_values } = recurrentForward(
        data.input,
        weights,
        biases,
        layerData.weightShape,
        seqLen,
        activationFuncString,
        layerData.return_sequence,
    );

    if (activatedOutput.some(Number.isNaN)) {
        console.error('NaN detected in activated outputs during feedforward in Recurrent Cell');
        throw new Error(errFlag.NAN_ERR);
    }
    if (z_values.some(Number.isNaN)) {
        console.error('NaN detected in z values during feedforward in Recurrent Cell');
        throw new Error(errFlag.NAN_ERR);
    }

    layerData.cache = { 
        layer_output: activatedOutput 
    };

    return {
        outputs: activatedOutput,
        z_values: z_values,
    };
};

module.exports = {
    feedforward,
};