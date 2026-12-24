const { positionalDenseForward } = require('../../core/bindings');
const errFlags = require('../../err_flags');

/**
 * Runs a shared dense projection over every timestep of the sequence.
 * `layerData.weights`/`layerData.biases` were loaded from the exported model.
 */
const feedforward = (data) => {
    const layerData = data.layerData;
    const input = data.input;
    const weights = layerData.weights;
    const biases = layerData.biases;
    const weightShape = layerData.weightShape;
    const seqLen = layerData.seqLen || 1;
    const activation = layerData.activation_function.name;
    const returnSequence = layerData.return_sequence ?? true;

    const { activatedOutput, z_values } = positionalDenseForward(
        input,
        weights,
        biases,
        weightShape,
        seqLen,
        activation,
        returnSequence,
    );

    if (activatedOutput.some(v => Number.isNaN(v)) || z_values.some(v => Number.isNaN(v))) {
        console.error("NaN detected during feedforward in positional dense layer");
        throw new Error(errFlags.NAN_ERR);
    }

    layerData.cache = {
        input: input,
        layer_output: activatedOutput,
        zs: z_values
    };

    return {
        outputs: activatedOutput,
        z_values: z_values,
    };
}

module.exports = {
    feedforward,
}
