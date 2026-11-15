const { DenseForward } = require("../../core/bindings");
const errFlags = require('../../err_flags');


const feedforward = (data) => {
    const input = data.input;
    const layerData = data.layerData; // data.LayerData holds the metadata object of a layer during init params and build time
    const weights = layerData.weights;
    const biases = layerData.biases;
    const weightShape = layerData.weightShape;
    const activation_function = layerData.activation_function.name;

    const {activated_output, z_values} = DenseForward(input, weights, biases, weightShape, activation_function);

    if (activated_output.some(v => Number.isNaN(v))) {
        console.error("NaN detected during feedforward in connected layer");
        throw new Error(errFlags.NAN_ERR);
    }

    return { 
        outputs: activated_output, 
        z_values: z_values, 
    };
}


module.exports = {
    feedforward,
}
