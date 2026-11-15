
const {transConvForward} = require("../../core/bindings");
const errFlags = require('../../err_flags');

const feedforward = (data) => {
    const layerData = data.layerData;
    const input = data.input;
    
    const inputShape = layerData.inputShape; // [iH, iW, iD]
    const outputShape = layerData.outputShape; // [oH, oW, oD]
    const weightShape = layerData.weightShape; // [f, kh, kw, d]
    const strides = layerData.strides;
    const filters = layerData.filters;
    const activation_function_string = layerData.activation_function.name;
    const weights = layerData.weights;
    const biases = layerData.biases;

    const {z_values, activated_output} = transConvForward(
        input,
        weights, 
        biases,
        inputShape, 
        outputShape, 
        strides, 
        filters, 
        weightShape, 
        activation_function_string, 
    );


    if (activated_output.some(v => Number.isNaN(v))) {
        console.error("[Trans Conv Error] output array has NaNs after applying activation");
        throw new Error(errFlags.NAN_ERR);
    }

    layerData.cache = {
        layer_output: activated_output,
    }

    return {
        outputs: activated_output,
        z_values: z_values,
    }
}

module.exports = {
    feedforward
}