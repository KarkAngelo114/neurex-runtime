const { ConvolveForward } = require("../../core/bindings");
const errFlags = require('../../err_flags');

const feedforward = (data) => {
    const layerData = data.layerData;
    const kernelShape = layerData.weightShape;
    const inputShape= layerData.inputShape;
    const outputShape = layerData.outputShape;
    const input = data.input;
    const weights = layerData.weights;
    const biases = layerData.biases;
    const [input_H, input_W, input_D] = inputShape;

    if (input.some(Number.isNaN)) {
        console.error("Input has NaNs detected during feedforward in convolutional layer");
        throw new Error(errFlags.NAN_ERR);
    }

    const totalSize = layerData.inputShape.reduce((acc, val) => acc * val, 1);

    if (input.length != totalSize) {
        console.error(`Input tensor doesn't match with the expected input tensor shape: Expected shape/size: ${[input_H, input_W, input_D]} or ${totalSize}. The size of the input entered is ${input.length}`);
        throw new Error(errFlags.SHAPE_ERR);
    }

    const activationFuncString = layerData.activation_function.name;
    const {z_values, activated_output} = ConvolveForward(input, weights, biases, inputShape, outputShape, kernelShape, activationFuncString);

    if (activated_output.some(v => Number.isNaN(v))) {
        console.error("NaN detected after activation function during feedforward in convolutional layer");
        throw new Error(errFlags.NAN_ERR);
    }

    layerData.cache = {
        layer_output: activated_output,
    }

    return {
        outputs: activated_output,
        z_values: z_values,
    };
}

module.exports = {
    feedforward
}
