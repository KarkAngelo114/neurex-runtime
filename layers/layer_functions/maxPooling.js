const { MaxPool } = require("../../core/bindings");
const errFlags = require('../../err_flags');


const feedforward = (data) => {
    const layerData = data.layerData;
    const input = data.input;
    
    const inputShape= layerData.inputShape;
    const outputShape = layerData.outputShape;
    const poolsize= layerData.poolSize;
    const strides = layerData.strides;
    let {output, maxIndices} = MaxPool(input, poolsize, inputShape, outputShape, strides);

    layerData.maxIndices = maxIndices;

    if (output.some(v => Number.isNaN(v))) {
        console.error("NaN detected after pooling operation in maxpooling during feedforward");
        throw new Error(errFlags.NAN_ERR);
    }

    return {
        outputs: output,
        z_values: output,
    }
}

module.exports = {
    feedforward,
}
