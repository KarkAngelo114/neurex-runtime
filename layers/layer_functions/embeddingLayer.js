
const { getEmbeddings } = require('../../core/bindings');
const errFlags = require('../../err_flags');


const feedforward = (data) => {
    const layerData = data.layerData;
    const embeddingDim = layerData.embeddingDim;
    const input = data.input;
    const weights = layerData.weights;

    const output = getEmbeddings(input, weights, embeddingDim);

    if (output.some(v => Number.isNaN(v))) {
        console.error("NaN detected during feedforward in embedding layer");
        throw new Error(errFlags.NAN_ERR);
    };

    
    return {
        outputs: output, 
        z_values: output,
    };
}

module.exports = {
    feedforward
}