const { setResidual } = require("./residual");


const feedforward = (data) => {
    // residual start will just pass through the input, but at the same time, it will cache the input to be use by the `residualEnd()`
    const input = data.input;
    const layerData = data.layerData;
    const layerID = layerData.layerID;

    setResidual(layerID, input);

    return {
        outputs: input,
        z_values: input,
    }
}



module.exports = {
    feedforward
}