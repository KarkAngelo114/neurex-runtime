const { element_wise_add } = require("../../core/bindings/entry");
const { getResidual } = require("./residual");


const feedforward = (data) => {
    // residualEnd will add the projected output by the previous layers to the stored input in an element-wise manner
    const input = data.input;
    const layerData = data.layerData;
    const layerID = layerData.layerID;

    const cached = getResidual(layerID); // this must be the cached input by the `residualStart`

    const output = element_wise_add(cached, input);

    if (output.some(v => Number.isNaN(v))) throw new Error("RESIDUAL_ADD_ERROR: output contains NaNs.");

    return {
        outputs: output,
        z_values: output,
    }
}



module.exports = {
    feedforward
}