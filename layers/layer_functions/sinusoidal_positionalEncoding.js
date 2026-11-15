const { sinusoidalPE } = require("../../core/bindings/entry");

const feedforward = (data) => {
    const layerData = data.layerData;
    const input = data.input;
    
    const embeddingDim = layerData.embeddingDim;
    const sequenceLength = layerData.maxSequenceLength;

    if (input.length !== embeddingDim * sequenceLength) {
        throw new Error(`[SINUSOIDAL ENCODING ERROR] Input size (${input.length}) does not ` + `match embeddingDim * sequenceLength (${embeddingDim * sequenceLength}).`);
    }

    const output = sinusoidalPE(input, embeddingDim, sequenceLength);

    if (output.some(v => Number.isNaN(v))) {
        throw new Error("Error - output array has NaNs on Sinusoidal Encoding layer (feedforward)");
    }

    return {
        outputs: output,
        z_values: output,
    };
};


module.exports = {
    feedforward,
};
