const { getGlobalParams } = require('../../params_init');
const { unpackQKVO, transpose2D } = require('../../utils/utils');

/**
  * this runtime version only needs feedforward related functions.
  * No need to use native bindings
  */

const functions = require('./float32Ops');

/**
 *  "✅☑️"
 * @function getEmbeddings
 * @param {Array<Number>} tokenVector an array of token vector 
 * @param {Number} embeddingDim embedding dim value
 * @param {Number} pointer pointer value corresponding to the global parameter of weights and biases 
 * @returns {Float32Array} flattened embeddings
 */
const getEmbeddings = (tokenVector, embeddingDim, pointer) => functions.getEmbeddings(
    Array.from(tokenVector), 
    embeddingDim, 
    getGlobalParams().globalWeights[pointer],
);

/**
 * "✅☑️"
 * @function MatMul
 * @param {Float32Array} inputs - 1D float32array of input features
 * @param {Number} inputSize - the output size of the previous layer is the input size of this layer
 * @param {Number} outputSize - the layer size of this layer
 * @param {Number} pointer - a pointer that will be use to index the corresponding parameter from global params
 * @returns 1D array of output
 */
const MatMul = (inputs, inputSize, outputSize, pointer) => functions.MatMul(
    inputs, 
    inputSize, 
    outputSize, 
    getGlobalParams().globalWeights[pointer], 
    getGlobalParams().globalBiases[pointer], 
);

/**
 * "✅☑️"
 * @function relu
 * @param {Float32Array} input - 1D array of features 
 * @returns - 1D array of activated features (Using ReLu)
 */
const relu = (input) => functions.Relu(input)

/**
 * "✅☑️"
 * @function sigmoid
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Sigmoid)
 */
const sigmoid = (input) => functions.Sigmoid(input);

/**
 * "✅☑️"
 * @function tanh
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Tanh)
 */
const tanh = (input) => functions.Tanh(input);

/**
 * "✅☑️"
 * @function softmax
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Softmax)
 */
const softmax = (input) => functions.Softmax(input);

/**
 * "✅☑️"
 * @function linear
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Linear)
 */
const linear = (input) => functions.Linear(input); 

/**
 * "✅☑️"
 * @function drelu
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using ReLu Derivative)
 */
const drelu = (input) => functions.DReLu(input);

/**
 * "✅☑️"
 * @function dsigmoid
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Sigmoid Derivative)
 */
const dsigmoid = (input) => functions.DSigmoid(input);

/**
 * "✅☑️"
 * @function dtanh
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Tanh Derivative)
 */
const dtanh = (input) => functions.DTanh(input);

/**
 * "✅☑️"
 * @function dsoftmax
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Softmax Derivative)
 */
const dsoftmax = (input) => functions.DSoftmax(input)

/**
 * "✅☑️"
 * @function dlinear
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Linear Derivative)
 */
const dlinear = (input) => functions.DLinear(input);

/**
 * "✅☑️"
 * @param {Float32Array} input 
 * @param {Number} inputH 
 * @param {Number} inputW 
 * @param {Number} channels 
 * @param {Number} padTop 
 * @param {Number} padBottom 
 * @param {Number} padLeft 
 * @param {Number} padRight 
 * @returns padded tensor
 */
const applyPadding = (input, inputH, inputW, channels, padTop, padBottom, padLeft, padRight) => functions.ApplyPadding(input, inputH, inputW, channels, padTop, padBottom, padLeft, padRight);

/**
 * "✅☑️"
 * @param {Float32Array} input input to perform convolution
 * @param {Number} strides stride value
 * @param {Array<Number>} outputShape [oH, oW]
 * @param {Array<Number>} kernelShape [num_filters, Kh, Kw, channels]
 * @param {Array<Number>} inputShape [iH, iW] 
 * @param {Number} pointer pointer value to fetch corresponding parameters of the layer from the global store
 * @returns {Float32Array} convolution result
 */
const Convolve = (input, strides, outputShape, kernelShape, inputShape, pointer) => functions.Convolve(
    input, 
    strides, 
    outputShape, 
    kernelShape, 
    inputShape, 
    getGlobalParams().globalWeights[pointer], 
    getGlobalParams().globalBiases[pointer], 
);

/**
 * "✅☑️" dilate the input inserting 0s
 * @param {Float32Array} input 
 * @param {Array<Number>} shape_array 
 * @param {Number} strides 
 * @returns {Object} {data, dilatedHeight, dilatedWidth}
 */
const Dilate_Input = (input, shape_array, strides) => functions.DilateInput(input, shape_array, strides);

/**
 * "✅☑️"
 * @function MaxPool
 * @param {Float32Array} input - current input passed down to this layer 
 * @param {Array<Number>} poolSize - pool size of the sliding window
 * @param {Array<Number>} inputShape - input shape of the current tensor
 * @param {Array<Number>} outputShape - output shape of the tensor
 * @param {Number} strides - determines how many pixels it will skipped
 */
const MaxPool = (input, poolSize, inputShape, outputShape, strides) => functions.MaxPooling(input, poolSize, inputShape, outputShape, strides);

/**
 * "☑️"
 * @param {Float32Array} input input vector
 * @param {Float32Array} prevHiddenState hidden temporal state
 * @param {Array<Number>} inputWeightShape input weight shape
 * @param {Array<Number>} recurrentWeightShape recurrent weight shape
 * @param {Number} pointer value to reference the weights and biases 
 * @returns 
 */
const recurrentMatMul = (input, prevHiddenState, inputWeightShape, recurrentWeightShape, pointer) => functions.recurrentMatMul(
    input, 
    prevHiddenState,
    inputWeightShape, 
    recurrentWeightShape, 
    getGlobalParams().globalWeights[pointer], 
    getGlobalParams().globalBiases[pointer],
);

/**
 * "✅☑️"
 * @param {Float32Array} input 
 * @param {Array<Number>} inputShape 
 * @param {Array<Number>} outputShape 
 * @param {Number} strides 
 * @param {Number} filters 
 * @param {Array<Number>} weightShape 
 * @param {Number} pointer 
 * @returns {Float32Array} trans conv output.
 */
const transConv = (input, inputShape, outputShape, strides, filters, weightShape, pointer) => functions.transConv(
    input, 
    inputShape, 
    outputShape, 
    strides, 
    filters, 
    weightShape, 
    getGlobalParams().globalWeights[pointer], 
    getGlobalParams().globalBiases[pointer],
);

/**
 * "☑️"
 * @param {Float32Array} arr1 
 * @param {Float32Array} arr2 
 * @param {Number} inputSize 
 * @param {Number} outputSize 
 * @returns {Float32Array}
 */
const dotProduct = (arr1, arr2, inputSize, outputSize) => functions.dotProduct(arr1, arr2, inputSize, outputSize);

const scale = (input, scalingValue) => functions.scale(input, scalingValue);

/**
 * "✅☑️"
 * @param {Float32Array} input 
 * @param {number} size 
 * @param {number} eps
 * @param {number} pointer 
 * @returns 
 */
const computeLayerNorm = (input, size, eps, pointer) => functions.computelayerNorm(
    input, 
    size, 
    getGlobalParams().globalWeights[pointer], 
    getGlobalParams().globalBiases[pointer], 
    eps,
    pointer
);

/**
 * 
 * @param {Float32Array} input 
 * @param {Object} layerData 
 * @param {Number} pointer 
 * @returns 
 */
const CoreAttention = (input, layerData, pointer) => {
    const { embedDim, dkRoot, seqLen } = layerData;
    const weights = getGlobalParams().globalWeights[pointer];
    const biases = getGlobalParams().globalBiases[pointer];

    const {Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias} = unpackQKVO(weights, biases, null, null, embedDim);

    const { Q, K, V } = functions.projectToQKV(input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embedDim, seqLen, pointer);

    const transpose_K = transpose2D(K, seqLen, embedDim);

    const scores = new Float32Array(seqLen * seqLen);
    for (let t = 0; t < seqLen; t++) {
        const Qrow = Q.subarray(t * embedDim, (t + 1) * embedDim);
        const rowScores = dotProduct(Qrow, transpose_K, embedDim, seqLen); // inputSize=embedDim, outputSize=seqLen
        scores.set(rowScores, t * seqLen);
    }

    const scaledvals = scale(scores, dkRoot);

    const softmaxOutput = new Float32Array(seqLen * seqLen);
    for (let t = 0; t < seqLen; t++) {
        const row = scaledvals.subarray(t * seqLen, (t + 1) * seqLen);
        softmaxOutput.set(softmax(row), t * seqLen);
    }

    const output = new Float32Array(seqLen * embedDim);
    for (let t = 0; t < seqLen; t++) {
        const srow = softmaxOutput.subarray(t * seqLen, (t + 1) * seqLen);
        const orow = dotProduct(srow, V, seqLen, embedDim); // inputSize=seqLen, outputSize=embedDim
        output.set(orow, t * embedDim);
    }

    layerData.cache = {
        X: input,
        Q: Q, 
        K: K, 
        V: V,
        S: softmaxOutput
    };
    
    return output;
}

const CoreMultiHeadAttention = (input, layerData, pointer) => {

    const {embedDim, seqLen, numHeads, headDim, dkRoot} = layerData;

    const weights = getGlobalParams().globalWeights[pointer];
    const biases = getGlobalParams().globalBiases[pointer];

    // 1. Unpack Q, K, V, and O
    const { Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, O_weights, O_bias } = unpackQKVO(weights, biases, null, null, embedDim, true);

    // 2. Project Input to Q, K, V [seqLen, embedDim]
    const {Q, K, V} = functions.projectToQKV(input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embedDim, seqLen, pointer);

    const mhaOutput = new Float32Array(seqLen * embedDim);
    const S_per_head = [];

    // 3. Process Each Head Independently
    for (let h = 0; h < numHeads; h++) {
        const headOffset = h * headDim;

        // Extract Head-specific Q, K, V slices [seqLen, headDim]
        const Q_h = new Float32Array(seqLen * headDim);
        const K_h = new Float32Array(seqLen * headDim);
        const V_h = new Float32Array(seqLen * headDim);

        for (let t = 0; t < seqLen; t++) {
            Q_h.set(Q.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
            K_h.set(K.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
            V_h.set(V.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
        }

        // just like in simple attention, we ran dot product each Q * (K^T)
        const transpose_K_h = transpose2D(K_h, seqLen, headDim);
        const scores = new Float32Array(seqLen * seqLen);
        for (let t = 0; t < seqLen; t++) {
            const Qrow = Q_h.subarray(t * headDim, (t + 1) * headDim);
            const rowScores = dotProduct(Qrow, transpose_K_h, headDim, seqLen);
            scores.set(rowScores, t * seqLen);
        }

        const scaledVals = scale(scores, dkRoot);
        const softmaxOutput = new Float32Array(seqLen * seqLen);

        for (let t = 0; t < seqLen; t++) {
            const row = scaledVals.subarray(t * seqLen, (t + 1) * seqLen);
            const softmaxRow = softmax(row);
            softmaxOutput.set(softmaxRow, t * seqLen);
        }
        S_per_head.push(softmaxOutput);

        // Multiply Softmax Scores with V_h & Write Back to Concatenated Array
        for (let t = 0; t < seqLen; t++) {
            const srow = softmaxOutput.subarray(t * seqLen, (t + 1) * seqLen);
            const headOutRow = dotProduct(srow, V_h, seqLen, headDim);
            
            // Insert back into the target head position in mhaOutput
            const targetIdx = t * embedDim + headOffset;
            mhaOutput.set(headOutRow, targetIdx);
        }
    }

    // Step 4. Final Linear Projection (W_O) [seqLen, embedDim]
    let finalOutput = new Float32Array(seqLen * embedDim);

    for (let t = 0; t < seqLen; t++) {
        const mhaRow = mhaOutput.subarray(t * embedDim, (t + 1) * embedDim);
        finalOutput.set(functions.MatMul(mhaRow, embedDim, embedDim, O_weights, O_bias), t * embedDim);
    }

    layerData.cache = {
        X: input,
        Q, K, V,
        mhaOutput,
        S_perHead: S_per_head
    };

    return finalOutput;
};

module.exports = {
    getEmbeddings,
    MatMul,
    relu,
    sigmoid,
    tanh,
    softmax,
    linear,
    applyPadding,
    Convolve,
    Dilate_Input,
    MaxPool,
    recurrentMatMul,
    transConv,
    CoreAttention,
    computeLayerNorm,
    CoreMultiHeadAttention,
    derivatives: {
        relu: drelu,
        sigmoid: dsigmoid,
        tanh: dtanh,
        softmax: dsoftmax,
        linear: dlinear
    },
}