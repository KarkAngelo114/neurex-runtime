const errFlags = require('../../err_flags');

/**
  * this runtime version only needs feedforward related functions.
  * No need to use native bindings
  */

const functions = require('./float32Ops');

/**
 * @function relu
 * @param {Float32Array} input - 1D array of features 
 * @returns - 1D array of activated features (Using ReLu)
 */
const relu = (input) => functions.Relu(input)

/**
 * @function sigmoid
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Sigmoid)
 */
const sigmoid = (input) => functions.Sigmoid(input);

/**
 * @function tanh
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Tanh)
 */
const tanh = (input) => functions.Tanh(input);

/**
 * @function softmax
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Softmax)
 */
const softmax = (input) => functions.Softmax(input);

/**
 * @function linear
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Linear)
 */
const linear = (input) => functions.Linear(input); 

/**
 *
 * @function drelu
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using ReLu Derivative)
 */
const drelu = (input) => functions.DReLu(input);

/**
 *
 * @function dsigmoid
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Sigmoid Derivative)
 */
const dsigmoid = (input) => functions.DSigmoid(input);

/**
 *
 * @function dtanh
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Tanh Derivative)
 */
const dtanh = (input) => functions.DTanh(input);

/**
 *
 * @function dsoftmax
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Softmax Derivative)
 */
const dsoftmax = (input) => functions.DSoftmax(input)

/**
 * @function dlinear
 * @param {Array<Number>} input - 1D array of features 
 * @returns - 1D array of activated features (Using Linear Derivative)
 */
const dlinear = (input) => functions.DLinear(input);

/**
 * @param {Array<Number>} arr1 - a flat array input
 * @param {Array<Number>} arr2- a flat array input
 * @returns {Float32Array}
 */
const element_wise_add = (arr1, arr2) => {
    if (arr1.length != arr2.length) {
        console.error(`[ERROR] Error: Both arrays are not equal in length. array1: ${arr1.length} | array2:${arr2.length}`);
        throw new Error(errFlags.UNEQUAL_SIZE);
    }

    return functions.element_wise_add(arr1, arr2);
}

/**
 * 
 * @function getEmbeddings
 * @param {Array<Number>} tokenVector an array of token vector 
 * @param {Float32Array} weights
 * @param {Number} embeddingDim embedding dim value
 * @returns {Float32Array} flattened embeddings
 */
const getEmbeddings = (tokenVector, weights, embeddingDim) => functions.getEmbeddings(
    Array.from(tokenVector), 
    embeddingDim, 
    weights
)

/**
 * 
 * Performs a linear operation of a classic dense layer and applies activation directly to the output as one bulk operation. 
 * @param {Float32Array} input 
 * @param {Array<Number>} weightShape 
 * @param {String} activationFunc 
 * @param {Float32Array} weights
 * @param {Float32Array} biases
 * @returns {{z_values: Float32Array, activated_output: Float32Array}}
 */
const DenseForward = (input, weights, biases, weightShape, activationFunc) =>  functions.DenseForward(
    input, 
    weightShape,
    activationFunc.toLowerCase(),
    weights, 
    biases,
);

/**
 * Applies a dense projection independently at each timestep, sharing the same weights across the sequence.
 * @param {Float32Array} input
 * @param {Float32Array} weights
 * @param {Float32Array} biases
 * @param {Array<Number>} weightShape [featureSize, units]
 * @param {Number} seqLen sequence length
 * @param {String} activationFunc
 * @param {Boolean} returnSequence whether to return every timestep or only the last one
 * @returns {{activatedOutput: Float32Array, z_values: Float32Array}}
 */
const positionalDenseForward = (input, weights, biases, weightShape, seqLen, activationFunc, returnSequence = true) => functions.positionalDenseForward(
    input,
    weights,
    biases,
    weightShape,
    seqLen,
    activationFunc.toLowerCase(),
    returnSequence !== false,
);

/**
 * Performs the classic operation of a convolution layer and applies activation function directly to the output as one bulk operation
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {Array<Number>} inputShape 
 * @param {Array<Number>} outputShape 
 * @param {Array<Number>} kernelShape 
 * @param {String} activationFunc 
 * @returns {{z_values: Float32Array,activated_output: Float32Array }}
 */
const ConvolveForward = (input, weights, biases, inputShape, outputShape, kernelShape, activationFunc) => functions.ConvolveForward(
    input,
    inputShape,
    outputShape,
    kernelShape,
    activationFunc.toLowerCase(),
    weights, 
    biases,
);

/**
 * @function MaxPool
 * @param {Float32Array} input - current input passed down to this layer 
 * @param {Array<Number>} poolSize - pool size of the sliding window
 * @param {Array<Number>} inputShape - input shape of the current tensor
 * @param {Array<Number>} outputShape - output shape of the tensor
 * @param {Number} strides - determines how many pixels it will skipped
 */
const MaxPool = (input, poolSize, inputShape, outputShape, strides) => functions.MaxPooling(input, poolSize, inputShape, outputShape, strides);

/**
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {Array<Number>} weightShape 
 * @param {Number} seqLen 
 * @param {String} activationFunc 
 * @param {Boolean} returnSequence 
 * @returns {{activatedOutput: Float32Array, z_values: Float32Array}}
 */
const recurrentForward = (input, weights, biases, weightShape, seqLen, activationFunc, returnSequence) => functions.recurrentForward(
    input,
    weightShape,
    weights,
    biases,
    seqLen,
    returnSequence,
    activationFunc.toLowerCase(),
);


/**
 * Performs the transpose convolution operation and applies activation output directly as one bulk operation
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {Array<Number>} inputShape 
 * @param {Array<Number>} outputShape 
 * @param {Number} strides 
 * @param {Number} filters 
 * @param {Array<Number>} weightShape 
 * @param {String} activationType
 * @returns {{z_values: Float32Array, activated_output: Float32Array}}
 */
const transConvForward = (input, weights, biases, inputShape, outputShape, strides, filters, weightShape, activationType) => functions.transConvForward(
    input, 
    inputShape, 
    outputShape, 
    strides, 
    filters, 
    weightShape,
    activationType.toLowerCase(),
    weights, 
    biases,
);

/**
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {number} size 
 * @param {number} eps
 * @returns 
 */
const computeLayerNorm = (input, weights, biases, size, eps) => functions.computelayerNorm(
    input, 
    size, 
    weights, 
    biases, 
    eps
);

/**
 * @param {Float32Array} input the input tensor
 * @param {Float32Array} weights 
 * @param {Float32Array} biases
 * @param {Number} embedDim embedding dimension
 * @param {Number} seqLen sequence length value 
 * @param {Number} dkRoot dkRoot value. Used for scaling attention scores
 * @param {Boolean} useCausalMasking cacusal masking boolean value 
 * @returns {{ X: Float32Array, Q: Float32Array, K: Float32Array, V: Float32Array, S: Float32Array, output: Float32Array}}
 */
const CoreSimpleAttention = (input, weights, biases, embedDim, seqLen, dkRoot, useCausalMasking) => functions.CoreSimpleAttention(
    input, 
    weights,
    biases,
    embedDim,
    seqLen,
    dkRoot,
    useCausalMasking
);

/**
 *
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {Number} embedDim embedding dimension
 * @param {Number} seqLen sequence length value 
 * @param {Number} numHeads number of heads that process scaled dot product in parallel
 * @param {Number} headDim head dim value
 * @param {Number} dkRoot dkRoot value. Used for scaling attention scores
 * @param {Boolean} useCausalMasking causal masking state. If set to `true`, it will apply casual masking on the attention scores in order to not look up to future tokens.
 * @returns {{X: Float32Array, Q: Float32Array, K: Float32Array, V: Float32Array, mhaOutput: Float32Array, S_perHead: Float32Array, finalOutput: Float32Array}}
 */
const CoreMultiHeadAttention = (input, weights, biases, embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking = false) => functions.CoreMultiHeadAttention(
    input,
    weights,
    biases,
    embedDim,
    seqLen, 
    numHeads,
    headDim, 
    dkRoot,
    useCausalMasking
);

/**
 * 
 * @param {Float32Array} input 
 * @param {Number} embeddingDim 
 * @param {Number} sequenceLength 
 * @returns {Float32Array}
 */
const sinusoidalPE = (input, embeddingDim, sequenceLength) => functions.SinusoidalPositionalEncoding(
    input, 
    embeddingDim, 
    sequenceLength,
);

module.exports = {
    relu,
    sigmoid,
    tanh,
    softmax,
    linear,
    element_wise_add,
    
    getEmbeddings,
    DenseForward,
    positionalDenseForward,
    ConvolveForward,
    computeLayerNorm,
    MaxPool,
    recurrentForward,
    transConvForward,
    CoreSimpleAttention,
    CoreMultiHeadAttention,
    sinusoidalPE,
    derivatives: {
        relu: drelu,
        sigmoid: dsigmoid,
        tanh: dtanh,
        softmax: dsoftmax,
        linear: dlinear
    },
}