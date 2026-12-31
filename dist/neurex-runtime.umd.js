(function (global, factory) {
    typeof exports === 'object' && typeof module !== 'undefined' ? factory(exports) :
    typeof define === 'function' && define.amd ? define(['exports'], factory) :
    (global = typeof globalThis !== 'undefined' ? globalThis : global || self, factory(global.NeurexRuntime = {}));
})(this, (function (exports) { 'use strict';

    var err_flags;
    var hasRequiredErr_flags;

    function requireErr_flags () {
    	if (hasRequiredErr_flags) return err_flags;
    	hasRequiredErr_flags = 1;
    	const NAN_ERR = "ERR_NAN_DETECTED"; // error flag means there are NaNs (Not a number) detected in an input or an output of an operator
    	const BUILD_ERR = "ERR_BUILD_ERROR"; // error flag triggered if there are problem building or reloading a model
    	const UNSUPPORTED_MODEL_VER = "ERR_UNSUPPORTED_NRX_VERSION"; // error flag triggered if loading an unsupported model version
    	const UNSUPPORTED_MODEL_TYPE = "ERR_MODEL_TYPE_UNSUPPORTED"; // error flag for loading unsupported model type
    	const SHAPE_ERR = "ERR_SHAPE_MISMATCH"; // error flag if shape input mismatch with the expected shape input
    	const MODEL_SAVE_ERR = "ERR_MODEL_SAVING"; // error flag if model saving has a problem
    	const UNEQUAL_SIZE = "ERR_SIZE_MISMATCH"; // error flag if inputs are unequal to each other (usually for comparing two or more arrays which must have equal size)
    	const ARGUMENT_NULL_OR_UNDEFINED = "ERR_ARG_NULLED_UNDEFINED"; // error flag if passing an argument to a function with nulled or undefined values
    	const NEGATIVE_NUMBER_ARGUMENT = "ERR_NEGATIVE_NUMBER"; // error flag for passing a negative number as an argument to a function
    	const OPENCL_ERR = "ERR_OPENCL_ERROR"; // error flag for OpenCL initialization
    	const PLUGIN_ERR = "ERR_PLUGIN_ERROR"; // error flag for plugin-related functions
    	const MODEL_PARAMETER_ERR = "ERR_MODEL_PARAMETER"; // error flag if there is now model parameter initialized upon model creation or reloading
    	const ACTIVATION_TYPE_ERR = "ERR_ACTIVATION_TYPE"; // error flag for unknown activation function used in a layer
    	const LOAD_MODEL_ERR = "ERR_LOAD_MODEL"; // error flag for loading model related functions
    	const UNSUPPORTED_LOSS_ERR = "ERR_UNSUPPORTED_LOSS_FUNC"; // error flag for using unsupported loss function
    	const NO_LAYER_UNIQUE_ID_ERR = "ERR_LAYER_ID_UNDEFINED"; // error flag if a layer type has no layerID
    	const VALUE_TYPE_ERR = "ERR_INVALID_VALUE_DATA_TYPE"; // error flag for value type error
    	const COMPUTE_BACKEND_ERR = "ERR_COMPUTE_BACKEND_SETTING"; // error flag for setting compute backend
    	const LABEL_MODE_ERR = "ERR_LABEL_MODE_ERR"; // error flag used when error triggered during data preprocessing
    	const ERR_UNRESOLVED_DIR_PATH = "ERR_UNRESOLVED_PATH_TO_DIR"; // error flag used if an error triggered navigating to a filesystem path
    	const ERR_TENSOR_SHAPE_INCOMPATIBLE = "ERR_TENSOR_SHAPE_INCOMPATIBLE"; // error flag for incompatible tensor shape
    	const PARSE_ERROR = "ERR_MODEL_PARSING"; // error flag to use when model parsing has an error

    	err_flags = {
    	    NAN_ERR,
    	    BUILD_ERR,
    	    UNSUPPORTED_MODEL_TYPE,
    	    UNSUPPORTED_MODEL_VER,
    	    SHAPE_ERR,
    	    MODEL_SAVE_ERR,
    	    UNEQUAL_SIZE,
    	    ARGUMENT_NULL_OR_UNDEFINED,
    	    NEGATIVE_NUMBER_ARGUMENT,
    	    OPENCL_ERR,
    	    PLUGIN_ERR,
    	    MODEL_PARAMETER_ERR,
    	    ACTIVATION_TYPE_ERR,
    	    LOAD_MODEL_ERR,
    	    UNSUPPORTED_LOSS_ERR,
    	    NO_LAYER_UNIQUE_ID_ERR,
    	    VALUE_TYPE_ERR,
    	    COMPUTE_BACKEND_ERR,
    	    LABEL_MODE_ERR,
    	    ERR_UNRESOLVED_DIR_PATH,
    	    PARSE_ERROR,
    	    ERR_TENSOR_SHAPE_INCOMPATIBLE
    	};
    	return err_flags;
    }

    var utils;
    var hasRequiredUtils;

    function requireUtils () {
    	if (hasRequiredUtils) return utils;
    	hasRequiredUtils = 1;
    	const XavierInitialization = (inputSize, outputSize) => {
    	    return Math.sqrt(2 / (inputSize + outputSize));
    	};

    	const calculateTensorShape = (inputHeight, inputWidth, kernelHeight, kernelWidth, outputdepth, stride, padding) => {
    	    // console.log(inputHeight, inputWidth, kernelHeight, kernelWidth, depth, stride, padding);
    	    let oH, oW;
    	    if (padding === "same") {
    	        oH = Math.ceil(inputHeight / stride);
    	        oW = Math.ceil(inputWidth / stride);
    	    } else {
    	        oH = Math.floor((inputHeight - kernelHeight) / stride + 1);
    	        oW = Math.floor((inputWidth - kernelWidth) / stride + 1);
    	    }

    	    return {
    	        OutputHeight: oH,
    	        OutputWidth: oW,
    	        CalculatedTensorShape: oH * oW * outputdepth
    	    };
    	};

    	/**
    	 * 
    	 * @param {Number} inputHeight 
    	 * @param {Number} inputWidth 
    	 * @param {Number} kernelHeight 
    	 * @param {Number} kernelWidth 
    	 * @param {Number} outputDepth 
    	 * @param {Number} stride 
    	 * @param {String} padding 
    	 * @returns {{OutputHeight: Number, OutputWidth: Number, CalculatedTensorShape: Number}}
    	 */
    	const calculateTransposedTensorShape = (inputHeight, inputWidth, kernelHeight, kernelWidth, outputDepth, stride = 1,  padding = "same") => {
    	    let oH, oW;

    	    if (padding === "same") {
    	        // "SAME" padding aims to scale spatial dimensions directly by the stride
    	        oH = inputHeight * stride;
    	        oW = inputWidth * stride;
    	    } else {
    	        // "VALID" padding (no extra padding added to the output boundary)
    	        oH = (inputHeight - 1) * stride + kernelHeight;
    	        oW = (inputWidth - 1) * stride + kernelWidth;
    	    }

    	    return {
    	        OutputHeight: oH,
    	        OutputWidth: oW,
    	        CalculatedTensorShape: oH * oW * outputDepth
    	    };
    	};

    	/**
    	 * 
    	 * @param {Number} inputH 
    	 * @param {Number} inputW 
    	 * @param {Number} kernelH 
    	 * @param {Number} kernelW 
    	 * @param {Number} stride 
    	 * @param {String} padding 
    	 * @returns {{top: Number, left: Number, dilatedH: number, dilatedW: Number}}
    	 */
    	const getTransposedPaddingSizes = (inputH, inputW, kernelH, kernelW, stride, padding) => {
    	    const dilatedH = (inputH - 1) * stride + 1;
    	    const dilatedW = (inputW - 1) * stride + 1;

    	    const targetH = padding === "valid" ? (inputH - 1) * stride + kernelH : inputH * stride;
    	    const targetW = padding === "valid" ? (inputW - 1) * stride + kernelW : inputW * stride;

    	    const totalPadH = targetH - dilatedH + kernelH - 1;
    	    const totalPadW = targetW - dilatedW + kernelW - 1;

    	    return {
    	        top: Math.floor(totalPadH / 2), bottom: totalPadH - Math.floor(totalPadH / 2),
    	        left: Math.floor(totalPadW / 2), right: totalPadW - Math.floor(totalPadW / 2),
    	        dilatedH: dilatedH, 
    	        dilatedW: dilatedW
    	    };
    	};

    	/**
    	 * 
    	 * @param {Number} inputH - height of the input
    	 * @param {Number} inputW - width of the input 
    	 * @param {Number} kernelH - height of the kernel
    	 * @param {Number} kernelW - width of the kernel
    	 * @param {Number} stride - stride value
    	 * @param {String} padding - "same" or "valid"
    	 * @returns 
    	 */
    	const getPaddingSizes = (inputH, inputW, kernelH, kernelW, stride, padding) => {
    	    if (padding === "valid") {
    	        return { top: 0, bottom: 0, left: 0, right: 0 };
    	    }

    	    // Standard formula for total padding needed
    	    const outputH = Math.ceil(inputH / stride);
    	    const outputW = Math.ceil(inputW / stride);

    	    const padH = Math.max(0, (outputH - 1) * stride + kernelH - inputH);
    	    const padW = Math.max(0, (outputW - 1) * stride + kernelW - inputW);

    	    // Distribute padding to sides (asymmetric if necessary)
    	    return {
    	        top: Math.floor(padH / 2),
    	        bottom: padH - Math.floor(padH / 2),
    	        left: Math.floor(padW / 2),
    	        right: padW - Math.floor(padW / 2)
    	    };
    	};

    	/**
    	 * 
    	 * @param {Array<Float32Array>} chunks an array collection of float32 array 
    	 * @returns { Float32Array }
    	 */
    	const concatenateFloat32Array = (chunks) => {
    	    const totalLength = chunks.reduce((acc, chunk) => acc + chunk.length, 0);
    	    const result = new Float32Array(totalLength);
    	    
    	    // 2. Copy each chunk into the target position
    	    let offset = 0;
    	    for (const chunk of chunks) {
    	        result.set(chunk, offset);
    	        offset += chunk.length;
    	    }
    	    
    	    return result;
    	};

    	/**
    	 * @function unpackQKVO allows you to unpack parameters of weights and biases of Q, K and V as well as the weights and biases zeroed accumulator. Optionally, you can get the Output projection parameters by passing `true` on the last argument if the allocated buffers is able to reach the fourth memory block.
    	 * @param {Float32Array} weights QKVO weights concatenated to one contagious array. (Nullable)
    	 * @param {Float32Array} biases QKVO biases concatenated to one contagious array. (Nullable)
    	 * @param {Float32Array} weightGrads QKVO weightsGrads concatenated to one contagious array. (Nullable)
    	 * @param {Float32Array} biasesGrads QKVO biasesGrads concatenated to one contagious array. (Nullable)
    	 * @param {number} embeddingDim embedding dimension value
    	 * @param {boolean} includeOutputProjectionParameters use to get the output projection parameters if needed. Default is `false`.
    	 * @returns {{ 
    	 *   Q_weights: Float32Array, 
    	 *   K_weights: Float32Array, 
    	 *   V_weights: Float32Array,
    	 *   O_weights: Float32Array,
    	 *   Q_bias: Floa32Array, 
    	 *   K_bias: Float32Array, 
    	 *   V_bias: Float32Array,
    	 *   O_bias: Float32Array,
    	 *   Q_weightGrads: Float32Array,
    	 *   K_weightGrads: Float32Array,
    	 *   V_weightGrads: Float32Array,
    	 *   O_weightGrads: Float32Array,
    	 *   Q_biasGrads: Float32Array,
    	 *   K_biasGrads: Float32Array,
    	 *   V_biasGrads: Float32Array,
    	 *   O_biasGrads: Float32Array,
    	 * }}
    	 *
    	 *
    	 *
    	 *
    	 */
    	const unpackQKVO = (weights, biases, weightGrads, biasGrads, embeddingDim, includeOutputProjectionParameters = false) => {
    	    const matrixSize = embeddingDim * embeddingDim;
    	    let Qw; // Q_weights
    	    let Kw; // K_weights
    	    let Vw; // V_weights
    	    let Ow; // O_weights

    	    let Qb; // Q_bias
    	    let Kb; // K_bias
    	    let Vb; // V_bias
    	    let Ob; // O_bias

    	    let QwG; // Q_weightGrads
    	    let KwG; // K_weightGrads
    	    let VwG; // V_weightGrads
    	    let OwG; // O_weightGrad

    	    let QbG; // Q_biasGrads
    	    let KbG; // K_biasGrads
    	    let VbG; // V_biasGrads
    	    let ObG; // O_weightGrad

    	    if (weights) {
    	        Qw = weights.subarray(0, matrixSize);
    	        Kw = weights.subarray(matrixSize, matrixSize * 2);
    	        Vw = weights.subarray(matrixSize * 2, matrixSize * 3);
    	        if (includeOutputProjectionParameters) {
    	            Ow = weights.subarray(matrixSize * 3, matrixSize * 4);
    	        }
    	    }

    	    if (biases) {
    	        Qb = biases.subarray(0, embeddingDim);
    	        Kb = biases.subarray(embeddingDim, embeddingDim * 2);
    	        Vb = biases.subarray(embeddingDim * 2, embeddingDim * 3);
    	        if (includeOutputProjectionParameters) {
    	            Ob = biases.subarray(embeddingDim * 3, embeddingDim * 4);
    	        }
    	    }

    	    if (weightGrads) {
    	        QwG = weightGrads.subarray(0, matrixSize);
    	        KwG = weightGrads.subarray(matrixSize, matrixSize * 2);
    	        VwG = weightGrads.subarray(matrixSize * 2, matrixSize * 3);
    	        if (includeOutputProjectionParameters) {
    	            OwG = weightGrads.subarray(matrixSize * 3, matrixSize * 4);
    	        }
    	    }

    	    if (biasGrads) {
    	        QbG = biasGrads.subarray(0, embeddingDim);
    	        KbG = biasGrads.subarray(embeddingDim, embeddingDim * 2);
    	        VbG = biasGrads.subarray(embeddingDim * 2, embeddingDim * 3);
    	        if (includeOutputProjectionParameters) {
    	            ObG = biasGrads.subarray(embeddingDim * 3, embeddingDim * 4);
    	        }
    	    }

    	    return { 
    	        Q_weights: Qw, 
    	        K_weights: Kw, 
    	        V_weights: Vw,
    	        O_weights: Ow,
    	        Q_bias: Qb, 
    	        K_bias: Kb, 
    	        V_bias: Vb,
    	        O_bias: Ob,
    	        Q_weightGrads: QwG,
    	        K_weightGrads: KwG,
    	        V_weightGrads: VwG,
    	        O_weightGrads: OwG,
    	        Q_biasGrads: QbG,
    	        K_biasGrads: KbG,
    	        V_biasGrads: VbG,
    	        O_biasGrads: ObG
    	    };
    	};

    	/**
    	 * Transposes a flattened 1D Float32Array representing a 2D matrix [rows x cols]
    	 * @param {Float32Array} matrix - Flattened matrix
    	 * @param {Number} rows - Number of rows
    	 * @param {Number} cols - Number of columns
    	 * @returns {Float32Array} Transposed flattened matrix [cols x rows]
    	 */
    	function transpose2D(matrix, rows, cols) {
    	    const output = new Float32Array(rows * cols);
    	    for (let r = 0; r < rows; r++) {
    	        for (let c = 0; c < cols; c++) {
    	            output[c * rows + r] = matrix[r * cols + c];
    	        }
    	    }
    	    return output;
    	}

    	/**
    	 * Creates a Float32Array tensor buffer using the requested initialization strategy.
    	 *
    	 * @param {number[]} shape - Tensor dimensions. Each dimension must be positive.
    	 * @param {Object} [options] - Buffer initialization options.
    	 * @param {number} [options.min=10] - Minimum value for random initialization.
    	 * @param {number} [options.max=10] - Maximum value for random initialization.
    	 * @param {string} [options.prefilledWith="zeroes"] - Initialization strategy:
    	 * `randint`, `randfloat`, `zeroes`, `rand_pos_int`, `rand_neg_int`,
    	 * `rand_pos_float`, `rand_neg_float`, `randintf`, `rand_pos_intf`,
    	 * `rand_neg_intf`, or `xavier`.
    	 * @returns {Float32Array|{shaoe: number[], data: Float32Array}} A zero-filled
    	 * buffer or, for other strategies, an object containing the shape and data.
    	 * @throws {Error} If the shape, initialization strategy, or random range is invalid.
    	 */
    	const createTensorBuffer = (shape, options) => {
    	    const min = options?.min ?? 10;
    	    const max = options?.max ?? 10;
    	    const prefilledWith = options?.prefilledWith || "zeroes";

    	    const types = [
    	        "randint", // random int (pos or neg
    	        "randfloat", // random float (pos or neg)
    	        "zeroes", // zeroes
    	        "ones", // ones
    	        "rand_pos_int", // random pos int only
    	        "rand_neg_int",  // random neg int only
    	        "rand_pos_float", // random pos float only (no ints)
    	        "rand_neg_float", // random neg float only (no ints)
    	        "randintf", // random floats and ints (pos or neg)
    	        "rand_pos_intf", // random pos floats and ints only
    	        "rand_neg_intf", // random neg floats and ints only
    	        "xavier", // initialized floats using a xavier
    	    ];

    	    if (!shape || !prefilledWith) {
    	        console.error("[ERROR] Missing 'shape' or 'prefilledWith' arguments");
    	        throw new Error('ERR_TENSOR_CREATION');
    	    }

    	    if (!Array.isArray(shape) || shape.some(n => n <= 0)) {
    	        console.error("[ERROR] shape must be a valid array with positive numbers");
    	        throw new Error("ERR_SHAPE_ERROR");
    	    }

    	    const size = shape.reduce((a, b) => a * b, 1);

    	    if (!types.includes(prefilledWith.toLowerCase())) {
    	        console.error(`Error prefilled type "${prefilledWith}". Use [${types.join(", ")}] only.`);
    	        throw new Error("ERR_TENSOR_PREFILLED_TYPE_UNK");
    	    }

    	    const type = prefilledWith.toLowerCase();
    	    if (type === "zeroes") {
    	        return {
    	            data: new Float32Array(size),
    	            shape: shape
    	        }
    	    }
    	    if (type === "ones") {
    	        return {
    	            data: new Float32Array(size).fill(1.0),
    	            shape: shape
    	        }
    	    }

    	    if (type === "xavier") {
    	        const limit = XavierInitialization(min, max);
    	        const arr = new Float32Array(size);

    	        for (let i = 0; i < size; i++) {
    	            arr[i] = (Math.random() * 2 - 1) * limit;
    	        }

    	        const obj = {
    	            data: arr,
    	            shape: shape
    	        };

    	        return obj;
    	    }

    	    if (!Number.isFinite(min) || !Number.isFinite(max) || min > max) {
    	        throw new Error("ERR_RANDOM_RANGE");
    	    }

    	    const integer = (low, high) => Math.floor(Math.random() * (Math.floor(high) - Math.ceil(low) + 1)) + Math.ceil(low);
    	    const nonInteger = (low, high) => { if (high <= low) return low;
    	        let value;
    	        do {
    	            value = Math.random() * (high - low) + low;
    	        } 
    	        while (Number.isInteger(value));
    	        return value;
    	    };
    	    const positiveMin = Math.max(0, min);
    	    const positiveMax = Math.max(0, max);
    	    const negativeMin = Math.min(0, min);
    	    const negativeMax = Math.min(0, max);
    	    const randomInteger = (low, high) => integer(Math.min(low, high), Math.max(low, high));
    	    const randomFloat = (low, high) => nonInteger(Math.min(low, high), Math.max(low, high));
    	    const generators = {
    	        randint: () => randomInteger(min, max),
    	        randfloat: () => randomFloat(min, max),
    	        rand_pos_int: () => randomInteger(positiveMin, positiveMax),
    	        rand_neg_int: () => randomInteger(negativeMin, negativeMax),
    	        rand_pos_float: () => randomFloat(positiveMin, positiveMax),
    	        rand_neg_float: () => randomFloat(negativeMin, negativeMax),
    	        randintf: () => Math.random() < 0.5 ? randomInteger(min, max) : randomFloat(min, max),
    	        rand_pos_intf: () => Math.random() < 0.5 ? randomInteger(positiveMin, positiveMax) : randomFloat(positiveMin, positiveMax),
    	        rand_neg_intf: () => Math.random() < 0.5 ? randomInteger(negativeMin, negativeMax) : randomFloat(negativeMin, negativeMax)
    	    };

    	    const data =  new Float32Array(Array.from({ length: size }, generators[type]));
    	    
    	    return {
    	        shape: shape,
    	        data: data
    	    }
    	};

    	utils = {
    	    calculateTensorShape,
    	    calculateTransposedTensorShape,
    	    getPaddingSizes,
    	    XavierInitialization,
    	    concatenateFloat32Array,
    	    getTransposedPaddingSizes,
    	    unpackQKVO,
    	    transpose2D,
    	    createTensorBuffer
    	};
    	return utils;
    }

    var float32Ops;
    var hasRequiredFloat32Ops;

    function requireFloat32Ops () {
    	if (hasRequiredFloat32Ops) return float32Ops;
    	hasRequiredFloat32Ops = 1;
    	const { unpackQKVO, transpose2D } = requireUtils();

    	const Relu = (arr) => {
    	    const output = new Float32Array(arr);
    	    for (let i = 0; i < output.length; i++) {
    	        output[i] = output[i] > 0 ? output[i] : 0;
    	    }
    	    return output;
    	};

    	const Sigmoid = (arr) => {
    	    const output = new Float32Array(arr);
    	    for (let i = 0; i < output.length; i++) {
    	        output[i] = 1 / (1 + Math.exp(-output[i]));
    	    }
    	    return output;
    	};

    	const Tanh = (arr) => {
    	    const output = new Float32Array(arr);
    	    for (let i = 0; i < output.length; i++) {
    	        output[i] = Math.tanh(output[i]);
    	    }
    	    return output;
    	};

    	const Softmax = (arr) => {
    	    const output = new Float32Array(arr);
    	    const maxVal = Math.max(...output);
    	    let sum = 0;

    	    for (let i = 0; i < output.length; i++) {
    	        output[i] = Math.exp(output[i] - maxVal);
    	        sum += output[i];
    	    }

    	    for (let i = 0; i < output.length; i++) {
    	        output[i] /= sum;
    	    }

    	    return output;
    	};

    	const Linear = (arr) => {
    	    return new Float32Array(arr);
    	};

    	const DReLu = (arr) => {
    	    const output = new Float32Array(arr);
    	    for (let i = 0; i < output.length; i++) {
    	        output[i] = output[i] > 0 ? 1 : 0;
    	    }
    	    return output;
    	};

    	const DSigmoid = (arr) => {
    	    const output = new Float32Array(arr);
    	    for (let i = 0; i < output.length; i++) {
    	        const s = 1 / (1 + Math.exp(-output[i]));
    	        output[i] = s * (1 - s);
    	    }
    	    return output;
    	};

    	const DTanh = (arr) => {
    	    const output = new Float32Array(arr);
    	    for (let i = 0; i < output.length; i++) {
    	        const t = Math.tanh(output[i]);
    	        output[i] = 1 - t * t;
    	    }
    	    return output;
    	};

    	const DSoftmax = (arr) => {

    	    return new Float32Array(arr.length).fill(1);
    	};

    	const DLinear = (arr) => {
    	    const output = new Float32Array(arr.length);
    	    output.fill(1);
    	    return output;
    	};

    	const element_wise_add = (arr1, arr2) => {
    	    const output = new Float32Array(arr1.length);

    	    for (let i = 0; i < arr1.length; i++) {
    	        output[i] = arr1[i] + arr2[i];
    	    }

    	    return output;
    	};

    	const MatMul = (input, inputSize, outputSize, weights, biases) => {

    	    const output = new Float32Array(outputSize);

    	    output.set(biases);

    	    for (let i = 0; i < inputSize; i++) {
    	        const inputVal = input[i];
    	        const rowStart = i * outputSize;
    	        const rowEnd = rowStart + outputSize;
    	        const weightRow = weights.subarray(rowStart, rowEnd);

    	        for (let j = 0; j < outputSize; j++) {
    	            output[j] += inputVal * weightRow[j];
    	        }
    	    }

    	    return output;
    	};

    	const getEmbeddings = (tokenVector, embeddingDim, lookup) => {
    	    const output = new Float32Array(tokenVector.length * embeddingDim);

    	    // helper function
    	    const getRow = (tokenID) => {
    	        const start = tokenID * embeddingDim;

    	        return lookup.subarray(start, start + embeddingDim);
    	    };

    	    const sequence_length = tokenVector.length;

    	    for (let i = 0; i < sequence_length; i++) {
    	        const row = getRow(tokenVector[i]);

    	        output.set(row, i * embeddingDim);
    	    }

    	    return output;
    	};

    	const DenseForward = (input, weightShape, activationFuncType, weights, biases) => {
    	    const [inputSize, outputSize] = weightShape;
    	    
    	    // map activation function string to the activation functions above
    	    const activationFunction = {
    	        "relu": Relu,
    	        "sigmoid":Sigmoid,
    	        "tanh":Tanh,
    	        "linear":Linear,
    	        "softmax":Softmax
    	    };

    	    const output = new Float32Array(outputSize);

    	    output.set(biases);

    	    for (let i = 0; i < inputSize; i++) {
    	        const inputVal = input[i];

    	        const rowStart = i * outputSize;
    	        const rowEnd = rowStart + outputSize;
    	        const weightRow = weights.subarray(rowStart, rowEnd);

    	        for (let j = 0; j < outputSize; j++) {
    	            output[j] += inputVal * weightRow[j];
    	        }
    	    }

    	    return {
    	        z_values: output,
    	        activated_output: activationFunction[activationFuncType](output)
    	    };
    	};

    	const positionalDenseForward = (input, weights, biases, weightShape, seqLen, activationFunc, returnSequence = true) => {
    	    // map activation function string to the activation functions above
    	    const activationFunction = {
    	        "relu": Relu,
    	        "sigmoid":Sigmoid,
    	        "tanh":Tanh,
    	        "linear":Linear,
    	        "softmax":Softmax
    	    };

    	    const [featureSize, units] = weightShape; // [featureSize, units]
    	    const returnSequenceEnabled = returnSequence !== false;
    	    const outputLength = returnSequenceEnabled ? units * seqLen : units;
    	    const activatedOutput = new Float32Array(outputLength);
    	    const z_values = new Float32Array(outputLength);

    	    // apply the same shared dense projection at every timestep
    	    for (let t = 0; t < seqLen; t++) {
    	        const input_featureOffset = t * featureSize;
    	        const input_feature = input.subarray(input_featureOffset, input_featureOffset + featureSize);

    	        const z_t = MatMul(input_feature, featureSize, units, weights, biases);

    	        const output = activationFunction[activationFunc](z_t);

    	        // when returnSequence is false only the last timestep is written out
    	        const writeOffset = returnSequenceEnabled ? t * units : (t === seqLen - 1 ? 0 : -1);
    	        if (writeOffset >= 0) {
    	            z_values.set(z_t, writeOffset);
    	            activatedOutput.set(output, writeOffset);
    	        }
    	    }

    	    return {
    	        activatedOutput: activatedOutput,
    	        z_values: z_values
    	    }
    	};

    	const ConvolveForward = (input, inputShape, outputShape, kernelShape, activationFuncType, weights, biases) => {
    	    const [f, kh, kw, d] = kernelShape;
    	    const [iH, iW, iD] = inputShape;
    	    const [oH, oW, oD] = outputShape;

    	    // map activation function string to the activation functions above
    	    const activationFunction = {
    	        "relu": Relu,
    	        "sigmoid":Sigmoid,
    	        "tanh":Tanh,
    	        "linear":Linear,
    	        "softmax":Softmax
    	    };

    	    const output = new Float32Array(oH * oW * oD);
    	    const padTop = oH === iH ? Math.floor((kh - 1) / 2) : 0;
    	    const padLeft = oW === iW ? Math.floor((kw - 1) / 2) : 0;

    	    for (let h = 0; h < oH; h++) {
    	        for (let w = 0; w < oW; w++) {
    	            for (let filter = 0; filter < f; filter++) {
    	                let sum = biases ? biases[filter] : 0;

    	                for (let kernelH = 0; kernelH < kh; kernelH++) {
    	                    const inputH = h + kernelH - padTop;
    	                    if (inputH < 0 || inputH >= iH) continue;

    	                    for (let kernelW = 0; kernelW < kw; kernelW++) {
    	                        const inputW = w + kernelW - padLeft;
    	                        if (inputW < 0 || inputW >= iW) continue;

    	                        const inputBase = (inputH * iW + inputW) * iD;
    	                        const weightBase = ((filter * kh + kernelH) * kw + kernelW) * d;
    	                        const channelLimit = d - (d % 4);

    	                        for (let channel = 0; channel < channelLimit; channel += 4) {
    	                            sum += input[inputBase + channel] * weights[weightBase + channel];
    	                            sum += input[inputBase + channel + 1] * weights[weightBase + channel + 1];
    	                            sum += input[inputBase + channel + 2] * weights[weightBase + channel + 2];
    	                            sum += input[inputBase + channel + 3] * weights[weightBase + channel + 3];
    	                        }

    	                        for (let channel = channelLimit; channel < d; channel++) {
    	                            sum += input[inputBase + channel] * weights[weightBase + channel];
    	                        }
    	                    }
    	                }

    	                output[(h * oW + w) * oD + filter] = sum;
    	            }
    	        }
    	    }

    	    const activatedOutput = activationFunction[activationFuncType](output);

    	    return {
    	        z_values: output,
    	        activated_output: activatedOutput
    	    };
    	};

    	const MaxPooling = (arr, pool_size, inputShape, outputShape, strides) => {
    	    const [poolH, poolW] = pool_size;
    	    const [inputH, inputW, inputD] = inputShape;
    	    const [outputH, outputW, outputD] = outputShape;

    	    const output = new Float32Array(outputH * outputW * outputD);
    	    const maxIdexes = new Int32Array(outputH * outputW * outputD);

    	    for (let d = 0; d < inputD; d++) {
    	        for (let i = 0; i < outputH; i++) {
    	            for (let j = 0; j < outputW; j++) {
    	                let maxVal = -Infinity;
    	                let maxIdx = -1;
    	                // Define the window boundaries based on strides
    	                const startH = i * strides;
    	                const startW = j * strides;

    	                for (let ph = 0; ph < poolH; ph++) {
    	                    for (let pw = 0; pw < poolW; pw++) {
    	                        const currH = startH + ph;
    	                        const currW = startW + pw;

    	                        // Check bounds to handle cases where window might exceed input dimensions
    	                        if (currH < inputH && currW < inputW) {
    	                            // Calculate index in the flattened 1D array
    	                            const idx = (currH * inputW * inputD) + (currW * inputD) + d;
    	                            const val = arr[idx];
    	                            if (val > maxVal) {
    	                                maxVal = val;
    	                                maxIdx = idx;
    	                            }	                        }
    	                    }
    	                }
    	                // Set the max value in the output array
    	                const outIdx = (i * outputW * outputD) + (j * outputD) + d;
    	                output[outIdx] = maxVal === -Infinity ? 0 : maxVal;
    	                maxIdexes[outIdx] = maxIdx;
    	            }
    	        }
    	    }
    	    return {
    	        output: output,
    	        maxIndices: maxIdexes
    	    };
    	};

    	const recurrentMatMul = (input, prevHiddenState, weightShape, input_weights, recurrent_weights, biases) => {

    	    const [inputSize, units] = weightShape;

    	    const output = new Float32Array(units);

    	    for (let j = 0; j < units; j++) {
    	        let z = biases[j];

    	        for (let i = 0; i < inputSize; i++) {
    	            z += input[i] * input_weights[i * units + j];
    	        }

    	        for (let h = 0; h < units; h++) {
    	            z += prevHiddenState[h] * recurrent_weights[h * units + j];
    	        }

    	        output[j] = z;
    	    }

    	    return output;
    	};

    	const recurrentForward = (input, weightShape, weights, biases, seqLen, returnSequence, activationFunc) => {

    	    // map activation function string to the activation functions above
    	    const activationFunction = {
    	        "relu": Relu,
    	        "sigmoid":Sigmoid,
    	        "tanh":Tanh,
    	        "linear":Linear,
    	        "softmax":Softmax
    	    };

    	    const [featureSize, units] = weightShape; // [featureSize, units, units, units] or just [featureSize, units]. Featuresize * units is for input recurrent weights and units * units is for recurrent weights.

    	    const input_weights_Size = featureSize * units;
    	    const recurrent_weights_size = units * units;

    	    const input_weights = weights.subarray(0, input_weights_Size);
    	    const recurrent_weights = weights.subarray(-recurrent_weights_size); // get the remaining weights

    	    // initialized hidden state
    	    let hidden_state = new Float32Array(units).fill(0);

    	    const all_z_values = new Float32Array(units * seqLen);
    	    const all_hidden_states = new Float32Array(units * seqLen);

    	    // loop through sequence
    	    for (let t = 0; t < seqLen; t++) {
    	        const input_featureOffset = t * featureSize;
    	        const input_feature = input.subarray(input_featureOffset, input_featureOffset + featureSize);

    	        // run recurrent matmul
    	        const z_per_timeStep = recurrentMatMul(input_feature, hidden_state, weightShape, input_weights, recurrent_weights, biases);

    	        // after the recurrent matmul, perform the activation function and it will become the prev hidden state
    	        hidden_state = activationFunction[activationFunc](z_per_timeStep);

    	        // write the z_per_timeStep (the pre-activated vector) to the `all_z_values` buffer for backprop derivative and BPTT
    	        all_z_values.set(z_per_timeStep, t * units);
    	        // write the hidden state to the `all_hidden_state` buffer.
    	        all_hidden_states.set(hidden_state, t * units);
    	    }

    	    // if `returnSequence` is true, return the entire hidden states, otherwise return only the last N elements representing the last vector
    	    const finalOutput = returnSequence ? all_hidden_states : all_hidden_states.subarray(-units);
    	    const final_z_values = all_z_values;


    	    return {
    	        activatedOutput: finalOutput,
    	        z_values: final_z_values
    	    }

    	};

    	const transConvForward = (input, inputShape, outputShape, strides, filters, weightShape, activationType, weights, biases) => {
    	    
    	    const [iH, iW, iD] = inputShape;
    	    const [oH, oW, oD] = outputShape;
    	    const [f, kh, kw, d] = weightShape;

    	    // map activation function string to the activation functions above
    	    const activationFunction = {
    	        "relu": Relu,
    	        "sigmoid":Sigmoid,
    	        "tanh":Tanh,
    	        "linear":Linear,
    	        "softmax":Softmax
    	    };

    	    const output = new Float32Array(oH * oW * oD);

    	    // Sanity checks
    	    if (d !== iD) {
    	        throw new Error(`TransConv: weight input depth (${d}) != input depth (${iD})`);
    	    }

    	    if (f !== oD) {
    	        throw new Error(`TransConv: number of filters (${f}) != output depth (${oD})`);
    	    }

    	    if (filters !== f) {
    	        throw new Error(`TransConv: filters (${filters}) != weightShape[0] (${f})`);
    	    }

    	    // Clear output first (just in case)
    	    output.fill(0);

    	    /*
    	     * Bias is added ONCE per output element
    	     */
    	    for (let y = 0; y < oH; y++) {
    	        for (let x = 0; x < oW; x++) {

    	            const outputBase = (y * oW + x) * f;

    	            for (let filter = 0; filter < f; filter++) {
    	                output[outputBase + filter] += biases[filter];
    	            }
    	        }
    	    }

    	    const padH = Math.max(0, (iH - 1) * strides + kh - oH);
    	    const padW = Math.max(0,(iW - 1) * strides + kw - oW);
    	    const padTop = Math.floor(padH / 2);
    	    const padLeft = Math.floor(padW / 2);

    	    for (let iy = 0; iy < iH; iy++) {
    	        for (let ix = 0; ix < iW; ix++) {

    	            const inputBase = (iy * iW + ix) * iD;

    	            for (let ky = 0; ky < kh; ky++) {

    	                const oy = iy * strides + ky - padTop;

    	                // Kernel row falls outside output.
    	                if (oy < 0 || oy >= oH) continue;

    	                for (let kx = 0; kx < kw; kx++) {

    	                    const ox = ix * strides + kx - padLeft;

    	                    // Kernel column falls outside output.
    	                    if (ox < 0 || ox >= oW) continue;

    	                    const outputBase = (oy * oW + ox) * f;

    	                    /*
    	                     * For every output filter, accumulate the
    	                     * input channels multiplied by the kernel.
    	                     */
    	                    for (let filter = 0; filter < f; filter++) {

    	                        let sum = 0;

    	                        const weightBase = ((filter * kh + ky) * kw + kx) * d;

    	                        for (let c = 0; c < d; c++) {
    	                            sum += input[inputBase + c] * weights[weightBase + c];
    	                        }

    	                        output[outputBase + filter] += sum;
    	                    }
    	                }
    	            }
    	        }
    	    }

    	    const activatedOutput = activationFunction[activationType](output);

    	    return {
    	        z_values: output,
    	        activated_output: activatedOutput 
    	    };
    	};

    	const computelayerNorm = (input, size, gamma, beta, eps) => {
    	    let mean = 0;

    	    for (let i = 0; i < size; i++) {
    	        mean += input[i];
    	    }
    	    mean /= size;

    	    let variance = 0;
    	    for (let i = 0; i < size; i++) {
    	        variance += (input[i] - mean) ** 2;
    	    }

    	    variance /= size;

    	    const std = Math.sqrt(variance + eps);
    	    const outputs = new Float32Array(size);

    	    for (let i = 0; i < size; i++) {
    	        const xHat = (input[i] - mean) / std;
    	        outputs[i] = gamma[i] * xHat + beta[i];
    	    }

    	    return outputs;
    	};

    	const projectToQKV = (input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embeddingDim, sequenceLen ) => {
    	    const Q = new Float32Array(sequenceLen * embeddingDim);
    	    const K = new Float32Array(sequenceLen * embeddingDim);
    	    const V = new Float32Array(sequenceLen * embeddingDim);

    	    for (let t = 0; t < sequenceLen; t++) {
    	        const tokenVec = input.subarray(t * embeddingDim, (t + 1) * embeddingDim);
    	        Q.set(MatMul(tokenVec, embeddingDim, embeddingDim, Q_weights, Q_bias), t * embeddingDim);
    	        K.set(MatMul(tokenVec, embeddingDim, embeddingDim, K_weights, K_bias), t * embeddingDim);
    	        V.set(MatMul(tokenVec, embeddingDim, embeddingDim, V_weights, V_bias), t * embeddingDim);
    	    }

    	    return {
    	        Q: Q,
    	        K: K,
    	        V: V
    	    }
    	};

    	const dotProduct = (arr1, arr2, inputSize, outputSize) => {
    	    const output = new Float32Array(outputSize);

    	    for (let i = 0; i < inputSize; i++) {
    	        const inputVal = arr1[i];

    	        const rowStart = i * outputSize;
    	        const rowEnd = rowStart + outputSize;
    	        const inputVal2 = arr2.subarray(rowStart, rowEnd);

    	        for (let j = 0; j < outputSize; j++) {
    	            output[j] += inputVal * inputVal2[j];
    	        }
    	    }

    	    return output;
    	};

    	const scale = (input, scalingValue) => {
    	    const output = input;

    	    for (let i = 0; i < input.length; i++) {
    	        output[i] /= scalingValue;
    	    }

    	    return output;
    	};

    	const CoreSimpleAttention = (input, weights, biases, embedDim, seqLen, dkRoot, useCausalMasking) => {
    	    const {Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias} = unpackQKVO(weights, biases, null, null, embedDim);

    	    const {Q, K, V} = projectToQKV(input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embedDim, seqLen);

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

    	        if (useCausalMasking) {
    	            for (let future = t + 1; future < seqLen; future++) {
    	                row[future] = -1e9;
    	            }
    	        }
    	        softmaxOutput.set(Softmax(row), t * seqLen);
    	    }

    	    const output = new Float32Array(seqLen * embedDim);
    	    for (let t = 0; t < seqLen; t++) {
    	        const srow = softmaxOutput.subarray(t * seqLen, (t + 1) * seqLen);
    	        const orow = dotProduct(srow, V, seqLen, embedDim); // inputSize=seqLen, outputSize=embedDim
    	        output.set(orow, t * embedDim);
    	    }

    	    const output_object = {
    	        X: input,
    	        Q: Q, 
    	        K: K, 
    	        V: V,
    	        S: softmaxOutput,
    	        output: output
    	    };

    	    return output_object;
    	};

    	const CoreMultiHeadAttention = (input, weights, biases, embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking) => {
    	    // 1. Unpack Q, K, V, and O
    	    const { Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, O_weights, O_bias } = unpackQKVO(weights, biases, null, null, embedDim, true);

    	    // 2. Project Input to Q, K, V [seqLen, embedDim]
    	    const {Q, K, V} = projectToQKV(input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embedDim, seqLen);

    	    const mhaOutput = new Float32Array(seqLen * embedDim);

    	    const scoresPerHead = seqLen * seqLen;
    	    const S_per_head = new Float32Array(numHeads * scoresPerHead);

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

    	        // causal masking
    	        if (useCausalMasking) {
    	            for (let i = 0; i < seqLen; i++) {
    	                for (let j = i + 1; j < seqLen; j++) {
    	                    scores[i * seqLen + j] = -1e9;
    	                }
    	            }
    	        }
    	    
    	        // scale scores
    	        const scaledVals = scale(scores, dkRoot);

    	        // apply softmax to scaled scores
    	        const softmaxOutput = new Float32Array(seqLen * seqLen);
    	        for (let t = 0; t < seqLen; t++) {
    	            const row = scaledVals.subarray(t * seqLen, (t + 1) * seqLen);
    	            const softmaxRow = Softmax(row);
    	            softmaxOutput.set(softmaxRow, t * seqLen);
    	        }
    	        
    	        S_per_head.set(softmaxOutput, h * scoresPerHead);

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
    	        finalOutput.set(MatMul(mhaRow, embedDim, embedDim, O_weights, O_bias), t * embedDim);
    	    }

    	    const output_object = {
    	        X: input,
    	        Q: Q, 
    	        K: K, 
    	        V: V,
    	        mhaOutput: mhaOutput,
    	        S_perHead: S_per_head,
    	        finalOutput: finalOutput
    	    };

    	    return output_object;
    	};

    	const SinusoidalPositionalEncoding = (input, embeddingDim, sequenceLength) => {
    	   if (input.length !== embeddingDim * sequenceLength) {
    	        throw new Error(
    	            `Sinusoidal positional encoding shape mismatch: input length ${input.length}, ` +
    	            `expected ${embeddingDim * sequenceLength}`
    	        );
    	    }

    	    const output = new Float32Array(input);

    	    for (let pos = 0; pos < sequenceLength; pos++) {
    	        const offset = pos * embeddingDim;

    	        let i = 0;

    	        // Unroll the embedding-dimension loop four times per iteration.
    	        for (; i <= embeddingDim - 4; i += 4) {
    	            const pairIndex = Math.floor(i / 2);
    	            const exponent = (2 * pairIndex) / embeddingDim;
    	            const angle = pos / Math.pow(10000, exponent);

    	            output[offset + i] += (i % 2 === 0) ? Math.sin(angle) : Math.cos(angle);

    	            const pairIndex1 = Math.floor((i + 1) / 2);
    	            const exponent1 = (2 * pairIndex1) / embeddingDim;
    	            const angle1 = pos / Math.pow(10000, exponent1);
    	            output[offset + i + 1] += (i % 2 === 1) ? Math.sin(angle1) : Math.cos(angle1);

    	            const pairIndex2 = Math.floor((i + 2) / 2);
    	            const exponent2 = (2 * pairIndex2) / embeddingDim;
    	            const angle2 = pos / Math.pow(10000, exponent2);
    	            output[offset + i + 2] += (i % 2 === 0) ? Math.sin(angle2) : Math.cos(angle2);

    	            const pairIndex3 = Math.floor((i + 3) / 2);
    	            const exponent3 = (2 * pairIndex3) / embeddingDim;
    	            const angle3 = pos / Math.pow(10000, exponent3);
    	            output[offset + i + 3] += (i % 2 === 1) ? Math.sin(angle3) : Math.cos(angle3);
    	        }

    	        for (; i < embeddingDim; i++) {
    	            const pairIndex = Math.floor(i / 2);
    	            const exponent = (2 * pairIndex) / embeddingDim;
    	            const angle = pos / Math.pow(10000, exponent);

    	            output[offset + i] += (i % 2 === 0) ? Math.sin(angle) : Math.cos(angle);
    	        }
    	    }

    	    return output;
    	};

    	float32Ops = {
    	    Relu,
    	    Sigmoid,
    	    Tanh,
    	    Softmax,
    	    Linear,
    	    DReLu,
    	    DSigmoid,
    	    DTanh,
    	    DSoftmax,
    	    DLinear,
    	    element_wise_add,
    	    getEmbeddings,
    	    DenseForward,
    	    positionalDenseForward,
    	    ConvolveForward,
    	    recurrentForward,
    	    MaxPooling,
    	    transConvForward,
    	    computelayerNorm,
    	    CoreSimpleAttention,
    	    CoreMultiHeadAttention,
    	    SinusoidalPositionalEncoding
    	};
    	return float32Ops;
    }

    var entry;
    var hasRequiredEntry;

    function requireEntry () {
    	if (hasRequiredEntry) return entry;
    	hasRequiredEntry = 1;
    	const errFlags = requireErr_flags();

    	/**
    	  * this runtime version only needs feedforward related functions.
    	  * No need to use native bindings
    	  */

    	const functions = requireFloat32Ops();

    	/**
    	 * @function relu
    	 * @param {Float32Array} input - 1D array of features 
    	 * @returns - 1D array of activated features (Using ReLu)
    	 */
    	const relu = (input) => functions.Relu(input);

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
    	const dsoftmax = (input) => functions.DSoftmax(input);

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
    	};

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
    	);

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

    	entry = {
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
    	};
    	return entry;
    }

    var inputLayer;
    var hasRequiredInputLayer;

    function requireInputLayer () {
    	if (hasRequiredInputLayer) return inputLayer;
    	hasRequiredInputLayer = 1;
    	/**
    	 * 
    	 * @param {Object} shapeConfig shape configuration object to set the size and shape the network is expecting
    	 * @returns {Object} input layer config 
    	 */
    	const inputConfig = (shapeConfig) => {
    	    try {
    	        if (shapeConfig.featureSize && shapeConfig.sequenceLength) {
    	            const { featureSize, sequenceLength } = shapeConfig;
    	            return {
    	                layer_name: "Input Layer",
    	                layer_size: featureSize * sequenceLength,
    	                input_shape: [1, 1, featureSize, sequenceLength]
    	            };
    	        }
    	        else if (shapeConfig.features) {
    	            const features = shapeConfig.features;
    	            return {
    	                layer_name: "Input Layer",
    	                layer_size: features,
    	                input_shape: [1, 1, features, 1]
    	            };
    	        }
    	        else if (shapeConfig.height && shapeConfig.width && shapeConfig.depth) {
    	            const { height, width, depth } = shapeConfig;

    	            return {
    	                layer_name: "Input Layer",
    	                layer_size: height * width * depth,
    	                input_shape: [height, width, depth]
    	            };
    	        } 
    	        else {
    	            throw new Error(`[ERROR]------- Invalid input shape config`);
    	        }
    	    } 
    	    catch (error) {
    	        console.error(error.message);
    	    }
    	};

    	inputLayer = inputConfig;
    	return inputLayer;
    }

    var connectedLayer;
    var hasRequiredConnectedLayer;

    function requireConnectedLayer () {
    	if (hasRequiredConnectedLayer) return connectedLayer;
    	hasRequiredConnectedLayer = 1;
    	const { DenseForward } = requireEntry();
    	const errFlags = requireErr_flags();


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
    	};


    	connectedLayer = {
    	    feedforward,
    	};
    	return connectedLayer;
    }

    var convolutionalLayer;
    var hasRequiredConvolutionalLayer;

    function requireConvolutionalLayer () {
    	if (hasRequiredConvolutionalLayer) return convolutionalLayer;
    	hasRequiredConvolutionalLayer = 1;
    	const { ConvolveForward } = requireEntry();
    	const errFlags = requireErr_flags();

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
    	    };

    	    return {
    	        outputs: activated_output,
    	        z_values: z_values,
    	    };
    	};

    	convolutionalLayer = {
    	    feedforward
    	};
    	return convolutionalLayer;
    }

    var maxPooling;
    var hasRequiredMaxPooling;

    function requireMaxPooling () {
    	if (hasRequiredMaxPooling) return maxPooling;
    	hasRequiredMaxPooling = 1;
    	const { MaxPool } = requireEntry();
    	const errFlags = requireErr_flags();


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
    	};

    	maxPooling = {
    	    feedforward,
    	};
    	return maxPooling;
    }

    var embeddingLayer;
    var hasRequiredEmbeddingLayer;

    function requireEmbeddingLayer () {
    	if (hasRequiredEmbeddingLayer) return embeddingLayer;
    	hasRequiredEmbeddingLayer = 1;
    	const { getEmbeddings } = requireEntry();
    	const errFlags = requireErr_flags();


    	const feedforward = (data) => {
    	    const layerData = data.layerData;
    	    const embeddingDim = layerData.embeddingDim;
    	    const input = data.input;
    	    const weights = layerData.weights;

    	    const output = getEmbeddings(input, weights, embeddingDim);

    	    if (output.some(v => Number.isNaN(v))) {
    	        console.error("NaN detected during feedforward in embedding layer");
    	        throw new Error(errFlags.NAN_ERR);
    	    }
    	    
    	    return {
    	        outputs: output, 
    	        z_values: output,
    	    };
    	};

    	embeddingLayer = {
    	    feedforward
    	};
    	return embeddingLayer;
    }

    var recurrentCell;
    var hasRequiredRecurrentCell;

    function requireRecurrentCell () {
    	if (hasRequiredRecurrentCell) return recurrentCell;
    	hasRequiredRecurrentCell = 1;
    	const bindings = requireEntry();
    	const errFlag = requireErr_flags();
    	const { recurrentForward } = bindings;

    	/**
    	 * Forward pass over the whole sequence in one native call.
    	 */
    	const feedforward = (data) => {
    	    const { layerData } = data;
    	    const seqLen = layerData.seqLen || 1;
    	    const activationFuncString = layerData.activation_function.name;
    	    const weights = layerData.weights;
    	    const biases = layerData.biases;

    	    const { activatedOutput, z_values } = recurrentForward(
    	        data.input,
    	        weights,
    	        biases,
    	        layerData.weightShape,
    	        seqLen,
    	        activationFuncString,
    	        layerData.return_sequence,
    	    );

    	    if (activatedOutput.some(Number.isNaN)) {
    	        console.error('NaN detected in activated outputs during feedforward in Recurrent Cell');
    	        throw new Error(errFlag.NAN_ERR);
    	    }
    	    if (z_values.some(Number.isNaN)) {
    	        console.error('NaN detected in z values during feedforward in Recurrent Cell');
    	        throw new Error(errFlag.NAN_ERR);
    	    }

    	    layerData.cache = { 
    	        layer_output: activatedOutput 
    	    };

    	    return {
    	        outputs: activatedOutput,
    	        z_values: z_values,
    	    };
    	};

    	recurrentCell = {
    	    feedforward,
    	};
    	return recurrentCell;
    }

    var transConv;
    var hasRequiredTransConv;

    function requireTransConv () {
    	if (hasRequiredTransConv) return transConv;
    	hasRequiredTransConv = 1;
    	const {transConvForward} = requireEntry();
    	const errFlags = requireErr_flags();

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
    	    };

    	    return {
    	        outputs: activated_output,
    	        z_values: z_values,
    	    }
    	};

    	transConv = {
    	    feedforward
    	};
    	return transConv;
    }

    var reshape;
    var hasRequiredReshape;

    function requireReshape () {
    	if (hasRequiredReshape) return reshape;
    	hasRequiredReshape = 1;
    	const feedforward = (data) => {
    	    return {
    	        outputs: data.input,
    	        z_values: data.input,
    	    }
    	};


    	reshape = {
    	    feedforward,
    	};
    	return reshape;
    }

    var simpleAttention;
    var hasRequiredSimpleAttention;

    function requireSimpleAttention () {
    	if (hasRequiredSimpleAttention) return simpleAttention;
    	hasRequiredSimpleAttention = 1;
    	const { CoreSimpleAttention } = requireEntry();

    	const feedforward = (data) => {
    	    const layerData = data.layerData;
    	    const input = data.input;
    	    const weights = layerData.weights;
    	    const biases = layerData.biases;

    	    const { embedDim, dkRoot, seqLen, useCausalMasking } = layerData;

    	    const {X, Q, K, V, S, output} = CoreSimpleAttention(input, weights, biases, embedDim, seqLen, dkRoot, useCausalMasking);

    	    layerData.cache = {
    	        X: X,
    	        Q: Q, 
    	        K: K, 
    	        V: V,
    	        S: S
    	    };

    	    if (output.some(v => Number.isNaN(v))) throw new Error("[ERROR]---- output array has NaNs (Simple Attention during feed forward)");

    	    return {
    	        outputs: output,
    	        z_values: output,
    	    };
    	};


    	simpleAttention = {
    	    feedforward,
    	};
    	return simpleAttention;
    }

    var MultiHeadAttention;
    var hasRequiredMultiHeadAttention;

    function requireMultiHeadAttention () {
    	if (hasRequiredMultiHeadAttention) return MultiHeadAttention;
    	hasRequiredMultiHeadAttention = 1;
    	const { CoreMultiHeadAttention} = requireEntry();
    	const errFlags = requireErr_flags();

    	const feedforward = (data) => {

    	    const layerData = data.layerData;
    	    const input = data.input;

    	    const {embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking, weights, biases} = layerData;

    	    const {Q, K, V, mhaOutput, S_perHead, finalOutput} = CoreMultiHeadAttention(input, weights, biases,  embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking);

    	    layerData.cache = {
    	        X: input,
    	        Q: Q, 
    	        K: K, 
    	        V: V,
    	        mhaOutput: mhaOutput,
    	        S_perHead: S_perHead
    	    };

    	    if (finalOutput.some(v => Number.isNaN(v))) {
    	        console.error("[ERROR] output array has NaNs (Multi-Head Attention during feed forward)");
    	        throw new Error(errFlags.NAN_ERR);
    	    }

    	    return {
    	        outputs: finalOutput,
    	        z_values: finalOutput,
    	    };
    	};

    	MultiHeadAttention = {
    	    feedforward,
    	};
    	return MultiHeadAttention;
    }

    var layerNorm;
    var hasRequiredLayerNorm;

    function requireLayerNorm () {
    	if (hasRequiredLayerNorm) return layerNorm;
    	hasRequiredLayerNorm = 1;
    	const { computeLayerNorm } = requireEntry();
    	const errFlags = requireErr_flags();

    	const feedforward = (data) => {
    	    const input = data.input;
    	    const layerData = data.layerData;
    	    const weights = layerData.weights;
    	    const biases = layerData.biases;

    	    const eps = layerData.eps || 1e-5;
    	    const D = input.length;

    	    const outputs = computeLayerNorm(input, weights, biases, D, eps);

    	    if (outputs.some(v => Number.isNaN(v))) {
    	        console.error("NaN detected after normalization operation on layerNorm");
    	        throw new Error(errFlags.NAN_ERR);
    	    }

    	    layerData.cache = {
    	        X: input
    	    };

    	    return { 
    	        outputs: outputs, 
    	        z_values: outputs, 
    	    };
    	};

    	layerNorm = {
    	    feedforward
    	};
    	return layerNorm;
    }

    var residual;
    var hasRequiredResidual;

    function requireResidual () {
    	if (hasRequiredResidual) return residual;
    	hasRequiredResidual = 1;
    	const cache = new Map();

    	const setResidual = (modelID, tensor) => {
    	    cache.set(modelID, tensor);
    	};

    	const getResidual = (modelID) => {
    	    const cached = cache.get(modelID);

    	    if (!cached) {
    	        console.log("No cached input to return. This is error will occur if you haven't start a residual connection by adding a `residualStart()` in your model.");
    	        throw new Error("ERR_NO_RESIDUAL_CACHED");
    	    }

    	    // removes the cached input, ending the residual connection
    	    cache.delete(modelID);
    	    return cached;
    	};

    	residual = {
    	    setResidual,
    	    getResidual
    	};
    	return residual;
    }

    var residual_start;
    var hasRequiredResidual_start;

    function requireResidual_start () {
    	if (hasRequiredResidual_start) return residual_start;
    	hasRequiredResidual_start = 1;
    	const { setResidual } = requireResidual();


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
    	};



    	residual_start = {
    	    feedforward
    	};
    	return residual_start;
    }

    var residual_end;
    var hasRequiredResidual_end;

    function requireResidual_end () {
    	if (hasRequiredResidual_end) return residual_end;
    	hasRequiredResidual_end = 1;
    	const { element_wise_add } = requireEntry();
    	const { getResidual } = requireResidual();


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
    	};



    	residual_end = {
    	    feedforward
    	};
    	return residual_end;
    }

    var sinusoidal_positionalEncoding;
    var hasRequiredSinusoidal_positionalEncoding;

    function requireSinusoidal_positionalEncoding () {
    	if (hasRequiredSinusoidal_positionalEncoding) return sinusoidal_positionalEncoding;
    	hasRequiredSinusoidal_positionalEncoding = 1;
    	const { sinusoidalPE } = requireEntry();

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


    	sinusoidal_positionalEncoding = {
    	    feedforward,
    	};
    	return sinusoidal_positionalEncoding;
    }

    var positionalDense;
    var hasRequiredPositionalDense;

    function requirePositionalDense () {
    	if (hasRequiredPositionalDense) return positionalDense;
    	hasRequiredPositionalDense = 1;
    	const { positionalDenseForward } = requireEntry();
    	const errFlags = requireErr_flags();

    	/**
    	 * Runs a shared dense projection over every timestep of the sequence.
    	 * `layerData.weights`/`layerData.biases` were loaded from the exported model.
    	 */
    	const feedforward = (data) => {
    	    const layerData = data.layerData;
    	    const input = data.input;
    	    const weights = layerData.weights;
    	    const biases = layerData.biases;
    	    const weightShape = layerData.weightShape;
    	    const seqLen = layerData.seqLen || 1;
    	    const activation = layerData.activation_function.name;
    	    const returnSequence = layerData.return_sequence ?? true;

    	    const { activatedOutput, z_values } = positionalDenseForward(
    	        input,
    	        weights,
    	        biases,
    	        weightShape,
    	        seqLen,
    	        activation,
    	        returnSequence,
    	    );

    	    if (activatedOutput.some(v => Number.isNaN(v)) || z_values.some(v => Number.isNaN(v))) {
    	        console.error("NaN detected during feedforward in positional dense layer");
    	        throw new Error(errFlags.NAN_ERR);
    	    }

    	    layerData.cache = {
    	        input: input,
    	        layer_output: activatedOutput,
    	        zs: z_values
    	    };

    	    return {
    	        outputs: activatedOutput,
    	        z_values: z_values,
    	    };
    	};

    	positionalDense = {
    	    feedforward,
    	};
    	return positionalDense;
    }

    var layers;
    var hasRequiredLayers;

    function requireLayers () {
    	if (hasRequiredLayers) return layers;
    	hasRequiredLayers = 1;
    	const activation = requireEntry();

    	// import modular functions of different layers.
    	const errFlags = requireErr_flags();
    	const inputConfig = requireInputLayer();
    	const ann = requireConnectedLayer();
    	const cnn = requireConvolutionalLayer();
    	const maxpool = requireMaxPooling();
    	const embedding = requireEmbeddingLayer();
    	const rnn = requireRecurrentCell();
    	const trans = requireTransConv();
    	const reshaper = requireReshape();
    	const simple_attention = requireSimpleAttention();
    	const mha = requireMultiHeadAttention();
    	const normModule = requireLayerNorm();
    	const residual_start = requireResidual_start();
    	const residual_end = requireResidual_end();
    	const spe = requireSinusoidal_positionalEncoding();
    	const pd = requirePositionalDense();

    	class Layers {
    	    /**
    	     * @method inputShape
    	     * @param {object} shapeConfig - specify the number of features
    	     * @returns {Object}
    	     * @example
    	     * model.sequentialBuild([
    	        layer.inputShape({features: 4}),
    	        layer.connectedLayer("relu", 5),
    	        layer.connectedLayer("softmax", 3);
    	     ]);

    	     the inputShape() method allows you to get the shape of your input.
    	     */
    	    inputShape = (shapeConfig) => inputConfig(shapeConfig);
    	    
    	    /**
    	     * @method reshape changes the dimensions (shape) of the data passing through it without changing the data values. This acts as the `input layer` to bridge data from layers that outputs 1D vector to be feed to convolutional layers which works on spatial grid-like data. 
    	     * @param targetShape specify the target shape for the data to be reshape. Default is `[28, 28, 3]`
    	     * @returns {Object} The reshape layer object configuration
    	    */
    	    reshape(targetShape = [28, 28, 3]) {

    	        return {
    	            layer_name: 'Reshape',
    	            targetShape: targetShape,
    	            isParametric: false,
    	            feedforward: (data) => reshaper.feedforward(data),
    	        }
    	    }

    	    /**
    	    * Creates an embedding layer for token encoding.
    	    *
    	    * @param {Number} vocabSize - The size of the vocabulary.
    	    * @param {Number} embeddingDim - The size of the dense vector used to represent each token.
    	    * @param {Number} maxSequenceLength - The length of the encoded token containing token IDs.
    	    * @returns {Object} - The embedding layer object configuration
    	    */
    	    embeddingLayer(vocabSize, embeddingDim, maxSequenceLength) {

    	        return {
    	            layer_name:"Embedding Layer",
    	            vocabSize: vocabSize,
    	            embeddingDim: embeddingDim,
    	            maxSequenceLength: maxSequenceLength,
    	            useBias: false, // Embedding layer doesn't have a bias
    	            shapeType: "sequential",
    	            isParametric: true,
    	            feedforward: (data) => embedding.feedforward(data),
    	        }
    	    }

    	    /**
    	     * A classic sinusoidal positional encoding
    	     * @returns {Object}
    	     */
    	    sinusoidalEncoding() {
    	        return {
    	            layer_name:"Sinusoidal Encoding",
    	            shapeType: "sequential",
    	            useBias: false,
    	            isParametric: false,
    	            feedforward: (data) => spe.feedforward(data),
    	        }
    	    }

    	    /**
    	     * @method connectedLayer
    	     * @param {Number} layer_size specify the number of neuron for this layer. Default is `5`
    	     * @param {String} activation specify the activation function for this layer (Available: sigmoid, relu, tanh, linear, softmax). Default is `relu`.
    	     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
    	     * @throws {Error} When activation function is undefined (no activation is provided) or layer size is not provided or it's 0
    	     * @returns {Object}
    	     *
    	     * Allows you to build a layer with number of neurons and the activation function to use in a layer. Stacking more layers will
    	     * build connected layers or multilayer perceptron
    	     */
    	    connectedLayer(layer_size = 5, activation_function = 'relu', useBias = true) {
    	        try {

    	            return {
    	                layer_name: "Connected Layer", 
    	                activation_function: activation[activation_function], 
    	                layer_size: layer_size,
    	                useBias: useBias,
    	                shapeType: "flat",
    	                isParametric: true,
    	                feedforward: (data) => ann.feedforward(data),
    	            };
    	        }
    	        catch (error) {
    	            console.error(error.message);
    	            throw error;
    	        }
    	    }

    	    /**
    	     * 
    	     * @method convolutionalLayer
    	     * @param {Number} filters - the number of filters for this convolutional layer. Produces the same number of output features
    	     * @param {Number} strides - It determines how much the filter overlaps with the input as it slides across.
    	     * @param {Array<Number>} kernel_size - the size of the kernel (or filter) that will slide and extracts input features
    	     * @param {String} activation_function - the activation function to be use for this layer
    	     * @param {String} padding - adds extra values (typically 0s) around the border of an input before applying a convolutional filter
    	     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
    	     * @throws {Error} - if any of the parameters are invalid.
    	     * @returns {Object}
    	     *
    	     * Allows you to add convolutional layers in your model architecture in sequential building.
    	     */
    	    convolutionalLayer(filters = 1, strides = 1, kernel_size = [3, 3], activation_function = 'relu', padding = 'same', useBias = true) {
    	        try {

    	            return {
    	                layer_name: "Convolutional Layer",
    	                activation_function: activation[activation_function],
    	                kernel_size: kernel_size,
    	                filters: filters,
    	                padding: padding.toLowerCase(),
    	                strides: strides,
    	                useBias: useBias,
    	                shapeType: "spatial",
    	                isParametric: true,
    	                feedforward: (data) => cnn.feedforward(data),
    	            }
    	        }
    	        catch (error) {
    	            console.error(error.message);
    	            throw error;
    	        }
    	    }

    	    /**
    	     * @method maxPooling
    	     * @param {Array<Number>} poolSize - determines the pool size window 
    	     * @param {Number} strides - It determines how much the pool window slides across the input tensor.
    	     * @param {String} padding - `same` or `valid`
    	     * @throws {Error} - if any of the values are 0s or negative for the pool size and strides or the padding is invalid
    	     *
    	     * `maxPooling` is use for downsampling operation that reduces the spatial dimensions of an input tensor by taking the maximum value over a defined sliding window
    	     */
    	    maxPooling(poolSize, strides = 1, padding = "same") {
    	        try {

    	            return {
    	                layer_name: "Max Pooling",
    	                poolSize: poolSize,
    	                padding: padding,
    	                strides: strides,
    	                shapeType: "spatial",
    	                isParametric: false,
    	                feedforward: (data) => maxpool.feedforward(data),
    	            }
    	        }
    	        catch (error) {
    	            console.error(error.message);
    	            throw error;
    	        }
    	    }

    	    /**
    	     * 
    	     * @param {Number} units This is the number of hidden units (neurons) in the layer. It dictates the dimensionality of the layer's output space and its internal memory state. 
    	     * @param {String} activation_function The activation function applied to the internal hidden state. Default value is `tanh`.
    	     * @param {Boolean} return_sequence default value is `false`. If `false`, Outputs only the final hidden state vector at the very last time step. If set to `true`, Outputs the hidden state vector for every single time step in the sequence. Must be set to `true` if another RNN layer follows.
    	     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
    	     */
    	    recurrentCell(units, activation_function = "tanh", return_sequence = false, useBias = true) {
    	        try {

    	            return {
    	                layer_name: "Recurrent Cell", 
    	                activation_function: activation[activation_function],
    	                units: units,
    	                return_sequence: return_sequence,
    	                useBias: useBias,
    	                shapeType: "sequential",
    	                isParametric: true,
    	                feedforward: (data) => rnn.feedforward(data),
    	            }
    	        }
    	        catch (error) {
    	            console.error(error.message);
    	            throw error;
    	        }
    	    }


    	    /**
    	     * 
    	     * @method transConvLayer
    	     * @param {Number} filters the number of filters for this convolutional layer. Produces the same number of output features
    	     * @param {Number} strides It determines how much the filter overlaps with the input as it slides across.
    	     * @param {Array<Number>} kernel_size the size of the kernel (or filter) that will slide and extracts input features
    	     * @param {String} activation_function the activation function to be use for this layer
    	     * @param {String} padding adds N amount of padding on all sides. Default is 0
    	     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
    	     * @return {Object} transConv layer configs
    	     * @throws {Error} if any of the parameters are invalid.
    	     */
    	    transConvLayer(filters = 1, strides = 1, kernel_size = [3, 3], activation_function = 'relu', padding = "Same", useBias = true) {
    	        try {

    	            return {
    	                layer_name: "Trans Convolution",
    	                activation_function: activation[activation_function],
    	                kernel_size: kernel_size,
    	                filters: filters,
    	                padding: padding.toLowerCase(),
    	                strides: strides,
    	                useBias: useBias,
    	                shapeType: "spatial",
    	                isParametric: true,
    	                feedforward: (data) => trans.feedforward(data),
    	            }
    	        }
    	        catch (error) {
    	            console.error(error.message);
    	            throw error;
    	        }
    	    }

    	    /**
    	     * @method `simpleAttention` layer is the implementation of an attention mechanism in its basic form.
    	     * @param {Boolean} useCausalMasking A boolean indicating whether to apply a causal mask to prevent tokens from attending to future tokens . Default is `false`
    	     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
    	     * @return {Object} simple attention layer configs
    	     */
    	    simpleAttention(useCausalMasking = false, useBias = true) {

    	        let function_name = "softmax";// default is softmax

    	        return {
    	            layer_name: "Simple Attention",
    	            useBias: useBias,
    	            activation_function: activation[function_name], 
    	            useBias: useBias,
    	            useCausalMasking: useCausalMasking,
    	            shapeType: "sequential",
    	            isParametric: true,
    	            feedforward: (data) => simple_attention.feedforward(data),
    	        };
    	    }

    	    /**
    	     * @method `multiHeadAttention` is the advance and improved variant of the existing `simpleAttention`. It splits Q, K, and V into different parts called `heads`
    	     * @param {number} numHeads Total number of attention heads. Default is `8.`
    	     * @param {Boolean} useCausalMasking A boolean indicating whether to apply a causal mask to prevent tokens from attending to future tokens . Default is `false`
    	     * @param {boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
    	     * @returns {object} multiHeadAttention config
    	     */
    	    multiHeadAttention(numHeads = 8, useCausalMasking = false, useBias = true) {
    	        try {
    	            if (numHeads <= 0 || !numHeads) {
    	                throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
    	            }
    	            
    	            let function_name = "softmax";// same for the simpleAttention, default is softmax

    	            return {
    	                layer_name: "Multi Head Attention",
    	                useBias: useBias,
    	                activation_function: activation[function_name],
    	                useBias: useBias,
    	                numHeads: numHeads,
    	                useCausalMasking: useCausalMasking,
    	                shapeType: "sequential",
    	                isParametric: true,
    	                feedforward: (data) => mha.feedforward(data),
    	            }

    	        }
    	        catch (error) {
    	            console.error(error.message);
    	            throw error;
    	        }
    	    }

    	    /**
    	    * @method layerNorm normalizes the activations of the previous layer for each individual sample independently.
    	    * @param {Number} eps Small epsilon constant to prevent division by zero. Default is 1e-5.
    	    * @returns {Object} LayerNorm configuration object
    	    */
    	    layerNorm(epsilon = 1e-5) {
    	        return {
    	            layer_name: "Layer Normalization",
    	            eps: epsilon,
    	            shapeType: "flat",
    	            useBias: true, // true by default
    	            isParametric: true,
    	            feedforward: (data) => normModule.feedforward(data),
    	        }
    	    }

    	    
    	    /**
    	     * this layer will cache the incoming input to be used by the `residualEnd`.
    	     */ 
    	    residualStart() {
    	        return {
    	            layer_name: "Residual Start",
    	            shapeType: null,
    	            endConnection: false,
    	            useBias: false,
    	            isParametric: false,
    	            feedforward: (data) => residual_start.feedforward(data),
    	        }
    	    }

    	    /**
    	     * this layer will use the cached original input by the `residualStart` and add the input to the transformed output
    	      */
    	    residualEnd() {
    	        return {
    	            layer_name: "Residual End",
    	            shapeType: null,
    	            endConnection: true,
    	            useBias: false,
    	            isParametric: false,
    	            feedforward: (data) => residual_end.feedforward(data),
    	        }
    	    }

    	    /**
    	     * A `positionalDense` applies a connected-layer projection independently at each timestep, sharing the same weights across the sequence.
    	     * Unlike a recurrent cell, it has no hidden state.
    	     * @param {Number} units output size per timestep. Default is `32`.
    	     * @param {String} activation_function specify the activation function for this layer (Available: sigmoid, relu, tanh, linear, softmax). Default is `relu`.
    	     * @param {Boolean} return_sequence default value is `true`. If `false`, outputs only the final timestep's output vector. If `true`, outputs every timestep's output vector.
    	     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
    	     * @returns {Object} `positional dense` layer config
    	     */
    	    positionalDense(units = 32, activation_function = "relu", return_sequence = true, useBias = true) {
    	        if (!activation_function || !units || units <= 0) {
    	            throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);
    	        }

    	        let function_name = activation_function.toLowerCase();

    	        if (!activation[function_name]) {
    	            throw new Error(errFlags.ACTIVATION_TYPE_ERR);
    	        }

    	        return {
    	            layer_name: "Positional Dense",
    	            activation_function: activation[function_name],
    	            units: units,
    	            useBias: useBias,
    	            return_sequence: return_sequence,
    	            shapeType: "sequential",
    	            isParametric: true,
    	            feedforward: (data) => pd.feedforward(data),
    	        }
    	    }

    	}

    	layers = Layers;
    	return layers;
    }

    var parser;
    var hasRequiredParser;

    function requireParser () {
    	if (hasRequiredParser) return parser;
    	hasRequiredParser = 1;
    	const Layers = requireLayers();

    	/**
    	 * Use to parse the model adn restructure it back
    	 * @param {Array<Object>} model_layers 
    	 * @param {Array<Float32Array>} weights 
    	 * @param {Array<Float32Array>} biases 
    	 * @param {Boolean} freezeWeights 
    	 * @returns {Array<Object>}
    	 */
    	const parseModel= (model_layers, weights, biases) => {

    	    const layerBuilder = new Layers();
    	    let paramPointer = 0;

    	    const layers = model_layers.map(layerData => {


    	        let newLayer;

    	        if (layerData.layer_name === "Connected Layer") {
    	            newLayer = layerBuilder.connectedLayer(layerData.layer_size, layerData.activation_function_name, layerData.useBias);
    	            newLayer.weightShape = layerData.weightShape;
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	        }
    	        else if (layerData.layer_name === "Convolutional Layer") {
    	            newLayer = layerBuilder.convolutionalLayer(layerData.filters, layerData.strides, layerData.kernel_size, layerData.activation_function_name, layerData.padding, layerData.useBias);
    	            newLayer.weightShape = layerData.weightShape;
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	        } 
    	        else if (layerData.layer_name === "Max Pooling") {
    	            newLayer = layerBuilder.maxPooling(layerData.poolSize, layerData.strides, layerData.padding);
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	        }
    	        else if (layerData.layer_name === "Embedding Layer") {
    	            const vocabSize = layerData.vocabSize;
    	            const embeddingDim = layerData.embeddingDim;
    	            const sequence_length = layerData.maxSequenceLength;
    	            const outputSize = sequence_length * embeddingDim;
    	            newLayer = layerBuilder.embeddingLayer(vocabSize, embeddingDim, sequence_length);
    	            newLayer.inputShape = [1, 1, sequence_length];
    	            newLayer.outputShape = [1, 1, embeddingDim, sequence_length];
    	            newLayer.weightShape = [vocabSize, embeddingDim];
    	            newLayer.outputSize = outputSize;
    	        }
    	        else if (layerData.layer_name === "Recurrent Cell") {
    	            const units = layerData.units;
    	            const return_sequence = layerData.return_sequence || false;
    	            newLayer = layerBuilder.recurrentCell(units, layerData.activation_function_name, return_sequence, layerData.useBias);
    	            newLayer.weightShape = layerData.weightShape;
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	            newLayer.seqLen = layerData.maxSequenceLength || 1;
    	        }
    	        else if (layerData.layer_name === "Trans Convolution") {
    	            const filters = layerData.filters;
    	            const strides = layerData.strides;
    	            const kernelSize = layerData.kernel_size;
    	            newLayer = layerBuilder.transConvLayer(filters, strides, kernelSize, layerData.activation_function_name, layerData.padding, layerData.useBias);
    	            newLayer.weightShape = layerData.weightShape;
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	        }
    	        else if (layerData.layer_name === "Reshape") {
    	            newLayer = layerBuilder.reshape(layerData.targetShape);
    	            newLayer.weightShape = layerData.weightShape;
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	        }
    	        else if (layerData.layer_name === "Simple Attention") {
    	            newLayer = layerBuilder.simpleAttention(layerData.useCausalMasking, layerData.useBias);
    	            newLayer.weightShape = layerData.weightShape;
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	            newLayer.dkRoot = layerData.dkRoot;
    	            newLayer.embedDim = layerData.embeddingDim;
    	            newLayer.seqLen = layerData.maxSequenceLength;
    	        }
    	        else if (layerData.layer_name === "Multi Head Attention") {
    	            newLayer = layerBuilder.multiHeadAttention(layerData.numHeads, layerData.useCausalMasking, layerData.useBias);
    	            newLayer.weightShape = layerData.weightShape;
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	            newLayer.dkRoot = layerData.dkRoot;
    	            newLayer.embedDim = layerData.embeddingDim;
    	            newLayer.seqLen = layerData.maxSequenceLength;
    	            newLayer.numHeads = layerData.numHeads;
    	            newLayer.headDim = layerData.headDim;
    	            newLayer.useCausalMasking = layerData.useCausalMasking;
    	        }
    	        else if (layerData.layer_name === "Layer Normalization") {
    	            newLayer = layerBuilder.layerNorm(layerData.eps);
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	            newLayer.weightShape = layerData.weightShape;
    	        }
    	        else if (layerData.layer_name === "Residual Start") {
    	            newLayer = layerBuilder.residualStart();
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	            newLayer.weightShape = layerData.weightShape;
    	        }
    	        else if (layerData.layer_name === "Residual End") {
    	            newLayer = layerBuilder.residualEnd();
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	            newLayer.weightShape = layerData.weightShape;
    	        }
    	        else if (layerData.layer_name === "Positional Dense") {
    	            // Old saved models always returned the full sequence, so default to true when field is missing.
    	            const return_sequence = layerData.return_sequence ?? true;
    	            newLayer = layerBuilder.positionalDense(layerData.units, layerData.activation_function_name, return_sequence, layerData.useBias);
    	            newLayer.weightShape = layerData.weightShape;
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	            newLayer.seqLen = layerData.maxSequenceLength || 1;
    	        }
    	        else if (layerData.layer_name === "Sinusoidal Encoding") {
    	            newLayer = layerBuilder.sinusoidalEncoding();
    	            newLayer.inputShape = layerData.inputShape;
    	            newLayer.outputShape = layerData.outputShape;
    	            newLayer.embeddingDim = layerData.embeddingDim;
    	            newLayer.maxSequenceLength = layerData.maxSequenceLength;
    	        }
    	        else {
    	            throw new Error(`Unknown layer type '${layerData.layer_name}' in model. The model may not be compatible with this version of Neurex Runtime.`);
    	        }

    	        // assign back layer IDs to all layer types
    	        newLayer.layerID = layerData.layerID;

    	        if (layerData.isParametric) {  
    	            newLayer.weights = weights[paramPointer];
    	            newLayer.biases = biases[paramPointer] || [];
    	            paramPointer++;
    	        }
    	        
    	        return newLayer;
    	    });

    	    return layers;
    	};

    	parser = {
    	    parseModel
    	};
    	return parser;
    }

    var core;
    var hasRequiredCore;

    function requireCore () {
    	if (hasRequiredCore) return core;
    	hasRequiredCore = 1;
    	/**
    	  * this runtime version only needs feedforward related functions
    	  */

    	// import necessary modules
    	const { parseModel } = requireParser();

    	class Runtime {
    	    constructor () {
    	        this.num_layers = 0;
    	        this.input_size = 1;
    	        this.input_shape = [1, 1, 1];
    	        this.output_shape = [];
    	        this.currentShape = null;
    	        this.currentSize = null;
    	        this.output_size = 0;
    	        this.layers = []; // layers (except input type layers) and their details will store here

    	        this.miscellaneous = null;
    	    }

    	    /**
    	     * 
    	     * @param {String} model - path to your model
    	     */
    	    async loadSavedModel(modelData, options = {}) {
    	        const showLog = options?.showLog ? true : false;

    	        if (!modelData || typeof modelData !== 'object') {
    	            throw new TypeError('A parsed JSON model object is required.');
    	        }

    	        if (this.layers.length > 0) {
    	            throw new Error('A model is already loaded in this Runtime instance.');
    	        }

    	        if (!Array.isArray(modelData.layers) || !Array.isArray(modelData.weights) || !Array.isArray(modelData.biases)) {
    	            throw new TypeError('Model data must include layers, weights, and biases arrays.');
    	        }

    	        if (modelData.layers.length === 0) {
    	            throw new TypeError('Model data must include at least one layer.');
    	        }

    	        const parameterLayerCount = modelData.layers.filter(layer => layer?.isParametric).length;
    	        if (modelData.weights.length !== parameterLayerCount || modelData.biases.length !== parameterLayerCount) {
    	            throw new TypeError(`Model data has ${parameterLayerCount} parametric layers but ${modelData.weights.length} weight arrays and ${modelData.biases.length} bias arrays.`);
    	        }
    	        if (!modelData.weights.every(Array.isArray) || !modelData.biases.every(Array.isArray)) {
    	            throw new TypeError('Each model weight and bias entry must be an array.');
    	        }

    	        const weights = modelData.weights.map(w => new Float32Array(w));
    	        const biases = modelData.biases.map(b => new Float32Array(b));

    	        const layers = parseModel(modelData.layers, weights, biases);

    	        // Commit model state only after parsing succeeds.
    	        this.miscellaneous = modelData.miscellaneous;
    	        this.num_layers = layers.length;
    	        this.input_shape = modelData.input_shape;
    	        this.input_size = modelData.input_size;
    	        this.layers = layers;

    	        let totalWeights = 0;
    	        let totalBiases = 0;

    	        for (const layer of layers) {
    	            if (layer.isParametric) {
    	                totalWeights += layer.weights.length;
    	                totalBiases += layer.biases.length;
    	            }
    	        }

    	        if (showLog) {
    	            console.log('[SUCCESS] Model loaded successfully');
    	            console.log("Total layers:", layers.length);
    	            console.log("Total parameters:", totalWeights + totalBiases);
    	        }
    	    }

    	    /**
    	     * @method get_miscellaneous_data
    	     * @returns {Object} Saved miscellaneous data upon model saving
    	     */
    	    get_miscellaneous_data() {
    	        return this.miscellaneous;
    	    }

    	    /**
    	     *  @method predict()
    	        @param {Array} input - input data 
    	        @returns Array of predictions
    	        @throws Error when there's shape mismatch and no input data

    	     produces predictions based on the input data
    	    */
    	    async predict(input) {
    	        if (this.layers.length === 0) {
    	            throw new Error('No model is loaded in this Runtime instance.');
    	        }

    	        if (!Array.isArray(input)) {
    	            throw new TypeError('Input must be an array of samples.');
    	        }

    	        const outputs = [];
    	        for (const sample of input) {
    	            if (!Array.isArray(sample) && !(sample instanceof Float32Array)) {
    	                throw new TypeError('Each input sample must be an array or Float32Array.');
    	            }

    	            const inputData = sample instanceof Float32Array
    	                ? sample
    	                : new Float32Array(sample.flat(Infinity));

    	            if (inputData.length !== (this.input_shape[0] * this.input_shape[1] * this.input_shape[2]) || inputData.length !== this.input_size) {
    	                throw new Error(`Input shape mismatch: received ${inputData.length} values; expected [${this.input_shape}] or ${this.input_size}.`);
    	            }

    	            const { predictions } = this.#Feedforward(inputData);
    	            outputs.push(predictions);
    	        }

    	        return outputs;
    	    }

    	    // ========= Private methods =======
    	    // forward propagation
    	    #Feedforward(input) {
    	        let current_input = input;
    	        let all_layer_outputs = [input];
    	        let zs = [];

    	        for (let layer_index = 0; layer_index < this.num_layers; layer_index++) {

    	            const current_layer = this.layers[layer_index];

    	            const feedforwardData = {
    	                input: current_input,
    	                layerData: current_layer
    	            };

    	            const { outputs, z_values } = current_layer.feedforward(feedforwardData);

    	            zs.push(z_values);
    	            current_input = outputs;
    	            all_layer_outputs.push(current_input);
    	        }


    	        return {
    	            predictions: current_input, 
    	            activations : all_layer_outputs,
    	            zs: zs
    	        };
    	    }
    	}

    	core = Runtime;
    	return core;
    }

    var tokenizer;
    var hasRequiredTokenizer;

    function requireTokenizer () {
    	if (hasRequiredTokenizer) return tokenizer;
    	hasRequiredTokenizer = 1;
    	// Marks the last symbol of a word so BPE can learn suffixes (e.g. "ing</w>").
    	const BPE_END_OF_WORD = "</w>";
    	const BPE_SPECIAL_TOKENS = ["<PAD>", "<UNK>"];
    	// NUL keeps pair keys unambiguous (symbols themselves never contain NUL).
    	const BPE_PAIR_SEPARATOR = "\u0000";

    	const tokenize = (sentence, options) => {
    	    const tokenize = sentence.toLowerCase().match(/<\/?[\p{L}][\p{L}\p{N}-]*>|[\p{L}]+(?:'[\p{L}]+)*|\p{N}+|[^\p{L}\p{N}\s]/gu) || [];
    	    
    	    // if user wants to automatically pad the tokenized words
    	    if (options) {
    	        const minLength = options?.minLen ?? 10;
    	        const filler = options?.filler ?? "<NONE>";

    	        if (tokenize.length < minLength) {
    	            const neededPad = Math.abs(tokenize.length - minLength);
    	            for (let i = 0; i < neededPad; i++) {
    	                tokenize.push(filler); // raw token strings with filler
    	            }
    	        }
    	    }

    	    return tokenize;
    	};

    	function splitBySyllables(sentence) {
    	    // Regex to approximate English syllables
    	    const syllableRegex = /[^aeiouy]*[aeiouy]+(?:[^aeiouy]*$|[^aeiouy](?=[^aeiouy]))?/gi;

    	    return sentence.toLowerCase().trim().split(/\s+/).flatMap(token => {
    	        // 1. Separate leading punctuation, core word, and trailing punctuation
    	        const match = token.match(/^([^\w]*)(.*?)([^\w]*)$/);
    	        if (!match) return [token];

    	        const [, leadingPunct, word, trailingPunct] = match;
    	        if (!word) return [token]; // Token was only punctuation (e.g., "—")

    	        // 2. Break the clean word into syllables
    	        const syllables = word.match(syllableRegex) || [word];

    	        // 3. Reattach punctuation to the first and last syllables
    	        syllables[0] = leadingPunct + syllables[0];
    	        syllables[syllables.length - 1] += trailingPunct;

    	        return syllables;
    	    });
    	}

    	const buildVocab = (sentences, tokenization_level = "word-level") => {

    	    if (tokenization_level.toLowerCase() === "word-level") {
    	        const data = Array.isArray(sentences)
    	            ? sentences
    	            : [sentences];

    	        return ["<PAD>", "<UNK>", ...new Set(data.flatMap(tokenize))];
    	    }
    	    else if (tokenization_level.toLowerCase() === "sub-word-level") {
    	        const data = Array.isArray(sentences)
    	            ? sentences
    	            : [sentences];

    	        return ["<PAD>", "<UNK>", ...new Set(data.flatMap(splitBySyllables))];
    	    }
    	    else {
    	        console.error("[ERROR] Unknown tokenization strategy: ",tokenization_level);
    	        throw new Error("UNKOWN_TOKENIZATION_STRATEGY");
    	    }
    	    
    	};

    	const buildWord2Id = (vocab) => {
    	    const SPECIAL_TOKENS = ["<PAD>", "<UNK>"];
    	    return Object.fromEntries(
    	        [...new Set([...SPECIAL_TOKENS, ...vocab])].map((word, i) => [word, i])
    	    );
    	};

    	// Encode now just uses the pre-built word2id
    	const Encode = (sentence, word2id, options) => {
    	    // Accept either an options object or a plain number for `max_length`.
    	    const encodeOptions = typeof options === "number" ? { max_length: options } : (options || {});
    	    const max_length = encodeOptions.max_length ?? 10;
    	    const padding_position = encodeOptions.padding_position || "right"; // default is right
    	    const tokenization_level = encodeOptions.tokenization_level || "word-level";
    	    const padId = word2id["<PAD>"] ?? 0;
    	    const getTokenId = (token) => {
    	        const specialToken = token.toUpperCase();
    	        const vocabToken = BPE_SPECIAL_TOKENS.includes(specialToken) ? specialToken : token;
    	        return word2id[vocabToken] ?? word2id["<UNK>"];
    	    };

    	    let token_array;

    	    if (tokenization_level.toLowerCase() === "word-level") {
    	        token_array = tokenize(sentence).map(getTokenId);
    	    }
    	    else if (tokenization_level.toLowerCase() === "sub-word-level") {
    	        token_array = splitBySyllables(sentence).map(getTokenId);
    	    }
    	    else {
    	        console.error("[ERROR] Unknown tokenization strategy: ",tokenization_level);
    	        throw new Error("UNKOWN_TOKENIZATION_STRATEGY");
    	    }

    	    // sentences has different lengths, so we either pad (append 0s) or truncate the encoded input sentence
    	    
    	    // this block ensures to pad the input if it's less than the given max length
    	    if (token_array.length < max_length) {
    	        const needed_length = max_length - token_array.length;
    	        const pad = new Array(needed_length).fill(padId);

    	        if (padding_position.toLowerCase() === "left") {
    	            token_array = [...pad, ...token_array];
    	        }
    	        else {
    	            token_array = [...token_array, ...pad];
    	        }
    	        
    	    }
    	    // this block is for truncating if the tokenize input is longer than the set maximumn length
    	    else if (token_array.length > max_length) {
    	        token_array.length = max_length;
    	    }

    	    return token_array;
    	};


    	/**
    	 * Byte-Pair Encoding (`BPE`) is a subword tokenization algorithm that builds a vocabulary by repeatedly merging the most frequent adjacent pairs of characters or bytes in a text corpus
    	 *
    	 * @param {string|string[]} corpus A sentence or an array of sentences.
    	 * @param {{ type?: string, vocabSize?: number }} [options]
    	 * @returns {{ type: string, vocabSize: number, vocab: string[], word2id: Object, merges: Array<[string, string]>, encode: Function, decode: Function }}
    	 */
    	const BPE_text_tokenizer = (corpus, options = {}) => {
    	    const requestedVocabSize = Number.isInteger(options.vocabSize) ? options.vocabSize : 8000;

    	    if (requestedVocabSize < BPE_SPECIAL_TOKENS.length + 1) {
    	        throw new Error("INVALID_VOCAB_SIZE: vocabSize must be at least 3");
    	    }
    	    if (typeof corpus !== "string" && !Array.isArray(corpus)) {
    	        throw new Error("INVALID_CORPUS: expected a string or an array of strings");
    	    }

    	    // "low" -> ["l", "o", "w</w>"]
    	    const splitWordIntoSymbols = (word) => {
    	        const symbols = Array.from(word);
    	        if (symbols.length > 0) {
    	            symbols[symbols.length - 1] += BPE_END_OF_WORD;
    	        }
    	        return symbols;
    	    };

    	    // Counts adjacent symbol pairs across every word, weighted by word frequency.
    	    const countBpePairs = (wordFrequencies) => {
    	        const pairCounts = new Map();

    	        for (const [symbols, frequency] of wordFrequencies) {
    	            for (let i = 0; i < symbols.length - 1; i++) {
    	                const pairKey = symbols[i] + BPE_PAIR_SEPARATOR + symbols[i + 1];
    	                pairCounts.set(pairKey, (pairCounts.get(pairKey) || 0) + frequency);
    	            }
    	        }

    	        return pairCounts;
    	    };

    	    // Replaces every occurrence of `left` + `right` in `symbols` with the merged
    	    // symbol. Mutates the array in place (its reference is the Map key).
    	    const applyBpeMerge = (symbols, left, right) => {
    	        let i = 0;
    	        while (i < symbols.length - 1) {
    	            if (symbols[i] === left && symbols[i + 1] === right) {
    	                symbols.splice(i, 2, left + right);
    	                // Stay at `i`: the merged symbol may pair with the next one.
    	            } else {
    	                i++;
    	            }
    	        }
    	    };

    	    // Tokenize the corpus with the existing word tokenizer and count words.
    	    const sentences = Array.isArray(corpus) ? corpus : [corpus];
    	    const wordTokenCounts = new Map();

    	    for (const sentence of sentences) {
    	        for (const token of tokenize(String(sentence))) {
    	            wordTokenCounts.set(token, (wordTokenCounts.get(token) || 0) + 1);
    	        }
    	    }

    	    if (wordTokenCounts.size === 0) {
    	        throw new Error("EMPTY_CORPUS: no tokens were found in the corpus");
    	    }

    	    // Each unique word is stored as its current symbols + corpus frequency.
    	    const wordFrequencies = new Map();
    	    for (const [token, frequency] of wordTokenCounts) {
    	        wordFrequencies.set(splitWordIntoSymbols(token), frequency);
    	    }

    	    // Start the vocabulary with special tokens and every character in the corpus.
    	    const vocabulary = new Set(BPE_SPECIAL_TOKENS);
    	    for (const symbols of wordFrequencies.keys()) {
    	        for (const symbol of symbols) {
    	            vocabulary.add(symbol);
    	        }
    	    }

    	    // clean token string for decoding. Removes any token attached to a word token when training BPE vocabulary
    	    const clean = (string) => string.replace(/<\/w>$/, "");

    	    // final clean ensuring punctuation is properly set (e.g: The decoded text is "How are you ?". It should be: "How are you?")
    	    const setPunctuations = (string) => string.trim().replace(/\s+/g, " ").replace(/\s+((?![\p{Ps}\p{Pi}])\p{P})/gu, "$1");

    	    const merges = [];

    	    // Learn merges until the vocabulary reaches the requested size.
    	    while (vocabulary.size < requestedVocabSize) {
    	        const pairCounts = countBpePairs(wordFrequencies);

    	        let bestPairKey = null;
    	        let bestPairCount = 0;

    	        for (const [pairKey, count] of pairCounts) {
    	            if (count > bestPairCount) {
    	                bestPairCount = count;
    	                bestPairKey = pairKey;
    	            }
    	        }

    	        if (bestPairKey === null) {
    	            break; // No adjacent pairs remain (all words are single symbols).
    	        }

    	        const [left, right] = bestPairKey.split(BPE_PAIR_SEPARATOR);
    	        merges.push([left, right]);
    	        vocabulary.add(left + right);

    	        for (const symbols of wordFrequencies.keys()) {
    	            applyBpeMerge(symbols, left, right);
    	        }
    	    }

    	    const vocab = [...vocabulary];
    	    const word2id = Object.fromEntries(vocab.map((token, index) => [token, index]));
    	    const padId = word2id["<PAD>"];
    	    const unkId = word2id["<UNK>"];

    	    // Applies the learned merges, in rank order, to a single word.
    	    const encodeWord = (word) => {
    	        const symbols = splitWordIntoSymbols(word);

    	        for (const [left, right] of merges) {
    	            applyBpeMerge(symbols, left, right);
    	        }

    	        return symbols.map((symbol) => (word2id[symbol] ?? unkId));
    	    };

    	    /**
    	     * Encodes text into token IDs.
    	     *
    	     * @param {string} text Input sentence or prompt.
    	     * @param {{ maxLength?: number, padding_position?: "left"|"right" }} [encodeOptions]
    	     * @returns {number[]} Token IDs. When `maxLength` is given, the result is
    	     * truncated to it and padded with `<PAD>` (id 0) to reach that length.
    	     */
    	    const encode = (text, encodeOptions = {}) => {
    	        const maxLength = encodeOptions.maxLength;
    	        const paddingPosition = (encodeOptions.padding_position || "right").toLowerCase();

    	        let ids = tokenize(String(text)).flatMap(encodeWord);

    	        if (Number.isInteger(maxLength) && maxLength > 0) {
    	            if (ids.length > maxLength) {
    	                ids = ids.slice(0, maxLength);
    	            } else if (ids.length < maxLength) {
    	                const padding = new Array(maxLength - ids.length).fill(padId);
    	                ids = paddingPosition === "left" ? [...padding, ...ids] : [...ids, ...padding];
    	            }
    	        }

    	        return ids;
    	    };

    	    const decode = (array_tokens, word2id) => {
    	        let decoded_text = "";
    	        const id_to_token = Object.fromEntries(
    	            Object.entries(word2id).map(([token, token_id]) => [token_id, token])
    	        );

    	        for (const token_id of array_tokens) {
    	            const token_string = id_to_token[token_id];
    	            if (token_string === undefined) {
    	                throw new Error(`INVALID_TOKEN_ID: ${token_id}`);
    	            }
    	            if (token_string !== "<PAD>") {
    	                decoded_text += ` ${clean(token_string)}`;
    	            }
    	        }


    	        return setPunctuations(decoded_text);
    	    };

    	    return {
    	        vocabSize: vocab.length,
    	        vocab,
    	        word2id,
    	        merges,
    	        encode,
    	        decode
    	    };
    	};

    	tokenizer = {
    	    tokenize,
    	    buildVocab,
    	    buildWord2Id,
    	    Encode,
    	    BPE_text_tokenizer
    	};
    	return tokenizer;
    }

    var neurexRuntime;
    var hasRequiredNeurexRuntime;

    function requireNeurexRuntime () {
    	if (hasRequiredNeurexRuntime) return neurexRuntime;
    	hasRequiredNeurexRuntime = 1;
    	// const Runtime = require('./core/core.js');
    	// const { buildVocab, buildWord2Id, Encode, tokenize } = require('./preprocessor/tokenizer.js')

    	// exports.Runtime = Runtime;

    	const Runtime = requireCore();
    	const { buildVocab, buildWord2Id, Encode, tokenize, BPE_text_tokenizer } = requireTokenizer();


    	// under `NeurexRuntime` namespace, they can use the exported module like this:
    	// 
    	// const nrx = new NeurexRuntime.Runtime(); // this is the runtime class
    	// 
    	// const vocab = NeurexRuntime.buildVocab(extracted_text_data);
    	// const word2ID_output = NeurexRuntime.buildWord2Id(vocab);
    	// const encoded_data = NeurexRuntime.Encode("Hello World", word2ID_output, 20);
    	neurexRuntime = {
    	  Runtime,
    	  buildVocab,
    	  buildWord2Id,
    	  Encode,
    	  tokenize,
    	  BPE_text_tokenizer
    	};
    	return neurexRuntime;
    }

    var neurexRuntimeExports = requireNeurexRuntime();

    const { 
        Runtime, 
        buildVocab,
        buildWord2Id,
        Encode,
        tokenize,
        BPE_text_tokenizer
    } = neurexRuntimeExports;

    exports.BPE_text_tokenizer = BPE_text_tokenizer;
    exports.Encode = Encode;
    exports.Runtime = Runtime;
    exports.buildVocab = buildVocab;
    exports.buildWord2Id = buildWord2Id;
    exports.tokenize = tokenize;

    Object.defineProperty(exports, '__esModule', { value: true });

}));
