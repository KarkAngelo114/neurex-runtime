/**
 * Neurex follows a Plugin-style architecture where in modifications on the core engine (the core file) are minimal and the logic are exposed by these methods of the Layers class.
 * This allows the library to be extensible, flexible, and clean separation of concern without touching the core engine
 * Read here about Plugin-style architecture: https://medium.com/omarelgabrys-blog/plug-in-architecture-dec207291800
 */

 /**
  * this runtime version only needs feedforward related functions
  */

const activation = require('../core/bindings/entry');

// import modular functions of different layers. 
const inputConfig = require('./layer_functions/inputLayer');
const ann = require('./layer_functions/connectedLayer');
const cnn = require('./layer_functions/convolutionalLayer');
const maxpool = require('./layer_functions/maxPooling');
const embedding = require('./layer_functions/embeddingLayer');
const rnn = require('./layer_functions/recurrentCell');
const transConv = require('./layer_functions/transConv');
const reshaper = require('./layer_functions/reshape');
const simple_attention = require('./layer_functions/simpleAttention');
const mha = require("./layer_functions/MultiHeadAttention");
const normModule = require('./layer_functions/layerNorm');


class Layers {
    constructor () {
        this.weights = [];
        this.biases = [];
        this.weightGrads = [];
        this.biaeGrads = [];
    }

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
        if (targetShape.some(n => !n || n <= 0)) throw new Error(`[ERROR]------- Values should never be 0, null or a negative value.`);

        return {
            layer_name: 'Reshape',
            targetShape: targetShape,
            isParametric: false,
            feedforward: (input) => reshaper.feedforward(input),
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
        if (vocabSize <= 0 || embeddingDim <= 0 || maxSequenceLength <= 0) throw new Error(`VocabSize or embeddingDim should not be a negative number or 0. vocabSize: ${vocabSize} | embeddingDim: ${embeddingDim} | maxSequenceLength: ${maxSequenceLength}`);

        return {
            layer_name:"Embedding Layer",
            vocabSize: vocabSize,
            embeddingDim: embeddingDim,
            maxSequenceLength: maxSequenceLength,
            feedforward: (input, current_layer, pointer) => embedding.feedforward(input, current_layer, pointer),
        }
    }

    /**
     * @method connectedLayer
     * @param {Number} layer_size specify the number of neuron for this layer. Default is `5`
     * @param {String} activation specify the activation function for this layer (Available: sigmoid, relu, tanh, linear, softmax). Default is `relu`.
     * @throws {Error} When activation function is undefined (no activation is provided) or layer size is not provided or it's 0
     * @returns {Object}
     *
     * Allows you to build a layer with number of neurons and the activation function to use in a layer. Stacking more layers will
     * build connected layers or multilayer perceptron
     */
    connectedLayer(layer_size = 5, activation_function = 'relu', useBias = true) {
        try {

            if (!activation_function || !layer_size || layer_size <= 0) {
                throw new Error(`[ERROR]------- Layer Error | Activation function: ${activation_function} | layer size: ${layer_size}`);
            }

            let function_name = activation_function.toLowerCase();

            if (!activation[function_name] || !activation.derivatives[function_name]) {
                throw new Error(`[ERROR]------- Activation function '${function_name}' or its derivative not found or invalid,`);
            }

            return {
                layer_name: "Connected Layer", 
                activation_function: activation[function_name], 
                derivative_activation_function: activation.derivatives[function_name],
                layer_size: layer_size,
                isParametric: true,
                useBias: useBias,
                feedforward: (input, current_layer, pointer) => ann.feedforward(input, current_layer, pointer),
            };
        }
        catch (error) {
            console.log(error.message);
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
     * @throws {Error} - if any of the parameters are invalid.
     * @returns {Object}
     *
     * Allows you to add convolutional layers in your model architecture in sequential building.
     */
    convolutionalLayer(filters = 1, strides = 1, kernel_size = [3, 3], activation_function = 'relu', padding = 'same', useBias = true) {
        try {
            if (!filters || filters <= 0) throw new Error(`[ERROR]-------- Filters cannot be empty, less than or equal to 0. Filters: ${filters}`);
            if (!strides || strides <= 0) throw new Error(`[ERROR]-------- Strides cannot be empty, less that or equal to 0. Strides: ${strides}`);
            if (!kernel_size || kernel_size.length == 0 || (kernel_size[0] <= 0 || kernel_size[1] <= 0)) throw new Error(`[ERROR]------- Kernels cannot be empty, nor it's height or width is less than or equal to 0. Kernel size: ${kernel_size}`);
            if (!activation_function || activation_function == undefined || activation_function == null || activation_function === "") throw new Error(`[ERROR]-------- activation_function cannot be empty, null or undefined.`);
            if (!padding || padding == undefined || padding == null || padding === "") throw new Error(`[ERROR]-------- Padding cannot be empty, null or undefined.`);

            // check if the padding is same/valid, otherwise throw error
            let paddings = ["same", "valid"];
            if (!paddings.includes(padding.toLowerCase())) {
                throw new Error(`[ERROR]------- ${padding.toLowerCase()} is invalid. Use 'same' or 'valid' only`);
            }

            // check if the activation function is valid
            const function_name = activation_function.toLowerCase();

            if (!activation[function_name] || !activation.derivatives[function_name]) {
                throw new Error(`[ERROR]------- Activation function '${function_name}' or its derivative not found or invalid,`);
            }

            return {
                layer_name: "Convolutional Layer",
                activation_function: activation[function_name],
                derivative_activation_function: activation.derivatives[function_name],
                kernel_size: kernel_size,
                filters: filters,
                padding: padding.toLowerCase(),
                strides: strides,
                isParametric: true,
                useBias: useBias,
                feedforward: (input, current_layer, pointer) => cnn.feedforward(input, current_layer, pointer),
            }
        }
        catch (error) {
            console.error(error);
            process.exit(1);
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
            if (poolSize[0] <= 0 || poolSize[1] <= 0) {
                throw new Error(`[ERROR]------- pool size value cannot be 0 or a negative value`);
            }

            // check if the padding is same/valid, otherwise throw error
            let paddings = ["same", "valid"];
            if (!paddings.includes(padding.toLowerCase())) {
                throw new Error(`[ERROR]------- ${padding.toLowerCase()} is invalid. Use 'same' or 'valid' only`);
            }

            if (!strides || strides <= 0) throw new Error(`[ERROR]-------- Strides cannot be empty, less that or equal to 0. Strides: ${strides}`);

            return {
                layer_name: "Max Pooling",
                poolSize: poolSize,
                padding: padding,
                strides: strides,
                isParametric: false,
                feedforward: (input, current_layer, pointer) => maxpool.feedforward(input, current_layer, pointer),
            }
        }
        catch (error) {
            console.error(error);
            process.exit(1);
        }
    }

    /**
     * 
     * @param {Number} units This is the number of hidden units (neurons) in the layer. It dictates the dimensionality of the layer's output space and its internal memory state. 
     * @param {String} activation_function The activation function applied to the internal hidden state. Default value is `tanh`.
     * @param {Boolean} return_sequence default value is `false`. If `false`, Outputs only the final hidden state vector at the very last time step. If set to `true`, Outputs the hidden state vector for every single time step in the sequence. Must be set to `true` if another RNN layer follows.
     */
    recurrentCell(units, activation_function = "tanh", return_sequence = false, useBias = true) {
        try {
            let function_name = activation_function.toLowerCase();

            if (!activation[function_name] || !activation.derivatives[function_name])  throw new Error(`[ERROR]------- Activation function '${function_name}' or its derivative not found or invalid.`);
            if (!units || units <= 0) throw new Error(`[ERROR]------- Units cannot be null, negative integer or a 0. | Units: ${units}`);

            return {
                layer_name: "Recurrent Cell", 
                activation_function: activation[function_name], 
                derivative_activation_function: activation.derivatives[function_name],
                units: units,
                return_sequence: return_sequence,
                isParametric: true,
                useBias: useBias,
                feedforward: (input, current_layer, pointer) => rnn.feedforward(input, current_layer, pointer),
            }
        }
        catch (error) {
            console.error(error);
            process.exit(1);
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
     * @param {Array<Number>} inputShape use to determine the shape of the input going to this layer, especially if the input comes from layers that works on 1D inputs (e.g. connected layers -> trans convolution where usual output shape of connected layers are [1, 1, outputSize])
     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
     * @return {Object} transConv layer configs
     * @throws {Error} if any of the parameters are invalid.
     */
    transConvLayer(filters = 1, strides = 1, kernel_size = [3, 3], activation_function = 'relu', padding = "Same", inputShape = [28, 28, 1], useBias = true) {
        try {
            if (!filters || filters <= 0) throw new Error(`[ERROR]-------- Filters cannot be empty, less than or equal to 0. Filters: ${filters}`);
            if (!strides || strides <= 0) throw new Error(`[ERROR]-------- Strides cannot be empty, less that or equal to 0. Strides: ${strides}`);
            if (!kernel_size || kernel_size.length == 0 || (kernel_size[0] <= 0 || kernel_size[1] <= 0)) throw new Error(`[ERROR]------- Kernels cannot be empty, nor it's height or width is less than or equal to 0. Kernel size: ${kernel_size}`);
            if (!activation_function || activation_function == undefined || activation_function == null || activation_function === "") throw new Error(`[ERROR]-------- activation_function cannot be empty, null or undefined.`);
            if (!padding || padding == undefined || padding == null || padding === "") throw new Error(`[ERROR]-------- Padding cannot be empty, null or undefined.`);
            if (inputShape.some(num => !(num > 0))) throw new Error('[ERROR]------- Input shape values should not be null, undefined, 0 or a negative number')

            // check if the padding is same/valid, otherwise throw error
            let paddings = ["same", "valid"];
            if (!paddings.includes(padding.toLowerCase())) {
                throw new Error(`[ERROR]------- ${padding.toLowerCase()} is invalid. Use 'same' or 'valid' only`);
            }

            // check if the activation function is valid
            const function_name = activation_function.toLowerCase();

            if (!activation[function_name] || !activation.derivatives[function_name]) {
                throw new Error(`[ERROR]------- Activation function '${function_name}' or its derivative not found or invalid,`);
            }

            return {
                layer_name: "Trans Convolution",
                activation_function: activation[function_name],
                derivative_activation_function: activation.derivatives[function_name],
                kernel_size: kernel_size,
                filters: filters,
                padding: padding.toLowerCase(),
                strides: strides,
                inputShape: inputShape,
                isParametric: true,
                useBias: useBias,
                feedforward: (input, current_layer, pointer) => transConv.feedforward(input, current_layer, pointer),
            }
        }
        catch (error) {
            console.error(error);
            process.exit(1);
        }
    }

    /**
     * @method `simpleAttention` layer is the implementation of an attention mechanism in its basic form.
     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
     * @return {Object} simple attention layer configs
     */
    simpleAttention(useBias = true) {

        let function_name = "softmax";// default is softmax

        return {
            layer_name: "Simple Attention",
            useBias: useBias,
            activation_function: activation[function_name], 
            derivative_activation_function: activation.derivatives[function_name],
            isParametric: true,
            useBias: useBias,
            feedforward: (input, current_layer, pointer) => simple_attention.feedforward(input, current_layer, pointer),
        };
    }

    /**
     * @method `multiHeadAttention` is the advance and improved variant of the existing `simpleAttention`. It splits Q, K, and V into different parts called `heads`
     * @param {number} numHeads Total number of attention heads. Default is `8.`
     * @param {boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
     * @returns {object} multiHeadAttention config
     */
    multiHeadAttention(numHeads = 8, useBias = true) {
        try {
            if (numHeads <= 0 || !numHeads) {
                throw new Error("Num heads cannot be 0, null, or a negative number")
            }
            
            let function_name = "softmax";// same for the simpleAttention, default is softmax

            return {
                layer_name: "Multi Head Attention",
                useBias: useBias,
                activation_function: activation[function_name], 
                derivative_activation_function: activation.derivatives[function_name],
                isParametric: true,
                useBias: useBias,
                numHeads: numHeads,
                shapeType: "sequential",
                feedforward: (input, current_layer, pointer) => mha.feedforward(input, current_layer, pointer),
            }

        }
        catch (error) {
            console.error(error);
            process.exit(1);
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
            feedforward: (input, current_layer, pointer) => normModule.feedforward(input, current_layer, pointer),
        }
    }
}

module.exports = Layers;
