
 /**
  * this runtime version only needs feedforward related functions
  */

// import necessary modules
const { parseModel } = require('./parser.js');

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
        let current_input = input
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

module.exports = Runtime;