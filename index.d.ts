/**
 * A browser-compatible library for running inference in the browser.
 */

export interface modelLoadingOption {
    /** Whether to log model-loading details. */
    showLog?: boolean;
}

export type TokenizationLevel = "word-level" | "sub-word-level";

export interface TokenizeOptions {
    /** Pad the token list to at least this length. */
    minLen?: number;
    /** Token to append when padding. */
    filler?: string;
}

export interface TokenizerTrainOptions {
    /** target vocabulary size, including `<PAD>` and `<UNK>`. Defaults to `8000` */
    vocabSize?: number;
}

/** options for `Tokenizer.encode()` */
 export interface TokenizerEncodeOptions {
    /** when provided, token IDs are truncated or padded to exactly this length */
    maxLength?: number;
    /** side where `<PAD>` tokens are added when the input is shorter than `maxLength`. Defaults to `"right"` */
    padding_position?: "left" | "right";
}

/** a tokenizer returned by `BPE_text_tokenizer()` */
export interface Tokenizer {
    /** tokenizer algorithm used, currently always `"bpe"` */
    type: string;
    /** number of tokens in the vocabulary */
    vocabSize: number;
    /** learned vocabulary, indexed by token ID */
    vocab: string[];
    /** maps each token string to its token ID */
    word2id: { [token: string]: number };
    /** learned BPE merge rules, in rank order */
    merges: Array<[string, string]>;
    /** encodes text into token IDs, optionally padded/truncated to `maxLength` */
    encode(text: string, options?: TokenizerEncodeOptions): number[];
    /** decodes token IDs to text, ignoring `<PAD>` tokens */
    decode(token_array: number[], word2id: { [token: string]: number }): string;
}

export interface EncodeOptions {
    /** Maximum length of the encoded token sequence. */
    max_length?: number;
    /** Whether padding is added to the beginning or end of the sequence. */
    padding_position?: "left" | "right";
    /** Tokenization strategy used before encoding. */
    tokenization_level?: TokenizationLevel;
}

export class Runtime {
    /** Returns the miscellaneous data stored with the loaded model. */
    get_miscellaneous_data(): any;

    /**
     * Loads a parsed JSON model.
     * @param modelData Parsed model data.
     * @param options Model-loading options.
     */
    loadSavedModel(modelData: object, options: modelLoadingOption): Promise<void>;

    /**
     * Produces predictions for a batch of inputs.
     * @param input Input samples, each flattened to the model's input shape.
     */
    predict(input: Array<number[] | Float32Array>): Promise<Float32Array[]>;
}

/**
 * Tokenizes a corpus into unique words, symbols, or approximate syllables.
 */
export function buildVocab(
    corpus: string | string[],
    tokenization_level?: TokenizationLevel
): string[];

/** Assigns unique numeric IDs to vocabulary tokens. */
export function buildWord2Id(vocab: string[]): Record<string, number>;

/** Tokenizes and encodes a sentence, padding or truncating it to the requested length. */
export function Encode(
    sentence: string,
    word2id: Record<string, number>,
    options?: number | EncodeOptions
): number[];

/** Tokenizes a sentence into words, symbols, and numbers. */
export function tokenize(sentence: string, options?: TokenizeOptions): string[];


/**
 * @function BPE_text_tokenizer is a subword tokenization method that builds a vocabulary by repeatedly merging the most frequent adjacent pairs of characters or bytes in a training corpus.
 * @param {String | Array<String>} corpus a sentence or an array of sentences
 * @param {TokenizerTrainOptions} options training options
 * @returns {Tokenizer} a trained tokenizer with an `encode(text, options)` method
 */
export function BPE_text_tokenizer(corpus: string | string[], options?: TokenizerTrainOptions): Tokenizer;