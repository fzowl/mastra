/**
 * VoyageAI Contextualized Chunk Embedding Model
 *
 * Embeds text chunks with document context, addressing the "context loss" problem
 * that occurs when documents are split into individual chunks.
 *
 * Each chunk receives an embedding that reflects both its independent meaning
 * AND its position within the broader document context.
 */

import type { VoyageAIClient } from 'voyageai';
import { countTokens, splitIntoBatches } from './batching';
import type { BatchLimit } from './batching';
import { createVoyageClient } from './client';
import type {
  VoyageContextModel,
  VoyageContextualizedEmbeddingConfig,
  VoyageProviderOptions,
  VoyageInputType,
  VoyageOutputDimension,
  VoyageOutputDtype,
} from './types';
import { CONTEXTUALIZED_MODEL_INFO } from './types';

/** Chunk size, in tokens, for server-side auto-chunking. 32,000 is the maximum Voyage accepts. */
const AUTO_CHUNK_SIZE = 32_000;

/** Embeddings of one input document, in chunk order. */
interface DocumentEmbeddings {
  embeddings: number[][];
  /** Chunk texts, present when the API returned them for the document. */
  chunkTexts?: string[];
}

/**
 * Convert our input type to VoyageAI SDK's expected format
 */
function toSdkInputType(inputType: VoyageInputType | undefined): 'query' | 'document' | undefined {
  if (inputType === null) return undefined;
  return inputType;
}

/**
 * VoyageAI Contextualized Chunk Embedding Model
 *
 * Note: This does NOT implement EmbeddingModelV2<string> because every input document
 * yields one embedding per chunk, so the result is not one vector per input.
 *
 * Two input shapes are accepted:
 *
 * - `string[]` (recommended): one string per document. With `inputType: 'document'` Voyage splits
 *   each document into chunks on its own (auto-chunking, chunk size 32,000 tokens) and returns
 *   one embedding per chunk, plus the chunk texts. With `inputType: 'query'` every string is one
 *   query and yields one embedding. An input type is required for this shape.
 * - `string[][]` (deprecated): documents that are already split into chunks, one inner array per
 *   document. Voyage does not chunk these. Prefer the `string[]` shape.
 *
 * @example
 * ```typescript
 * const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4' });
 *
 * // Embed whole documents, Voyage chunks them
 * const docResult = await model.doEmbed({
 *   values: ['Leafy Inc Q2 2024... Revenue grew 15%...', 'Acme Corp announced... The merger will...'],
 *   inputType: 'document',
 * });
 * console.log(docResult.chunkCounts, docResult.chunkTexts);
 *
 * // Embed queries
 * const queryResult = await model.doEmbed({
 *   values: ['What was Leafy Inc revenue growth?'],
 *   inputType: 'query',
 * });
 * ```
 */
export class VoyageContextualizedEmbeddingModel {
  readonly provider = 'voyage' as const;
  readonly modelId: string;
  readonly maxEmbeddingsPerCall = 1000; // Max inputs
  readonly maxTotalChunks = 16000; // Max total chunks across all inputs
  readonly supportsParallelCalls = true;

  private client: VoyageAIClient;
  private config: VoyageContextualizedEmbeddingConfig;

  constructor(config: VoyageContextualizedEmbeddingConfig) {
    this.modelId = config.model;
    this.config = config;
    this.client = createVoyageClient(config);
  }

  /**
   * Generate contextualized embeddings
   *
   * @param args.values - `string[]`: one string per document (Voyage chunks `document` inputs).
   *   `string[][]` (deprecated): documents already split into chunks.
   * @param args.inputType - 'query' for search queries, 'document' for content being indexed
   * @param args.outputDimension - Output embedding dimension (256, 512, 1024, or 2048)
   * @param args.outputDtype - Output data type
   * @param args.providerOptions - Runtime options to override config
   * @returns Flattened embeddings (one per chunk across all documents), the chunk count per document,
   *   and the chunk texts per document when Voyage returned them
   */
  async doEmbed(args: {
    values: string[] | string[][];
    inputType?: VoyageInputType;
    outputDimension?: VoyageOutputDimension;
    outputDtype?: VoyageOutputDtype;
    abortSignal?: AbortSignal;
    headers?: Record<string, string>;
    providerOptions?: VoyageProviderOptions;
  }): Promise<{ embeddings: number[][]; chunkCounts: number[]; chunkTexts?: string[][] }> {
    const documents = await this.embedDocuments(args);

    return {
      embeddings: documents.flatMap(doc => doc.embeddings),
      chunkCounts: documents.map(doc => doc.embeddings.length),
      ...chunkTextsOf(documents),
    };
  }

  /**
   * Generate contextualized embeddings and return grouped by document
   *
   * @param args - Same as doEmbed
   * @returns Embeddings grouped by document, and the chunk texts per document when Voyage returned them
   */
  async doEmbedGrouped(args: {
    values: string[] | string[][];
    inputType?: VoyageInputType;
    outputDimension?: VoyageOutputDimension;
    outputDtype?: VoyageOutputDtype;
    abortSignal?: AbortSignal;
    headers?: Record<string, string>;
    providerOptions?: VoyageProviderOptions;
  }): Promise<{ embeddingsByDocument: number[][][]; chunkTexts?: string[][] }> {
    const documents = await this.embedDocuments(args);

    return {
      embeddingsByDocument: documents.map(doc => doc.embeddings),
      ...chunkTextsOf(documents),
    };
  }

  /**
   * Generate a query embedding
   *
   * @param query - The search query text
   * @returns Single embedding vector
   */
  async embedQuery(query: string): Promise<number[]> {
    const result = await this.doEmbed({
      values: [query],
      inputType: 'query',
    });
    return result.embeddings[0] ?? [];
  }

  /**
   * Generate document chunk embeddings with context
   *
   * @deprecated Pre-split chunks use the deprecated `string[][]` input. Pass whole documents to
   * `doEmbed` as `string[]` with `inputType: 'document'` and let Voyage chunk them.
   * @param chunks - Array of text chunks from the same document
   * @returns Array of embeddings, one per chunk
   */
  async embedDocumentChunks(chunks: string[]): Promise<number[][]> {
    const result = await this.doEmbed({
      values: [chunks],
      inputType: 'document',
    });
    return result.embeddings;
  }

  /**
   * Embed the input documents in as many requests as the Voyage limits require.
   * Results are returned in input order.
   */
  private async embedDocuments(args: {
    values: string[] | string[][];
    inputType?: VoyageInputType;
    outputDimension?: VoyageOutputDimension;
    outputDtype?: VoyageOutputDtype;
    providerOptions?: VoyageProviderOptions;
  }): Promise<DocumentEmbeddings[]> {
    const { values, providerOptions } = args;

    // Merge config with runtime options (runtime takes precedence)
    const inputType = toSdkInputType(args.inputType ?? providerOptions?.voyage?.inputType ?? this.config.inputType);
    const outputDimension =
      args.outputDimension ?? providerOptions?.voyage?.outputDimension ?? this.config.outputDimension;
    const outputDtype = args.outputDtype ?? providerOptions?.voyage?.outputDtype ?? this.config.outputDtype;

    if (values.length === 0) return [];

    const preChunked = isPreChunked(values);

    // Auto-chunking only works for documents given as one string each; Voyage answers 400 for
    // queries and for pre-chunked inputs.
    let autoChunk = false;
    if (!preChunked) {
      if (inputType === 'document') {
        autoChunk = true;
      } else if (inputType !== 'query') {
        throw new Error(
          `Contextualized embeddings with a string[] input require inputType 'document' (Voyage chunks each string) or 'query', got ${String(inputType)}. Pass nested string[][] to embed pre-chunked documents.`,
        );
      }
    }

    // Request limits: with auto-chunking the total is capped by maxRequestTokens (120K), without it by the
    // context length (32K), as listed on https://docs.voyageai.com/docs/contextualized-chunk-embeddings. Pre-chunked requests are also capped at 16,000 chunks in total.
    const info = CONTEXTUALIZED_MODEL_INFO[this.modelId as VoyageContextModel];
    const maxRequestTokens = autoChunk ? info?.maxRequestTokens : info?.maxInputTokens;

    const limits: BatchLimit[] = [];
    if (maxRequestTokens !== undefined) {
      const texts = preChunked ? (values as string[][]).flat() : (values as string[]);
      const tokens = await countTokens(this.client, this.modelId, texts);
      limits.push({
        weights: preChunked ? sumPerDocument(values as string[][], tokens) : tokens,
        max: maxRequestTokens,
      });
    }
    if (preChunked) {
      limits.push({ weights: (values as string[][]).map(doc => doc.length), max: this.maxTotalChunks });
    }

    const batches = splitIntoBatches<string | string[]>(
      values as Array<string | string[]>,
      this.maxEmbeddingsPerCall,
      limits,
    );

    const documents: DocumentEmbeddings[] = [];
    for (const batch of batches) {
      const result = await this.client.contextualizedEmbed({
        inputs: batch as string[] | string[][],
        model: this.modelId,
        inputType,
        outputDimension: outputDimension,
        outputDtype: outputDtype,
        ...(autoChunk ? { enableAutoChunking: true, chunkSize: AUTO_CHUNK_SIZE } : {}),
      });

      // Structure: result.results[docIndex].embeddings[chunkIndex]
      for (const doc of [...result.results].sort((a, b) => a.index - b.index)) {
        documents.push({ embeddings: doc.embeddings, chunkTexts: doc.chunkTexts });
      }
    }

    return documents;
  }
}

/**
 * Whether the values are documents already split into chunks. Mixed shapes are rejected.
 */
function isPreChunked(values: string[] | string[][]): values is string[][] {
  const nested = (values as unknown[]).filter(Array.isArray).length;
  if (nested !== 0 && nested !== values.length) {
    throw new Error('Contextualized embedding values must be all strings or all string arrays, not a mix.');
  }
  return nested > 0;
}

/**
 * Sum per-text token counts back into one count per document.
 */
function sumPerDocument(documents: string[][], tokens: number[]): number[] {
  let offset = 0;
  return documents.map(doc => {
    const sum = tokens.slice(offset, offset + doc.length).reduce((total, count) => total + count, 0);
    offset += doc.length;
    return sum;
  });
}

/**
 * Chunk texts per document, only when the API returned them for every document.
 */
function chunkTextsOf(documents: DocumentEmbeddings[]): { chunkTexts?: string[][] } {
  const texts = documents.map(doc => doc.chunkTexts);
  return texts.length > 0 && texts.every((t): t is string[] => t !== undefined) ? { chunkTexts: texts } : {};
}

/**
 * Create a VoyageAI contextualized chunk embedding model
 *
 * @param config - Model configuration or model name string
 * @returns VoyageContextualizedEmbeddingModel instance
 *
 * @example
 * ```typescript
 * // With model name only
 * const model = createVoyageContextualizedEmbedding('voyage-context-3');
 *
 * // With full config
 * const model = createVoyageContextualizedEmbedding({
 *   model: 'voyage-context-3',
 *   outputDimension: 512,
 * });
 *
 * // Embed whole documents, Voyage chunks them
 * const result = await model.doEmbed({
 *   values: ['First document...', 'Second document...'],
 *   inputType: 'document',
 * });
 * ```
 */
export function createVoyageContextualizedEmbedding(
  config: VoyageContextualizedEmbeddingConfig | VoyageContextModel,
): VoyageContextualizedEmbeddingModel {
  const normalizedConfig: VoyageContextualizedEmbeddingConfig = typeof config === 'string' ? { model: config } : config;
  return new VoyageContextualizedEmbeddingModel(normalizedConfig);
}
