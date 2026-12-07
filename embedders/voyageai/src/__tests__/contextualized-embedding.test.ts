import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { VoyageContextualizedEmbeddingModel } from '../contextualized-embedding';

const mockContextualizedEmbed = vi.fn();
const mockTokenize = vi.fn();

vi.mock('voyageai', () => {
  return {
    VoyageAIClient: class MockVoyageAIClient {
      contextualizedEmbed = mockContextualizedEmbed;
      tokenize = mockTokenize;
      appendClientMetadata = vi.fn();
    },
  };
});

/** SDK result for documents, each with the given chunk texts. */
function sdkResult(docs: string[][], withText = true) {
  return {
    results: docs.map((chunks, index) => ({
      index,
      embeddings: chunks.map((_, c) => [index, c]),
      chunkTexts: withText ? chunks : undefined,
    })),
    totalTokens: 1,
  };
}

const originalEnv = process.env;

describe('VoyageContextualizedEmbeddingModel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    process.env = { ...originalEnv, VOYAGE_API_KEY: 'test-api-key' };
    mockTokenize.mockImplementation((texts: string[]) =>
      Promise.resolve(texts.map(() => ({ tokens: [], ids: new Array(10) }))),
    );
  });
  afterEach(() => {
    process.env = originalEnv;
  });

  describe('documents as one string each', () => {
    it('lets Voyage chunk documents with a 32,000 token chunk size and returns the chunks', async () => {
      mockContextualizedEmbed.mockResolvedValue(sdkResult([['a1', 'a2'], ['b1']]));
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4' });

      const result = await model.doEmbed({ values: ['doc a', 'doc b'], inputType: 'document' });

      expect(mockContextualizedEmbed).toHaveBeenCalledTimes(1);
      expect(mockContextualizedEmbed).toHaveBeenCalledWith(
        expect.objectContaining({
          inputs: ['doc a', 'doc b'],
          model: 'voyage-context-4',
          inputType: 'document',
          enableAutoChunking: true,
          chunkSize: 32_000,
        }),
      );
      expect(result.embeddings).toEqual([
        [0, 0],
        [0, 1],
        [1, 0],
      ]);
      expect(result.chunkCounts).toEqual([2, 1]);
      expect(result.chunkTexts).toEqual([['a1', 'a2'], ['b1']]);
    });

    it('does not auto-chunk queries and sends them as a flat list', async () => {
      mockContextualizedEmbed.mockResolvedValue(sdkResult([['q']]));
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-3' });

      expect(await model.embedQuery('q')).toEqual([0, 0]);

      const request = mockContextualizedEmbed.mock.calls[0][0];
      expect(request).toMatchObject({ inputs: ['q'], inputType: 'query' });
      expect(request).not.toHaveProperty('enableAutoChunking');
      expect(request).not.toHaveProperty('chunkSize');
    });

    it('requires an input type instead of guessing one', async () => {
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4' });
      await expect(model.doEmbed({ values: ['doc'] })).rejects.toThrow("require inputType 'document'");
      expect(mockContextualizedEmbed).not.toHaveBeenCalled();
    });

    it('uses the input type from config or provider options', async () => {
      mockContextualizedEmbed.mockResolvedValue(sdkResult([['x']]));
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4', inputType: 'document' });
      await model.doEmbed({ values: ['doc'] });
      expect(mockContextualizedEmbed.mock.calls[0][0]).toMatchObject({ enableAutoChunking: true });

      await model.doEmbed({ values: ['q'], providerOptions: { voyage: { inputType: 'query' } } });
      expect(mockContextualizedEmbed.mock.calls[1][0]).not.toHaveProperty('enableAutoChunking');
    });

    it('omits chunk texts when the API did not return them', async () => {
      mockContextualizedEmbed.mockResolvedValue(sdkResult([['a']], false));
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4' });
      const result = await model.doEmbed({ values: ['doc'], inputType: 'document' });
      expect(result).not.toHaveProperty('chunkTexts');
    });

    it('splits documents over the 120,000 token request limit and keeps their order', async () => {
      // 3 documents of 50,000 tokens each: two fit in 120,000, three do not.
      mockTokenize.mockImplementation((texts: string[]) =>
        Promise.resolve(texts.map(() => ({ tokens: [], ids: new Array(50_000) }))),
      );
      mockContextualizedEmbed
        .mockResolvedValueOnce(sdkResult([['a'], ['b']]))
        .mockResolvedValueOnce(sdkResult([['c']]));
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4' });

      const result = await model.doEmbedGrouped({ values: ['a', 'b', 'c'], inputType: 'document' });

      expect(mockContextualizedEmbed).toHaveBeenCalledTimes(2);
      expect(mockContextualizedEmbed.mock.calls[0][0].inputs).toEqual(['a', 'b']);
      expect(mockContextualizedEmbed.mock.calls[1][0].inputs).toEqual(['c']);
      expect(result.embeddingsByDocument).toEqual([[[0, 0]], [[1, 0]], [[0, 0]]]);
      expect(result.chunkTexts).toEqual([['a'], ['b'], ['c']]);
    });

    it('splits by the 1000 document limit', async () => {
      const docs = Array.from({ length: 1001 }, (_, i) => `doc${i}`);
      mockContextualizedEmbed
        .mockResolvedValueOnce(sdkResult(Array.from({ length: 1000 }, () => ['x'])))
        .mockResolvedValueOnce(sdkResult([['x']]));
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4' });

      const result = await model.doEmbed({ values: docs, inputType: 'document' });

      expect(mockContextualizedEmbed.mock.calls.map(c => c[0].inputs.length)).toEqual([1000, 1]);
      expect(result.chunkCounts).toHaveLength(1001);
    });

    it('sends no request for no values', async () => {
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4' });
      expect(await model.doEmbed({ values: [], inputType: 'document' })).toEqual({ embeddings: [], chunkCounts: [] });
      expect(mockContextualizedEmbed).not.toHaveBeenCalled();
    });
  });

  describe('pre-chunked documents (deprecated string[][])', () => {
    it('sends nested chunks as before, without auto-chunking', async () => {
      mockContextualizedEmbed.mockResolvedValue(sdkResult([['a1', 'a2'], ['b1']]));
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4' });

      const result = await model.doEmbed({
        values: [['a1', 'a2'], ['b1']],
        inputType: 'document',
      });

      const request = mockContextualizedEmbed.mock.calls[0][0];
      expect(request.inputs).toEqual([['a1', 'a2'], ['b1']]);
      expect(request).not.toHaveProperty('enableAutoChunking');
      expect(request).not.toHaveProperty('chunkSize');
      expect(result.chunkCounts).toEqual([2, 1]);
    });

    it('splits by the 32,000 token limit that applies without auto-chunking, counting all chunks of a document', async () => {
      // Each chunk is 10,000 tokens; document 1 has 2 chunks (20,000), document 2 has 2 (20,000).
      mockTokenize.mockImplementation((texts: string[]) =>
        Promise.resolve(texts.map(() => ({ tokens: [], ids: new Array(10_000) }))),
      );
      mockContextualizedEmbed
        .mockResolvedValueOnce(sdkResult([['a1', 'a2']]))
        .mockResolvedValueOnce(sdkResult([['b1', 'b2']]));
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-3' });

      await model.doEmbed({
        values: [
          ['a1', 'a2'],
          ['b1', 'b2'],
        ],
        inputType: 'document',
      });

      expect(mockContextualizedEmbed.mock.calls.map(c => c[0].inputs)).toEqual([[['a1', 'a2']], [['b1', 'b2']]]);
    });

    it('splits by the 16,000 total chunk limit', async () => {
      const big = Array.from({ length: 10_000 }, (_, i) => `c${i}`);
      mockTokenize.mockImplementation((texts: string[]) =>
        Promise.resolve(texts.map(() => ({ tokens: [], ids: [1] }))),
      );
      mockContextualizedEmbed.mockResolvedValue(sdkResult([['x']]));
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-3' });

      await model.doEmbed({ values: [big, big], inputType: 'document' });

      expect(mockContextualizedEmbed).toHaveBeenCalledTimes(2);
    });

    it('rejects a mix of strings and string arrays', async () => {
      const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4' });
      await expect(model.doEmbed({ values: ['doc', ['a', 'b']] as any, inputType: 'document' })).rejects.toThrow(
        'all strings or all string arrays',
      );
      expect(mockContextualizedEmbed).not.toHaveBeenCalled();
    });
  });

  it('passes output dimension and data type through', async () => {
    mockContextualizedEmbed.mockResolvedValue(sdkResult([['x']]));
    const model = new VoyageContextualizedEmbeddingModel({ model: 'voyage-context-4', outputDimension: 256 });
    await model.doEmbed({ values: ['doc'], inputType: 'document', outputDtype: 'int8' });
    expect(mockContextualizedEmbed.mock.calls[0][0]).toMatchObject({ outputDimension: 256, outputDtype: 'int8' });
  });
});
