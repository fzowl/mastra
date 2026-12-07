import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import packageJson from '../../package.json';
import { VoyageRelevanceScorer } from '../reranker';
import { VoyageTextEmbeddingModelV2 } from '../text-embedding';

// These tests use the real Voyage SDK and replace only the network, so they
// show what actually goes over the wire.
const fetchMock = vi.fn();

function jsonResponse(body: unknown) {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } });
}

const embeddingResponse = { object: 'list', data: [{ object: 'embedding', embedding: [0.1], index: 0 }], model: 'm' };

describe('Voyage client requests', () => {
  const originalEnv = process.env;

  beforeEach(() => {
    fetchMock.mockReset();
    fetchMock.mockImplementation(async () => jsonResponse(embeddingResponse));
    vi.stubGlobal('fetch', fetchMock);
    process.env = { ...originalEnv };
    delete process.env.VOYAGE_API_KEY;
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    process.env = originalEnv;
  });

  function lastRequest() {
    const [url, init] = fetchMock.mock.calls.at(-1)!;
    return { url: String(url), headers: new Headers(init.headers) };
  }

  it('sends the model in X-Voyage-Model and registers Mastra as wrapper', async () => {
    // voyage-code-4 has no documented token limit, so no tokenizer is involved.
    const model = new VoyageTextEmbeddingModelV2({ model: 'voyage-code-4', apiKey: 'pa-test' });
    await model.doEmbed({ values: ['hello'] });

    const { headers } = lastRequest();
    expect(headers.get('X-Voyage-Model')).toBe('voyage-code-4');
    expect(headers.get('X-Voyage-Wrapper')).toBe(`mastra/${packageJson.version}`);
    expect(headers.get('User-Agent')).toMatch(/^voyageai-typescript\//);
  });

  it('sends the same headers from the reranker', async () => {
    fetchMock.mockImplementation(async () =>
      jsonResponse({ object: 'list', data: [{ index: 0, relevance_score: 0.5 }] }),
    );
    const scorer = new VoyageRelevanceScorer({ model: 'rerank-3', apiKey: 'pa-test' });
    await scorer.getRelevanceScore('q', 'd');

    const { url, headers } = lastRequest();
    expect(url).toBe('https://api.voyageai.com/v1/rerank');
    expect(headers.get('X-Voyage-Model')).toBe('rerank-3');
    expect(headers.get('X-Voyage-Wrapper')).toBe(`mastra/${packageJson.version}`);
  });

  it('uses the Voyage AI host for pa- keys', async () => {
    await new VoyageTextEmbeddingModelV2({ model: 'voyage-code-4', apiKey: 'pa-test' }).doEmbed({ values: ['x'] });
    expect(lastRequest().url).toBe('https://api.voyageai.com/v1/embeddings');
  });

  it('uses the MongoDB host for al- keys', async () => {
    await new VoyageTextEmbeddingModelV2({ model: 'voyage-code-4', apiKey: 'al-test' }).doEmbed({ values: ['x'] });
    expect(lastRequest().url).toBe('https://ai.mongodb.com/v1/embeddings');
  });

  it('picks the host from the key in VOYAGE_API_KEY too', async () => {
    process.env.VOYAGE_API_KEY = 'al-from-env';
    await new VoyageTextEmbeddingModelV2({ model: 'voyage-code-4' }).doEmbed({ values: ['x'] });
    expect(lastRequest().url).toBe('https://ai.mongodb.com/v1/embeddings');
  });

  it('lets an explicit baseUrl win over the key', async () => {
    await new VoyageTextEmbeddingModelV2({
      model: 'voyage-code-4',
      apiKey: 'al-test',
      baseUrl: 'https://eu.ai.mongodb.com/v1',
    }).doEmbed({ values: ['x'] });
    expect(lastRequest().url).toBe('https://eu.ai.mongodb.com/v1/embeddings');
  });
});
