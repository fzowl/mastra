---
'@mastra/voyageai': minor
---

Fixed embedding requests failing when the Voyage tokenizer wasn't installed, and brought the package up to date with Voyage AI by MongoDB.

**Batching fixes**

- `@huggingface/transformers` is now a dependency, so token counting works out of the box. Before, every text embedding call failed without it.
- Requests are split by the current Voyage limits: 120,000 tokens for `voyage-code-3`, `voyage-finance-2` and `voyage-law-2` (they were capped at 32,000), and 1,000 inputs for all models. `voyage-code-4` has no documented token limit, so it's only split by input count.
- Contextualized and multimodal embeddings are now split into several requests when they exceed the limits. Results keep the order of your inputs.

**Contextualized embeddings**

Pass one string per document and Voyage splits it into chunks. The chunk texts come back in `chunkTexts`.

```typescript
import { voyageContextualizedEmbedding } from '@mastra/voyageai';

const contextual = voyageContextualizedEmbedding('voyage-context-4');
const { embeddings, chunkCounts, chunkTexts } = await contextual.doEmbed({
  values: ['The full text of the first document...', 'The full text of the second document...'],
  inputType: 'document',
});
```

Passing documents you already split as `string[][]` still works but is deprecated. A `string[]` input needs `inputType` set to `document` or `query`.

**Rerankers**

Added `voyage.reranker3` (`rerank-3`) and `voyage.reranker3lite` (`rerank-3-lite`). The default reranker is still `rerank-2.5`.

**SDK update**

Updated the `voyageai` SDK to 0.6.1. API keys that start with `al-` now use `https://ai.mongodb.com/v1` automatically, and an explicit `baseUrl` still wins. Requests now identify Mastra as the wrapper in the `X-Voyage-Wrapper` header.

Renamed Voyage AI to Voyage AI by MongoDB in the docs and package description.
