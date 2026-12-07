/**
 * Token-aware request batching for Voyage AI by MongoDB.
 *
 * Voyage limits every request by the number of inputs and by the total number of tokens.
 * Token counts come from the official SDK tokenizer (`client.tokenize`), never from an estimate.
 */

import type { VoyageAIClient } from 'voyageai';

/** A per-request budget: `weights[i]` is what item `i` costs, `max` is what one request may carry. */
export interface BatchLimit {
  weights: number[];
  max: number;
}

/**
 * Split items into consecutive batches so that no batch holds more than `maxItems` items
 * or exceeds any of the given limits. Order is preserved: concatenating the batches returns
 * the items exactly as given. An item that exceeds a limit on its own is sent alone so the
 * API can report it.
 */
export function splitIntoBatches<T>(items: T[], maxItems: number, limits: BatchLimit[] = []): T[][] {
  const batches: T[][] = [];
  let current: T[] = [];
  let totals = limits.map(() => 0);

  for (let i = 0; i < items.length; i++) {
    const weights = limits.map(limit => limit.weights[i] ?? 0);
    const overflows = current.length >= maxItems || limits.some((limit, l) => totals[l]! + weights[l]! > limit.max);

    if (current.length > 0 && overflows) {
      batches.push(current);
      current = [];
      totals = limits.map(() => 0);
    }

    current.push(items[i]!);
    totals = totals.map((total, l) => total + weights[l]!);
  }

  if (current.length > 0) {
    batches.push(current);
  }

  return batches;
}

/**
 * Count tokens with the SDK tokenizer, one count per text.
 */
export async function countTokens(client: VoyageAIClient, model: string, texts: string[]): Promise<number[]> {
  if (texts.length === 0) return [];
  const results = await client.tokenize(texts, model);
  if (results.length !== texts.length) {
    throw new Error(`Voyage tokenizer returned ${results.length} results for ${texts.length} texts.`);
  }
  return results.map(result => result.ids.length);
}
