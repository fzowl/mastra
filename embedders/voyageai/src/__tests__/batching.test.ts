import { describe, it, expect, vi } from 'vitest';
import { countTokens, splitIntoBatches } from '../batching';

describe('splitIntoBatches', () => {
  it('keeps everything in one batch when no limit is hit', () => {
    expect(splitIntoBatches(['a', 'b', 'c'], 1000, [{ weights: [1, 1, 1], max: 10 }])).toEqual([['a', 'b', 'c']]);
  });

  it('splits when the token total would exceed the limit', () => {
    const batches = splitIntoBatches(['a', 'b', 'c', 'd'], 1000, [{ weights: [60, 60, 30, 30], max: 100 }]);
    expect(batches).toEqual([['a'], ['b', 'c'], ['d']]);
  });

  it('allows a batch to reach the limit exactly', () => {
    expect(splitIntoBatches(['a', 'b'], 1000, [{ weights: [50, 50], max: 100 }])).toEqual([['a', 'b']]);
  });

  it('splits by item count when there is no token limit', () => {
    const items = Array.from({ length: 2500 }, (_, i) => i);
    const batches = splitIntoBatches(items, 1000);
    expect(batches.map(b => b.length)).toEqual([1000, 1000, 500]);
  });

  it('returns the items in their original order across batches', () => {
    const items = Array.from({ length: 50 }, (_, i) => i);
    const weights = items.map(i => (i % 7) * 10 + 5);
    const batches = splitIntoBatches(items, 8, [{ weights, max: 120 }]);
    expect(batches.length).toBeGreaterThan(1);
    expect(batches.flat()).toEqual(items);
    for (const batch of batches) {
      expect(batch.length).toBeLessThanOrEqual(8);
      expect(batch.reduce((total, i) => total + weights[i]!, 0)).toBeLessThanOrEqual(120);
    }
  });

  it('sends an item that exceeds the limit on its own instead of dropping it', () => {
    const batches = splitIntoBatches(['a', 'huge', 'b'], 1000, [{ weights: [10, 500, 10], max: 100 }]);
    expect(batches).toEqual([['a'], ['huge'], ['b']]);
  });

  it('respects every limit', () => {
    const batches = splitIntoBatches(['a', 'b', 'c'], 1000, [
      { weights: [10, 10, 10], max: 100 },
      { weights: [9000, 9000, 9000], max: 16000 },
    ]);
    expect(batches).toEqual([['a'], ['b'], ['c']]);
  });

  it('returns no batches for no items', () => {
    expect(splitIntoBatches([], 1000, [{ weights: [], max: 10 }])).toEqual([]);
  });
});

describe('countTokens', () => {
  it('returns one SDK token count per text', async () => {
    const tokenize = vi.fn().mockResolvedValue([{ ids: [1, 2, 3] }, { ids: [1] }]);
    const counts = await countTokens({ tokenize } as any, 'voyage-4', ['a b c', 'd']);
    expect(counts).toEqual([3, 1]);
    expect(tokenize).toHaveBeenCalledWith(['a b c', 'd'], 'voyage-4');
  });

  it('fails instead of guessing when the tokenizer returns fewer results than texts', async () => {
    const tokenize = vi.fn().mockResolvedValue([{ ids: [1] }]);
    await expect(countTokens({ tokenize } as any, 'voyage-4', ['a', 'b'])).rejects.toThrow(
      'returned 1 results for 2 texts',
    );
  });

  it('does not call the tokenizer for no texts', async () => {
    const tokenize = vi.fn();
    expect(await countTokens({ tokenize } as any, 'voyage-4', [])).toEqual([]);
    expect(tokenize).not.toHaveBeenCalled();
  });
});
